"""Sampling pipeline: load data -> fit -> sample -> save."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from src.sample.base import WaveformSampler, TargetSampler
from src.sample.io import load_h5, save_h5

logger = logging.getLogger(__name__)

WAVEFORM_REGISTRY: dict[str, type[WaveformSampler]] = {}
TARGET_REGISTRY: dict[str, type[TargetSampler]] = {}


def _ensure_registries() -> None:
    """Lazy-import concrete sampler classes to avoid circular imports."""
    if WAVEFORM_REGISTRY:
        return
    from src.sample.sampler.PPCASampler import PPCASampler
    from src.sample.sampler.VAESampler import VAESampler
    from src.sample.sampler.NewVAESampler import ConvVAESampler
    from src.sample.sampler.KDE3DSampler import KDETargetSampler

    WAVEFORM_REGISTRY.update({
        "PPCA": PPCASampler,
        "VAE": VAESampler,
        "ConvVAE": ConvVAESampler,
    })
    TARGET_REGISTRY.update({
        "KDE": KDETargetSampler,
    })


class SamplingPipeline:
    """End-to-end: load H5 -> fit waveform + target models -> sample -> save.

    Parameters
    ----------
    config : dict
        Loaded from a YAML file (see ``src/sample/configs/``).  Expected keys::

            n_samples, input_h5, output_h5, save_mode,
            waveform: {type, ...sampler params},
            target:   {type, ...sampler params}
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config

    def run(self) -> dict[str, Any]:
        _ensure_registries()
        cfg = self.config

        n_samples = int(cfg["n_samples"])
        input_h5 = str(cfg["input_h5"])
        output_h5 = str(cfg.get("output_h5", "data/real/combined_samples.h5"))
        save_mode = str(cfg.get("save_mode", "overwrite"))

        wf_cfg = dict(cfg["waveform"])
        tg_cfg = dict(cfg.get("target", {"type": "KDE"}))

        wf_type = wf_cfg.pop("type")
        tg_type = tg_cfg.pop("type")

        if wf_type not in WAVEFORM_REGISTRY:
            raise ValueError(f"Unknown waveform sampler: {wf_type}. "
                             f"Available: {list(WAVEFORM_REGISTRY)}")
        if tg_type not in TARGET_REGISTRY:
            raise ValueError(f"Unknown target sampler: {tg_type}. "
                             f"Available: {list(TARGET_REGISTRY)}")

        model_path = wf_cfg.pop("model_path", None)

        logger.warning(f"Pipeline: waveform={wf_type}, target={tg_type}, n={n_samples}"
                       + (f", model_path={model_path}" if model_path else ""))

        # 1. Load
        logger.warning("1. Loading data...")
        time_intervals, waveforms, targets, keys = load_h5(input_h5)

        # 2. Fit or load waveform model
        if model_path:
            logger.warning(f"2. Loading pre-trained waveform model from {model_path}...")
            wf_cls = WAVEFORM_REGISTRY[wf_type]
            if not hasattr(wf_cls, "load_model"):
                raise ValueError(
                    f"Sampler {wf_type} does not support load_model(). "
                    "Only VAE / ConvVAE support loading from checkpoint."
                )
            wf_sampler: WaveformSampler = wf_cls.load_model(model_path)
        else:
            logger.warning("2. Fitting waveform model...")
            wf_sampler: WaveformSampler = WAVEFORM_REGISTRY[wf_type](wf_cfg)
            wf_sampler.fit(waveforms)

        # 3. Fit target model
        logger.warning("3. Fitting target model...")
        tg_sampler: TargetSampler = TARGET_REGISTRY[tg_type](tg_cfg)
        tg_sampler.fit(targets)

        # 4. Sample
        logger.warning(f"4. Generating {n_samples} samples...")
        gen_waveforms = wf_sampler.sample(n_samples)
        gen_targets = tg_sampler.sample(n_samples)

        # 5. Build time grid from first sample's intervals
        time_template = time_intervals[0]
        time_grid = np.cumsum(time_template.astype(np.float64))
        params = cfg.get("params", {})
        time_start = float(params.get("time_start", 0.0))
        if time_start == 0.0:
            try:
                import scripts.raw2real as r2r
                time_start = float(r2r.CONFIG["params"]["time_start"])
            except Exception:
                pass
        time_grid += time_start

        # 6. Save
        logger.warning("5. Saving...")
        saved_file = save_h5(
            output_h5,
            gen_waveforms,
            gen_targets,
            time_grid.astype(np.float32),
            sampler_type=wf_type,
            sampler_config=cfg,
            save_mode=save_mode,
        )

        # 7. Optionally save model weights (VAE/ConvVAE)
        if hasattr(wf_sampler, "save_model"):
            try:
                model_path = wf_sampler.save_model()
                logger.warning(f"Model weights saved to: {model_path}")
            except Exception as e:
                logger.warning(f"Model weight saving failed: {e}")

        logger.warning("Pipeline complete.")

        return {
            "original_data_info": {
                "n_original_samples": len(keys),
                "waveform_shape": waveforms.shape,
                "target_shape": targets.shape,
            },
            "generated_data_info": {
                "n_generated_samples": n_samples,
                "generated_waveforms_shape": gen_waveforms.shape,
                "generated_targets_shape": gen_targets.shape,
            },
            "saved_file": saved_file,
            "waveform_model_info": wf_sampler.get_model_info(),
            "target_model_info": tg_sampler.get_model_info(),
        }
