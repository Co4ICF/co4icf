"""CLI entry-point for the sampling pipeline.

Loads a YAML config from ``src/sample/configs/`` and delegates to
:class:`~src.sample.pipeline.SamplingPipeline`.

Usage examples::

    # Train from scratch and generate
    python -m src.sampling --sampler_type VAE

    # Generate from a pre-trained model (skip training)
    python -m src.sampling --sampler_type VAE --model_path data/real/models/vae_waveform_xxx.pth
"""

from __future__ import annotations

import logging
import os

from pathlib import Path
from omegaconf import OmegaConf

from src.sample.pipeline import SamplingPipeline

logger = logging.getLogger(__name__)

_CONFIGS_DIR = Path(__file__).resolve().parent / "sample" / "configs"


def run_sampling(
    sampler_type: str,
    model_path: str | None = None,
) -> None:
    """Run the full sampling pipeline for *sampler_type*.

    Parameters
    ----------
    sampler_type : str
        ``PPCA``, ``VAE``, or ``ConvVAE`` (case-insensitive).
    model_path : str or None
        Path to a pre-trained ``.pth`` checkpoint.  When provided the
        pipeline skips waveform model training and loads from the
        checkpoint instead.
    """
    yaml_path = os.path.join(_CONFIGS_DIR, f"{sampler_type.lower()}.yaml")
    if not os.path.isfile(yaml_path):
        raise FileNotFoundError(
            f"No config found for sampler type '{sampler_type}' "
            f"(expected {yaml_path})"
        )

    config = OmegaConf.load(yaml_path)
    config = OmegaConf.to_container(config, resolve=True)

    if model_path:
        config["waveform"]["model_path"] = model_path

    logger.warning(f"Sampling: type={sampler_type}, config={yaml_path}"
                   + (f", model={model_path}" if model_path else ""))

    result = SamplingPipeline(config).run()

    logger.warning(
        f"Done: {result['generated_data_info']['n_generated_samples']} "
        f"samples -> {result['saved_file']}"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run the sampling pipeline (train or generate from checkpoint)."
    )
    parser.add_argument(
        "--sampler_type",
        type=str,
        default="VAE",
        choices=["PPCA", "VAE", "ConvVAE"],
        help="Sampler type: PPCA, VAE, ConvVAE",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to a pre-trained .pth checkpoint (skip training, generate only)",
    )
    args = parser.parse_args()
    run_sampling(args.sampler_type, model_path=args.model_path)
