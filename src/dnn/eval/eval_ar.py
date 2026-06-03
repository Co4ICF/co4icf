"""
AR Model Evaluation Script

Rollout 160 steps using model.generate(), compute per-quantity metrics.

Usage:
    python -m src.dnn.eval.eval_ar --model_path <ckpt_path> [--database <jsonl>]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch as th
from omegaconf import DictConfig, OmegaConf

from src.dnn.train_utils import build_model, seed_everything
from src.dnn.utils import (
    cosine_similarity,
    max_abs_l1_error,
    max_rel_l1_error,
    mean_abs_l1_error,
    mean_l2_error,
    mean_rel_l1_error,
    pearson_corr,
    peak_x_abs_error,
    peak_x_rel_error,
    peak_y_abs_error,
    peak_y_rel_error,
    r2_score,
    root_mean_l2_error,
)

from src.co4icf.pipeline.schema import GLOBAL_SCALE

OUTPUT_PREFIX = "outputs/eval_ar"
_ROLLOUT_LEN = 160


def load_checkpoint_weights(
    model: th.nn.Module,
    checkpoint_path: str,
    device: th.device,
    use_ema: bool = False,
) -> None:
    checkpoint = th.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        if use_ema and "ema_state_dict" in checkpoint:
            base_sd = checkpoint["model_state_dict"]
            base_sd.update(checkpoint["ema_state_dict"])
            model.load_state_dict(base_sd)
        else:
            model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)


def _parse_target_quantities(arg: Optional[str]) -> Optional[list[str]]:
    if arg is None:
        return None
    items = [x.strip() for x in str(arg).split(",")]
    items = [x for x in items if x]
    return items or None


class JsonlRandomAccess:
    def __init__(self, jsonl_path: str, max_rows: Optional[int] = None):
        self.jsonl_path = str(jsonl_path)
        if not os.path.exists(self.jsonl_path):
            raise FileNotFoundError(self.jsonl_path)

        self._offsets: list[int] = []
        self._shot_names: list[Optional[str]] = []
        max_rows_i = None if max_rows is None else int(max_rows)

        with open(self.jsonl_path, "rb") as f:
            while True:
                if max_rows_i is not None and len(self._offsets) >= max_rows_i:
                    break
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                self._offsets.append(int(pos))
                try:
                    obj = json.loads(line.decode("utf-8"))
                    self._shot_names.append(obj.get("shot_name"))
                except Exception:
                    self._shot_names.append(None)

        self._fh = None

    def __len__(self) -> int:
        return int(len(self._offsets))

    def _get_fh(self):
        if self._fh is None:
            self._fh = open(self.jsonl_path, "rb")
        return self._fh

    def get(self, idx: int) -> dict[str, Any]:
        n = len(self)
        if idx < 0:
            idx = n + int(idx)
        if idx < 0 or idx >= n:
            raise IndexError(idx)
        fh = self._get_fh()
        fh.seek(int(self._offsets[int(idx)]))
        line = fh.readline()
        if not line:
            raise IndexError(idx)
        try:
            return json.loads(line.decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Failed to parse jsonl at idx={idx}") from exc


def _as_float_tensor(v: Any) -> th.Tensor:
    a = np.asarray(v)
    if a.ndim == 0:
        return th.tensor(float(a), dtype=th.float32)
    if a.ndim == 2 and a.shape[0] == 1:
        a = a.reshape(-1)
    elif a.ndim > 1:
        a = a.reshape(-1)
    return th.as_tensor(a, dtype=th.float32)


def main() -> None:
    ps = argparse.ArgumentParser(description="eval_ar: rollout 160 steps, compute metrics")
    ps.add_argument("--model_path", type=str, required=True)
    ps.add_argument("--database", type=str, default=None)
    ps.add_argument("--out_dir", type=str, default=None)
    ps.add_argument("--num_tests", type=int, default=200)
    ps.add_argument("--device", type=str, default=None)
    ps.add_argument("--seed", type=int, default=42)
    ps.add_argument("--use_ema", action="store_true")
    ps.add_argument("--target_quantities", type=str, default=None, help="comma separated")
    ps.add_argument("--max_rows", type=int, default=None)
    args = ps.parse_args()

    model_path = Path(args.model_path)
    cfg_path = model_path.parent / ".hydra" / "config.yaml"
    cfg: DictConfig = OmegaConf.load(str(cfg_path))

    seed_everything(int(args.seed))

    device = (
        th.device(str(args.device))
        if args.device is not None
        else th.device("cuda" if th.cuda.is_available() else "cpu")
    )

    database = args.database
    if database is None:
        database = cfg.get("data", {}).get("database_path", None)
    if database is None:
        raise ValueError("database path is not provided")

    target_quantities = _parse_target_quantities(args.target_quantities)
    if target_quantities is None:
        tq_cfg = cfg.get("data", {}).get("target_quantities", None)
        target_quantities = list(tq_cfg) if tq_cfg is not None else None
    if target_quantities is None:
        target_quantities = ["TI_mean", "V_mean", "RHO_mean", "RHORDT"]

    model_cfg = cfg.model
    model = build_model(model_cfg)
    load_checkpoint_weights(model, str(model_path), device=device, use_ema=bool(args.use_ema))
    model.to(device)
    model.eval()

    ra = JsonlRandomAccess(str(database), max_rows=args.max_rows)
    n_total = len(ra)
    n_tests = int(min(max(int(args.num_tests), 0), n_total))
    rng = np.random.default_rng(int(args.seed))
    indices = rng.choice(n_total, size=n_tests, replace=False) if n_tests > 0 else np.array([], dtype=np.int64)

    metric_names = [
        "r2",
        "pearson",
        "cosine",
        "max_abs_l1_error",
        "max_rel_l1_error",
        "mean_abs_l1_error",
        "mean_rel_l1_error",
        "mean_l2_error",
        "root_mean_l2_error",
        "peak_x_abs_error",
        "peak_x_rel_error",
        "peak_y_abs_error",
        "peak_y_rel_error",
    ]

    per_qty_values: dict[str, dict[str, list[float]]] = {q: {m: [] for m in metric_names} for q in target_quantities}

    with th.no_grad():
        for idx in indices.tolist():
            obj = ra.get(int(idx))

            if "LPOWER" not in obj or "TARGET" not in obj:
                continue

            laser_raw = _as_float_tensor(obj["LPOWER"]).reshape(-1)
            target_raw = _as_float_tensor(obj["TARGET"]).reshape(-1)

            s_laser = float(GLOBAL_SCALE.get("LPOWER", 1.0) or 1.0)
            s_target = float(GLOBAL_SCALE.get("TARGET", 1.0) or 1.0)

            laser = (laser_raw / s_laser).to(device)
            target = (target_raw / s_target).to(device)
            context = th.cat([laser, target], dim=0).unsqueeze(0)

            gen = model.generate(context=context, max_len=_ROLLOUT_LEN, stop_threshold=1e9)
            y_pred_scaled = gen["y"].detach().cpu().numpy().reshape(_ROLLOUT_LEN, -1)

            if not all(q in obj for q in target_quantities):
                continue

            for qi, q in enumerate(target_quantities):
                t_raw = _as_float_tensor(obj[q]).reshape(-1)
                s_q = float(GLOBAL_SCALE.get(q, 1.0) or 1.0)
                t_scaled = (t_raw / s_q).numpy()

                if t_scaled.shape[0] < _ROLLOUT_LEN:
                    t_scaled = np.pad(t_scaled, (0, _ROLLOUT_LEN - t_scaled.shape[0]), constant_values=0.0)
                elif t_scaled.shape[0] > _ROLLOUT_LEN:
                    t_scaled = t_scaled[:_ROLLOUT_LEN]

                yt = th.as_tensor(t_scaled, dtype=th.float32)
                yp = th.as_tensor(y_pred_scaled[:, qi], dtype=th.float32)

                per_qty_values[q]["r2"].append(float(r2_score(yt, yp).item()))
                per_qty_values[q]["pearson"].append(float(pearson_corr(yt, yp).item()))
                per_qty_values[q]["cosine"].append(float(cosine_similarity(yt, yp).item()))

                per_qty_values[q]["max_abs_l1_error"].append(float(max_abs_l1_error(yt, yp).item()))
                per_qty_values[q]["max_rel_l1_error"].append(float(max_rel_l1_error(yt, yp).item()))
                per_qty_values[q]["mean_abs_l1_error"].append(float(mean_abs_l1_error(yt, yp).item()))
                per_qty_values[q]["mean_rel_l1_error"].append(float(mean_rel_l1_error(yt, yp).item()))
                per_qty_values[q]["mean_l2_error"].append(float(mean_l2_error(yt, yp).item()))
                per_qty_values[q]["root_mean_l2_error"].append(float(root_mean_l2_error(yt, yp).item()))

                per_qty_values[q]["peak_x_abs_error"].append(float(peak_x_abs_error(yt, yp, reverse=False).item()))
                per_qty_values[q]["peak_x_rel_error"].append(float(peak_x_rel_error(yt, yp, reverse=False).item()))
                per_qty_values[q]["peak_y_abs_error"].append(float(peak_y_abs_error(yt, yp, reverse=False).item()))
                per_qty_values[q]["peak_y_rel_error"].append(float(peak_y_rel_error(yt, yp, reverse=False).item()))

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    else:
        try:
            relative_path = model_path.parent.relative_to(model_path.parent.parent.parent)
            out_dir = Path(OUTPUT_PREFIX) / relative_path
        except Exception:
            out_dir = Path(OUTPUT_PREFIX) / model_path.parent.name

    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / "metrics.csv"
    fieldnames = ["quantity", "n"]
    for m in metric_names:
        fieldnames.append(f"{m}_mean")
        fieldnames.append(f"{m}_std")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for q in target_quantities:
            row = {"quantity": q, "n": len(per_qty_values[q][metric_names[0]]) if metric_names else 0}
            for m in metric_names:
                arr = np.asarray(per_qty_values[q][m], dtype=np.float64)
                if arr.size == 0:
                    row[f"{m}_mean"] = ""
                    row[f"{m}_std"] = ""
                else:
                    row[f"{m}_mean"] = float(np.mean(arr))
                    row[f"{m}_std"] = float(np.std(arr))
            w.writerow(row)

    print(f"Wrote metrics CSV: {out_csv}")


if __name__ == "__main__":
    main()
