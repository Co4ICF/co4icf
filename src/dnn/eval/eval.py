from __future__ import annotations
import argparse
import json 
import os
import csv
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch as th

from omegaconf import OmegaConf, DictConfig

from src.dnn.train_utils import build_model, seed_everything
from src.dnn.dataset import JsonlDataset
from src.dnn.utils import (
    max_abs_l1_error,
    max_rel_l1_error,
    mean_abs_l1_error,
    mean_rel_l1_error,
    mean_l2_error,
    root_mean_l2_error,
    r2_score,
    pearson_corr,
    cosine_similarity,
    peak_x_abs_error,
    peak_x_rel_error,
    peak_y_abs_error,
    peak_y_rel_error,
)

from src.co4icf.pipeline.schema import GLOBAL_SCALE

OUTPUT_PREFIX = 'outputs/eval'


def load_checkpoint_weights(
    model: th.nn.Module,
    checkpoint_path: str,
    device: th.device,
    use_ema: bool = False,
) -> None:
    checkpoint = th.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        if use_ema and 'ema_state_dict' in checkpoint:
            base_sd = checkpoint['model_state_dict']
            base_sd.update(checkpoint['ema_state_dict'])
            model.load_state_dict(base_sd)
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

class JsonlRandomAccess:
    def __init__(self, jsonl_path: str, max_rows: Optional[int] = None):
        self.jsonl_path = str(jsonl_path)
        if not os.path.exists(self.jsonl_path):
            raise FileNotFoundError(self.jsonl_path)

        self._offsets: list[int] = []
        self._shot_names: list[Optional[str]] = []
        max_rows_i = None if max_rows is None else int(max_rows)

        with open(self.jsonl_path, 'rb') as f:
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
                    obj = json.loads(line.decode('utf-8'))
                    self._shot_names.append(obj.get('shot_name'))
                except Exception:
                    self._shot_names.append(None)

        self._fh = None

    def __len__(self) -> int:
        return int(len(self._offsets))

    def _get_fh(self):
        if self._fh is None:
            self._fh = open(self.jsonl_path, 'rb')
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
            return json.loads(line.decode('utf-8'))
        except Exception as exc:
            raise RuntimeError(f'Failed to parse jsonl at idx={idx}') from exc

    def shot_name_at(self, idx: int) -> Optional[str]:
        n = len(self)
        if idx < 0:
            idx = n + int(idx)
        if idx < 0 or idx >= n:
            return None
        return self._shot_names[int(idx)]


def _infer_dt_from_time_seq(obj: dict[str, Any]) -> float:
    ts = obj.get("TIME_SEQ")
    if ts is None:
        return 1.0
    a = np.asarray(ts, dtype=np.float64).reshape(-1)
    if a.size < 2:
        return 1.0
    d = np.diff(a)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return 1.0
    dt = float(np.median(d))
    return dt if dt > 0 else 1.0


def _build_output_slices(
    dataset: JsonlDataset,
    first_obj: dict[str, Any],
    first_y: th.Tensor,
) -> tuple[list[str], dict[str, slice]]:
    active_quantities: list[str] = []
    lengths: dict[str, int] = {}
    for q in dataset.target_quantities:
        if q in first_obj:
            lengths[q] = int(np.asarray(first_obj[q]).reshape(-1).shape[0])
            active_quantities.append(q)

    total_len = sum(lengths.values())
    y_len = int(first_y.numel())

    if total_len != y_len:
        if len(active_quantities) > 0 and y_len % len(active_quantities) == 0:
            seg = int(y_len // len(active_quantities))
            lengths = {q: seg for q in active_quantities}
        else:
            raise RuntimeError(
                f"Cannot infer output slices: sum(lengths)={total_len} != y_len={y_len}. "
                f"active_quantities={active_quantities}"
            )

    slices: dict[str, slice] = {}
    start = 0
    for q in active_quantities:
        end = start + int(lengths[q])
        slices[q] = slice(start, end)
        start = end
    return active_quantities, slices


def main() -> None:
    ps = argparse.ArgumentParser(description="eval to csv file")
    ps.add_argument('--model_path', type=str, required=True)
    ps.add_argument('--database', type=str, default=None)
    ps.add_argument('--out_dir', type=str, default=None)
    ps.add_argument('--num_tests', type=int, default=100)
    ps.add_argument('--device', type=str, default=None)
    ps.add_argument('--seed', type=int, default=42)

    ps.add_argument('--target_quantities', type=str, default=None, help='comma separated')
    args = ps.parse_args()

    model_path = Path(args.model_path)
    cfg_path = model_path.parent / '.hydra' / 'config.yaml'

    cfg = OmegaConf.load(str(cfg_path))

    seed_everything(int(args.seed))

    device = (
        th.device(str(args.device))
        if args.device is not None
        else th.device("cuda" if th.cuda.is_available() else "cpu")
    )

    database = args.database
    if database is None:
        database = cfg.get('data', {}).get('database_path', None)
    if database is None:
        raise ValueError('database path not provided (use --database or set data.database_path in config)')

    target_quantities = None
    if args.target_quantities is not None and str(args.target_quantities).strip():
        target_quantities = [s.strip() for s in str(args.target_quantities).split(",") if s.strip()]
    if target_quantities is None:
        tq_cfg = cfg.get('data', {}).get('target_quantities', None)
        target_quantities = list(tq_cfg) if tq_cfg is not None else None

    model_cfg = cfg.model

    model = build_model(model_cfg)
    load_checkpoint_weights(model, str(model_path), device=device, use_ema=False)
    model.to(device)
    model.eval()

    dataset = JsonlDataset(jsonl_path=str(database), target_quantities=target_quantities)

    ra = JsonlRandomAccess(str(database), max_rows=1)
    first_obj = ra.get(0)
    _ = _infer_dt_from_time_seq(first_obj)
    first_row = dataset[0]
    active_quantities, out_slices = _build_output_slices(
        dataset=dataset,
        first_obj=first_obj,
        first_y=first_row["output"],
    )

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

    n_total = len(dataset)
    n_tests = int(min(max(int(args.num_tests), 0), n_total))
    rng = np.random.default_rng(int(args.seed))
    indices = rng.choice(n_total, size=n_tests, replace=False) if n_tests > 0 else np.array([], dtype=np.int64)

    per_qty_values: dict[str, dict[str, list[float]]] = {q: {m: [] for m in metric_names} for q in active_quantities}

    with th.no_grad():
        for idx in indices.tolist():
            row = dataset[int(idx)]
            lw = row["laser_waveform"].to(device)
            tp = row["target_params"].to(device)
            x = th.cat([lw, tp], dim=0).reshape(1, -1)

            y_true = row["output"].to(device).reshape(-1)
            y_pred = model(x)
            y_pred = y_pred.reshape(-1)

            for q in active_quantities:
                sl = out_slices[q]
                yt = y_true[sl]
                yp = y_pred[sl]

                s = float(GLOBAL_SCALE.get(q, 1.0) or 1.0)
                # yt = (yt * s).detach().cpu()
                # yp = (yp * s).detach().cpu()
                yt = (yt).detach().cpu()
                yp = (yp).detach().cpu()

                if q == "V_mean":
                    yt = -yt
                    yp = -yp

                v = r2_score(yt, yp)
                per_qty_values[q]["r2"].append(float(v.detach().cpu().item()))
                v = pearson_corr(yt, yp)
                per_qty_values[q]["pearson"].append(float(v.detach().cpu().item()))
                v = cosine_similarity(yt, yp)
                per_qty_values[q]["cosine"].append(float(v.detach().cpu().item()))

                v = max_abs_l1_error(yt, yp)
                per_qty_values[q]["max_abs_l1_error"].append(float(v.detach().cpu().item()))
                v = max_rel_l1_error(yt, yp)
                per_qty_values[q]["max_rel_l1_error"].append(float(v.detach().cpu().item()))
                v = mean_abs_l1_error(yt, yp)
                per_qty_values[q]["mean_abs_l1_error"].append(float(v.detach().cpu().item()))
                v = mean_rel_l1_error(yt, yp)
                per_qty_values[q]["mean_rel_l1_error"].append(float(v.detach().cpu().item()))
                v = mean_l2_error(yt, yp)
                per_qty_values[q]["mean_l2_error"].append(float(v.detach().cpu().item()))
                v = root_mean_l2_error(yt, yp)
                per_qty_values[q]["root_mean_l2_error"].append(float(v.detach().cpu().item()))

                v = peak_x_abs_error(yt, yp, reverse=False)
                per_qty_values[q]["peak_x_abs_error"].append(float(v.detach().cpu().item()))
                v = peak_x_rel_error(yt, yp, reverse=False)
                per_qty_values[q]["peak_x_rel_error"].append(float(v.detach().cpu().item()))

                v = peak_y_abs_error(yt, yp, reverse=False)
                per_qty_values[q]["peak_y_abs_error"].append(float(v.detach().cpu().item()))
                v = peak_y_rel_error(yt, yp, reverse=False)
                per_qty_values[q]["peak_y_rel_error"].append(float(v.detach().cpu().item()))

    out_dir = Path(args.out_dir) if args.out_dir is not None else (model_path.parent / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "metrics.csv"

    fieldnames = ["quantity", "n"]
    for m in metric_names:
        fieldnames.append(f"{m}_mean")
        fieldnames.append(f"{m}_std")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for q in active_quantities:
            row: dict[str, Any] = {"quantity": q, "n": len(per_qty_values[q][metric_names[0]]) if metric_names else 0}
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


if __name__ == '__main__':
    main()
