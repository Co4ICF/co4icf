from __future__ import annotations
import argparse
import json
import os
import csv
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from omegaconf import OmegaConf, DictConfig
from tqdm import trange

from src.dnn.train_utils import build_model, seed_everything
from src.dnn.losses import MSELossWithPhysics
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

METRIC_FNS = {
    "r2": lambda yt, yp: r2_score(yt, yp),
    "pearson": lambda yt, yp: pearson_corr(yt, yp),
    "cosine": lambda yt, yp: cosine_similarity(yt, yp),
    "max_abs_l1_error": lambda yt, yp: max_abs_l1_error(yt, yp),
    "max_rel_l1_error": lambda yt, yp: max_rel_l1_error(yt, yp),
    "mean_abs_l1_error": lambda yt, yp: mean_abs_l1_error(yt, yp),
    "mean_rel_l1_error": lambda yt, yp: mean_rel_l1_error(yt, yp),
    "mean_l2_error": lambda yt, yp: mean_l2_error(yt, yp),
    "root_mean_l2_error": lambda yt, yp: root_mean_l2_error(yt, yp),
    "peak_x_abs_error": lambda yt, yp: peak_x_abs_error(yt, yp, reverse=False),
    "peak_x_rel_error": lambda yt, yp: peak_x_rel_error(yt, yp, reverse=False),
    "peak_y_abs_error": lambda yt, yp: peak_y_abs_error(yt, yp, reverse=False),
    "peak_y_rel_error": lambda yt, yp: peak_y_rel_error(yt, yp, reverse=False),
}


def load_checkpoint_weights(
    model: torch.nn.Module,
    checkpoint_path: str,
    device: torch.device,
    use_ema: bool = False,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        if use_ema and 'ema_state_dict' in checkpoint:
            base_sd = checkpoint['model_state_dict']
            base_sd.update(checkpoint['ema_state_dict'])
            model.load_state_dict(base_sd)
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)


def _as_float_tensor(v: Any) -> torch.Tensor:
    a = np.asarray(v)
    if a.ndim == 0:
        return torch.tensor(float(a), dtype=torch.float32)
    if a.ndim >= 2:
        a = a.reshape(-1)
    return torch.as_tensor(a, dtype=torch.float32)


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


def main() -> None:
    ps = argparse.ArgumentParser(description="Eval NAR PC model → metrics CSV")
    # ps.add_argument('--checkpoint', type=str, required=True)
    ps.add_argument('--checkpoint', type=str, default="/mnt/shared/Learning/Documents/2025Au/高级专业研修课/icfcode/icf_ml_framework_/ckpts/narwo/2026-02-07/00-09-11/best_model.pth")
    ps.add_argument('--database', type=str, default="/mnt/shared/Learning/Documents/2025Au/高级专业研修课/icfcode/icf_ml_framework_/data/simu/holy.jsonl")
    ps.add_argument('--out_dir', type=str, default=None)
    ps.add_argument('--num_tests', type=int, default=100)
    ps.add_argument('--use_ema', action='store_true')
    ps.add_argument('--device', type=str, default=None)
    ps.add_argument('--seed', type=int, default=42)
    args = ps.parse_args()

    ckpt_path = Path(args.checkpoint)
    cfg_path = ckpt_path.parent / '.hydra' / 'config.yaml'
    cfg: DictConfig = OmegaConf.load(str(cfg_path))

    seed_everything(int(args.seed))

    device = (
        torch.device(str(args.device))
        if args.device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    database_path = args.database
    if database_path is None:
        database_path = cfg.get('data', {}).get('database_path', None)
    if database_path is None:
        raise ValueError('database path not provided (use --database or set data.database_path in config)')

    target_quantities: list[str] = list(cfg.get('data', {}).get('target_quantities', []))
    if not target_quantities:
        raise ValueError('target_quantities not found in config (data.target_quantities)')

    model = build_model(cfg.model)
    load_checkpoint_weights(model, str(ckpt_path), device=device, use_ema=args.use_ema)
    model.to(device)
    model.eval()

    ra = JsonlRandomAccess(database_path)
    n_total = len(ra)
    if n_total == 0:
        raise ValueError('jsonl dataset is empty')

    n_tests = int(min(max(int(args.num_tests), 0), n_total))
    rng = np.random.default_rng(int(args.seed))
    indices = rng.choice(n_total, size=n_tests, replace=False).tolist() if n_tests > 0 else []

    first_obj = ra.get(indices[0] if indices else 0)
    seq_len = int(_as_float_tensor(first_obj.get('LPOWER', [0])).numel())

    metric_names = list(METRIC_FNS.keys())
    per_qty: dict[str, dict[str, list[float]]] = {
        q: {m: [] for m in metric_names} for q in target_quantities
    }

    physical_loss = {
        "m": {"count": 0, "sum": 0.0},
        "p": {"count": 0, "sum": 0.0},
        "E": {"count": 0, "sum": 0.0},
    }

    with torch.no_grad():
        for i in trange(len(indices), desc="Eval"):
            idx = indices[i]
            obj = ra.get(idx)

            laser_raw = _as_float_tensor(obj['LPOWER']).reshape(-1)
            target_raw = _as_float_tensor(obj['TARGET']).reshape(-1)
            laser = laser_raw / float(GLOBAL_SCALE.get('LPOWER', 1.0) or 1.0)
            target = target_raw / float(GLOBAL_SCALE.get('TARGET', 1.0) or 1.0)

            x = torch.cat([laser, target], dim=0).unsqueeze(0).to(device)
            y_pred = model(x).detach().cpu().reshape(-1)
            y_pred_loss = y_pred.unsqueeze(0)
            obj["laser_waveform"] = obj["LPOWER"]
            for k, v in obj.items():
                if isinstance(v, list):
                    obj[k] = _as_float_tensor(v).reshape(-1).unsqueeze(0)
            _, lm, lp, le, _ = MSELossWithPhysics(cfg)(y_pred_loss, obj)

            if lm != 0:
                physical_loss["m"]["count"] += 1
                physical_loss["m"]["sum"] += lm.item()
            if lp != 0:
                physical_loss["p"]["count"] += 1
                physical_loss["p"]["sum"] += lp.item()
            if le != 0:
                physical_loss["E"]["count"] += 1
                physical_loss["E"]["sum"] += le.item()

            offset = 0
            for q in target_quantities:
                s_q = float(GLOBAL_SCALE.get(q, 1.0) or 1.0)

                gt_raw = _as_float_tensor(obj[q]).reshape(-1)
                pred_scaled = y_pred[offset:offset + seq_len]
                offset += seq_len

                gt = gt_raw / s_q
                pred = pred_scaled

                for m, fn in METRIC_FNS.items():
                    v = fn(gt, pred)
                    per_qty[q][m].append(float(v.item()))

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    else:
        relative_path = ckpt_path.parent.relative_to(ckpt_path.parent.parent.parent)
        out_dir = Path('outputs') / 'eval_pc' / relative_path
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
            row: dict[str, Any] = {"quantity": q, "n": len(per_qty[q][metric_names[0]])}
            for m in metric_names:
                arr = np.asarray(per_qty[q][m], dtype=np.float64)
                if arr.size == 0:
                    row[f"{m}_mean"] = ""
                    row[f"{m}_std"] = ""
                else:
                    row[f"{m}_mean"] = float(np.mean(arr))
                    row[f"{m}_std"] = float(np.std(arr))
            w.writerow(row)

    print(f"Wrote metrics CSV → {out_csv}  ({n_tests} samples, {len(target_quantities)} quantities)")

    print("Physical Loss Violation:")
    for k, v in physical_loss.items():
        print(f"{k} pass@1: {v['count'] / n_tests}")
        print(f"{k} mean: {v['sum'] / n_tests}")


if __name__ == '__main__':
    main()
