"""
Physics-Constrained Model Inference Script (JSONL, per-sample)

Aligned with infer_jsonl.py: uses JsonlRandomAccess for per-sample inference,
outputs 5 PC quantities:
  0: ablation_mass_avg_density
  1: ablation_mass_avg_velocity
  2: ablation_mass_avg_temperature
  3: ablation_boundary
  4: ablation_boundary_radius

Usage:
    python -m src.dnn.infer.infer_jsonl_pc --checkpoint <ckpt_path> [--database <jsonl>]
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from omegaconf import OmegaConf, DictConfig

from src.dnn.train_utils import build_model

from src.co4icf.pipeline.schema import GLOBAL_SCALE

TARGET_QUANTITIES = [
    'new_ablation_mass_avg_density',
    'new_ablation_mass_avg_velocity',
    'new_ablation_mass_avg_temperature',
    'ablation_boundary',
    'new_ablation_boundary_radius',
]

UNITS = {
    'new_ablation_mass_avg_density': 'g/cm^3',
    'new_ablation_mass_avg_velocity': 'cm/s',
    'new_ablation_mass_avg_temperature': 'eV',
    'ablation_boundary': 'index',
    'new_ablation_boundary_radius': 'cm',
}


def l1loss(seq1, seq2) -> torch.Tensor:
    seq1 = torch.as_tensor(seq1)
    seq2 = torch.as_tensor(seq2)
    return torch.max(torch.abs(seq1 - seq2))


def l2loss(seq1, seq2) -> torch.Tensor:
    seq1 = torch.as_tensor(seq1)
    seq2 = torch.as_tensor(seq2)
    return torch.mean(torch.pow(seq1 - seq2, 2))


def load_checkpoint_weights(
    model: torch.nn.Module,
    checkpoint_path: str,
    device: torch.device,
    use_ema: bool = False,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        if use_ema and 'ema_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['ema_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)


def plot_predictions(
    output_info: list[dict],
    gt_dict: dict,
    pred_dict: dict,
    time_axis_ns: np.ndarray,
    out_path: str,
    title: Optional[str] = None,
) -> None:
    n_plots = len(output_info)
    fig, axes = plt.subplots(n_plots, 1, figsize=(10, 2.6 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    for i, info in enumerate(output_info):
        name = info['name']
        unit = info.get('unit', 'N/A')

        gt = gt_dict[name]['data']
        pred = pred_dict[name]['data']

        mae = l1loss(gt, pred).item()
        l2 = l2loss(gt, pred).item()

        axes[i].plot(time_axis_ns, gt, label='GT', linewidth=1.6)
        axes[i].plot(time_axis_ns, pred, label='Pred', linewidth=1.6)
        axes[i].set_ylabel(f"{name} ({unit})")
        axes[i].set_title(f"MAE: {mae:.4f}, L2: {l2:.6f}")
        axes[i].grid(True, alpha=0.3)
        axes[i].legend()

    axes[-1].set_xlabel('Time (ns)')
    if title is not None:
        fig.suptitle(title)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)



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


def _as_float_tensor(v: Any) -> torch.Tensor:
    a = np.asarray(v)
    if a.ndim == 0:
        return torch.tensor(float(a), dtype=torch.float32)
    if a.ndim == 2 and a.shape[0] == 1:
        a = a.reshape(-1)
    elif a.ndim > 1:
        a = a.reshape(-1)
    return torch.as_tensor(a, dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description='ICF PC model inference + plotting (JSONL)')
    parser.add_argument('--database', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--out_dir', type=str, default='outputs/infer')

    parser.add_argument('--use_ema', action='store_true')
    parser.add_argument('--device', type=str, default=None, help='cpu/cuda, default auto')

    parser.add_argument('--list_shots', action='store_true')
    parser.add_argument('--shot_name', type=str, default=None)
    parser.add_argument('--index', type=int, default=None)
    parser.add_argument('--n_samples', type=int, default=10)

    parser.add_argument('--max_rows', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    ckpt_path = str(args.checkpoint)
    cfg_path = Path(ckpt_path).parent / ".hydra" / "config.yaml"

    cfg: DictConfig = OmegaConf.load(str(cfg_path))

    seed = int(args.seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    database_path = args.database
    if database_path is None:
        database_path = cfg.get('data', {}).get('database_path', None)
    if database_path is None:
        raise ValueError('database path is not provided (use --database or set data.database_path in config)')

    if args.device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(device)

    ra = JsonlRandomAccess(database_path, max_rows=args.max_rows)
    if len(ra) == 0:
        raise ValueError('jsonl dataset is empty')

    if args.list_shots:
        for i in range(len(ra)):
            s = ra.shot_name_at(i)
            if s is None:
                s = f'idx_{i}'
            print(i, s)
        return

    model_cfg: DictConfig = cfg.model
    print(model_cfg)
    model = build_model(model_cfg)
    load_checkpoint_weights(model, args.checkpoint, device=device, use_ema=args.use_ema)
    model.to(device)
    model.eval()

    if args.shot_name is not None:
        indices: list[int] = []
        for i in range(len(ra)):
            if ra.shot_name_at(i) == args.shot_name:
                indices = [i]
                break
        if not indices:
            raise ValueError(f'shot_name not found in jsonl: {args.shot_name}')
    elif args.index is not None:
        indices = [int(args.index)]
    else:
        n = max(int(args.n_samples), 1)
        indices = np.random.choice(len(ra), size=n, replace=False).tolist()

    output_info = [{'name': q, 'unit': UNITS.get(q, 'N/A')} for q in TARGET_QUANTITIES]

    ckpt_path = Path(args.checkpoint)
    relative_path = ckpt_path.parent.relative_to(ckpt_path.parent.parent.parent)
    args.out_dir = Path('outputs') / 'infer_pc' / relative_path
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / 'model_cfg.yaml', 'w') as f:
        OmegaConf.save(model_cfg, f)

    time_step_ns = 0.05

    with torch.no_grad():
        import time
        time_count = 0

        for idx in indices:
            obj = ra.get(idx)

            if 'LPOWER' not in obj:
                raise KeyError('jsonl sample missing LPOWER')
            if 'TARGET' not in obj:
                raise KeyError('jsonl sample missing TARGET')

            laser_raw = _as_float_tensor(obj['LPOWER']).reshape(-1)
            target_raw = _as_float_tensor(obj['TARGET']).reshape(-1)

            s_laser = float(GLOBAL_SCALE.get('LPOWER', 1.0) or 1.0)
            s_target = float(GLOBAL_SCALE.get('TARGET', 1.0) or 1.0)

            laser = laser_raw / s_laser
            target = target_raw / s_target

            fixed_length = int(laser.numel())
            time_axis_ns = np.arange(fixed_length, dtype=np.float32) * time_step_ns

            y_gt_parts = []
            gt_unscaled: dict[str, dict[str, np.ndarray]] = {}
            for q in TARGET_QUANTITIES:
                if q not in obj:
                    raise KeyError(f'jsonl sample missing target quantity: {q}')
                t_raw = _as_float_tensor(obj[q]).reshape(-1)
                s_q = float(GLOBAL_SCALE.get(q, 1.0) or 1.0)
                t_scaled = t_raw / s_q
                y_gt_parts.append(t_scaled)
                gt_unscaled[q] = {'data': (t_scaled.detach().cpu().numpy() * s_q)}

            y_gt = torch.cat(y_gt_parts, dim=0).reshape(-1)

            x = torch.cat([laser, target], dim=0).unsqueeze(0).to(device)
            t_start = time.time()
            y_pred = model(x).detach().cpu().numpy().reshape(-1)
            t_end = time.time()
            time_count += t_end - t_start
            y_gt_np = y_gt.detach().cpu().numpy().reshape(-1)

            pred_unscaled: dict[str, dict[str, np.ndarray]] = {}
            offset = 0
            for q in TARGET_QUANTITIES:
                s_q = float(GLOBAL_SCALE.get(q, 1.0) or 1.0)
                seg = y_pred[offset:offset + fixed_length]
                offset += fixed_length
                pred_unscaled[q] = {'data': (seg * s_q)}

            shot_name = obj.get('shot_name', f'idx_{idx}')

            npz_path = out_dir / f"{shot_name}.npz"
            np.savez(
                npz_path,
                time_ns=time_axis_ns,
                pred_scaled=y_pred,
                gt_scaled=y_gt_np,
            )

            fig_path = out_dir / f"{shot_name}.png"
            plot_predictions(
                output_info=output_info,
                gt_dict=gt_unscaled,
                pred_dict=pred_unscaled,
                time_axis_ns=time_axis_ns,
                out_path=str(fig_path),
                title=f"{shot_name}",
            )

            print(f"Saved: {fig_path}")

        print(f"Time: {time_count}")

if __name__ == '__main__':
    main()