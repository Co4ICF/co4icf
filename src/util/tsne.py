import os
import argparse

from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
plt.tight_layout()
plt.rcParams.update({"font.size": 14})

import inspect

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def _shots_group(f: h5py.File):
    return f["shots"] if "shots" in f else f

if __name__ == "__main__":
    ps = argparse.ArgumentParser()

    ps.add_argument("--h5_dir", type=str, default="data/real")
    ps.add_argument("--out_dir", type=str, default="outputs/plots/real")

    ps.add_argument("--base_file", type=str, default="exp_raw_0.75.h5")
    ps.add_argument("--pca_dim", type=int, default=100)
    ps.add_argument("--tsne_perplexity", type=float, default=300)
    ps.add_argument("--tsne_iters", type=int, default=1000)
    ps.add_argument("--sample_per_file", type=int, default=700)
    ps.add_argument("--sample_ratio", type=float, default=1.0)
    ps.add_argument("--seed", type=int, default=42)

    ps.add_argument("--ds_time", type=str, default="TIME")
    ps.add_argument("--ds_wave", type=str, default="LPOWER")
    ps.add_argument("--ds_target", type=str, default="TARGET")


    args = ps.parse_args()

    base_dir = Path(args.h5_dir)
    out_dir = Path(args.out_dir)
    base_file = base_dir / args.base_file

    files = [
        "exp_raw_0.75.h5",
        # "vae.h5",
        # "pca.h5",
        "fourier_n5.h5",
    ]

    rng = np.random.default_rng(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_ratio = float(args.sample_ratio)
    if not (0.0 < sample_ratio <= 1.0):
        raise ValueError("sample_ratio must be in (0, 1]")

    def _get_feature_vector(shot_grp: h5py.Group) -> np.ndarray:
        t = np.asarray(shot_grp[args.ds_time][...], dtype=np.float64).reshape(-1)
        w = np.asarray(shot_grp[args.ds_wave][...], dtype=np.float64).reshape(-1)
        target = np.asarray(shot_grp[args.ds_target][...], dtype=np.float64).reshape(-1)

        if t.size != w.size:
            raise ValueError(f"TIME and LPOWER length mismatch: {t.size} vs {w.size}")

        dt = np.zeros_like(t)
        if t.size > 1:
            dt[1:] = t[1:] - t[:-1]

        x = np.concatenate([dt, w, target[:3]], axis=0)
        return x.astype(np.float32)

    if not base_file.exists():
        raise FileNotFoundError(f"H5 not found: {base_file}")

    label_names = [Path(fn).stem for fn in files]

    # 1) Fit PCA on base_file
    base_feats: list[np.ndarray] = []
    with h5py.File(base_file, "r") as f:
        shots = _shots_group(f)
        keys = list(shots.keys())
        keys.sort()
        if not keys:
            raise ValueError(f"No shots in: {base_file}")

        for k in keys:
            base_feats.append(_get_feature_vector(shots[k]))

    X_base = np.stack(base_feats, axis=0)
    if args.pca_dim >= X_base.shape[1]:
        raise ValueError(f"pca_dim must be < feature_dim, got {args.pca_dim} >= {X_base.shape[1]}")

    pca = PCA(n_components=args.pca_dim, random_state=args.seed)
    pca.fit(X_base)

    # 2) Project each file's shots to the PCA space, then concatenate for t-SNE
    X_list: list[np.ndarray] = []
    labels_list: list[int] = []

    for lab, fn in enumerate(files):
        h5_path = base_dir / fn
        if not h5_path.exists():
            raise FileNotFoundError(f"H5 not found: {h5_path}")

        feats: list[np.ndarray] = []
        with h5py.File(h5_path, "r") as f:
            shots = _shots_group(f)
            keys = list(shots.keys())
            keys.sort()
            if not keys:
                continue
            for k in keys:
                feats.append(_get_feature_vector(shots[k]))

        if not feats:
            continue

        Xf = pca.transform(np.stack(feats, axis=0))

        if sample_ratio < 1.0 and Xf.shape[0] > 1:
            k_ratio = int(max(1, np.floor(Xf.shape[0] * sample_ratio)))
            if k_ratio < Xf.shape[0]:
                sel = rng.choice(Xf.shape[0], size=int(k_ratio), replace=False)
                Xf = Xf[sel]

        if args.sample_per_file is not None and args.sample_per_file > 0 and Xf.shape[0] > args.sample_per_file:
            sel = rng.choice(Xf.shape[0], size=int(args.sample_per_file), replace=False)
            Xf = Xf[sel]

        X_list.append(Xf)
        labels_list.extend([lab] * int(Xf.shape[0]))

    if not X_list:
        raise ValueError(f"No shots loaded from files={files}")

    X = np.concatenate(X_list, axis=0)
    labels = np.asarray(labels_list, dtype=np.int64)

    def _plot_2d(z: np.ndarray, title: str, out_path: Path):
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111)

        cmap = plt.get_cmap("tab10")
        for lab in np.unique(labels):
            m = labels == lab
            color = cmap(int(lab) % 10)
            ax.scatter(z[m, 0], z[m, 1], s=10, alpha=0.6, color=color, label=label_names[int(lab)])

        ax.set_title(title)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(markerscale=1, fontsize=12)
        fig.tight_layout()
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        print(out_path)

    def _plot_3d(z: np.ndarray, title: str, out_path: Path):
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        cmap = plt.get_cmap("tab10")
        for lab in np.unique(labels):
            m = labels == lab
            color = cmap(int(lab) % 10)
            ax.scatter(
                z[m, 0],
                z[m, 1],
                z[m, 2],
                s=4,
                alpha=0.6,
                color=color,
                label=label_names[int(lab)],
            )

        ax.set_title(title)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.set_zlabel("t-SNE 3")
        ax.legend(markerscale=4, fontsize=12)
        fig.tight_layout()
        fig.savefig(out_path, dpi=200)
        plt.show()
        plt.close(fig)

    tsne_kwargs = dict(
        perplexity=args.tsne_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=args.seed,
    )
    tsne_sig = inspect.signature(TSNE)
    if "n_iter" in tsne_sig.parameters:
        tsne_kwargs["n_iter"] = args.tsne_iters
    else:
        tsne_kwargs["max_iter"] = args.tsne_iters

    tsne_2d = TSNE(
        n_components=2,
        **tsne_kwargs,
    )
    Z2 = tsne_2d.fit_transform(X)
    _plot_2d(
        Z2,
        # title=f"t-SNE 2D (PCA fit on {base_file.name}, pca_dim={args.pca_dim})",
        title="",
        out_path=out_dir / "tsne_2d.png",
    )

    # tsne_3d = TSNE(
    #     n_components=3,
    #     **tsne_kwargs,
    # )
    # Z3 = tsne_3d.fit_transform(X)
    # _plot_3d(
    #     Z3,
    #     title=f"t-SNE 3D (PCA fit on {base_file.name}, pca_dim={args.pca_dim})",
    #     out_path=out_dir / "tsne_3d.png",
    # )