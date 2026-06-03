import inspect
import io
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

plt.rcParams.update({"font.size": 14})

H5_DIR = Path("data/real")

def _shots_group(f: h5py.File):
    return f["shots"] if "shots" in f else f


def _get_feature_vector(shot_grp: h5py.Group, ds_time: str, ds_wave: str, ds_target: str) -> np.ndarray:
    t = np.asarray(shot_grp[ds_time][...], dtype=np.float64).reshape(-1)
    w = np.asarray(shot_grp[ds_wave][...], dtype=np.float64).reshape(-1)
    target = np.asarray(shot_grp[ds_target][...], dtype=np.float64).reshape(-1)

    if t.size != w.size:
        raise ValueError(f"TIME and LPOWER length mismatch: {t.size} vs {w.size}")

    dt = np.zeros_like(t)
    if t.size > 1:
        dt[1:] = t[1:] - t[:-1]

    x = np.concatenate([dt, w, target[:3]], axis=0)
    return x.astype(np.float32)


def run_tsne(
    files: list[str],
    base_file: str,
    pca_dim: int,
    tsne_perplexity: float,
    tsne_iters: int,
    sample_per_file: int,
    sample_ratio: float,
    seed: int,
    ds_time: str,
    ds_wave: str,
    ds_target: str,
) -> plt.Figure:
    rng = np.random.default_rng(seed)
    base_path = H5_DIR / base_file
    label_names = [Path(fn).stem for fn in files]

    # Fit PCA on base_file
    base_feats: list[np.ndarray] = []
    with h5py.File(base_path, "r") as f:
        shots = _shots_group(f)
        keys = sorted(shots.keys())
        if not keys:
            raise ValueError(f"No shots in: {base_path}")
        for k in keys:
            base_feats.append(_get_feature_vector(shots[k], ds_time, ds_wave, ds_target))

    X_base = np.stack(base_feats, axis=0)
    if pca_dim >= X_base.shape[1]:
        raise ValueError(f"pca_dim ({pca_dim}) must be < feature_dim ({X_base.shape[1]})")

    pca = PCA(n_components=pca_dim, random_state=seed)
    pca.fit(X_base)

    # Project each file and collect
    X_list: list[np.ndarray] = []
    labels_list: list[int] = []

    for lab, fn in enumerate(files):
        h5_path = H5_DIR / fn
        feats: list[np.ndarray] = []
        with h5py.File(h5_path, "r") as f:
            shots = _shots_group(f)
            keys = sorted(shots.keys())
            if not keys:
                continue
            for k in keys:
                feats.append(_get_feature_vector(shots[k], ds_time, ds_wave, ds_target))

        if not feats:
            continue

        Xf = pca.transform(np.stack(feats, axis=0))

        if sample_ratio < 1.0 and Xf.shape[0] > 1:
            k_ratio = int(max(1, np.floor(Xf.shape[0] * sample_ratio)))
            if k_ratio < Xf.shape[0]:
                sel = rng.choice(Xf.shape[0], size=k_ratio, replace=False)
                Xf = Xf[sel]

        if sample_per_file > 0 and Xf.shape[0] > sample_per_file:
            sel = rng.choice(Xf.shape[0], size=sample_per_file, replace=False)
            Xf = Xf[sel]

        X_list.append(Xf)
        labels_list.extend([lab] * int(Xf.shape[0]))

    if not X_list:
        raise ValueError("No shots loaded from selected files.")

    X = np.concatenate(X_list, axis=0)
    labels = np.asarray(labels_list, dtype=np.int64)

    tsne_kwargs: dict = dict(
        perplexity=tsne_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    )
    tsne_sig = inspect.signature(TSNE)
    if "n_iter" in tsne_sig.parameters:
        tsne_kwargs["n_iter"] = tsne_iters
    else:
        tsne_kwargs["max_iter"] = tsne_iters

    Z2 = TSNE(n_components=2, **tsne_kwargs).fit_transform(X)

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(8, 6))
    for lab in np.unique(labels):
        m = labels == lab
        color = cmap(int(lab) % 10)
        ax.scatter(Z2[m, 0], Z2[m, 1], s=10, alpha=0.6, color=color, label=label_names[int(lab)])

    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(markerscale=1, fontsize=12)
    fig.tight_layout()
    return fig


# ── Streamlit UI ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="t-SNE Explorer", layout="wide")
st.title("t-SNE Explorer")

available_h5 = sorted(p.name for p in H5_DIR.glob("*.h5"))

with st.sidebar:
    st.header("Parameters")

    selected_files = st.multiselect(
        "H5 files to visualize",
        options=available_h5,
        default=available_h5[:2] if len(available_h5) >= 2 else available_h5,
    )

    base_file = st.selectbox(
        "Base file (PCA fit)",
        options=available_h5,
        index=available_h5.index("exp_raw_0.75.h5") if "exp_raw_0.75.h5" in available_h5 else 0,
    )

    st.subheader("PCA / t-SNE")
    pca_dim = st.number_input("PCA dimensions", min_value=2, max_value=500, value=100, step=1)
    tsne_perplexity = st.number_input("t-SNE perplexity", min_value=5.0, max_value=2000.0, value=300.0, step=10.0)
    tsne_iters = st.number_input("t-SNE iterations", min_value=100, max_value=10000, value=1000, step=100)

    st.subheader("Sampling")
    sample_per_file = st.number_input("Max samples per file (0 = no limit)", min_value=0, max_value=100000, value=700, step=100)
    sample_ratio = st.slider("Sample ratio", min_value=0.01, max_value=1.0, value=1.0, step=0.01)
    seed = st.number_input("Random seed", min_value=0, max_value=99999, value=42, step=1)

    st.subheader("Dataset keys")
    ds_time = st.text_input("Time dataset key", value="TIME")
    ds_wave = st.text_input("Wave dataset key", value="LPOWER")
    ds_target = st.text_input("Target dataset key", value="TARGET")

    generate = st.button("Generate", type="primary", use_container_width=True)

if generate:
    if not selected_files:
        st.error("Please select at least one H5 file.")
    else:
        if base_file not in selected_files:
            st.warning(f"Base file '{base_file}' is not in the selected files list — it will only be used for PCA fitting.")
        with st.spinner("Running PCA + t-SNE… this may take a while."):
            try:
                fig = run_tsne(
                    files=selected_files,
                    base_file=base_file,
                    pca_dim=int(pca_dim),
                    tsne_perplexity=float(tsne_perplexity),
                    tsne_iters=int(tsne_iters),
                    sample_per_file=int(sample_per_file),
                    sample_ratio=float(sample_ratio),
                    seed=int(seed),
                    ds_time=ds_time,
                    ds_wave=ds_wave,
                    ds_target=ds_target,
                )
                st.pyplot(fig)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=200)
                st.download_button("Download PNG", data=buf.getvalue(), file_name="tsne_2d.png", mime="image/png")
            except Exception as e:
                st.error(f"Error: {e}")
else:
    st.info("Configure parameters in the sidebar and click **Generate** to start.")
