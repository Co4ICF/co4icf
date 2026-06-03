"""Streamlit dashboard for visualizing data/real/ H5 files.

All shots are displayed sorted by noise_score ascending (cleanest first).

Usage:
    streamlit run src/util/web_real.py
"""

from pathlib import Path

import numpy as np
import h5py
import streamlit as st
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "real"

TARGET_NAMES = ["DT ice (cm)", "Cd (cm)", "CHCl (cm)"]


@st.cache_data
def list_h5_files() -> list[str]:
    if not DATA_DIR.exists():
        return []
    return sorted(f.name for f in DATA_DIR.glob("*.h5"))


@st.cache_data
def load_h5(filename: str):
    path = DATA_DIR / filename
    shots = []

    with h5py.File(str(path), "r") as f:
        file_attrs = dict(f.attrs)
        shots_grp = f["shots"] if "shots" in f else f

        for key in shots_grp:
            grp = shots_grp[key]
            if "LPOWER" not in grp:
                continue
            shots.append({
                "key": key,
                "time": np.asarray(grp["TIME"][...], dtype=np.float32) if "TIME" in grp else None,
                "lpower": np.asarray(grp["LPOWER"][...], dtype=np.float32).ravel(),
                "target": np.asarray(grp["TARGET"][...], dtype=np.float32).ravel() if "TARGET" in grp else None,
                "shot_num": str(grp.attrs.get("shot_num", "")),
                "channel": str(grp.attrs.get("channel", "")),
                "noise_score": float(grp.attrs["noise_score"]) if "noise_score" in grp.attrs else float("inf"),
            })

    shots.sort(key=lambda s: s["noise_score"])
    return shots, file_attrs


def make_colormap_array(n: int):
    """Return (n, 4) RGBA array from blue (clean) to red (noisy)."""
    cmap = plt.cm.coolwarm
    return cmap(np.linspace(0, 1, max(n, 1)))


def main():
    st.set_page_config(page_title="ICF Real Data Viewer", layout="wide")
    st.title("ICF Real Data Viewer")

    files = list_h5_files()
    if not files:
        st.warning(f"No .h5 files found in `{DATA_DIR}`. Run `python scripts/raw2real.py` first.")
        return

    selected_file = st.sidebar.selectbox("H5 file", files)
    shots, file_attrs = load_h5(selected_file)

    if not shots:
        st.error("Selected file contains no shot data.")
        return

    scores = np.array([s["noise_score"] for s in shots])
    n = len(shots)
    colors = make_colormap_array(n)

    # ── Overview ──────────────────────────────────────────────
    st.header("Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total shots", n)
    c2.metric("Unique shot numbers", len({s["shot_num"] for s in shots if s["shot_num"]}))
    c3.metric("Waveform length", shots[0]["lpower"].shape[0])
    c4.metric("Noise score range", f"{scores[0]:.1f} – {scores[-1]:.1f}")

    if file_attrs:
        with st.expander("File attributes"):
            st.json({k: str(v) for k, v in file_attrs.items()})

    # ── Waveforms filtered by noise_score ────────────────────
    st.header("Waveforms")

    filter_mode = st.radio("Filter by", ["threshold", "rank"], horizontal=True)
    score_min, score_max = float(scores[0]), float(scores[-1])

    if filter_mode == "threshold":
        threshold = st.slider(
            "Noise score threshold (keep ≤)",
            min_value=score_min,
            max_value=score_max,
            value=score_max,
            step=max((score_max - score_min) / 200, 0.01),
        )
        filtered = [s for s in shots if s["noise_score"] <= threshold]
        st.caption(f"Showing **{len(filtered)}** / {n} shots  (noise_score ≤ {threshold:.2f})")
    else:
        top_k = st.slider("Keep top-K cleanest shots", 1, n, n)
        filtered = shots[:top_k]
        cutoff = filtered[-1]["noise_score"] if filtered else 0
        st.caption(f"Showing **{len(filtered)}** / {n} shots  (rank ≤ {top_k}, noise_score ≤ {cutoff:.2f})")

    if filtered:
        fig, ax = plt.subplots(figsize=(10, 4))
        for s in filtered:
            x = s["time"] if s["time"] is not None else np.arange(len(s["lpower"]))
            ax.plot(x, s["lpower"], color="steelblue", alpha=0.2, linewidth=0.6)

        waves = np.stack([s["lpower"] for s in filtered])
        x0 = filtered[0]["time"] if filtered[0]["time"] is not None else np.arange(waves.shape[1])
        median_wave = np.median(waves, axis=0)
        ax.plot(x0, median_wave, color="orangered", linewidth=2, label=f"median (n={len(filtered)})")

        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Power (TW)")
        ax.legend()
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No shots below this threshold.")

    # ── Noise score distribution ──────────────────────────────
    st.header("Noise Score Distribution")
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(range(n), scores, color=colors, width=1.0, edgecolor="none")
    ax.set_xlabel("Shot rank (by noise score)")
    ax.set_ylabel("Noise score (TW)")
    ax.grid(True, alpha=0.2, axis="y")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # ── Target parameters ─────────────────────────────────────
    targets = [s["target"][:3] for s in shots if s["target"] is not None and s["target"].size >= 3]
    if targets:
        arr = np.stack(targets)
        st.header("Target Parameters")

        fig, axes = plt.subplots(1, 3, figsize=(10, 3))
        for i, ax in enumerate(axes):
            ax.hist(arr[:, i], bins=25, color="teal", edgecolor="white", alpha=0.8)
            ax.set_xlabel(TARGET_NAMES[i])
            ax.set_ylabel("Count")
            ax.grid(True, alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ── Single Shot Inspector (ordered by noise_score) ────────
    st.header("Single Shot Inspector")

    labels = [f"#{i}  {s['key']}  (noise={s['noise_score']:.1f})" for i, s in enumerate(shots)]
    choice = st.selectbox("Select shot (ordered by noise score ↑)", labels)
    idx = labels.index(choice)
    s = shots[idx]

    col_info = st.columns(5)
    col_info[0].metric("Rank", f"#{idx} / {n}")
    col_info[1].metric("Noise score", f"{s['noise_score']:.2f}")
    col_info[2].metric("Shot num", s["shot_num"])
    col_info[3].metric("Channel", s["channel"])
    col_info[4].metric("Key", s["key"])

    fig, ax = plt.subplots(figsize=(10, 3))
    x = s["time"] if s["time"] is not None else np.arange(len(s["lpower"]))
    ax.plot(x, s["lpower"], color=colors[idx], linewidth=1.2)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Power (TW)")
    ax.set_title(f"{s['key']}  noise_score={s['noise_score']:.2f}")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    if s["target"] is not None:
        tc = st.columns(min(len(s["target"]), len(TARGET_NAMES)))
        for i, v in enumerate(s["target"][:len(TARGET_NAMES)]):
            tc[i].metric(TARGET_NAMES[i], f"{v:.6f}")


if __name__ == "__main__":
    main()
