"""Merge multiple HDF5 files into a single file."""

import argparse
import json
import re
from pathlib import Path

import h5py

try:
    from ._common import copy_h5_attrs, project_root
except ImportError:
    from _common import copy_h5_attrs, project_root


def _stem(path: str | Path) -> str:
    p = Path(path)
    return p.stem


def _sanitize(s: str, max_len: int = 64) -> str:
    s = re.sub(r"\s+", "", str(s))
    s = re.sub(r"[^0-9a-zA-Z._=-]", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return (s or "meta")[:max_len]


def _attr_to_str(v) -> str:
    try:
        if hasattr(v, "item"):
            v = v.item()
    except Exception:
        pass
    return str(v)


def _attrs_to_jsonable(attrs) -> dict[str, str]:
    out: dict[str, str] = {}
    for k in attrs.keys():
        try:
            out[str(k)] = _attr_to_str(attrs[k])
        except Exception:
            out[str(k)] = "<unserializable>"
    return out


def _meta_tag(attrs) -> str:
    preferred = [
        "benchmark_type",
        "fourier_noise_scale",
        "pca_components",
        "pca_extra_noise_std",
        "benchmark_samples_count",
        "target_mode",
        "fourier_target_mode",
        "pca_target_mode",
        "target_hist_bins",
    ]
    parts: list[str] = []
    for k in preferred:
        if k in attrs:
            parts.append(f"{k}={_sanitize(_attr_to_str(attrs[k]), max_len=24)}")

    if not parts:
        for k in sorted(list(attrs.keys()))[:4]:
            parts.append(f"{k}={_sanitize(_attr_to_str(attrs[k]), max_len=24)}")

    return _sanitize("__".join(parts), max_len=96)


def merge_h5(
    inputs: list[str | Path],
    output_h5: str | Path,
    overwrite: bool,
) -> Path:
    """Merge multiple H5 files into one, preserving per-shot metadata."""
    output_h5 = Path(output_h5)
    if output_h5.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {output_h5}  (use --overwrite)"
            )
        output_h5.unlink()

    output_h5.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_h5, "w") as f_out:
        shots_out = f_out.create_group("shots")
        f_out.attrs["merged_inputs"] = "|".join(
            str(Path(p).resolve()) for p in inputs
        )

        global_id = 0

        for in_path in inputs:
            in_path = Path(in_path)
            with h5py.File(in_path, "r") as f_in:
                shots_in = f_in["shots"] if "shots" in f_in else f_in
                in_stem = _sanitize(_stem(in_path), max_len=64)
                root_attrs_json = json.dumps(
                    _attrs_to_jsonable(f_in.attrs), ensure_ascii=False,
                )
                tag = _meta_tag(f_in.attrs)

                for shot_key in shots_in.keys():
                    src = shots_in[shot_key]
                    global_id += 1
                    dst_key = f"{in_stem}_{global_id:08d}"
                    dst = shots_out.create_group(dst_key)

                    copy_h5_attrs(src, dst)

                    dst.attrs["merged_source_file"] = str(in_path.resolve())
                    dst.attrs["merged_source_stem"] = in_stem
                    dst.attrs["merged_source_shot"] = str(shot_key)
                    dst.attrs["merged_source_meta_tag"] = tag
                    dst.attrs["merged_source_root_attrs"] = root_attrs_json
                    dst.attrs["merged_id"] = global_id

                    for ds_name in src.keys():
                        src.copy(src[ds_name], dst, name=ds_name)

    return output_h5


def main() -> None:
    root = project_root()
    parser = argparse.ArgumentParser(description="Merge multiple H5 files")
    parser.add_argument("--inputs", nargs="+", help="Input .h5 files")
    parser.add_argument(
        "--output", default=str(root / "data" / "real" / "merged.h5"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.inputs:
        real = root / "data" / "real"
        args.inputs = [
            str(real / "exp_0.75_lpower_x0.9.h5"),
            str(real / "exp_0.75.h5"),
            str(real / "exp_0.75_lpower_x1.1.h5"),
        ]

    print(merge_h5(
        inputs=args.inputs,
        output_h5=args.output,
        overwrite=args.overwrite,
    ))


if __name__ == "__main__":
    main()
