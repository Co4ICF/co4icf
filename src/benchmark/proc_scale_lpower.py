"""Scale the LPOWER dataset inside an HDF5 file by a given factor."""

import argparse
from pathlib import Path

import h5py
import numpy as np

try:
    from ._common import copy_h5_attrs, ensure_output
except ImportError:
    from _common import copy_h5_attrs, ensure_output


def _scaled_output_path(
    input_path: str | Path, scale: float, output_path: str | Path | None,
) -> Path:
    """Derive an output path from the input when none is given explicitly."""
    if output_path is not None and str(output_path).strip():
        return Path(output_path)
    p = Path(input_path)
    suffix = f"_lpower_x{scale:.3f}".rstrip("0").rstrip(".")
    return p.with_name(f"{p.stem}{suffix}{p.suffix or '.h5'}")


def scale_lpower_h5(
    input_h5: str | Path,
    scale: float,
    output_h5: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Create a new H5 file with LPOWER scaled by *scale*."""
    input_h5 = Path(input_h5)
    output_path = _scaled_output_path(input_h5, scale, output_h5)
    output_path = ensure_output(output_path, overwrite)

    with h5py.File(input_h5, "r") as f_in, h5py.File(output_path, "w") as f_out:
        copy_h5_attrs(f_in, f_out)

        shots_in = f_in["shots"] if "shots" in f_in else f_in
        shots_out = f_out.create_group("shots")
        copy_h5_attrs(shots_in, shots_out)

        for key in shots_in.keys():
            g_in = shots_in[key]
            g_out = shots_out.create_group(str(key))
            copy_h5_attrs(g_in, g_out)

            if "TIME" in g_in:
                d = g_in["TIME"]
                d2 = g_out.create_dataset("TIME", data=d[...], dtype=d.dtype)
                copy_h5_attrs(d, d2)

            if "TARGET" in g_in:
                d = g_in["TARGET"]
                d2 = g_out.create_dataset("TARGET", data=d[...], dtype=d.dtype)
                copy_h5_attrs(d, d2)

            if "LPOWER" in g_in:
                d = g_in["LPOWER"]
                data = np.asarray(d[...], dtype=np.float32) * float(scale)
                d2 = g_out.create_dataset(
                    "LPOWER", data=data.astype(d.dtype, copy=False), dtype=d.dtype,
                )
                copy_h5_attrs(d, d2)

        if "_noise" in f_in:
            n_in = f_in["_noise"]
            n_out = f_out.create_group("_noise")
            copy_h5_attrs(n_in, n_out)

            for name in n_in.keys():
                d = n_in[name]
                if name in {"MEDIAN_LPOWER", "TIME_NOISE", "NOISE_SCORE"}:
                    data = np.asarray(d[...], dtype=np.float32) * float(scale)
                    d2 = n_out.create_dataset(
                        name, data=data.astype(d.dtype, copy=False), dtype=d.dtype,
                    )
                else:
                    d2 = n_out.create_dataset(name, data=d[...], dtype=d.dtype)
                copy_h5_attrs(d, d2)

        f_out.attrs["benchmark_source_h5"] = str(input_h5.resolve())
        f_out.attrs["benchmark_lpower_scale"] = float(scale)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale LPOWER in an H5 file")
    parser.add_argument("--input", required=True, help="Input exp_*.h5 file")
    parser.add_argument("--scale", type=float, required=True, help="Scale factor")
    parser.add_argument("--output", default=None, help="Output .h5 file")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    print(scale_lpower_h5(
        input_h5=args.input,
        scale=args.scale,
        output_h5=args.output,
        overwrite=args.overwrite,
    ))


if __name__ == "__main__":
    main()
