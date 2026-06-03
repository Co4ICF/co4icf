"""Convert an HDF5 file to Parquet (one row per shot, all datasets flattened)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np

try:
    from ._common import require_pyarrow, tqdm_iter
except ImportError:
    from _common import require_pyarrow, tqdm_iter


def _sanitize_key(parts: list[str]) -> str:
    return "__".join(p.strip().replace("/", "__") for p in parts if p.strip())


def _attr_col(path: list[str], attr: str) -> str:
    key = _sanitize_key(path + [attr]) if path else _sanitize_key([attr])
    return f"attr__{key}"


def _dataset_arrow_type(pa, dataset: h5py.Dataset):
    kind = dataset.dtype.kind
    base = pa.string() if kind in {"S", "U", "O"} else pa.from_numpy_dtype(dataset.dtype)
    out = base
    for _ in range(int(dataset.ndim)):
        out = pa.list_(out)
    return out


def _decode_scalar(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _attr_value(value) -> str:
    if isinstance(value, (list, tuple, np.ndarray)):
        try:
            return str([_decode_scalar(v) for v in np.asarray(value).reshape(-1).tolist()])
        except Exception:
            return str(value)
    return str(_decode_scalar(value))


def _dataset_value(dataset: h5py.Dataset):
    data = dataset[...]
    if getattr(data, "ndim", 0) == 0:
        return _decode_scalar(data)
    if data.dtype.kind in {"S", "U", "O"}:
        return np.asarray(data).astype(str).tolist()
    return np.asarray(data).tolist()


def _iter_shot_keys(shots_group: h5py.Group, max_shots: int | None) -> list[str]:
    keys = [str(k) for k in shots_group.keys()]
    if max_shots is not None:
        keys = keys[:int(max_shots)]
    return keys


def _collect_columns(
    shots_group: h5py.Group,
    shot_keys: list[str],
) -> tuple[list[str], dict[str, object]]:
    pa, _ = require_pyarrow()
    columns: dict[str, object] = {"shot_name": pa.string()}

    def add_col(name: str, pa_type) -> None:
        if name not in columns:
            columns[name] = pa_type

    def walk_group(group: h5py.Group, path: list[str]) -> None:
        for ak in group.attrs.keys():
            add_col(_attr_col(path, str(ak)), pa.string())

        for name, item in group.items():
            if isinstance(item, h5py.Dataset):
                data_col = _sanitize_key(path + [str(name)])
                add_col(data_col, _dataset_arrow_type(pa, item))
                for ak in item.attrs.keys():
                    add_col(_attr_col(path + [str(name)], str(ak)), pa.string())
            elif isinstance(item, h5py.Group):
                walk_group(item, path + [str(name)])

    for shot in tqdm_iter(shot_keys, desc="scan shots", unit="shot"):
        walk_group(shots_group[shot], [])

    ordered = ["shot_name"] + sorted(c for c in columns if c != "shot_name")
    return ordered, {k: columns[k] for k in ordered}


def _build_row(shot_name: str, shot_group: h5py.Group) -> dict[str, Any]:
    row: dict[str, Any] = {"shot_name": shot_name}

    def walk_group(group: h5py.Group, path: list[str]) -> None:
        for ak, av in group.attrs.items():
            row[_attr_col(path, str(ak))] = _attr_value(av)
        for name, item in group.items():
            if isinstance(item, h5py.Dataset):
                data_col = _sanitize_key(path + [str(name)])
                row[data_col] = _dataset_value(item)
                for ak, av in item.attrs.items():
                    row[_attr_col(path + [str(name)], str(ak))] = _attr_value(av)
            elif isinstance(item, h5py.Group):
                walk_group(item, path + [str(name)])

    walk_group(shot_group, [])
    return row


def _build_row_from_file(args: tuple[str, str]) -> dict[str, Any]:
    input_h5, shot_name = args
    with h5py.File(input_h5, "r") as f:
        shots_group = f["shots"] if "shots" in f else f
        return _build_row(shot_name, shots_group[shot_name])


def h5_to_parquet(
    input_h5: str | Path,
    output_parquet: str | Path,
    overwrite: bool,
    compression: str | None,
    chunk_size: int,
    max_shots: int | None,
    workers: int,
    map_chunksize: int,
) -> Path:
    """Convert an H5 file to Parquet."""
    pa, pq = require_pyarrow()
    input_h5 = Path(input_h5)
    output_parquet = Path(output_parquet)

    if output_parquet.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {output_parquet}  (use --overwrite)"
            )
        output_parquet.unlink()

    output_parquet.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(input_h5, "r") as f:
        shots_group = f["shots"] if "shots" in f else f
        shot_keys = _iter_shot_keys(shots_group, max_shots)
        columns, types = _collect_columns(shots_group, shot_keys)

        writer = None
        rows: list[dict[str, Any]] = []

        def flush() -> None:
            nonlocal writer, rows
            if not rows:
                return

            arrays = {col: pa.array([r.get(col) for r in rows], type=types[col]) for col in columns}
            table = pa.table(arrays, schema=pa.schema([(c, types[c]) for c in columns]))

            if writer is None:
                writer = pq.ParquetWriter(
                    str(output_parquet), table.schema,
                    compression=compression, use_dictionary=True,
                )
            writer.write_table(table)
            rows = []

        workers_n = max(1, int(workers))
        if workers_n <= 1:
            for shot in tqdm_iter(shot_keys, desc="write parquet", unit="shots"):
                rows.append(_build_row(shot, shots_group[shot]))
                if len(rows) >= chunk_size:
                    flush()
        else:
            tasks = [(str(input_h5), s) for s in shot_keys]
            with ProcessPoolExecutor(max_workers=workers_n) as ex:
                it = ex.map(_build_row_from_file, tasks, chunksize=max(1, int(map_chunksize)))
                for row in tqdm_iter(it, desc="write parquet", unit="shot", total=len(shot_keys)):
                    rows.append(row)
                    if len(rows) >= chunk_size:
                        flush()

        flush()
        if writer is not None:
            writer.close()

    return output_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description="H5 -> Parquet conversion")
    parser.add_argument("--input", required=True, help="Input .h5 file")
    parser.add_argument("--output", default=None, help="Output .parquet file")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--compression", default="zstd",
        choices=["zstd", "snappy", "gzip", "brotli", "lz4", "none"],
    )
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--max-shots", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--map-chunksize", type=int, default=8)
    args = parser.parse_args()

    output = args.output
    if not output or not str(output).strip():
        output = str(Path(args.input).with_suffix(".parquet"))

    compression = None if args.compression == "none" else args.compression

    print(h5_to_parquet(
        input_h5=args.input,
        output_parquet=output,
        overwrite=args.overwrite,
        compression=compression,
        chunk_size=args.chunk_size,
        max_shots=args.max_shots,
        workers=args.workers,
        map_chunksize=args.map_chunksize,
    ))


if __name__ == "__main__":
    main()
