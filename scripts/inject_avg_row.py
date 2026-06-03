"""Inject a row-wise average row into all eval CSV files under outputs/."""

import argparse
import glob
import pandas as pd
from pathlib import Path

AVG_LABEL = "AVERAGE"


def inject_avg_row(csv_path: str, *, dry_run: bool = False) -> None:
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    if AVG_LABEL in df.iloc[:, 0].values:
        print(f"[skip] {csv_path}  (already has {AVG_LABEL} row)")
        return

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    avg_row = {}
    for col in df.columns:
        if col in numeric_cols:
            avg_row[col] = df[col].mean()
        else:
            avg_row[col] = AVG_LABEL

    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

    if dry_run:
        print(f"[dry-run] {csv_path}")
        print(df.tail(1).to_string(index=False))
    else:
        df.to_csv(csv_path, index=False)
        print(f"[done] {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Inject average row into eval CSVs")
    parser.add_argument(
        "--root",
        default="outputs",
        help="Root directory to search for CSV files (default: outputs)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview without writing")
    args = parser.parse_args()

    root = Path(args.root)
    csv_files = sorted(glob.glob(str(root / "**" / "*.csv"), recursive=True))
    if not csv_files:
        print(f"No CSV files found under {root}")
        return

    print(f"Found {len(csv_files)} CSV file(s) under {root}\n")
    for f in csv_files:
        inject_avg_row(f, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
