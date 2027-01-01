"""Purpose: reads a huge dataset straight from a zip (or a folder of CSVs) and keeps a class-capped random sample.

Big datasets do not fit in memory. This tool streams through every CSV in small chunks and keeps, for
each label, a uniform random sample of at most N rows. Nothing is extracted to disk. The result is one
normal CSV that the rest of the pipeline (data.preprocess, ...) can use.

Usage (from the repo root):
    python -m data.sample_dataset --source data/raw/CSV.zip
    python -m data.sample_dataset --source data/raw/CSV.zip --per-class 20000 --benign 150000
    python -m data.sample_dataset --source data/raw/CSV.zip --per-class 0 --benign 0   # keep everything (only if it fits)

Then set the dataset path to the output and run the pipeline:
    FLIDS_DATA_PATH=data/raw/sampled.csv python -m data.preprocess

Outputs:
    data/raw/sampled.csv        the sample
    data/raw/sampled_info.json  rows seen and kept per label (report the REAL class sizes from this)

Important for the report: capping classes changes how common each class is. Results on this sample
describe a class-balanced mix, not real-world traffic proportions.
"""
import argparse
import io
import json
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config


def list_csvs(source):
    """Return [(name, opener)] for every CSV in a zip, a folder, or a single file."""
    source = Path(source)
    if not source.exists():
        raise SystemExit(f"Source not found: {source}")
    if source.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(source)
        names = sorted(n for n in zf.namelist()
                       if n.lower().endswith(".csv") and not n.startswith("__MACOSX")
                       and not Path(n).name.startswith("._"))
        return [(n, (lambda n=n: zf.open(n))) for n in names]
    if source.is_dir():
        files = sorted(p for p in source.rglob("*.csv") if not p.name.startswith("._"))
        return [(str(p.relative_to(source)), (lambda p=p: open(p, "rb"))) for p in files]
    return [(source.name, (lambda: open(source, "rb")))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="a .zip, a folder of CSVs, or one CSV")
    parser.add_argument("--out", default=str(config.RAW_DIR / "sampled.csv"))
    parser.add_argument("--per-class", type=int, default=20000,
                        help="max rows kept for each attack class (0 = no limit)")
    parser.add_argument("--benign", type=int, default=150000,
                        help="max rows kept for normal traffic (0 = no limit)")
    parser.add_argument("--chunksize", type=int, default=300000, help="rows read at a time")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    files = list_csvs(args.source)
    if not files:
        raise SystemExit("No CSV files found in the source.")
    label_col = config.LABEL_COLUMN
    benign = {b.lower() for b in config.BENIGN_LABELS}
    rng = np.random.default_rng(args.seed)

    def cap_for(label):
        cap = args.benign if label.lower() in benign else args.per_class
        return cap if cap > 0 else None

    kept = {}        # label -> DataFrame (with a random key column "_k")
    seen = {}        # label -> rows seen in total
    columns = None
    total_rows, t0 = 0, time.time()
    warned = False
    print(f"{len(files)} CSV file(s). Caps: {args.per_class} per attack class, {args.benign} benign "
          f"(0 = unlimited). Reading in chunks of {args.chunksize} rows...")

    for i, (name, opener) in enumerate(files, start=1):
        with opener() as raw:
            reader = pd.read_csv(io.BufferedReader(raw) if not hasattr(raw, "peek") else raw,
                                 chunksize=args.chunksize, low_memory=False)
            for chunk in reader:
                chunk.columns = [str(c).strip() for c in chunk.columns]
                if label_col not in chunk.columns:
                    raise SystemExit(f"Label column '{label_col}' not found in {name}. "
                                     f"Columns: {list(chunk.columns)[:15]}... Set LABEL_COLUMN in config.py.")
                if columns is None:
                    columns = list(chunk.columns)
                elif list(chunk.columns) != columns:
                    if set(chunk.columns) != set(columns):
                        raise SystemExit(f"{name} has different columns from the first file.")
                    chunk = chunk[columns]
                chunk[label_col] = chunk[label_col].astype(str).str.strip()
                chunk["_k"] = rng.random(len(chunk))
                total_rows += len(chunk)
                for label, part in chunk.groupby(label_col, sort=False):
                    seen[label] = seen.get(label, 0) + len(part)
                    cap = cap_for(label)
                    merged = part if label not in kept else pd.concat([kept[label], part], ignore_index=True)
                    # keeping the rows with the smallest random keys = a uniform random sample
                    kept[label] = merged if cap is None else merged.nsmallest(cap, "_k")
                if not warned:
                    warned = True
                    if not any(l.lower() in benign for l in seen):
                        print(f"WARNING: none of {config.BENIGN_LABELS} appears in the first chunk. Labels seen so far: "
                              f"{sorted(seen)[:12]}. If normal traffic has another name, press Ctrl+C, add it to "
                              "BENIGN_LABELS in config.py and start again. Otherwise normal rows are capped like attacks.",
                              flush=True)
        elapsed = time.time() - t0
        print(f"[{i}/{len(files)}] {name}: {total_rows:,} rows read, {len(kept)} labels, {elapsed:.0f}s", flush=True)

    sample = pd.concat(kept.values(), ignore_index=True).drop(columns="_k")
    sample = sample.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False)

    info = {label: {"rows_in_dataset": seen[label], "rows_kept": int(len(kept[label]))} for label in sorted(seen)}
    with open(out.with_name(out.stem + "_info.json"), "w") as f:
        json.dump({"source": str(args.source), "total_rows": total_rows, "label_column": label_col,
                   "per_class_cap": args.per_class, "benign_cap": args.benign, "labels": info}, f, indent=2)

    print(f"\n{'label':<36}{'in dataset':>13}{'kept':>10}")
    for label, v in info.items():
        print(f"{label:<36}{v['rows_in_dataset']:>13,}{v['rows_kept']:>10,}")
    print(f"\nRead {total_rows:,} rows, kept {len(sample):,} ({out.stat().st_size / 1e6:.0f} MB) -> {out}")
    print("Use it with:  FLIDS_DATA_PATH=" + str(out) + " python -m data.preprocess")
    if not any(label.lower() in benign for label in seen):
        print(f"WARNING: none of {config.BENIGN_LABELS} found among the labels. "
              "Update BENIGN_LABELS in config.py before preprocessing.")


if __name__ == "__main__":
    main()
