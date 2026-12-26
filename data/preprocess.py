"""Purpose: loads and cleans the dataset, then saves processed train/val/test arrays.

Usage (from the repo root):
    python -m data.preprocess

Output (in data/processed/): X_train.npy, y_train.npy, X_val.npy, y_val.npy,
X_test.npy, y_test.npy, meta.json. The fitted scaler/encoder goes to data/scaler.pkl.
The scaler is fitted on the training split only, so nothing leaks from val/test.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config


def load_raw(path):
    """Read one .csv/.parquet file, or every .csv inside a folder."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.is_dir():
        files = sorted(path.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No .csv files in {path}")
        df = pd.concat((pd.read_csv(f, low_memory=False) for f in files), ignore_index=True)
    elif path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]   # CIC-IDS has padded names
    return df


def coerce_numeric(df, skip):
    """Turn text columns that are really numbers (e.g. stray 'Infinity' strings) into numeric."""
    for c in df.columns:
        if c in skip or pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        converted = pd.to_numeric(df[c], errors="coerce")
        if converted.notna().mean() >= 0.99 * df[c].notna().mean():
            df[c] = converted
    return df


def clean(df):
    """Remove bad rows and useless columns. Returns (clean_df, report)."""
    report = {"rows_loaded": len(df)}
    label = config.LABEL_COLUMN
    if label not in df.columns:
        raise KeyError(
            f"Label column '{label}' not found. Columns are: {list(df.columns)[:15]}... "
            "Set LABEL_COLUMN in config.py."
        )
    df[label] = df[label].astype(str).str.strip()

    drop = {c.lower() for c in config.DROP_COLUMNS}
    to_drop = [c for c in df.columns if c.lower() in drop and c != label]
    df = df.drop(columns=to_drop)
    report["dropped_id_columns"] = to_drop

    skip = set(config.CATEGORICAL_COLUMNS or []) | {label}
    df = coerce_numeric(df, skip)
    df = df.replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna()
    report["rows_dropped_nan_inf"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates()
    report["rows_dropped_duplicates"] = before - len(df)

    features = [c for c in df.columns if c != label]
    constant = [c for c in features if df[c].nunique() <= 1]
    df = df.drop(columns=constant)
    report["dropped_constant_columns"] = constant
    report["rows_after_cleaning"] = len(df)
    return df.reset_index(drop=True), report


def make_labels(y_raw):
    """Turn label text into integers. Returns (y, class_names).

    Class 0 is ALWAYS normal traffic ("BENIGN"). The evaluation and alert code
    rely on this. In multiclass mode the attack types follow in alphabetical order.
    """
    benign = {b.lower() for b in config.BENIGN_LABELS}
    is_benign = y_raw.str.lower().isin(benign)
    if not is_benign.any():
        print(f"WARNING: none of {config.BENIGN_LABELS} found in the label column. "
              f"Labels present: {sorted(y_raw.unique())[:15]}. Update BENIGN_LABELS in config.py.")
    if config.BINARY:
        return (~is_benign).astype(np.int64).to_numpy(), ["BENIGN", "ATTACK"]
    y_norm = y_raw.where(~is_benign, "BENIGN")
    others = sorted(v for v in y_norm.unique() if v != "BENIGN")
    class_names = (["BENIGN"] if is_benign.any() else []) + others
    mapping = {name: i for i, name in enumerate(class_names)}
    return y_norm.map(mapping).astype(np.int64).to_numpy(), class_names


def safe_split(X, y, test_size, seed):
    """Stratified split, falling back to a plain split if a class is too small."""
    _, counts = np.unique(y, return_counts=True)
    stratify = y if counts.min() >= 2 else None
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=stratify)


def main():
    if config.DATA_PATH is None:
        raise SystemExit(
            "DATA_PATH is not set. Put the dataset in data/raw/ and either set DATA_PATH "
            "in config.py or run:  FLIDS_DATA_PATH=data/raw/yourfile.csv python -m data.preprocess"
        )

    df = load_raw(config.DATA_PATH)
    df, report = clean(df)

    y, class_names = make_labels(df[config.LABEL_COLUMN])
    X_df = df.drop(columns=[config.LABEL_COLUMN])

    cat_cols = config.CATEGORICAL_COLUMNS
    if cat_cols is None:
        cat_cols = X_df.select_dtypes(exclude="number").columns.tolist()
    num_cols = [c for c in X_df.columns if c not in cat_cols]

    # split first, then fit the scaler on training rows only
    X_trainval, X_test, y_trainval, y_test = safe_split(X_df, y, config.TEST_SIZE, config.RANDOM_SEED)
    val_fraction = config.VAL_SIZE / (1 - config.TEST_SIZE)
    X_train, X_val, y_train, y_val = safe_split(X_trainval, y_trainval, val_fraction, config.RANDOM_SEED)

    transformers = [("num", StandardScaler(), num_cols)]
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
    prep = ColumnTransformer(transformers)
    prep.fit(X_train)

    out = {}
    for name, part in (("train", X_train), ("val", X_val), ("test", X_test)):
        out[name] = prep.transform(part).astype(np.float32)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, y_part in (("train", y_train), ("val", y_val), ("test", y_test)):
        np.save(config.PROCESSED_DIR / f"X_{name}.npy", out[name])
        np.save(config.PROCESSED_DIR / f"y_{name}.npy", y_part)
    joblib.dump(prep, config.SCALER_PATH)

    counts = np.bincount(y_train, minlength=len(class_names))
    class_weights = (len(y_train) / (len(class_names) * np.maximum(counts, 1))).round(4).tolist()

    meta = {
        "n_features": int(out["train"].shape[1]),
        "n_classes": len(class_names),
        "class_names": class_names,
        "binary": config.BINARY,
        "feature_names": [str(n) for n in prep.get_feature_names_out()],
        "rows": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
        "train_class_counts": counts.tolist(),
        "class_weights": class_weights,
        "cleaning_report": report,
    }
    with open(config.META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print("Cleaning report:", json.dumps(report, indent=2))
    print(f"Features: {meta['n_features']}   Classes: {class_names}")
    print(f"Rows  train={len(y_train)}  val={len(y_val)}  test={len(y_test)}")
    print(f"Train class counts: {counts.tolist()}")
    print(f"Saved to {config.PROCESSED_DIR}")


if __name__ == "__main__":
    main()
