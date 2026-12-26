"""Purpose: centralized random forest baseline.

A quick, strong reference to compare the neural network and federated results against.
Usage (from the repo root):
    python -m models.baseline_rf
    python -m models.baseline_rf --max-rows 500000     # for very large datasets
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import config
from models.evaluate import compute_metrics, print_metrics
from models.model import load_meta, load_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-rows", type=int, default=None, help="train on a random subset (speed)")
    args = parser.parse_args()

    meta = load_meta()
    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")

    if args.max_rows and len(X_train) > args.max_rows:
        idx = np.random.default_rng(config.RANDOM_SEED).choice(len(X_train), args.max_rows, replace=False)
        X_train, y_train = X_train[idx], y_train[idx]

    rf = RandomForestClassifier(
        n_estimators=args.n_estimators, n_jobs=-1, class_weight="balanced",
        random_state=config.RANDOM_SEED,
    )
    rf.fit(X_train, y_train)
    metrics = compute_metrics(y_test, rf.predict(X_test), meta["class_names"])
    print_metrics(metrics, "Random forest baseline (test set)")

    (config.ROOT / "results").mkdir(exist_ok=True)
    (config.ROOT / "models" / "saved").mkdir(parents=True, exist_ok=True)
    joblib.dump(rf, config.ROOT / "models" / "saved" / "baseline_rf.pkl")
    with open(config.ROOT / "results" / "baseline_rf_metrics.json", "w") as f:
        json.dump({"test": metrics, "n_estimators": args.n_estimators}, f, indent=2)
    print("\nSaved results/baseline_rf_metrics.json")


if __name__ == "__main__":
    main()
