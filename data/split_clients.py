"""Purpose: splits the processed training data across the simulated federated clients.

Usage (from the repo root), after data.preprocess:
    python -m data.split_clients

SPLIT_MODE in config.py:
    "iid"     -> every client gets a random, evenly-mixed share
    "non_iid" -> clients get different mixes of attack types (Dirichlet split),
                 which is closer to real networks and harder for federated learning
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import pandas as pd

import config


def iid_split(y, n_clients, rng):
    idx = rng.permutation(len(y))
    return [part for part in np.array_split(idx, n_clients)]


def dirichlet_split(y, n_clients, alpha, rng, min_size=10, max_tries=200):
    """Give each class to the clients in random proportions drawn from Dirichlet(alpha)."""
    classes = np.unique(y)
    for _ in range(max_tries):
        batches = [[] for _ in range(n_clients)]
        for c in classes:
            idx_c = np.where(y == c)[0]
            rng.shuffle(idx_c)
            proportions = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
            for batch, part in zip(batches, np.split(idx_c, cuts)):
                batch.extend(part.tolist())
        if min(len(b) for b in batches) >= min_size:
            return [np.array(b) for b in batches]
    raise RuntimeError("Could not make a split where every client has enough rows. "
                       "Increase NON_IID_ALPHA or reduce NUM_CLIENTS in config.py.")


def main():
    X = np.load(config.PROCESSED_DIR / "X_train.npy")
    y = np.load(config.PROCESSED_DIR / "y_train.npy")
    rng = np.random.default_rng(config.RANDOM_SEED)

    if config.SPLIT_MODE == "iid":
        parts = iid_split(y, config.NUM_CLIENTS, rng)
    elif config.SPLIT_MODE == "non_iid":
        parts = dirichlet_split(y, config.NUM_CLIENTS, config.NON_IID_ALPHA, rng)
    else:
        raise SystemExit("SPLIT_MODE must be 'iid' or 'non_iid' in config.py")

    config.CLIENTS_DIR.mkdir(parents=True, exist_ok=True)
    n_classes = int(y.max()) + 1
    rows = []
    for i, idx in enumerate(parts, start=1):
        rng.shuffle(idx)
        np.savez_compressed(config.CLIENTS_DIR / f"client_{i}.npz", X=X[idx], y=y[idx])
        counts = np.bincount(y[idx], minlength=n_classes)
        rows.append({"client": i, "rows": len(idx), **{f"class_{c}": int(counts[c]) for c in range(n_classes)}})

    summary = pd.DataFrame(rows)
    summary.to_csv(config.CLIENTS_DIR / "split_summary.csv", index=False)
    with open(config.CLIENTS_DIR / "split_info.json", "w") as f:
        json.dump({"mode": config.SPLIT_MODE, "alpha": config.NON_IID_ALPHA,
                   "num_clients": len(parts)}, f, indent=2)
    print(f"Split mode: {config.SPLIT_MODE}, clients: {config.NUM_CLIENTS}")
    print(summary.to_string(index=False))
    print(f"Saved to {config.CLIENTS_DIR}")


if __name__ == "__main__":
    main()
