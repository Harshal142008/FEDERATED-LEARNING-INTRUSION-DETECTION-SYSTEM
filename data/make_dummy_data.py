"""Purpose: creates a fake traffic dataset so the pipeline can be tested before the real dataset arrives.

Results from this data mean nothing. It exists only to test the code.
Usage:  python -m data.make_dummy_data
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

import config


def main(n_rows=20000, n_features=20, seed=0):
    rng = np.random.default_rng(seed)
    X, y = make_classification(
        n_samples=n_rows, n_features=n_features, n_informative=12,
        n_redundant=4, n_classes=4, n_clusters_per_class=1,
        weights=[0.70, 0.12, 0.10, 0.08], class_sep=1.5, random_state=seed,
    )
    names = ["BENIGN", "DoS", "PortScan", "BruteForce"]
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(n_features)])
    df["protocol"] = rng.choice(["tcp", "udp", "icmp"], size=n_rows)
    df["src_ip"] = [f"10.0.{rng.integers(0, 255)}.{rng.integers(0, 255)}" for _ in range(n_rows)]
    df["constant_col"] = 1
    df["label"] = [names[i] for i in y]

    # add a few bad values on purpose, to test the cleaning step
    df.loc[rng.choice(n_rows, 20, replace=False), "feat_0"] = np.inf
    df.loc[rng.choice(n_rows, 20, replace=False), "feat_1"] = np.nan
    df = pd.concat([df, df.iloc[:50]], ignore_index=True)  # duplicates

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RAW_DIR / "dummy_traffic.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")
    print("Use it with:  FLIDS_DATA_PATH=data/raw/dummy_traffic.csv python -m data.preprocess")


if __name__ == "__main__":
    main()
