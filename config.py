"""Purpose: central settings shared by every module of the FL-IDS project.

Nothing else in the project should hard-code a dataset path, label name or
client count. Change values here only.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- dataset
# Path to the dataset: a single .csv/.parquet file, or a folder of .csv files.
# Leave as None until the mentor provides it, or set it without editing this
# file:   FLIDS_DATA_PATH=data/raw/yourfile.csv python -m data.preprocess
DATA_PATH = os.environ.get("FLIDS_DATA_PATH") or None

# Name of the column holding the traffic label (spaces are stripped on load).
LABEL_COLUMN = "label"

# Label values (case-insensitive) that mean "normal traffic".
# Add the mentor dataset's name for normal traffic if it is different.
BENIGN_LABELS = ["benign", "normal"]

# True  -> binary task: normal vs attack
# False -> multiclass task: one class per attack type
BINARY = True

# Identifier / leak-prone columns removed before training (case-insensitive).
DROP_COLUMNS = [
    "flow id", "id", "source ip", "destination ip", "src_ip", "dst_ip",
    "timestamp", "source port", "src_port",
]

# Columns to one-hot encode. None = auto-detect (text columns).
CATEGORICAL_COLUMNS = None

# ------------------------------------------------------------------ split
TEST_SIZE = 0.20          # fraction of all rows kept for the final test
VAL_SIZE = 0.10           # fraction of all rows kept for validation
RANDOM_SEED = 42

# ---------------------------------------------------------------- clients
NUM_CLIENTS = 5
SPLIT_MODE = "iid"        # "iid" = even random split, "non_iid" = uneven
NON_IID_ALPHA = 0.5       # smaller = more uneven (0.1 very uneven, 10 near even)

# ------------------------------------------------------------------ paths
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CLIENTS_DIR = ROOT / "data" / "clients"
SCALER_PATH = ROOT / "data" / "scaler.pkl"
META_PATH = PROCESSED_DIR / "meta.json"

# -------------------------------------------------------------- federated
FL_ROUNDS = 10               # number of federated rounds
FL_LOCAL_EPOCHS = 2          # epochs each client trains per round
FL_BATCH_SIZE = 256
FL_LEARNING_RATE = 1e-3

# Aggregation method used by the server:
#   fedavg        plain weighted average (the standard method)
#   fedmedian     coordinate-wise median            (robust to bad clients)
#   fedtrimmedavg trimmed mean                      (robust to bad clients)
#   krum          keeps the single most "typical" update   (robust)
#   multikrum     averages the most "typical" updates      (robust)
#   bulyan        Krum selection + trimmed mean            (robust)
FL_STRATEGY = "fedavg"
FL_TRIM_FRACTION = 0.2       # fedtrimmedavg: share trimmed from each end
FL_NUM_MALICIOUS = 0         # krum/multikrum/bulyan: how many bad clients to tolerate

# Where the federated model and its alert threshold are saved
FEDERATED_SAVED_DIR = ROOT / "federated" / "saved"
RESULTS_DIR = ROOT / "results"
