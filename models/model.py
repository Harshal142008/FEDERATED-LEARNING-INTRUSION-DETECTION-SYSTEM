"""Purpose: defines the detection model and the helpers shared by centralized and federated training.

Everything the federated code needs lives here: building the model, getting and
setting its weights, loading data, training for one epoch, and predicting.
"""
import json
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import config


# ------------------------------------------------------------------- data
def load_meta():
    """Read data/processed/meta.json (written by data.preprocess)."""
    if not config.META_PATH.exists():
        raise SystemExit("meta.json not found. Run first:  python -m data.preprocess")
    with open(config.META_PATH) as f:
        return json.load(f)


def load_split(name):
    """Load the 'train', 'val' or 'test' arrays. Returns (X, y)."""
    return (np.load(config.PROCESSED_DIR / f"X_{name}.npy"),
            np.load(config.PROCESSED_DIR / f"y_{name}.npy"))


def load_client(client_id):
    """Load one federated client's training data (client ids start at 1)."""
    path = config.CLIENTS_DIR / f"client_{client_id}.npz"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run first:  python -m data.split_clients")
    d = np.load(path)
    return d["X"], d["y"]


def make_loader(X, y, batch_size=256, shuffle=False):
    ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).long())
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


# ------------------------------------------------------------------ model
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FLIDSNet(nn.Module):
    """Small fully-connected network: features -> 128 -> 64 -> classes."""

    def __init__(self, n_features, n_classes, hidden=(128, 64), dropout=0.2):
        super().__init__()
        layers, prev = [], n_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_model(meta=None):
    """Create a fresh model whose input/output sizes come from meta.json."""
    meta = meta or load_meta()
    return FLIDSNet(meta["n_features"], meta["n_classes"])


# ------------------------------------------- weights (used by federated code)
def get_weights(model):
    """Model weights as a list of numpy arrays (what a client sends to the server)."""
    return [v.detach().cpu().numpy() for v in model.state_dict().values()]


def set_weights(model, weights):
    """Load a list of numpy arrays (what the server sends back) into the model."""
    keys = list(model.state_dict().keys())
    if len(keys) != len(weights):
        raise ValueError(f"Expected {len(keys)} weight arrays, got {len(weights)}")
    model.load_state_dict(OrderedDict((k, torch.tensor(w)) for k, w in zip(keys, weights)), strict=True)


# --------------------------------------------------------------- training
def train_one_epoch(model, loader, optimizer, loss_fn, device):
    """One pass over the data. Returns the mean loss."""
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(xb)
        n += len(xb)
    return total / max(n, 1)


@torch.no_grad()
def predict_proba(model, X, device, batch_size=2048):
    """Class probabilities, shape (rows, n_classes)."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).float().to(device)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, 0))
