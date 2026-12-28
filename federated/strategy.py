"""Purpose: aggregation strategy configuration.

Builds the server-side aggregation method from the name set in config.py (FL_STRATEGY).
All strategies come from Flower. "fedavg" is the standard method; the others are
robust methods that limit the damage a faulty or malicious client can do.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flwr.serverapp.strategy import Bulyan, FedAvg, FedMedian, FedTrimmedAvg, Krum, MultiKrum

STRATEGIES = ["fedavg", "fedmedian", "fedtrimmedavg", "krum", "multikrum", "bulyan"]


def make_strategy(name, num_clients, trim_fraction=0.2, num_malicious=0):
    """Return a Flower strategy.

    Every strategy waits for all clients each round. Federated evaluation on the
    clients is switched off: the server evaluates the global model itself on the
    held-out validation set (see server.py).
    """
    name = name.lower()
    common = dict(
        fraction_train=1.0,
        fraction_evaluate=0.0,
        min_train_nodes=num_clients,
        min_available_nodes=num_clients,
    )
    if name == "fedavg":
        return FedAvg(**common)
    if name == "fedmedian":
        return FedMedian(**common)
    if name == "fedtrimmedavg":
        return FedTrimmedAvg(beta=trim_fraction, **common)
    if name == "krum":
        return Krum(num_malicious_nodes=num_malicious, **common)
    if name == "multikrum":
        keep = max(1, num_clients - num_malicious - 2)
        return MultiKrum(num_malicious_nodes=num_malicious, num_nodes_to_select=keep, **common)
    if name == "bulyan":
        return Bulyan(num_malicious_nodes=num_malicious, **common)
    raise ValueError(f"Unknown strategy '{name}'. Choose one of: {STRATEGIES}")
