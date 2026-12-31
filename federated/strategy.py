"""Purpose: aggregation strategy configuration.

Builds the server-side aggregation method from the name set in config.py (FL_STRATEGY).
    fedavg      the standard weighted average
    clippedavg  fedavg with update clipping            (security/defenses/clipping.py)
    others      robust methods from Flower             (security/defenses/robust_strategy.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flwr.serverapp.strategy import FedAvg

from security.defenses.clipping import ClippedFedAvg
from security.defenses.robust_strategy import ROBUST_STRATEGIES, make_robust_strategy

STRATEGIES = ["fedavg", "clippedavg"] + ROBUST_STRATEGIES


def make_strategy(name, num_clients, trim_fraction=0.2, num_malicious=0, clip_multiplier=1.0):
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
    if name == "clippedavg":
        return ClippedFedAvg(clip_multiplier=clip_multiplier, **common)
    if name in ROBUST_STRATEGIES:
        return make_robust_strategy(name, common, num_clients, trim_fraction, num_malicious)
    raise ValueError(f"Unknown strategy '{name}'. Choose one of: {STRATEGIES}")
