"""Purpose: robust aggregation methods (median, trimmed mean, Krum).

Wraps the robust strategies that ship with Flower so the rest of the project can build
them by name. All of them aim to keep a few bad clients from steering the global model.

    fedmedian      per-weight median of all client updates
    fedtrimmedavg  per-weight mean after dropping the highest and lowest values
    krum           keeps only the one update closest to the others
    multikrum      averages the several updates closest to the others
    bulyan         multikrum selection followed by a trimmed mean (needs many clients)

`num_malicious` is the number of bad clients the defender ASSUMES there are at most.
Standard in the literature, but in real life that number is a guess.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flwr.serverapp.strategy import Bulyan, FedMedian, FedTrimmedAvg, Krum, MultiKrum

ROBUST_STRATEGIES = ["fedmedian", "fedtrimmedavg", "krum", "multikrum", "bulyan"]


def check_feasible(name, num_clients, num_malicious):
    """Return (ok, reason). Some methods only work with enough clients."""
    f, n = num_malicious, num_clients
    if name == "bulyan" and n < 4 * f + 3:
        return False, f"Bulyan needs at least {4 * f + 3} clients to tolerate {f} bad one(s); have {n}"
    if name in ("krum", "multikrum") and n < 2 * f + 3:
        return False, f"{name} needs at least {2 * f + 3} clients to tolerate {f} bad one(s); have {n}"
    if name == "fedtrimmedavg" and f >= n / 2:
        return False, "trimmed mean cannot tolerate half or more of the clients being bad"
    return True, ""


def make_robust_strategy(name, common, num_clients, trim_fraction=0.2, num_malicious=0):
    """Build one robust strategy. `common` are the shared Flower settings (see federated/strategy.py)."""
    ok, reason = check_feasible(name, num_clients, num_malicious)
    if not ok:
        raise ValueError(reason)
    if name == "fedmedian":
        return FedMedian(**common)
    if name == "fedtrimmedavg":
        # trim at least as many clients from each end as we assume are bad
        beta = trim_fraction
        if num_malicious > 0:
            beta = min(0.49, max(trim_fraction, num_malicious / num_clients + 1e-6))
        return FedTrimmedAvg(beta=beta, **common)
    if name == "krum":
        return Krum(num_malicious_nodes=num_malicious, **common)
    if name == "multikrum":
        keep = max(1, num_clients - num_malicious - 2)
        return MultiKrum(num_malicious_nodes=num_malicious, num_nodes_to_select=keep, **common)
    if name == "bulyan":
        return Bulyan(num_malicious_nodes=num_malicious, **common)
    raise ValueError(f"Unknown robust strategy '{name}'")
