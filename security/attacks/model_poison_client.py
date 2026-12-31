"""Purpose: simulated faulty client sending corrupted updates, for robustness testing.

The malicious client trains normally, then tampers with the weights it sends back:
    scale  update = global + strength * (local - global)
           strength < 0 reverses the update, a large |strength| overpowers the average
    noise  update = global + strength * random noise
This runs only inside the simulation.
"""
from collections import OrderedDict

import torch


def poison_state(global_state, local_state, kind, strength, seed):
    """Return the tampered weights (a state dict)."""
    gen = torch.Generator().manual_seed(int(seed))
    out = OrderedDict()
    for name, g in global_state.items():
        local = local_state[name]
        if not torch.is_floating_point(local):
            out[name] = local.clone()
        elif kind == "scale":
            out[name] = g + strength * (local - g)
        elif kind == "noise":
            out[name] = g + strength * torch.randn(g.shape, generator=gen, dtype=g.dtype)
        else:
            raise ValueError(f"Unknown model poisoning kind: {kind}")
    return out


def apply_model_poison(global_state, local_state, attack, client_number, seed):
    """Called by the client after training. Returns the honest weights unless this client is malicious."""
    if attack.kind not in ("scale", "noise") or not attack.applies_to(client_number):
        return local_state
    return poison_state(global_state, local_state, attack.kind, attack.strength, seed)
