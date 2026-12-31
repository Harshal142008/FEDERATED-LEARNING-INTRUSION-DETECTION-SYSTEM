"""Purpose: simulated faulty client with flipped labels, for robustness testing.

The malicious client relabels attack traffic as normal (class 0) in its own training
data, then trains as usual. Goal of such an attacker: make the global model overlook
attacks. This runs only inside the simulation and only on data we own.
"""
import numpy as np


def flip_labels(y, fraction=1.0, seed=0):
    """Return a copy of y where `fraction` of the attack rows are relabelled as normal (0)."""
    y = np.asarray(y).copy()
    attack_rows = np.where(y != 0)[0]
    n_flip = int(round(fraction * len(attack_rows)))
    if n_flip > 0:
        chosen = np.random.default_rng(seed).choice(attack_rows, n_flip, replace=False)
        y[chosen] = 0
    return y


def apply_label_flip(y, attack, client_number, seed):
    """Called by the client before training. Does nothing unless this client is malicious."""
    if attack.kind != "label_flip" or not attack.applies_to(client_number):
        return y
    return flip_labels(y, attack.flip_fraction, seed)
