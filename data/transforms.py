"""Purpose: feature transforms that must be importable by name.

They live in their own module (not inside preprocess.py) so the fitted scaler saved in
data/scaler.pkl can be loaded later by other programs, for example the alert engine.
"""
import numpy as np


def signed_log1p(X):
    """sign(x) * log(1 + |x|): squeezes huge values, keeps zeros and the sign."""
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))
