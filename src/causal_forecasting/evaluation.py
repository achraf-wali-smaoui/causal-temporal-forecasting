"""Explicit chronological membership and train-only normalization."""

import numpy as np


def chronological_windows(values, length, target_start, target_end):
    """Return [sample, history, feature] windows for the half-open target range."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("expected a finite one-dimensional series")
    bounds = (length, target_start, target_end)
    if not (all(isinstance(value, (int, np.integer)) and not isinstance(value, bool)
                for value in bounds) and length > 0 and
            length <= target_start < target_end <= len(values)):
        raise ValueError("invalid window or target range")
    windows = np.stack([values[t-length:t] for t in range(target_start, target_end)])
    return windows[..., None], values[target_start:target_end].copy()


def fit_standardizer(train_values):
    """Fit a mean and population standard deviation on the supplied training values."""
    values = np.asarray(train_values, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("expected finite training values")
    scale = values.std()
    return float(values.mean()), float(scale if scale > 0 else 1.0)
