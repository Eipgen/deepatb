"""Regression metrics reported separately for DeePaTB energies and forces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ErrorMetrics:
    """MAE, RMSE, and maximum absolute error for scalar components."""

    count: int
    mae: float
    rmse: float
    max_abs: float


def error_metrics(prediction: np.ndarray, target: np.ndarray) -> ErrorMetrics:
    """Compute component-wise metrics after strict shape validation."""

    prediction = np.asarray(prediction, dtype=float)
    target = np.asarray(target, dtype=float)
    if prediction.shape != target.shape:
        raise ValueError(f"prediction/target shape mismatch: {prediction.shape} != {target.shape}")
    if prediction.size == 0:
        raise ValueError("cannot compute metrics for an empty array")
    difference = prediction - target
    if not np.isfinite(difference).all():
        raise ValueError("prediction or target contains non-finite values")
    return ErrorMetrics(
        count=difference.size,
        mae=float(np.mean(np.abs(difference))),
        rmse=float(np.sqrt(np.mean(np.square(difference)))),
        max_abs=float(np.max(np.abs(difference))),
    )
