import numpy as np
import pytest

from deepatb.metrics import error_metrics


def test_error_metrics():
    metrics = error_metrics(np.asarray([1.0, 3.0]), np.asarray([0.0, 1.0]))
    assert metrics.count == 2
    assert metrics.mae == pytest.approx(1.5)
    assert metrics.rmse == pytest.approx(np.sqrt(2.5))
    assert metrics.max_abs == pytest.approx(2.0)


def test_error_metrics_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        error_metrics(np.zeros(2), np.zeros((2, 1)))
