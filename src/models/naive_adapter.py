import numpy as np

from .common import QUANTILES


def predict_naive(target_history, horizon):

    target_history = np.asarray(
        target_history,
        dtype=np.float32,
    )

    assert target_history.ndim == 1
    assert target_history.size > 0
    assert np.isfinite(target_history).all()
    assert horizon > 0

    last_value = target_history[-1]

    forecast = np.full(
        (horizon, len(QUANTILES)),
        last_value,
        dtype=np.float32,
    )

    return forecast