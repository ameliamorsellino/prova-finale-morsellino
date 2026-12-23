import numpy as np


QUANTILES = np.asarray(
    [i / 10 for i in range(1, 10)],
    dtype=np.float64,
)


def target_scale(y_true):

    y_true = np.asarray(
        y_true,
        dtype=np.float64,
    )

    if y_true.ndim != 1 or y_true.size == 0:

        raise ValueError(
            "Invalid target shape"
        )

    if not np.isfinite(y_true).all():

        raise ValueError(
            "Target contains NaN or Inf"
        )

    denominator = np.sum(
        np.abs(y_true)
    )

    if denominator == 0:

        raise ValueError(
            "Zero target denominator"
        )

    return denominator


def wape(y_true, y_pred):

    y_true = np.asarray(
        y_true,
        dtype=np.float64,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64,
    )

    assert y_true.shape == y_pred.shape
    assert np.isfinite(y_pred).all()

    denominator = target_scale(y_true)

    numerator = np.sum(
        np.abs(y_true - y_pred)
    )

    return float(
        numerator / denominator
    )


def weighted_quantile_loss(
    y_true,
    forecast,
    quantiles=QUANTILES,
):

    y_true = np.asarray(
        y_true,
        dtype=np.float64,
    )

    forecast = np.asarray(
        forecast,
        dtype=np.float64,
    )

    quantiles = np.asarray(
        quantiles,
        dtype=np.float64,
    )

    assert quantiles.ndim == 1
    assert quantiles.size > 0
    assert np.all(quantiles > 0)
    assert np.all(quantiles < 1)
    assert np.all(np.diff(quantiles) > 0)

    assert forecast.shape == (
        len(y_true),
        len(quantiles),
    )

    assert np.isfinite(forecast).all()

    denominator = target_scale(y_true)

    errors = (
        y_true[:, None] - forecast
    )

    losses = np.maximum(
        quantiles[None, :] * errors,
        (quantiles[None, :] - 1) * errors,
    )

    quantile_losses = (
        np.sum(losses, axis=0)
        / denominator
    )

    return float(
        np.mean(quantile_losses)
    )


def evaluate_forecast(
    y_true,
    forecast,
    quantiles=QUANTILES,
):

    forecast = np.asarray(
        forecast,
        dtype=np.float64,
    )

    quantiles = np.asarray(
        quantiles,
        dtype=np.float64,
    )

    median_indices = np.flatnonzero(
        np.isclose(quantiles, 0.5)
    )

    assert len(median_indices) == 1

    median_index = median_indices[0]

    return {
        "wql": weighted_quantile_loss(
            y_true,
            forecast,
            quantiles,
        ),
        "wape": wape(
            y_true,
            forecast[:, median_index],
        ),
    }


def skill_score(
    model_errors,
    baseline_errors,
):

    model_errors = np.asarray(
        model_errors,
        dtype=np.float64,
    )

    baseline_errors = np.asarray(
        baseline_errors,
        dtype=np.float64,
    )

    assert (
        model_errors.shape
        == baseline_errors.shape
    )

    assert model_errors.ndim == 1
    assert model_errors.size > 0

    assert np.isfinite(model_errors).all()
    assert np.isfinite(baseline_errors).all()

    assert np.all(model_errors >= 0)
    assert np.all(baseline_errors >= 0)

    ratios = np.ones_like(
        model_errors
    )

    positive_baseline = (
        baseline_errors > 0
    )

    np.divide(
        model_errors,
        baseline_errors,
        out=ratios,
        where=positive_baseline,
    )

    # Baseline perfect, model imperfect

    ratios[
        (baseline_errors == 0)
        & (model_errors > 0)
    ] = 100.0

    # When both errors are zero,
    # ratio remains 1 (equal performance).

    ratios = np.clip(
        ratios,
        0.01,
        100.0,
    )

    return float(
        1.0 - np.exp(
            np.mean(
                np.log(ratios)
            )
        )
    )