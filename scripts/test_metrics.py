import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import (
    QUANTILES,
    wape,
    weighted_quantile_loss,
    evaluate_forecast,
    skill_score,
)

from src.models.naive_adapter import predict_naive


# Test 1: Perfect forecast

y_true = np.asarray([10.0, 20.0])

forecast = np.repeat(
    y_true[:, None],
    9,
    axis=1,
)

metrics = evaluate_forecast(
    y_true,
    forecast,
)

assert np.isclose(metrics["wape"], 0.0)
assert np.isclose(metrics["wql"], 0.0)

print("Perfect forecast test PASSED.")


# Test 2: Known analytical result

y_pred = np.asarray([8.0, 16.0])

forecast = np.repeat(
    y_pred[:, None],
    9,
    axis=1,
)

metrics = evaluate_forecast(
    y_true,
    forecast,
)

assert np.isclose(metrics["wape"], 0.2)
assert np.isclose(metrics["wql"], 0.1)

print("Analytical metric test PASSED.")


# Test 3: Signed targets

assert np.isclose(
    wape(
        [-10.0, 20.0],
        [-8.0, 16.0],
    ),
    0.2,
)

print("Signed target test PASSED.")


# Test 4: Asymmetric quantile loss

assert np.isclose(
    weighted_quantile_loss(
        [10.0],
        [[8.0]],
        [0.9],
    ),
    0.18,
)

assert np.isclose(
    weighted_quantile_loss(
        [10.0],
        [[12.0]],
        [0.9],
    ),
    0.02,
)

print("Quantile asymmetry test PASSED.")


# Test 5: Naive baseline

history = np.asarray(
    [5.0, 8.0, 12.0]
)

forecast = predict_naive(
    history,
    4,
)

assert forecast.shape == (4, 9)
assert np.all(forecast == 12.0)

print("Naive baseline test PASSED.")


# Test 6: Equal performance

assert np.isclose(
    skill_score(
        [0.2, 0.4],
        [0.2, 0.4],
    ),
    0.0,
)

print("Equal skill test PASSED.")


# Test 7: Error reduced by 50%

assert np.isclose(
    skill_score(
        [0.1, 0.2],
        [0.2, 0.4],
    ),
    0.5,
)

print("Positive skill test PASSED.")


# Test 8: Model worse than baseline

assert np.isclose(
    skill_score(
        [0.4],
        [0.2],
    ),
    -1.0,
)

print("Negative skill test PASSED.")


# Test 9: Geometric aggregation

expected = 1.0 - np.sqrt(
    0.5 * 0.25
)

assert np.isclose(
    skill_score(
        [0.5, 0.25],
        [1.0, 1.0],
    ),
    expected,
)

print("Geometric aggregation test PASSED.")


# Test 10: Clipping

assert np.isclose(
    skill_score(
        [0.0],
        [1.0],
    ),
    0.99,
)

assert np.isclose(
    skill_score(
        [1000.0],
        [1.0],
    ),
    -99.0,
)

print("Clipping test PASSED.")


# Test 11: Zero baseline errors

assert np.isclose(
    skill_score(
        [0.0],
        [0.0],
    ),
    0.0,
)

assert np.isclose(
    skill_score(
        [0.1],
        [0.0],
    ),
    -99.0,
)

print("Zero baseline error test PASSED.")


# Test 12: Zero target denominator

try:

    wape(
        [0.0, 0.0],
        [1.0, 2.0],
    )

except ValueError:

    print(
        "Zero target denominator test PASSED."
    )

else:

    raise AssertionError(
        "Undefined WAPE was not detected"
    )


print("\nAll metric tests PASSED.")