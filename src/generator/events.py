import numpy as np


HISTORY_FACTORS = [2.0, 4.0, 6.0, 8.0]


def event_profile(peak_factor, length, shape):

    if length <= 0:
        raise ValueError("Invalid event length")

    if peak_factor < 1:
        raise ValueError("Invalid peak factor")

    if shape == "step":

        return np.full(
            length,
            peak_factor,
            dtype=np.float64,
        )

    if shape == "bell":

        t = np.arange(length, dtype=np.float64)

        midpoint = (length - 1) / 2
        sigma = length / 6

        return (
            1
            + (peak_factor - 1)
            * np.exp(
                -0.5 * ((t - midpoint) / sigma) ** 2
            )
        )

    raise ValueError(f"Unknown event shape: {shape}")


def apply_event(
    factor_matrix,
    start,
    length,
    peak_factors,
    covariate_names,
    covariates,
):

    end = start + length

    if start < 0 or end > factor_matrix.shape[1]:
        raise ValueError("Event outside valid interval")

    if len(peak_factors) != len(covariate_names):
        raise ValueError("Invalid number of factors")

    for i, name in enumerate(covariate_names):

        shape = covariates[name]["shape"]

        factor_matrix[i, start:end] = event_profile(
            peak_factors[i],
            length,
            shape,
        )


def encode_covariates(
    factors,
    covariate_names,
    covariates,
):

    factors = np.asarray(
        factors,
        dtype=np.float64,
    )

    encoded = np.empty_like(factors)

    encodings = []

    for i, name in enumerate(covariate_names):

        info = covariates[name]

        base = info["base_value"]

        if base == 0:

            # Explicit approximation for zero base values
            encoded[i] = factors[i]

            encoding = "factor"
            unit = "dimensionless"

        else:

            encoded[i] = base * factors[i]

            encoding = "physical"
            unit = info["unit"]

        encodings.append({
            "name": name,
            "original_base_value": base,
            "encoding": encoding,
            "input_unit": unit,
        })

    return encoded, encodings