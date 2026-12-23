from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PrimaryRelationship:

    covariate: str
    a: float
    c: float


# --------------------------------------------------
# 1. Primary target-covariate mapping
# --------------------------------------------------

def get_primary_relationship(target_name):

    target_class, element_id = target_name.rsplit("_", 1)
    element_number = int(element_id)

    # Pressure targets
    if target_class == "pressure":

        if element_id == "2":

            return PrimaryRelationship(
                covariate="tank_2_init_level",
                a=0.09,
                c=1.0,
            )

        return PrimaryRelationship(
            covariate=f"junction_{element_id}_base_demand",
            a=0.09,
            c=1 + 0.05 * (element_number % 10),
        )

    # Demand targets
    if target_class == "demand":

        if element_id == "9":

            return PrimaryRelationship(
                covariate="reservoir_9_base_head",
                a=0.09,
                c=1.0,
            )

        if element_id == "2":

            return PrimaryRelationship(
                covariate="tank_2_init_level",
                a=0.09,
                c=1.0,
            )

    # Flowrate targets
    if target_class == "flowrate":

        if element_id == "9":

            return PrimaryRelationship(
                covariate="pump_9_setting",
                a=0.09,
                c=1.0,
            )

        return PrimaryRelationship(
            covariate=f"pipe_{element_id}_diameter",
            a=0.09,
            c=1 + 0.10 * (element_number % 10),
        )

    # Velocity targets
    if target_class == "velocity":

        return PrimaryRelationship(
            covariate=f"pipe_{element_id}_roughness",
            a=0.10,
            c=1 + 0.02 * (element_number % 10),
        )

    raise ValueError(f"Unknown target: {target_name}")


# --------------------------------------------------
# 2. Nonlinear primary relationship
# --------------------------------------------------

def g(f):

    f = np.asarray(f, dtype=np.float64)

    return (
        np.sign(f - 1)
        * np.abs(f - 1) ** 0.4
    )


def primary_ratio(f, a, c):

    f = np.asarray(f, dtype=np.float64)

    return (
        1
        + a * c * g(f)
        + 0.01 * c * (f - 1)
    )


# --------------------------------------------------
# 3. Secondary covariate weights
# --------------------------------------------------

def secondary_weight(target_name, covariate_name):

    target_class = target_name.rsplit("_", 1)[0]

    h = sum(ord(char) for char in covariate_name)

    if target_class == "pressure":
        return 0.10 + 0.05 * (h % 5)

    if target_class == "demand":
        return 0.10 + 0.02 * (h % 5)

    if target_class == "flowrate":
        return 0.10 + 0.04 * (h % 6)

    if target_class == "velocity":
        return 0.10 + 0.03 * (h % 6)

    raise ValueError(
        f"Unknown target class: {target_class}"
    )


# --------------------------------------------------
# 4. Joint dampening
# --------------------------------------------------

def joint_dampening(n_secondary):

    if n_secondary < 0:
        raise ValueError(
            "Number of secondary covariates cannot be negative"
        )

    if n_secondary <= 1:
        return 1.0

    return 1.0 / np.sqrt(n_secondary)


# --------------------------------------------------
# 5. Secondary relationship
# --------------------------------------------------

def secondary_ratio(f, weight, dampening):

    f = np.asarray(f, dtype=np.float64)

    return (
        1
        + dampening * weight * (f ** 0.4 - 1)
        + 0.01 * dampening * weight * (f - 1)
    )


# --------------------------------------------------
# 6. Combine primary and secondary effects
# --------------------------------------------------

def apply_relationships(
    baseline,
    target_name,
    covariate_names,
    factors,
):

    baseline = np.asarray(
        baseline,
        dtype=np.float64,
    )

    factors = np.asarray(
        factors,
        dtype=np.float64,
    )

    K = len(covariate_names)

    if baseline.ndim != 1:
        raise ValueError("Baseline must be one-dimensional")

    if K < 1:
        raise ValueError("At least one covariate is required")

    if len(set(covariate_names)) != K:
        raise ValueError("Duplicate covariates")

    if factors.shape != (K, len(baseline)):
        raise ValueError("Invalid factor matrix shape")

    if not np.isfinite(baseline).all():
        raise ValueError("Invalid baseline values")

    if not np.isfinite(factors).all():
        raise ValueError("Invalid factors")

    if np.any(factors < 1):
        raise ValueError("EPANET factors must be >= 1")

    primary = get_primary_relationship(target_name)

    if covariate_names[0] != primary.covariate:
        raise ValueError(
            f"Expected primary covariate: {primary.covariate}"
        )

    # Apply primary relationship
    modified = baseline * primary_ratio(
        factors[0],
        primary.a,
        primary.c,
    )

    # Apply secondary relationships
    n_secondary = K - 1

    s = joint_dampening(n_secondary)

    for i in range(1, K):

        weight = secondary_weight(
            target_name,
            covariate_names[i],
        )

        modified *= secondary_ratio(
            factors[i],
            weight,
            s,
        )

    if not np.isfinite(modified).all():
        raise ValueError("Invalid modified target")

    return modified