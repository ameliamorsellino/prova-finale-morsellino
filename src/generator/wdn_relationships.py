"""Network-independent semi-synthetic relationships.

Original Net1 mathematics is imported unchanged. This module adds only
network-aware covariate discovery, target mapping and selection.
No hydraulic state is modified.
"""
import re

import numpy as np

from .relationships import (
    PrimaryRelationship,
    primary_ratio,
    secondary_ratio,
    joint_dampening,
    secondary_weight as legacy_secondary_weight,
)


def extract_covariates(wn):
    """Read static parameters in the same family order as the Net1 catalog."""
    result = {}

    def add(entity_type, entity_id, parameter, base_value, unit, shape):
        name = f"{entity_type}_{entity_id}_{parameter}"
        base_value = float(base_value)
        if name in result:
            raise ValueError(f"Duplicate covariate: {name}")
        if not np.isfinite(base_value):
            raise ValueError(f"Nonfinite base value: {name}")
        result[name] = {
            "base_value": base_value,
            "unit": unit,
            "shape": shape,
            "entity_type": entity_type,
            "entity_id": str(entity_id),
            "parameter": parameter,
        }

    for i in wn.junction_name_list:
        node = wn.get_node(i)
        demand = sum(float(item.base_value) for item in node.demand_timeseries_list)
        add("junction", i, "base_demand", demand, "m3/s", "step")

    for i in wn.reservoir_name_list:
        add("reservoir", i, "base_head", wn.get_node(i).base_head, "m", "bell")

    for i in wn.tank_name_list:
        add("tank", i, "init_level", wn.get_node(i).init_level, "m", "bell")

    for i in wn.pump_name_list:
        add("pump", i, "setting", wn.get_link(i).base_speed, "dimensionless", "bell")

    for i in wn.pipe_name_list:
        pipe = wn.get_link(i)
        add("pipe", i, "diameter", pipe.diameter, "m", "step")
        add("pipe", i, "roughness", pipe.roughness, "dimensionless", "step")

    # The Net1 reconstruction uses Hazen-Williams, whose roughness is dimensionless.
    # Do not silently use the same units for a different head-loss convention.
    if str(wn.options.hydraulic.headloss).upper() != "H-W":
        raise ValueError("This relationship catalog requires the H-W headloss model")

    return result


def split_target(target_name):
    # Split once to support component IDs that themselves contain underscores.
    target_class, separator, entity_id = target_name.partition("_")
    if not separator or not entity_id or target_class not in (
        "pressure", "demand", "flowrate", "velocity"
    ):
        raise ValueError(f"Unsupported target: {target_name}")
    return target_class, entity_id


def identifier_digit(entity_id):
    """Preserve the Net1 modulo-10 rule; stable fallback for nonnumeric IDs."""
    match = re.search(r"([0-9])$", entity_id)
    if match is not None:
        return int(match.group(1))
    return sum(ord(character) for character in entity_id) % 10


def get_primary_relationship(target_name, covariates):
    target_class, entity_id = split_target(target_name)
    digit = identifier_digit(entity_id)

    if target_class == "pressure":
        possibilities = [
            PrimaryRelationship(f"junction_{entity_id}_base_demand", 0.09, 1 + 0.05 * digit),
            PrimaryRelationship(f"tank_{entity_id}_init_level", 0.09, 1.0),
        ]
    elif target_class == "demand":
        possibilities = [
            PrimaryRelationship(f"reservoir_{entity_id}_base_head", 0.09, 1.0),
            PrimaryRelationship(f"tank_{entity_id}_init_level", 0.09, 1.0),
        ]
    elif target_class == "flowrate":
        possibilities = [
            PrimaryRelationship(f"pipe_{entity_id}_diameter", 0.09, 1 + 0.10 * digit),
            PrimaryRelationship(f"pump_{entity_id}_setting", 0.09, 1.0),
        ]
    else:
        possibilities = [
            PrimaryRelationship(f"pipe_{entity_id}_roughness", 0.10, 1 + 0.02 * digit),
        ]

    matches = [
        relationship for relationship in possibilities
        if relationship.covariate in covariates
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one primary mapping for {target_name}: {matches}")
    return matches[0]


def secondary_weight(target_name, covariate_name):
    # The legacy weight depends on target class and covariate name only.
    # A dummy numeric suffix avoids its rsplit issue on IDs containing underscores.
    target_class, _ = split_target(target_name)
    return legacy_secondary_weight(f"{target_class}_0", covariate_name)


def select_covariates(target_name, K, covariates):
    """Match the legacy policy: primary then first nonzero candidates in catalog order."""
    if not 1 <= K <= 5:
        raise ValueError("K must be between 1 and 5")

    primary = get_primary_relationship(target_name, covariates).covariate
    needed = K - 1
    if needed == 0:
        return [primary]

    if len(covariates) < K:
        raise ValueError(f"Not enough covariates for K={K}")

    nonzero = []
    zero = []
    for name, info in covariates.items():
        if name == primary:
            continue
        if info["base_value"] != 0:
            nonzero.append(name)
            if len(nonzero) == needed:
                break
        elif len(zero) < needed:
            zero.append(name)

    chosen = [primary, *(nonzero + zero)[:needed]]
    if len(chosen) != K or len(set(chosen)) != K:
        raise ValueError("Invalid covariate selection")
    return chosen


def apply_relationships(baseline, target_name, covariate_names, factors, covariates):
    """Apply exactly the legacy primary and secondary ratio functions."""
    baseline = np.asarray(baseline, dtype=np.float64)
    factors = np.asarray(factors, dtype=np.float64)
    K = len(covariate_names)

    if baseline.ndim != 1:
        raise ValueError("Baseline must be one-dimensional")
    if not 1 <= K <= 5 or len(set(covariate_names)) != K:
        raise ValueError("Expected 1 to 5 distinct covariates")
    if factors.shape != (K, len(baseline)):
        raise ValueError("Invalid factor matrix shape")
    if not np.isfinite(baseline).all() or not np.isfinite(factors).all():
        raise ValueError("Invalid baseline or factors")
    if np.any(factors < 1):
        raise ValueError("EPANET factors must be >= 1")
    if any(name not in covariates for name in covariate_names):
        raise ValueError("Unknown input covariate")

    primary = get_primary_relationship(target_name, covariates)
    if covariate_names[0] != primary.covariate:
        raise ValueError(f"Expected primary covariate: {primary.covariate}")

    modified = baseline * primary_ratio(factors[0], primary.a, primary.c)
    dampening = joint_dampening(K - 1)
    for i in range(1, K):
        weight = secondary_weight(target_name, covariate_names[i])
        modified *= secondary_ratio(factors[i], weight, dampening)

    if not np.isfinite(modified).all():
        raise ValueError("Invalid modified target")
    return modified
