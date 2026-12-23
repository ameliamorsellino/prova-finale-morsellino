import sys
import json
from pathlib import Path
from dataclasses import asdict

import numpy as np
import pandas as pd
import wntr

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.generator.relationships import (
    get_primary_relationship,
    primary_ratio,
    secondary_weight,
    joint_dampening,
    apply_relationships,
)


NETWORK_FILE = ROOT / "data" / "networks" / "Net1.inp"

BASELINE_DIR = ROOT / "data" / "baseline"

OUTPUT_DIR = ROOT / "results" / "net1"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. Load baseline and network
# --------------------------------------------------

print("Loading baseline...")

baseline = pd.read_csv(
    BASELINE_DIR / "net1_baseline.csv",
    index_col="time_s",
)

wn = wntr.network.WaterNetworkModel(
    str(NETWORK_FILE)
)

assert baseline.shape == (8761, 37)


# --------------------------------------------------
# 2. Extract all 36 covariates
# --------------------------------------------------

covariates = {}


def add_covariate(name, value, unit, shape):

    covariates[name] = {
        "base_value": float(value),
        "unit": unit,
        "shape": shape,
    }


for junction_id in wn.junction_name_list:

    junction = wn.get_node(junction_id)

    add_covariate(
        f"junction_{junction_id}_base_demand",
        junction.base_demand,
        "m3/s",
        "step",
    )


add_covariate(
    "reservoir_9_base_head",
    wn.get_node("9").base_head,
    "m",
    "bell",
)

add_covariate(
    "tank_2_init_level",
    wn.get_node("2").init_level,
    "m",
    "bell",
)

add_covariate(
    "pump_9_setting",
    wn.get_link("9").base_speed,
    "dimensionless",
    "bell",
)


for pipe_id in wn.pipe_name_list:

    pipe = wn.get_link(pipe_id)

    add_covariate(
        f"pipe_{pipe_id}_diameter",
        pipe.diameter,
        "m",
        "step",
    )

    add_covariate(
        f"pipe_{pipe_id}_roughness",
        pipe.roughness,
        "dimensionless",
        "step",
    )


assert len(covariates) == 36

print("\nCovariates:", len(covariates))

for name, info in covariates.items():

    print(
        f"{name}: "
        f"{info['base_value']:.6f} "
        f"{info['unit']} | "
        f"{info['shape']}"
    )


# --------------------------------------------------
# 3. Identify zero-valued base covariates
# --------------------------------------------------

zero_covariates = [
    name
    for name, info in covariates.items()
    if info["base_value"] == 0
]

print("\nZero-valued base covariates:")
print(zero_covariates)


# --------------------------------------------------
# 4. Validate target-covariate mappings
# --------------------------------------------------

mappings = {}

print("\nPrimary relationships:")

for target_name in baseline.columns:

    relationship = get_primary_relationship(
        target_name
    )

    assert relationship.covariate in covariates

    mappings[target_name] = asdict(relationship)

    print(
        f"{target_name} -> "
        f"{relationship.covariate} | "
        f"a={relationship.a:.2f} | "
        f"c={relationship.c:.2f}"
    )

assert len(mappings) == 37


# --------------------------------------------------
# 5. Save covariates and mappings
# --------------------------------------------------

with (BASELINE_DIR / "net1_covariates.json").open("w") as file:

    json.dump(covariates, file, indent=4)

with (BASELINE_DIR / "net1_target_mapping.json").open("w") as file:

    json.dump(mappings, file, indent=4)


# --------------------------------------------------
# 6. Validate formulas against known results
# --------------------------------------------------

print("\nTesting mathematical formulas...")

# pressure_22:
# a = 0.09
# c = 1.10
# f = 2
# Expected ratio = 1.11

relationship = get_primary_relationship("pressure_22")

ratio = primary_ratio(
    2.0,
    relationship.a,
    relationship.c,
)

assert np.isclose(ratio, 1.11)

assert np.isclose(
    secondary_weight(
        "pressure_22",
        "pipe_112_diameter",
    ),
    0.15,
)

assert np.isclose(joint_dampening(0), 1.0)
assert np.isclose(joint_dampening(1), 1.0)
assert np.isclose(joint_dampening(4), 0.5)

print("Formula tests PASSED.")


# --------------------------------------------------
# 7. Test all 37 targets
# --------------------------------------------------

print("\nTesting all targets...")

test_count = 0

T = 256
event_start = 128
event_end = 192

for target_name in baseline.columns:

    y = baseline[target_name].to_numpy()[:T]

    primary = get_primary_relationship(target_name)

    available_secondary = [
        name for name in covariates
        if name != primary.covariate
    ]

    for K in [1, 3, 5]:

        names = [
            primary.covariate,
            *available_secondary[:K - 1],
        ]

        factors = np.ones((K, T))

        # No intervention
        unchanged = apply_relationships(
            y,
            target_name,
            names,
            factors,
        )

        np.testing.assert_array_equal(
            unchanged,
            y,
        )

        # Apply an intervention
        factors[:, event_start:event_end] = 4.0

        modified = apply_relationships(
            y,
            target_name,
            names,
            factors,
        )

        assert modified.shape == y.shape
        assert np.isfinite(modified).all()

        # Outside the event, nothing must change
        np.testing.assert_array_equal(
            modified[:event_start],
            y[:event_start],
        )

        np.testing.assert_array_equal(
            modified[event_end:],
            y[event_end:],
        )

        # Multiplication must preserve signs
        np.testing.assert_array_equal(
            np.sign(modified),
            np.sign(y),
        )

        # The magnitude must not decrease
        assert np.all(
            np.abs(modified) >= np.abs(y)
        )

        test_count += 1

print(f"Target/configuration tests PASSED: {test_count}")


# --------------------------------------------------
# 8. Representative example: pressure_22
# --------------------------------------------------

target_name = "pressure_22"

y = baseline[target_name].to_numpy()[:T]

primary = get_primary_relationship(target_name)

names = [
    primary.covariate,
    "pipe_112_diameter",
    "pipe_112_roughness",
]

factors = np.ones((3, T))

factors[0, event_start:event_end] = 4.0
factors[1, event_start:event_end] = 6.0
factors[2, event_start:event_end] = 8.0


primary_only = apply_relationships(
    y,
    target_name,
    names[:1],
    factors[:1],
)

combined = apply_relationships(
    y,
    target_name,
    names,
    factors,
)


# --------------------------------------------------
# 9. Plot example
# --------------------------------------------------

t = np.arange(T)

fig, axes = plt.subplots(
    2, 1,
    figsize=(13, 8),
    sharex=True,
)

for i, name in enumerate(names):

    axes[0].step(
        t,
        factors[i],
        where="post",
        label=name,
    )

axes[0].set_ylabel("Intervention factor")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    t, y,
    label="Baseline",
    color="steelblue",
)

axes[1].plot(
    t, primary_only,
    label="Primary effect (K=1)",
    color="darkorange",
)

axes[1].plot(
    t, combined,
    label="Combined effect (K=3)",
    color="seagreen",
)

axes[1].set_ylabel("Pressure [m]")
axes[1].set_xlabel("Timestep")
axes[1].legend()
axes[1].grid(alpha=0.3)

for ax in axes:

    ax.axvspan(
        event_start,
        event_end,
        color="gray",
        alpha=0.1,
    )

fig.suptitle(
    "Net1 - Covariate-target relationships"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "net1_relationships_test.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


print("\nRelationship test PASSED.")