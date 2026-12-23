import os
import json
import hashlib
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wntr


ROOT = Path(__file__).resolve().parents[1]

NETWORK_FILE = ROOT / "data" / "networks" / "Net1.inp"
BASELINE_DIR = ROOT / "data" / "baseline"
OUTPUT_DIR = ROOT / "results" / "net1"

BASELINE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

os.chdir(ROOT)

SIMULATION_DAYS = 365
SECONDS_PER_DAY = 24 * 3600


# --------------------------------------------------
# 1. Load original network
# --------------------------------------------------

print("Loading Net1...", flush=True)

wn = wntr.network.WaterNetworkModel(str(NETWORK_FILE))

assert wn.num_nodes == 11
assert wn.num_links == 13

junction_ids = wn.junction_name_list
pipe_ids = wn.pipe_name_list


# --------------------------------------------------
# 2. Extend simulation duration
# --------------------------------------------------

wn.options.time.duration = (
    SIMULATION_DAYS * SECONDS_PER_DAY
)

report_timestep = wn.options.time.report_timestep

print("\nSimulation parameters:")
print("Duration:", SIMULATION_DAYS, "days")
print("Hydraulic timestep:",
      wn.options.time.hydraulic_timestep, "s")
print("Report timestep:", report_timestep, "s")
print("Pattern timestep:",
      wn.options.time.pattern_timestep, "s")

expected_samples = (
    int(wn.options.time.duration) // report_timestep + 1
)

assert expected_samples >= 8192 + 512

print("Expected observations:", expected_samples)


# --------------------------------------------------
# 3. Run EPANET simulation
# --------------------------------------------------

print("\nRunning EPANET 2.2...", flush=True)

simulator = wntr.sim.EpanetSimulator(wn)

start = perf_counter()

results = simulator.run_sim(
    file_prefix="results/net1/net1_extended",
    version=2.2,
    convergence_error=True,
)

elapsed = perf_counter() - start

print(f"Simulation time: {elapsed:.3f} s")


# --------------------------------------------------
# 4. Extract raw simulation results
# --------------------------------------------------

pressure = results.node["pressure"]
demand = results.node["demand"]

flowrate = results.link["flowrate"]
velocity = results.link["velocity"]
status = results.link["status"]

print("\nRaw result dimensions:")
print("Pressure:", pressure.shape)
print("Demand:", demand.shape)
print("Flowrate:", flowrate.shape)
print("Velocity:", velocity.shape)

expected_times = np.arange(
    0,
    int(wn.options.time.duration) + 1,
    report_timestep,
)

for frame in [pressure, demand, flowrate, velocity, status]:

    assert frame.index.is_unique

    assert np.array_equal(
        frame.index.to_numpy(),
        expected_times,
    )

    assert np.isfinite(frame.to_numpy()).all()


# --------------------------------------------------
# 5. Select the 37 WhatIf-Bench targets
# --------------------------------------------------

targets = {}
units = {}


def add_target(name, values, unit):
    targets[name] = values
    units[name] = unit


# Pressure: 9 junctions + tank 2
for junction_id in junction_ids:

    add_target(
        f"pressure_{junction_id}",
        pressure[junction_id],
        "m",
    )

add_target(
    "pressure_2",
    pressure["2"],
    "m",
)


# Demand: reservoir 9 + tank 2
for node_id in ["9", "2"]:

    add_target(
        f"demand_{node_id}",
        demand[node_id],
        "m3/s",
    )


# Flowrate: 12 pipes + pump 9
for link_id in pipe_ids + ["9"]:

    add_target(
        f"flowrate_{link_id}",
        flowrate[link_id],
        "m3/s",
    )


# Velocity: 12 pipes
for pipe_id in pipe_ids:

    add_target(
        f"velocity_{pipe_id}",
        velocity[pipe_id],
        "m/s",
    )


baseline = pd.DataFrame(targets)
baseline.index.name = "time_s"


# --------------------------------------------------
# 6. Validate baseline dataset
# --------------------------------------------------

assert baseline.shape == (expected_samples, 37)
assert baseline.columns.is_unique
assert np.isfinite(baseline.to_numpy()).all()

assert sum(
    c.startswith("pressure_")
    for c in baseline.columns
) == 10

assert sum(
    c.startswith("demand_")
    for c in baseline.columns
) == 2

assert sum(
    c.startswith("flowrate_")
    for c in baseline.columns
) == 13

assert sum(
    c.startswith("velocity_")
    for c in baseline.columns
) == 12

print("\nBaseline dataset shape:", baseline.shape)

print("\nSelected targets:")

for name in baseline.columns:
    print(name)


# --------------------------------------------------
# 7. Save baseline dataset
# --------------------------------------------------

csv_file = BASELINE_DIR / "net1_baseline.csv"

baseline.to_csv(csv_file)

npz_file = BASELINE_DIR / "net1_baseline.npz"

np.savez_compressed(
    npz_file,
    time_s=baseline.index.to_numpy(dtype=np.int64),
    values=baseline.to_numpy(dtype=np.float32),
    target_names=np.array(
        baseline.columns,
        dtype=str,
    ),
)

print("\nCSV saved to:", csv_file)
print("NPZ saved to:", npz_file)


# --------------------------------------------------
# 8. Calculate descriptive statistics
# --------------------------------------------------

statistics = pd.DataFrame({
    "unit": pd.Series(units),
    "min": baseline.min(),
    "max": baseline.max(),
    "mean": baseline.mean(),
    "std": baseline.std(),
    "zero_count": baseline.eq(0).sum(),
    "negative_count": baseline.lt(0).sum(),
})

statistics["zero_fraction"] = (
    statistics["zero_count"] / len(baseline)
)

statistics.index.name = "target"

statistics.to_csv(
    OUTPUT_DIR / "net1_baseline_statistics.csv"
)

print("\nBaseline statistics:")

print(
    statistics.round(6).to_string()
)


# --------------------------------------------------
# 9. Save reproducibility metadata
# --------------------------------------------------

network_sha256 = hashlib.sha256(
    NETWORK_FILE.read_bytes()
).hexdigest()

metadata = {
    "network": "Net1",
    "network_sha256": network_sha256,
    "wntr_version": wntr.__version__,
    "epanet_version": "2.2",
    "simulation_days": SIMULATION_DAYS,
    "hydraulic_timestep_s": int(
        wn.options.time.hydraulic_timestep
    ),
    "report_timestep_s": int(report_timestep),
    "pattern_timestep_s": int(
        wn.options.time.pattern_timestep
    ),
    "headloss_model": wn.options.hydraulic.headloss,
    "demand_model": wn.options.hydraulic.demand_model,
    "n_observations": len(baseline),
    "n_targets": len(baseline.columns),
    "target_names": baseline.columns.tolist(),
    "units": units,
    "sign_convention": "Original WNTR results",
    "simulation_seconds": elapsed,
}

with (BASELINE_DIR / "net1_metadata.json").open("w") as file:
    json.dump(metadata, file, indent=4)


# --------------------------------------------------
# 10. Plot representative baseline series
# --------------------------------------------------

# First seven days, including the initial observation
samples_to_plot = (
    7 * SECONDS_PER_DAY // report_timestep + 1
)

subset = baseline.iloc[:samples_to_plot]

time_days = subset.index.to_numpy() / SECONDS_PER_DAY

representative_targets = [
    "pressure_22",
    "demand_9",
    "flowrate_112",
    "velocity_112",
]

colors = [
    "steelblue",
    "seagreen",
    "darkorange",
    "mediumpurple",
]

fig, axes = plt.subplots(
    4, 1,
    figsize=(14, 11),
    sharex=True,
)

for ax, name, color in zip(
    axes,
    representative_targets,
    colors,
):

    ax.plot(
        time_days,
        subset[name],
        color=color,
    )

    ax.set_title(name)
    ax.set_ylabel(units[name])
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Time [days]")

fig.suptitle(
    "Net1 - Intervention-free baseline"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "net1_baseline_week.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)

print("\nPump 9 status values:", status["9"].unique())

print("\nBaseline generation PASSED.")