import os
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import wntr


ROOT = Path(__file__).resolve().parents[1]
NETWORK_FILE = ROOT / "data" / "networks" / "Net1.inp"
OUTPUT_DIR = ROOT / "results" / "net1"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Use relative paths for EPANET.
# This avoids problems with accented characters
# in the absolute project directory.
os.chdir(ROOT)


# --------------------------------------------------
# 1. Load network
# --------------------------------------------------

print("Loading Net1...", flush=True)

wn = wntr.network.WaterNetworkModel(str(NETWORK_FILE))

print("WNTR version:", wntr.__version__)

print("\nNetwork structure:")
print("Nodes:", wn.num_nodes)
print("Links:", wn.num_links)

print("Junctions:", wn.junction_name_list)
print("Reservoirs:", wn.reservoir_name_list)
print("Tanks:", wn.tank_name_list)
print("Pipes:", wn.pipe_name_list)
print("Pumps:", wn.pump_name_list)

assert wn.num_nodes == 11
assert wn.num_links == 13
assert len(wn.junction_name_list) == 9
assert len(wn.reservoir_name_list) == 1
assert len(wn.tank_name_list) == 1
assert len(wn.pipe_name_list) == 12
assert len(wn.pump_name_list) == 1


# --------------------------------------------------
# 2. Inspect original simulation parameters
# --------------------------------------------------

print("\nOriginal simulation parameters:")

time_options = wn.options.time

print("Duration:", time_options.duration, "s")
print("Hydraulic timestep:", time_options.hydraulic_timestep, "s")
print("Report timestep:", time_options.report_timestep, "s")
print("Pattern timestep:", time_options.pattern_timestep, "s")

print("Headloss model:", wn.options.hydraulic.headloss)
print("Demand model:", wn.options.hydraulic.demand_model)

print("\nNetwork controls:")

for name, control in wn.controls():
    print(name, ":", control)


# --------------------------------------------------
# 3. Plot network topology
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 8))

wntr.graphics.plot_network(
    wn,
    node_labels=True,
    link_labels=True,
    ax=ax,
    title="Net1 - Network topology",
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "net1_topology.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


# --------------------------------------------------
# 4. Run original EPANET simulation
# --------------------------------------------------

print("\nRunning EPANET 2.2 simulation...", flush=True)

simulator = wntr.sim.EpanetSimulator(wn)

start = perf_counter()

results = simulator.run_sim(
    file_prefix="results/net1/net1_original",
    version=2.2,
    convergence_error=True,
)

elapsed = perf_counter() - start

print(f"Simulation time: {elapsed:.4f} s")


# --------------------------------------------------
# 5. Inspect and validate results
# --------------------------------------------------

pressure = results.node["pressure"]
demand = results.node["demand"]

flowrate = results.link["flowrate"]
velocity = results.link["velocity"]
status = results.link["status"]

print("\nSimulation results:")

for name, values in [
    ("Pressure", pressure),
    ("Demand", demand),
    ("Flowrate", flowrate),
    ("Velocity", velocity),
    ("Status", status),
]:
    print(f"{name} shape: {values.shape}")

    assert np.isfinite(values.to_numpy()).all(), (
        f"Non-finite values in {name}"
    )

expected_times = np.arange(
    time_options.report_start,
    time_options.duration + 1,
    time_options.report_timestep,
)

assert np.array_equal(
    pressure.index.to_numpy(),
    expected_times,
)

print("\nNumber of timesteps:", len(pressure))
print("Pressure range [m]:",
      pressure.min().min(),
      pressure.max().max())

print("Pump 9 status values:",
      status["9"].unique())

print("\nPressure - first five timesteps:")
print(pressure.head())

print("\nFlowrate - first five timesteps:")
print(flowrate.head())


# --------------------------------------------------
# 6. Plot representative time series
# --------------------------------------------------

time_hours = pressure.index.to_numpy() / 3600

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 9),
    sharex=True,
)

axes[0].plot(
    time_hours,
    pressure["22"],
    color="steelblue",
)

axes[0].set_ylabel("Pressure [m]")
axes[0].set_title("Junction 22")
axes[0].grid(alpha=0.3)

axes[1].plot(
    time_hours,
    pressure["2"],
    color="seagreen",
)

axes[1].set_ylabel("Pressure [m]")
axes[1].set_title("Tank 2")
axes[1].grid(alpha=0.3)

axes[2].plot(
    time_hours,
    flowrate["9"],
    color="darkorange",
)

axes[2].set_ylabel("Flowrate [m3/s]")
axes[2].set_xlabel("Time [hours]")
axes[2].set_title("Pump 9")
axes[2].grid(alpha=0.3)

fig.suptitle("Net1 - Original EPANET simulation")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "net1_original_simulation.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)

print("\nResults saved to:", OUTPUT_DIR)

print("\nNet1 simulation test PASSED.")