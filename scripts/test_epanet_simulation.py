from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import wntr


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "smoke_tests"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("WNTR version:", wntr.__version__)

# Create an empty water distribution network
wn = wntr.network.WaterNetworkModel()

# Variable water demand pattern
wn.add_pattern(
    "demand_pattern",
    [1.0, 1.3, 1.6, 1.3],
)

# Reservoir
wn.add_reservoir(
    "R1",
    base_head=60.0,
    coordinates=(0, 0),
)

# Junction
wn.add_junction(
    "J1",
    base_demand=0.01,
    demand_pattern="demand_pattern",
    elevation=20.0,
    coordinates=(1000, 0),
)

# Pipe
wn.add_pipe(
    "P1",
    "R1",
    "J1",
    length=1000.0,
    diameter=0.2,
    roughness=100.0,
    minor_loss=0.0,
    initial_status="OPEN",
)

# Simulation configuration
wn.options.time.duration = 4 * 3600
wn.options.time.hydraulic_timestep = 3600
wn.options.time.report_timestep = 3600
wn.options.time.pattern_timestep = 3600

wn.options.hydraulic.demand_model = "DD"

print("Nodes:", wn.num_nodes)
print("Links:", wn.num_links)

print("Running EPANET 2.2 simulation...")

simulator = wntr.sim.EpanetSimulator(wn)

start = perf_counter()

results = simulator.run_sim(
    file_prefix="results/smoke_tests/epanet_smoke",
    version=2.2,
    convergence_error=True,
)

elapsed = perf_counter() - start

# Extract hydraulic time series
pressure = results.node["pressure"]["J1"]
demand = results.node["demand"]["J1"]
flow = results.link["flowrate"]["P1"]

data = pd.DataFrame({
    "time_hours": pressure.index / 3600,
    "pressure_m": pressure.values,
    "demand_m3_s": demand.values,
    "flowrate_m3_s": flow.values,
})

print("\nSimulation results:")
print(data.to_string(index=False))

print(f"\nSimulation time: {elapsed:.4f} s")

# Validation
assert len(data) == 5
assert np.isfinite(data.to_numpy()).all()
assert (pressure > 0).all()

assert np.allclose(
    demand.values,
    flow.values,
    rtol=1e-4,
    atol=1e-6,
)

# Higher demand should reduce pressure
assert pressure.iloc[2] < pressure.iloc[0]

output_file = OUTPUT_DIR / "epanet_smoke_test.csv"

data.to_csv(output_file, index=False)

print("Results saved to:", output_file)
print("\nEPANET simulation test PASSED.")