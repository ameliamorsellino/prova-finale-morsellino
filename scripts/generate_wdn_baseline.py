"""Generate native-duration smoke runs or 365-day Net3/Net6 baselines.

Run from the root of the local thesis repository with .venv-wntr.
The full baseline contains candidate target series, before sampling.
"""

import argparse
import hashlib
import json
import os
import resource
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import wntr


ROOT = Path(__file__).resolve().parents[1]
NETWORK_DIR = ROOT / "data" / "networks"
WORK_DIR = ROOT / "results" / "network_analysis" / "epanet_runs"
SMOKE_DIR = ROOT / "results" / "network_analysis" / "simulation_smoke"
BASELINE_DIR = ROOT / "data" / "baseline"

VARIABLE_UNITS = {
    "pressure": "m",
    "demand": "m3/s",
    "flowrate": "m3/s",
    "velocity": "m/s",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", required=True, choices=["Net3", "Net6"])
    parser.add_argument(
        "--mode", choices=["smoke", "baseline"], default="smoke",
        help="Native network duration or 365-day annual baseline",
    )
    parser.add_argument(
        "--csv", action="store_true",
        help="Also write the complete time-series CSV (potentially large)",
    )
    return parser.parse_args()


def timing_options(wn):
    t = wn.options.time
    return {
        "duration_s": int(t.duration),
        "hydraulic_timestep_s": int(t.hydraulic_timestep),
        "report_timestep_s": int(t.report_timestep),
        "pattern_timestep_s": int(t.pattern_timestep),
        "report_start_s": int(t.report_start),
        "pattern_start_s": int(t.pattern_start),
    }


def select_candidate_targets(wn):
    # Same four target families as in the Net1 reconstruction.
    # Valve targets are reserved for a later explicit mapping extension.
    groups = [
        ("pressure", "node", list(wn.junction_name_list) + list(wn.tank_name_list)),
        ("demand", "node", list(wn.reservoir_name_list) + list(wn.tank_name_list)),
        ("flowrate", "link", list(wn.pipe_name_list) + list(wn.pump_name_list)),
        ("velocity", "link", list(wn.pipe_name_list)),
    ]
    catalog = []
    for variable, entity_kind, entity_ids in groups:
        for entity_id in entity_ids:
            obj = (
                wn.get_node(entity_id)
                if entity_kind == "node"
                else wn.get_link(entity_id)
            )
            entity_type = (
                obj.node_type if entity_kind == "node" else obj.link_type
            )
            catalog.append({
                "target_name": f"{variable}_{entity_id}",
                "variable": variable,
                "entity_kind": entity_kind,
                "entity_id": str(entity_id),
                "entity_type": entity_type,
                "unit": VARIABLE_UNITS[variable],
            })

    names = [row["target_name"] for row in catalog]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate target names in candidate catalog")

    return catalog


def extract_candidates(wn, results, catalog, expected_times):
    frames = {
        "pressure": results.node["pressure"],
        "demand": results.node["demand"],
        "flowrate": results.link["flowrate"],
        "velocity": results.link["velocity"],
    }
    for variable, frame in frames.items():
        actual_times = frame.index.to_numpy(dtype=np.int64)
        if not np.array_equal(actual_times, expected_times):
            raise ValueError(
                f"Unexpected time axis for {variable}: "
                f"got {len(actual_times)}, expected {len(expected_times)}"
            )
        expected_ids = (
            wn.node_name_list if variable in {"pressure", "demand"}
            else wn.link_name_list
        )
        if set(frame.columns) != set(expected_ids):
            raise ValueError(f"Unexpected columns for {variable}")
        print(f"{variable}: {frame.shape}", flush=True)

    # Column-contiguous float32 storage is convenient for per-target processing.
    values = np.empty((len(expected_times), len(catalog)), dtype=np.float32, order="F")
    statistics = []

    for i, row in enumerate(catalog):
        column = frames[row["variable"]][row["entity_id"]].to_numpy(dtype=np.float32)
        values[:, i] = column

        if not np.isfinite(column).all():
            raise ValueError(f"Nonfinite values in {row['target_name']}")

        minimum = float(column.min())
        maximum = float(column.max())
        avg = float(column.mean(dtype=np.float64))
        std = float(column.std(dtype=np.float64))
        mean_abs = float(np.abs(column).mean(dtype=np.float64))
        zero_count = int(np.count_nonzero(column == 0))
        negative_count = int(np.count_nonzero(column < 0))
        statistics.append({
            **row,
            "min": minimum,
            "max": maximum,
            "mean": avg,
            "std": std,
            "mean_abs": mean_abs,
            "relative_std": std / mean_abs if mean_abs > 0 else None,
            "zero_count": zero_count,
            "negative_count": negative_count,
            "zero_fraction": zero_count / len(column),
            "is_constant": minimum == maximum,
            "all_zero": zero_count == len(column),
        })

    assert values.shape == (len(expected_times), len(catalog))
    return values, pd.DataFrame(statistics)


def report_warnings(path):
    count = 0
    examples = []
    if path.exists():
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if "WARNING" in line.upper():
                    count += 1
                    example = line.strip()
                    if example not in examples and len(examples) < 5:
                        examples.append(example)
    else:
        raise FileNotFoundError(f"EPANET report not found: {path}")
    return count, examples


def save_npz_atomic(path, times, values, names):
    temporary = path.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        time_s=times,
        values=values,
        target_names=np.asarray(names, dtype=str),
    )
    temporary.replace(path)


def main():
    args = parse_args()
    network = args.network
    label = network.lower()
    mode = args.mode
    source_path = NETWORK_DIR / f"{network}.inp"
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    # Use relative EPANET paths, avoiding non-ASCII absolute path problems.
    os.chdir(ROOT)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = SMOKE_DIR if mode == "smoke" else BASELINE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = f"{label}_{mode}"

    wn = wntr.network.WaterNetworkModel(str(source_path))
    original_options = timing_options(wn)

    if mode == "baseline":
        wn.options.time.duration = 365 * 24 * 3600
        wn.options.time.report_start = 0
        wn.options.time.report_timestep = 3600
        if int(wn.options.time.hydraulic_timestep) != 3600:
            raise ValueError("Unexpected native hydraulic timestep; review manually")

    options = timing_options(wn)
    if options["report_timestep_s"] <= 0:
        raise ValueError("Nonpositive report timestep")
    expected_times = np.arange(
        options["report_start_s"],
        options["duration_s"] + 1,
        options["report_timestep_s"],
        dtype=np.int64,
    )
    if mode == "baseline":
        assert len(expected_times) == 8761
        assert expected_times[0] == 0

    catalog = select_candidate_targets(wn)
    target_counts = dict(Counter(row["variable"] for row in catalog))

    # Capture original operational rules for later methodological review.
    control_text = [f"{name}: {control}" for name, control in wn.controls()]
    (output_dir / f"{output_stem}_controls.txt").write_text(
        "\n".join(control_text) + "\n", encoding="utf-8"
    )

    # Only reduce printed report detail, not the physical simulation.
    wn.options.report.nodes = False
    wn.options.report.links = False
    wn.options.report.status = "NO"

    print("Network:", network, flush=True)
    print("Mode:", mode)
    print("WNTR:", wntr.__version__)
    print("Nodes:", wn.num_nodes, "| Links:", wn.num_links)
    print("Native timing:", json.dumps(original_options))
    print("Run timing:", json.dumps(options))
    print("Expected observations:", len(expected_times))
    print("Candidate targets:", target_counts)
    print("Total candidates:", len(catalog))
    print("Original controls:", len(control_text))
    print("\nRunning EPANET 2.2...", flush=True)

    prefix = WORK_DIR / output_stem
    relative_prefix = str(prefix.relative_to(ROOT))
    start = perf_counter()

    simulator = wntr.sim.EpanetSimulator(wn)
    results = simulator.run_sim(
        file_prefix=relative_prefix,
        version=2.2,
        convergence_error=True,
    )
    simulation_seconds = perf_counter() - start
    print(f"Simulation time: {simulation_seconds:.3f} s", flush=True)

    # Keep the generated input, binary output and report available for audit.
    warning_count, warning_examples = report_warnings(prefix.with_suffix(".rpt"))
    print("EPANET report warning lines:", warning_count, flush=True)
    for example in warning_examples:
        print("  ", example)

    print("\nResult dimensions:", flush=True)
    values, stats = extract_candidates(wn, results, catalog, expected_times)

    if "status" in results.link and wn.pump_name_list:
        status = results.link["status"].loc[:, wn.pump_name_list]
        moving_pumps = int((status.nunique(axis=0) > 1).sum())
        print(f"Pumps with changing status: {moving_pumps}/{len(wn.pump_name_list)}")

    names = [row["target_name"] for row in catalog]
    candidate_path = output_dir / f"{output_stem}.npz"
    catalog_path = output_dir / f"{output_stem}_target_catalog.csv"
    statistics_path = output_dir / f"{output_stem}_statistics.csv"

    # Release the simulator and unneeded full result frames before writing.
    del results, simulator
    if "status" in locals():
        del status

    save_npz_atomic(candidate_path, expected_times, values, names)
    pd.DataFrame(catalog).to_csv(catalog_path, index=False)
    stats.to_csv(statistics_path, index=False)

    if args.csv:
        pd.DataFrame(values, index=expected_times, columns=names).to_csv(
            output_dir / f"{output_stem}.csv", index_label="time_s"
        )

    pressure_rows = stats["variable"] == "pressure"
    constant_count = int(stats["is_constant"].sum())
    zero_count = int(stats["all_zero"].sum())
    negative_pressure_count = int(
        (pressure_rows & (stats["negative_count"] > 0)).sum()
    )
    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2

    metadata = {
        "network": network,
        "mode": mode,
        "engine": "EPANET 2.2",
        "wntr_version": wntr.__version__,
        "numpy_version": np.__version__,
        "inp_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "original_timing": original_options,
        "run_timing": options,
        "headloss_model": str(wn.options.hydraulic.headloss),
        "demand_model": str(wn.options.hydraulic.demand_model),
        "original_controls_retained": len(control_text),
        "observations": len(expected_times),
        "candidate_targets": len(catalog),
        "candidate_counts": target_counts,
        "candidate_policy": "Net1 families: junction/tank pressure, reservoir/tank demand, pipe/pump flow, pipe velocity; valve targets deferred",
        "constant_targets": constant_count,
        "all_zero_targets": zero_count,
        "targets_with_negative_pressure": negative_pressure_count,
        "report_warning_lines": warning_count,
        "report_warning_examples": warning_examples,
        "simulation_seconds": simulation_seconds,
        "peak_process_ram_gib": peak_rss_gib,
        "epanet_report": str(prefix.with_suffix(".rpt").relative_to(ROOT)),
        "data_file": str(candidate_path.relative_to(ROOT)),
    }
    (output_dir / f"{output_stem}_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\nCandidate dataset shape:", values.shape)
    print("Constant candidates:", constant_count)
    print("All-zero candidates:", zero_count)
    print("Pressure candidates with negative values:", negative_pressure_count)
    print(f"Peak process RAM: {peak_rss_gib:.2f} GiB")
    print("NPZ saved to:", candidate_path)
    print("Statistics saved to:", statistics_path)
    print("EPANET report:", prefix.with_suffix(".rpt"))
    print("\nBaseline technical checks PASSED.")
    if warning_count or negative_pressure_count:
        print("Review hydraulic warnings and negative pressures before task generation.")
    if mode == "baseline":
        print("Annual candidate baseline saved; target sampling still pending.")
    else:
        print("Native-duration smoke test completed; annual run still pending.")


if __name__ == "__main__":
    main()
