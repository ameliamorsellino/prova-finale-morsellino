"""Reproducible target selection, without running any forecasting model.

Reads annual baseline NPZ files and the structural topology CSVs.
Writes candidate audit and Pilot/Reduced/Full target manifests.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NETWORKS = ("Net1", "Net3", "Net6")
EXPECTED_COUNTS = {"Net1": 37, "Net3": 336, "Net6": 11107}
EXPECTED_TIMES = np.arange(8761, dtype=np.int64) * 3600

# Joint quotas: same target variable AND component type in every network.
QUOTAS = {
    ("pressure", "junction"): 3,
    ("pressure", "tank"): 1,
    ("demand", "reservoir"): 1,
    ("demand", "tank"): 1,
    ("flowrate", "pipe"): 2,
    ("flowrate", "pump"): 1,
    ("velocity", "pipe"): 3,
}

# Pilot is a fixed subset of Reduced, not a separately drawn sample.
PILOT_STRATA = {
    ("pressure", "junction"): 2,
    ("demand", "tank"): 1,
    ("flowrate", "pipe"): 1,
    ("velocity", "pipe"): 2,
}

VARIABLE_UNITS = {
    "pressure": "m",
    "demand": "m3/s",
    "flowrate": "m3/s",
    "velocity": "m/s",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_topology(root):
    folder = root / "results" / "network_analysis"
    node_path = folder / "node_topology_metrics.csv"
    link_path = folder / "link_topology_metrics.csv"
    nodes = pd.read_csv(
        node_path, dtype={"network": str, "node_id": str},
        keep_default_na=False,
    )
    links = pd.read_csv(
        link_path, dtype={"network": str, "link_id": str},
        keep_default_na=False,
    )
    if nodes.duplicated(["network", "node_id"]).any():
        raise ValueError("Duplicate node IDs in topology catalog")
    if links.duplicated(["network", "link_id"]).any():
        raise ValueError("Duplicate link IDs in topology catalog")
    return nodes, links, node_path, link_path


def warning_pumps(root, network, net1_report=None):
    # The legacy Net1 report path is not part of the verified baseline schema.
    # Do not silently interpret an unavailable report as zero warnings.
    path = (
        root / "results" / "network_analysis" / "epanet_runs"
        / f"{network.lower()}_baseline.rpt"
    )
    if network == "Net1" and net1_report is not None:
        path = Path(net1_report)
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            raise FileNotFoundError(f"Specified Net1 report not found: {path}")
    if not path.is_file():
        if network != "Net1":
            raise FileNotFoundError(f"Annual EPANET report required: {path}")
        return set(), {
            "report_available": False,
            "report_warning_lines": None,
            "pump_warning_lines": None,
            "warned_pump_count": None,
        }

    count = 0
    pump_lines = 0
    pumps = set()
    pattern = re.compile(r"\bWARNING\s*:\s*Pump\s+(\S+)", re.IGNORECASE)
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if "WARNING" not in line.upper():
                continue
            count += 1
            match = pattern.search(line)
            if match:
                pumps.add(match.group(1).casefold())
                pump_lines += 1
    return pumps, {
        "report_available": True,
        "report_warning_lines": count,
        "pump_warning_lines": pump_lines,
        "warned_pump_count": len(pumps),
        "report_file": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
        "report_sha256": sha256_file(path),
    }


def metrics_for_target(variable, entity_id, node_rows, link_rows):
    if variable in {"pressure", "demand"}:
        if entity_id not in node_rows.index:
            raise ValueError(f"Node missing from topology: {entity_id}")
        row = node_rows.loc[entity_id]
        return {
            "entity_kind": "node",
            "entity_type": str(row["node_type"]).lower(),
            "topology_degree": float(row["degree"]),
            "topology_betweenness": float(row["betweenness_centrality"]),
            "topology_closeness": float(row["closeness_centrality"]),
            "topology_source_distance_hops": float(row["reservoir_or_tank_distance_hops"]),
        }

    if variable in {"flowrate", "velocity"}:
        if entity_id not in link_rows.index:
            raise ValueError(f"Link missing from topology: {entity_id}")
        row = link_rows.loc[entity_id]
        return {
            "entity_kind": "link",
            "entity_type": str(row["link_type"]).lower(),
            "topology_degree": float(row["endpoint_mean_degree"]),
            "topology_betweenness": float(row["endpoint_mean_betweenness"]),
            "topology_closeness": float(row["endpoint_mean_closeness"]),
            "topology_source_distance_hops": float(row["nearest_reservoir_or_tank_hops"]),
        }

    raise ValueError(f"Unexpected target variable: {variable}")


def build_candidates(root, network, nodes, links, net1_report=None):
    path = root / "data" / "baseline" / f"{network.lower()}_baseline.npz"
    with np.load(path, allow_pickle=False) as data:
        times = data["time_s"]
        values = data["values"]
        try:
            names = data["target_names"].astype(str).tolist()
        except ValueError as exc:
            if network != "Net1" or "Object arrays" not in str(exc):
                raise
            # Legacy Net1 files may store target names as an object array.
            # Do not enable pickle. Recover names from the original CSV instead
            # and verify that the ordered numeric columns match the NPZ.
            legacy_csv = root / "data" / "baseline" / "net1_baseline.csv"
            table = pd.read_csv(legacy_csv)
            names = [
                str(col) for col in table.columns
                if any(str(col).startswith(v + "_") for v in VARIABLE_UNITS)
            ]
            csv_values = table[names].to_numpy(dtype=values.dtype)
            if csv_values.shape != values.shape or not np.allclose(
                csv_values, values, rtol=1e-6, atol=1e-12, equal_nan=True
            ):
                raise ValueError("Legacy Net1 CSV does not match NPZ values") from exc

    if not np.array_equal(times, EXPECTED_TIMES):
        raise ValueError(f"{network}: baseline time index differs from hourly 365-day grid")
    if values.shape != (len(EXPECTED_TIMES), EXPECTED_COUNTS[network]):
        raise ValueError(f"{network}: unexpected baseline shape {values.shape}")
    if len(names) != values.shape[1] or len(names) != len(set(names)):
        raise ValueError(f"{network}: invalid/duplicate target names")

    node_rows = nodes[nodes["network"] == network].set_index("node_id")
    link_rows = links[links["network"] == network].set_index("link_id")
    warned_pumps, warning_audit = warning_pumps(root, network, net1_report)

    records = []
    for i, name in enumerate(names):
        variable, entity_id = name.split("_", 1)
        topology = metrics_for_target(variable, entity_id, node_rows, link_rows)
        group = (variable, topology["entity_type"])
        flags = []

        if group not in QUOTAS:
            flags.append("unsupported_target_family")
        if not all(np.isfinite(topology[field]) for field in (
            "topology_degree", "topology_betweenness",
            "topology_closeness", "topology_source_distance_hops"
        )):
            flags.append("nonfinite_topology")

        y = values[:, i]
        finite = bool(np.isfinite(y).all())

        if finite:
            lo, hi = float(y.min()), float(y.max())
            std = float(y.std(dtype=np.float64))
            mean_abs = float(np.abs(y).mean(dtype=np.float64))
            history_std = float(y[:1024].std(dtype=np.float64))
            zero_count = int(np.count_nonzero(y == 0))
            negative_count = int(np.count_nonzero(y < 0))
            if zero_count == len(y):
                flags.append("all_zero")
            elif lo == hi:
                flags.append("constant")
            if variable == "pressure" and negative_count:
                flags.append("negative_pressure")
        else:
            lo = hi = std = mean_abs = history_std = None
            zero_count = negative_count = None
            flags.append("nonfinite_baseline")

        if (topology["entity_type"] == "pump"
                and entity_id.casefold() in warned_pumps):
            flags.append("pump_report_warning")

        records.append({
            "network": network,
            "target_name": name,
            "variable": variable,
            "entity_id": entity_id,
            **topology,
            "unit": VARIABLE_UNITS[variable],
            "baseline_file": str(path.relative_to(root)),
            "baseline_column": i,
            "baseline_min": lo,
            "baseline_max": hi,
            "baseline_std": std,
            "baseline_mean_abs": mean_abs,
            "baseline_relative_std": (
                std / mean_abs if finite and mean_abs > 0 else None
            ),
            "history_1024_std": history_std,
            "baseline_zero_fraction": (
                zero_count / len(y) if finite else None
            ),
            "baseline_negative_count": negative_count,
            "eligible": not flags,
            "exclusion_reason": ";".join(flags),
            "report_available": warning_audit["report_available"],
        })

    df = pd.DataFrame(records)
    trace = {
        "network": network,
        "baseline_file": str(path.relative_to(root)),
        "baseline_sha256": sha256_file(path),
        "baseline_shape": list(values.shape),
        "warning_audit": warning_audit,
    }
    del values
    return df, trace


def seed_for_group(seed, network, variable, entity_type):
    key = f"{seed}|{network}|{variable}|{entity_type}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def select_reduced(candidates, seed):
    selected = []
    eligible = candidates[candidates["eligible"]].copy()

    for network in NETWORKS:
        network_df = eligible[eligible["network"] == network]
        for (variable, entity_type), quota in QUOTAS.items():
            group = network_df[
                (network_df["variable"] == variable)
                & (network_df["entity_type"] == entity_type)
            ].copy()
            if len(group) < quota:
                raise ValueError(
                    f"{network}: {variable}/{entity_type} has only "
                    f"{len(group)} eligible targets; quota is {quota}. "
                    "Do not silently relax the experimental design."
                )

            # Stable initial order and seeded random tie-breaks.
            group = group.sort_values("target_name").reset_index(drop=True)
            rng = np.random.default_rng(
                seed_for_group(seed, network, variable, entity_type)
            )
            group["tie_break"] = rng.permutation(len(group))
            group = group.sort_values(
                ["topology_betweenness", "tie_break"]
            ).reset_index(drop=True)
            group["centrality_rank_fraction"] = (
                group["topology_betweenness"].rank(method="average", pct=True)
            )

            # Rank-based groups of approximately equal size. For tied scores,
            # different strata can share the same centrality value.
            for stratum, indices in enumerate(
                np.array_split(np.arange(len(group)), quota), start=1
            ):
                pick = int(rng.choice(indices))
                record = group.iloc[pick].drop(labels="tie_break").to_dict()
                record.update({
                    "selection_stratum": stratum,
                    "stratum_count": quota,
                    "stratum_size": len(indices),
                    "group_candidate_count": len(group),
                    "selection_seed": seed,
                })
                selected.append(record)

    result = pd.DataFrame(selected)
    for network in NETWORKS:
        frame = result[result["network"] == network]
        assert len(frame) == sum(QUOTAS.values())
        for group, quota in QUOTAS.items():
            count = (
                (frame["variable"] == group[0])
                & (frame["entity_type"] == group[1])
            ).sum()
            assert count == quota
    assert not result.duplicated(["network", "target_name"]).any()
    assert result["eligible"].all()
    return result


def select_pilot(reduced):
    mask = [
        PILOT_STRATA.get((row.variable, row.entity_type)) == row.selection_stratum
        for row in reduced.itertuples(index=False)
    ]
    pilot = reduced.loc[mask].copy()
    assert len(pilot) == 4 * len(NETWORKS)
    return pilot


def run_selection(root, seed, net1_report=None):
    nodes, links, node_path, link_path = read_topology(root)
    candidates = []
    traces = []

    for network in NETWORKS:
        print(f"\nReading annual baseline: {network}", flush=True)
        frame, trace = build_candidates(root, network, nodes, links, net1_report)
        candidates.append(frame)
        traces.append(trace)
        reasons = Counter(
            reason
            for value in frame.loc[~frame["eligible"], "exclusion_reason"]
            for reason in value.split(";")
        )
        print(f"Candidates: {len(frame)}")
        print(f"Eligible: {int(frame['eligible'].sum())}")
        print(f"Excluded: {int((~frame['eligible']).sum())}")
        print("Exclusion reasons:", dict(reasons))
        print("EPANET report audit:", trace["warning_audit"])

    candidates = pd.concat(candidates, ignore_index=True)
    output = root / "data" / "baseline" / "target_selection"
    output.mkdir(parents=True, exist_ok=True)

    # Save the audit even if later quota validation fails.
    candidates.to_csv(output / "candidate_audit.csv", index=False)

    reduced = select_reduced(candidates, seed)
    pilot = select_pilot(reduced)
    full = candidates[candidates["eligible"]].copy()

    selections = {"pilot": pilot, "reduced": reduced, "full": full}
    for mode, frame in selections.items():
        frame = frame.copy()
        frame.insert(0, "selection_mode", mode)
        frame.to_csv(output / f"targets_{mode}.csv", index=False)

    summary = (
        candidates.groupby(["network", "variable", "entity_type"])
        .agg(candidate_count=("eligible", "size"), eligible_count=("eligible", "sum"))
        .reset_index()
    )
    counts = (
        reduced.groupby(["network", "variable", "entity_type"])
        .size().rename("reduced_count").reset_index()
    )
    summary = summary.merge(
        counts, on=["network", "variable", "entity_type"], how="left",
        validate="1:1",
    )
    summary["reduced_count"] = summary["reduced_count"].fillna(0).astype(int)
    summary.to_csv(output / "selection_summary.csv", index=False)

    config = {
        "seed": seed,
        "networks": list(NETWORKS),
        "quota_per_network": [
            {"variable": v, "entity_type": t, "count": n}
            for (v, t), n in QUOTAS.items()
        ],
        "method": "rank strata on node/endpoint-mean betweenness; uniform seeded draw per stratum",
        "pilot_method": "fixed subset of reduced targets",
        "other_recorded_features": [
            "degree", "closeness", "source_distance_hops", "baseline variability"
        ],
        "eligibility_scope": "offline annual baseline screening, not based on model errors",
        "exclusion_policy": [
            "unsupported family", "nonfinite topology or baseline",
            "all zero or constant annual target", "negative pressure",
            "pump directly named in a recorded annual EPANET pump warning"
        ],
        "node_topology_sha256": sha256_file(node_path),
        "link_topology_sha256": sha256_file(link_path),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "baseline_audits": traces,
        "manifests": {
            mode: {
                "count_by_network": {
                    network: int((frame["network"] == network).sum())
                    for network in NETWORKS
                },
                "sha256": sha256_file(output / f"targets_{mode}.csv"),
            }
            for mode, frame in selections.items()
        },
    }
    (output / "selection_config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\nTarget composition:")
    print(summary.to_string(index=False))
    print("\nReduced selections:")
    print(reduced[[
        "network", "target_name", "entity_type", "selection_stratum",
        "stratum_count", "topology_betweenness", "baseline_std"
    ]].to_string(index=False))
    print("\nTarget budgets:")
    for mode, frame in selections.items():
        counts = frame.groupby("network").size().to_dict()
        print(f"{mode}: {counts}")
    print(f"\nOutput directory: {output}")
    print("Target selection PASSED. No model inference was started.")

    return selections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--net1-report", type=Path, default=None,
                        help="Optional path to the legacy Net1 annual EPANET report")
    args = parser.parse_args()
    run_selection(ROOT, args.seed, args.net1_report)


if __name__ == "__main__":
    main()
