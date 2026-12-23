"""Exploratory topology/performance analysis, not a causal or inferential test.

Smoke: descriptive joins only. Complete reduced/pilot: target-balanced
performance, complete paired support, entity-level associations and matched
cross-network associations. Repeated tasks are never treated as independent
topology observations.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_wdn_inference import sha256_file
from scripts.compare_wdn_results import NETWORKS, MODELS, verified_csv, validate_tasks
from src.evaluation.metrics import skill_score

FEATURES = [
    "topology_degree", "topology_betweenness", "topology_closeness",
    "topology_source_distance_hops",
]
TARGET_ATTRIBUTES = [
    "entity_kind", "entity_type", "entity_id", "variable",
    "selection_stratum", "centrality_rank_fraction", *FEATURES,
    "baseline_relative_std",
]
RESPONSES = ["skill_wql_pct", "skill_wape_pct"]
GAPS = ["replay_minus_novel_wql_pp", "replay_minus_novel_wape_pp"]
CORRELATION_COLUMNS = [
    "support", "analysis_level", "network", "entity_kind", "variable",
    "entity_type", "model", "scenario", "feature", "response",
    "n_observations", "n_networks", "spearman_rho", "status",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--networks", nargs="+", choices=NETWORKS, default=list(NETWORKS))
    parser.add_argument("--mode", choices=["pilot", "reduced", "full"], default="reduced")
    parser.add_argument("--scope", choices=["smoke", "complete"], default="complete")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    args.networks = [n for n in NETWORKS if n in args.networks]
    if len(args.networks) < 2:
        parser.error("Select at least two distinct networks")
    return args


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def topology_inputs(args):
    directory = ROOT / "results/network_analysis"
    summary_path = directory / "topology_metrics.csv"
    node_path = directory / "node_topology_metrics.csv"
    link_path = directory / "link_topology_metrics.csv"
    selection_dir = ROOT / "data/baseline/target_selection"
    selection_path = selection_dir / f"targets_{args.mode}.csv"
    cfg = load_json(selection_dir / "selection_config.json")
    hashes = {p.name: sha256_file(p) for p in (summary_path, node_path, link_path, selection_path)}
    if hashes[node_path.name] != cfg["node_topology_sha256"]:
        raise ValueError("Node topology differs from target-selection source")
    if hashes[link_path.name] != cfg["link_topology_sha256"]:
        raise ValueError("Link topology differs from target-selection source")
    if hashes[selection_path.name] != cfg["manifests"][args.mode]["sha256"]:
        raise ValueError("Target selection changed")
    topology = pd.read_csv(summary_path, keep_default_na=False)
    topology = topology[topology.network.isin(args.networks)].copy()
    if len(topology) != len(args.networks) or topology.network.duplicated().any():
        raise ValueError("Network topology table is incomplete")
    topology["physical_bridge_fraction"] = topology.physical_bridges / topology.physical_links
    topology["articulation_point_fraction"] = topology.articulation_points / topology.nodes
    topology["cycles_per_node"] = topology.physical_cycle_rank / topology.nodes
    selection = pd.read_csv(selection_path, keep_default_na=False)
    selection = selection[selection.network.isin(args.networks)].copy()
    if selection.duplicated(["network", "target_name"]).any():
        raise ValueError("Duplicate target selection")
    return topology, selection, hashes


def load_sources(args, selection, hashes):
    comparison_dir = (ROOT / "results/comparison/wdn" / args.mode / args.scope /
                      "-".join(n.lower() for n in args.networks))
    comparison_path = comparison_dir / "comparison_summary.json"
    comparison = load_json(comparison_path)
    if (comparison["scope"] != args.scope or comparison["mode"] != args.mode
            or comparison["networks"] != args.networks):
        raise ValueError("Comparison configuration does not match")
    if comparison["metrics_sha256"] != sha256_file(ROOT / "src/evaluation/metrics.py"):
        raise ValueError("Metric implementation changed")
    receipts = {}
    raw_parts = []
    # Full mode is deliberately network-level only: unstratified millions
    # of task rows need a separate scalable local sampling design.
    local = args.mode != "full"
    for network in args.networks:
        path = ROOT / "results/evaluation/wdn" / network.lower() / args.mode / args.scope
        meta_path = path / "evaluation_summary.json"
        if sha256_file(meta_path) != comparison["input_evaluation_summary_sha256"][network]:
            raise ValueError(f"{network}: evaluation changed; rerun comparison")
        meta = load_json(meta_path)
        if meta["target_selection_sha256"] != hashes[f"targets_{args.mode}.csv"]:
            raise ValueError("Evaluation uses another target selection")
        receipts[network] = meta
        if local:
            tasks = verified_csv(path / "task_metrics.csv", meta)
            validate_tasks(tasks, network, meta)
            raw_parts.append(tasks)
    raw_overall = verified_csv(comparison_dir / "raw_overall_metrics.csv", comparison)
    raw_overall["support"] = "raw"
    network_overall = [raw_overall]
    task_frames = {}
    if local:
        task_frames["raw_pairs_deduplicated"] = pd.concat(raw_parts, ignore_index=True)
    if args.scope == "complete" and comparison.get("matched_pairs_per_network"):
        frame = verified_csv(comparison_dir / "matched_overall_metrics.csv", comparison)
        frame["support"] = "matched"
        network_overall.append(frame)
        if local:
            matched = verified_csv(comparison_dir / "matched_task_metrics.csv", comparison)
            expected = 8 * comparison["matched_pairs_per_network"] * len(args.networks)
            if len(matched) != expected or matched.duplicated(["network", "task_id", "model"]).any():
                raise ValueError("Invalid matched task table")
            task_frames["matched"] = matched
    return pd.concat(network_overall, ignore_index=True), task_frames, comparison, sha256_file(comparison_path)


def retain_complete_pairs(tasks):
    naive = tasks[tasks.model == "naive"]
    keys = ["network", "pair_id"]
    complete = naive.groupby(keys).agg(n=("scenario", "size"), scenarios=("scenario", "nunique"))
    complete = complete[(complete.n == 2) & (complete.scenarios == 2)].reset_index()[keys]
    frame = tasks.merge(complete, on=keys, how="inner", validate="many_to_one")
    return frame[~frame.duplicate_regime.astype(str).str.lower().eq("true")].copy()


def target_scores(tasks, selection, support):
    tasks = retain_complete_pairs(tasks)
    columns = ["network", "target_name", "model", "scenario"]
    rows = []
    for key, group in tasks.groupby(columns, sort=True):
        q = skill_score(group.wql.to_numpy(), group.naive_wql.to_numpy())
        a = skill_score(group.wape.to_numpy(), group.naive_wape.to_numpy())
        rows.append({
            **dict(zip(columns, key)), "support": support, "n_tasks": len(group),
            "skill_wql_pct": 100*q, "skill_wape_pct": 100*a,
        })
    if not rows:
        raise ValueError(f"No complete pairs for {support}")
    # Rejoin the verified target selection rather than trusting copied
    # topology fields in individual forecast records.
    attrs = selection[["network", "target_name", *TARGET_ATTRIBUTES]].copy()
    for col in ["centrality_rank_fraction", *FEATURES, "baseline_relative_std"]:
        attrs[col] = pd.to_numeric(attrs[col], errors="coerce")
    out = pd.DataFrame(rows).merge(attrs, on=["network", "target_name"],
                                   how="left", validate="many_to_one", indicator=True)
    if not out["_merge"].eq("both").all():
        raise ValueError("Scored target missing from verified target selection")
    out = out.drop(columns="_merge")
    return out


def scenario_gaps(targets):
    keys = ["support", "network", "target_name", "model"]
    r = targets[targets.scenario == "replay"].drop(columns="scenario")
    n = targets[targets.scenario == "novel"][keys + ["n_tasks", *RESPONSES]]
    pairs = r.merge(n, on=keys, suffixes=("_replay", "_novel"), validate="one_to_one")
    if len(pairs) * 2 != len(targets) or not (pairs.n_tasks_replay == pairs.n_tasks_novel).all():
        raise ValueError("Target-level Replay/Novel support differs")
    for response, gap in zip(RESPONSES, GAPS):
        pairs[gap] = pairs[response + "_replay"] - pairs[response + "_novel"]
    return pairs


def entities(frame, value_fields, use_scenario):
    # A pipe may occur as both a flowrate and velocity target. Average
    # target-level scores so each physical entity gets one observation.
    keys = ["support", "network", "entity_kind", "entity_id", "model"]
    if use_scenario:
        keys.append("scenario")
    fields = [*FEATURES, *value_fields]
    return frame.groupby(keys, as_index=False)[fields].mean()


def corr_record(frame, prefix, feature, response, min_count=4):
    x = pd.to_numeric(frame[feature], errors="coerce")
    y = pd.to_numeric(frame[response], errors="coerce")
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    count = int(mask.sum())
    if count < min_count:
        status, rho = "insufficient_entities", None
    elif x.nunique() < 2 or y.nunique() < 2:
        status, rho = "constant_feature_or_response", None
    else:
        status = "descriptive_only"
        rho = float(x.rank(method="average").corr(y.rank(method="average")))
    return {**prefix, "feature": feature, "response": response,
            "n_observations": count, "n_networks": frame.loc[mask, "network"].nunique(),
            "spearman_rho": rho, "status": status}


def correlations(targets, gaps, entity_scores, entity_gaps):
    rows = []
    # Within-network, use physical entities; never mix nodes and links.
    for frame, fields, has_scenario in [
        (entity_scores, RESPONSES, True), (entity_gaps, GAPS, False)
    ]:
        keys = ["support", "network", "entity_kind", "model"]
        if has_scenario:
            keys.append("scenario")
        for key, group in frame[frame.model != "naive"].groupby(keys, sort=True):
            prefix = dict(zip(keys, key))
            prefix.update(analysis_level="within_network_entity",
                          variable="", entity_type="")
            prefix.setdefault("scenario", "replay_minus_novel")
            for feature in FEATURES:
                for response in fields:
                    rows.append(corr_record(group, prefix, feature, response))

    # Across networks, restrict each group to one measured variable and
    # component family. Relative rank helps with differing network sizes.
    # No p-values: targets nested in only 2–3 networks are not independent.
    for frame, fields, has_scenario in [(targets, RESPONSES, True), (gaps, GAPS, False)]:
        keys = ["support", "variable", "entity_kind", "entity_type", "model"]
        if has_scenario:
            keys.append("scenario")
        for key, group in frame[frame.model != "naive"].groupby(keys, sort=True):
            prefix = dict(zip(keys, key))
            prefix.update(analysis_level="pooled_same_variable_component", network="pooled")
            prefix.setdefault("scenario", "replay_minus_novel")
            for feature in ["centrality_rank_fraction", "baseline_relative_std"]:
                for response in fields:
                    rows.append(corr_record(group, prefix, feature, response))
    return pd.DataFrame(rows, columns=CORRELATION_COLUMNS)


def scatter_targets(targets, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    subset = targets[(targets.scenario == "novel") & (targets.model != "naive")]
    if "matched" in set(subset.support):
        support = "matched"
    else:
        support = "raw_pairs_deduplicated"
    subset = subset[subset.support == support]
    colors = {"Net1": "#4477AA", "Net3": "#228833", "Net6": "#CC6677"}
    markers = {"pressure": "o", "demand": "s", "flowrate": "^", "velocity": "D"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True, constrained_layout=True)
    for model, ax in zip(MODELS[:3], axes):
        for (network, variable), frame in subset[subset.model == model].groupby(["network", "variable"]):
            ax.scatter(frame.centrality_rank_fraction, frame.skill_wql_pct, alpha=.8,
                       color=colors[network], marker=markers[variable], label=f"{network} {variable}")
        ax.axhline(0, linewidth=.8, color="#666")
        ax.set_title(model)
        ax.set_xlabel("Relative betweenness rank")
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Novel wQL Skill Score (%)")
    handles, labels = axes[-1].get_legend_handles_labels()
    axes[-1].legend(handles, labels, fontsize=6, frameon=False, loc="best")
    fig.suptitle(f"Exploratory target-level performance ({support})")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(args):
    topology, selection, hashes = topology_inputs(args)
    overall, task_frames, comparison, comparison_hash = load_sources(args, selection, hashes)
    out = (ROOT / "results/topology_performance/wdn" / args.mode / args.scope /
           "-".join(n.lower() for n in args.networks))
    out.mkdir(parents=True, exist_ok=True)
    network_table = overall.merge(topology, on="network", validate="many_to_one")
    scopes = []
    with tempfile.TemporaryDirectory(prefix=".topology_", dir=out) as temp:
        stage = Path(temp)
        network_table.to_csv(stage / "network_performance_topology.csv", index=False)
        if task_frames:
            targets = pd.concat([target_scores(data, selection, name)
                                 for name, data in task_frames.items()], ignore_index=True)
            gaps = scenario_gaps(targets)
            entity_scores = entities(targets, RESPONSES, True)
            entity_gaps = entities(gaps, GAPS, False)
            targets.to_csv(stage / "target_performance_topology.csv", index=False)
            gaps.to_csv(stage / "target_scenario_gap.csv", index=False)
            entity_scores.to_csv(stage / "entity_performance_topology.csv", index=False)
            entity_gaps.to_csv(stage / "entity_scenario_gap.csv", index=False)
            scopes = sorted(set(targets.support))
            print("\nTarget coverage (unique targets / physical entities):")
            print(targets.groupby(["support", "network"]).apply(
                lambda x: pd.Series({"targets": x.target_name.nunique(),
                    "entities": x[["entity_kind", "entity_id"]].drop_duplicates().shape[0]}),
                include_groups=False).to_string())
            if args.scope == "complete":
                coeff = correlations(targets, gaps, entity_scores, entity_gaps)
                coeff.to_csv(stage / "exploratory_spearman.csv", index=False)
                print("Exploratory correlation rows:", len(coeff))
                print("Defined descriptive correlations:", (coeff.status == "descriptive_only").sum())
                if not args.no_plots:
                    scatter_targets(targets, stage / "target_topology_scatter.png")
            else:
                print("Smoke preview: correlations deliberately skipped.")
        else:
            print("Full unstratified mode: network-level descriptive analysis only.")

        print("\nNetwork-level descriptive comparison:")
        print(network_table[["support", "network", "nodes", "physical_links", "model",
                             "n_tasks", "skill_wql_pct", "skill_wape_pct"]].round(2).to_string(index=False))
        summary = {
            "mode": args.mode, "scope": args.scope, "networks": args.networks,
            "comparison_summary_sha256": comparison_hash, "topology_input_sha256": hashes,
            "target_supports": scopes, "correlations_computed": bool(task_frames and args.scope == "complete"),
            "method": "original skill aggregated by target and scenario; complete paired nonduplicated task support; physical entity means for within-network correlations",
            "limitations": [
                "Only three network topologies; no network-level regression or significance testing.",
                "Within-network correlations use physical entities, not individual forecasting tasks.",
                "Pooled same-variable/component rank correlations are exploratory, not causal.",
                "At least four valid observations and nonconstant ranks are required for correlations.",
                "Structural graph metrics ignore hydraulic operating states; link features are endpoint summaries.",
                "Target type, baseline dynamics, intervention factors and selection may confound associations.",
                "Smoke evaluations provide coverage and join validation only.",
            ],
            "output_sha256": {p.name: sha256_file(p) for p in stage.glob("*") if p.is_file()},
        }
        receipt = stage / "topology_performance_summary.json"
        receipt.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in stage.glob("*"):
            if path != receipt:
                os.replace(path, out / path.name)
        os.replace(receipt, out / receipt.name)
    print("\nResults:", out)
    print("Topology-performance analysis PASSED.")


if __name__ == "__main__":
    run(parse_args())
