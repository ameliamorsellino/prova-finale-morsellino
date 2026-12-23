"""Descriptive and matched-support comparisons of water network evaluations.

Uses the validated wQL/WAPE Skill Score implementation. Comparisons an
identical grid cell (target stratum, context, horizon, K, event length and
history regime) rather than pretending that targets from distinct networks
are the same physical time series. Smoke results remain descriptive only.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import skill_score, QUANTILES
from scripts.run_wdn_inference import sha256_file

NETWORKS = ("Net1", "Net3", "Net6")
MODELS = ("t0", "chronos2", "tirex2", "naive")
LABELS = {"t0": "t0-gamma", "chronos2": "Chronos-2",
          "tirex2": "TiRex-2", "naive": "Naive"}
RAW_TABLES = (
    "overall_metrics.csv", "scenario_metrics.csv", "covariate_metrics.csv",
    "configuration_metrics.csv", "event_length_metrics.csv",
    "history_events_metrics.csv", "regime_metrics.csv", "target_metrics.csv",
    "variable_metrics.csv", "component_metrics.csv", "stratum_metrics.csv",
    "configuration_covariate_metrics.csv",
)
CELL_FIELDS = [
    "variable", "entity_type", "selection_stratum", "stratum_count",
    "configuration", "nominal_context_length", "context_length",
    "prediction_length", "n_covariates", "event_length", "n_events", "regime",
]
MATCH_GROUPS = {
    "overall_metrics.csv": [],
    "scenario_metrics.csv": ["scenario"],
    "covariate_metrics.csv": ["scenario", "n_covariates"],
    "configuration_metrics.csv": ["scenario", "configuration"],
    "event_length_metrics.csv": ["scenario", "event_length"],
    "history_events_metrics.csv": ["scenario", "n_events"],
    "regime_metrics.csv": ["scenario", "regime"],
    "variable_metrics.csv": ["scenario", "variable"],
    "component_metrics.csv": ["scenario", "variable", "entity_type"],
    "stratum_metrics.csv": ["scenario", "variable", "entity_type", "selection_stratum"],
    "target_metrics.csv": ["scenario", "target_name"],
    "configuration_covariate_metrics.csv": ["scenario", "configuration", "n_covariates"],
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--networks", nargs="+", choices=NETWORKS, default=list(NETWORKS))
    p.add_argument("--mode", choices=["pilot", "reduced", "full"], default="reduced")
    p.add_argument("--scope", choices=["smoke", "complete"], default="complete")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()
    if len(set(args.networks)) < 2:
        p.error("Select at least two distinct networks")
    args.networks = [n for n in NETWORKS if n in args.networks]
    return args


def verified_csv(path, receipt):
    expected = receipt["output_sha256"].get(path.name)
    if not expected or sha256_file(path) != expected:
        raise RuntimeError(f"Missing or modified evaluation table: {path}")
    return pd.read_csv(path, keep_default_na=False)


def load_evaluations(args):
    raw = {}
    frames = []
    summaries = {}
    source_hashes = {}
    metrics_sha = sha256_file(ROOT / "src/evaluation/metrics.py")
    need_matching = args.scope == "complete" and args.mode in ("pilot", "reduced")
    for network in args.networks:
        path = ROOT / "results/evaluation/wdn" / network.lower() / args.mode / args.scope
        meta_path = path / "evaluation_summary.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (not meta["complete"] or meta["network"] != network
                or meta["dataset_mode"] != args.mode or meta["scope"] != args.scope):
            raise ValueError(f"Incorrect evaluation metadata: {meta_path}")
        if args.scope == "complete" and (
                not meta["represents_complete_grid"] or meta["selected_tasks"] != meta["grid_tasks"]):
            raise ValueError(f"Not a complete evaluation grid: {network}")
        if meta["metrics_sha256"] != metrics_sha:
            raise ValueError(f"Metric implementation differs: {network}")
        if set(meta["models"]) != set(MODELS) or not np.allclose(meta["quantiles"], QUANTILES):
            raise ValueError(f"Model/quantile mismatch: {network}")
        if meta["task_model_rows"] != 4 * meta["evaluated_tasks"]:
            raise ValueError(f"Unexpected result count: {network}")
        source_hashes[network] = sha256_file(meta_path)
        summaries[network] = meta

        for filename in RAW_TABLES:
            if filename == "stratum_metrics.csv" and args.mode == "full":
                continue
            frame = verified_csv(path / filename, meta)
            if set(frame["network"]) != {network} or set(frame["scope"]) != {args.scope}:
                raise ValueError(f"Wrong network or scope: {path / filename}")
            if set(frame["model"]) != set(MODELS):
                raise ValueError(f"Missing model in aggregate: {path / filename}")
            if filename == "overall_metrics.csv" and (
                    len(frame) != 4 or not (frame["n_tasks"] == meta["evaluated_tasks"]).all()):
                raise ValueError(f"Incorrect overall task counts: {network}")
            raw.setdefault(filename, []).append(frame)
        if need_matching:
            tasks = verified_csv(path / "task_metrics.csv", meta)
            validate_tasks(tasks, network, meta)
            frames.append(tasks)

    return {name: pd.concat(parts, ignore_index=True) for name, parts in raw.items()}, frames, summaries, source_hashes


def validate_tasks(tasks, network, meta):
    if len(tasks) != meta["task_model_rows"] or set(tasks["network"]) != {network}:
        raise ValueError(f"Invalid task table: {network}")
    if tasks.duplicated(["task_id", "model"]).any():
        raise ValueError(f"Duplicate task/model rows: {network}")
    if not (tasks.groupby("task_id")["model"].nunique() == len(MODELS)).all():
        raise ValueError(f"Models do not share the same task support: {network}")
    if set(tasks["model"]) != set(MODELS) or set(tasks["scenario"]) - {"replay", "novel"}:
        raise ValueError(f"Unexpected model or scenario: {network}")
    for col in ["wql", "wape", "naive_wql", "naive_wape"]:
        tasks[col] = pd.to_numeric(tasks[col], errors="raise")
        if not np.isfinite(tasks[col]).all() or (tasks[col] < 0).any():
            raise ValueError(f"Invalid metric in {network}: {col}")
    for col in CELL_FIELDS:
        if col not in ("variable", "entity_type", "configuration", "regime"):
            tasks[col] = pd.to_numeric(tasks[col], errors="raise").astype(int)
    # Verify that all model records use the same pair metadata and baseline.
    for field in [*CELL_FIELDS, "scenario", "pair_id", "target_name",
                  "duplicate_regime", "naive_wql", "naive_wape"]:
        if not (tasks.groupby("task_id")[field].nunique(dropna=False) == 1).all():
            raise ValueError(f"Task/model metadata mismatch: {network}/{field}")
    naive = tasks[tasks["model"] == "naive"]
    for field in ("wql", "wape"):
        if not np.array_equal(naive[field].to_numpy(), naive["naive_" + field].to_numpy()):
            raise ValueError(f"Naive reference mismatch: {network}/{field}")


def cell_id(values):
    # JSON serialization of normalized Python scalars yields a stable ID.
    plain = [v.item() if isinstance(v, np.generic) else v for v in values]
    return hashlib.sha256(json.dumps(plain, separators=(",", ":")).encode()).hexdigest()


def match_support(frames, networks):
    candidates = {}
    audits = []
    for frame, network in zip(frames, networks):
        # All models have identical task support; use the naive rows to
        # identify complete Replay/Novel pairs.
        naive = frame[frame["model"] == "naive"]
        entries = []
        for pair_id, pair in naive.groupby("pair_id", sort=False):
            reason = ""
            if len(pair) != 2 or set(pair["scenario"]) != {"replay", "novel"}:
                reason = "incomplete_evaluated_pair"
            for field in [*CELL_FIELDS, "target_name", "duplicate_regime"]:
                if pair[field].nunique(dropna=False) != 1:
                    raise ValueError(f"Pair metadata mismatch: {network}/{pair_id}/{field}")
            row = pair.iloc[0]
            key = tuple(row[field] for field in CELL_FIELDS)
            duplicate = str(row["duplicate_regime"]).lower() == "true"
            if duplicate and not reason:
                reason = "duplicate_many_regime"
            entries.append({
                "network": network, "pair_id": pair_id, "target_name": row["target_name"],
                **dict(zip(CELL_FIELDS, key)), "cell_id": cell_id(key),
                "eligible": not reason, "reason": reason,
            })
        audit = pd.DataFrame(entries)
        eligible = audit[audit["eligible"]]
        if eligible["cell_id"].duplicated().any():
            raise ValueError(f"More than one target/pair in a matching cell: {network}")
        candidates[network] = set(eligible["cell_id"])
        audits.append(audit)
    common = set.intersection(*(candidates[n] for n in networks))
    parts = []
    coverage = []
    for frame, audit, network in zip(frames, audits, networks):
        audit["matched"] = audit["eligible"] & audit["cell_id"].isin(common)
        audit.loc[audit["eligible"] & ~audit["matched"], "reason"] = "not_common_to_all_networks"
        mapping = audit[audit["matched"]][["pair_id", "cell_id"]]
        matched = frame.merge(mapping, on="pair_id", how="inner", validate="many_to_one")
        if len(matched) != len(common) * 2 * len(MODELS):
            raise ValueError(f"Unequal common support: {network}")
        parts.append(matched)
        coverage.append({
            "network": network, "evaluated_tasks": int(len(frame) / 4),
            "pairs_with_evaluated_task": len(audit),
            "incomplete_pairs": int((audit["reason"] == "incomplete_evaluated_pair").sum()),
            "duplicate_many_pairs": int((audit["reason"] == "duplicate_many_regime").sum()),
            "eligible_pairs_after_deduplication": len(candidates[network]),
            "common_pairs": len(common), "common_tasks": 2 * len(common),
            "fraction_of_evaluated_tasks_matched": (2 * len(common) / (len(frame) / 4)),
        })
    return pd.concat(parts, ignore_index=True), pd.concat(audits, ignore_index=True), pd.DataFrame(coverage)


def aggregate(frame, fields):
    output = []
    keys = ["network", *fields, "model"]
    for key, group in frame.groupby(keys, sort=True, dropna=False):
        q = skill_score(group["wql"].to_numpy(), group["naive_wql"].to_numpy())
        a = skill_score(group["wape"].to_numpy(), group["naive_wape"].to_numpy())
        output.append({
            **dict(zip(keys, key)), "n_tasks": len(group),
            "mean_wql": group["wql"].mean(), "mean_wape": group["wape"].mean(),
            "skill_wql": q, "skill_wape": a,
            "skill_wql_pct": 100 * q, "skill_wape_pct": 100 * a,
        })
    return pd.DataFrame(output, columns=[*keys, "n_tasks", "mean_wql", "mean_wape",
                          "skill_wql", "skill_wape", "skill_wql_pct", "skill_wape_pct"])


def scenario_gap(frame, support):
    rows = []
    for (network, model), group in frame.groupby(["network", "model"], sort=True):
        by = group.set_index("scenario")
        if len(by) != 2 or not {"replay", "novel"}.issubset(by.index):
            continue
        r, n = by.loc["replay"], by.loc["novel"]
        rows.append({
            "network": network, "model": model, "support": support,
            "replay_tasks": r["n_tasks"], "novel_tasks": n["n_tasks"],
            "replay_wql_skill_pct": r["skill_wql_pct"],
            "novel_wql_skill_pct": n["skill_wql_pct"],
            "replay_minus_novel_wql_pp": r["skill_wql_pct"] - n["skill_wql_pct"],
            "replay_wape_skill_pct": r["skill_wape_pct"],
            "novel_wape_skill_pct": n["skill_wape_pct"],
            "replay_minus_novel_wape_pp": r["skill_wape_pct"] - n["skill_wape_pct"],
        })
    return pd.DataFrame(rows)


def plot_skills(frame, output, networks, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(MODELS))
    width = 0.8 / len(networks)
    colors = {"Net1": "#4477AA", "Net3": "#228833", "Net6": "#CC6677"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, metric in zip(axes, ("wql", "wape")):
        for i, network in enumerate(networks):
            values = frame[frame["network"] == network].set_index("model")
            values = values.loc[list(MODELS), f"skill_{metric}_pct"].to_numpy()
            ax.bar(x + (i - (len(networks) - 1) / 2) * width, values, width,
                   label=network, color=colors[network])
        ax.axhline(0, linewidth=.9, color="#555555")
        ax.set_xticks(x, [LABELS[m] for m in MODELS], rotation=15)
        ax.set_ylabel("Skill Score (%)")
        ax.set_title(metric.upper() if metric != "wql" else "wQL")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle(title)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run(args):
    raw, frames, summaries, hashes = load_evaluations(args)
    output = (ROOT / "results/comparison/wdn" / args.mode / args.scope /
              "-".join(n.lower() for n in args.networks))
    output.mkdir(parents=True, exist_ok=True)
    matched_count = None
    with tempfile.TemporaryDirectory(prefix=".comparison_", dir=output) as temp:
        stage = Path(temp)
        for filename, frame in raw.items():
            frame.to_csv(stage / ("raw_" + filename), index=False)
        gap = scenario_gap(raw["scenario_metrics.csv"], "raw_unmatched")
        gap.to_csv(stage / "raw_scenario_gap.csv", index=False)
        if not args.no_plots:
            plot_skills(raw["overall_metrics.csv"], stage / "raw_comparison.png", args.networks,
                        "Smoke test only (nonrepresentative)" if args.scope == "smoke"
                        else "Network comparison – raw task support")
        print("Raw comparison (descriptive):")
        print(raw["overall_metrics.csv"][["network", "model", "n_tasks",
               "skill_wql_pct", "skill_wape_pct"]].round(2).to_string(index=False))
        if frames:
            matched, audit, coverage = match_support(frames, args.networks)
            matched_count = int(coverage["common_pairs"].iloc[0])
            audit.to_csv(stage / "matching_audit.csv", index=False)
            coverage.to_csv(stage / "matching_coverage.csv", index=False)
            print("\nMatched coverage:")
            print(coverage.to_string(index=False))
            if matched_count:
                matched.to_csv(stage / "matched_task_metrics.csv", index=False)
                for filename, fields in MATCH_GROUPS.items():
                    aggregate(matched, fields).to_csv(stage / ("matched_" + filename), index=False)
                overall = aggregate(matched, [])
                scenario_gap(aggregate(matched, ["scenario"]), "matched_complete_pairs").to_csv(
                    stage / "matched_scenario_gap.csv", index=False)
                if not args.no_plots:
                    plot_skills(overall, stage / "matched_comparison.png", args.networks,
                                "Matched experimental cells – complete, nonduplicated pairs")
                print("\nMatched comparison:")
                print(overall.round(3).to_string(index=False))
            else:
                print("No common matched cells. Do not construct matched rankings.")
        else:
            print("Matched support is not evaluated for smoke previews or unstratified full mode.")

        summary = {
            "mode": args.mode, "scope": args.scope, "networks": args.networks,
            "input_evaluation_summary_sha256": hashes,
            "metrics_sha256": sha256_file(ROOT / "src/evaluation/metrics.py"),
            "evaluated_tasks_by_network": {n: summaries[n]["evaluated_tasks"] for n in args.networks},
            "matching_cell_fields": CELL_FIELDS,
            "matched_pairs_per_network": matched_count,
            "matched_tasks_per_network": 2 * matched_count if matched_count is not None else None,
            "matching_policy": "intersection of complete Replay/Novel cells; remove duplicate many regimes",
            "raw_support": "all valid evaluated tasks; not necessarily common across networks",
            "limitations": [
                "Target strata match variable/component/relative-centrality class, not physical identity.",
                "Covariate factors, encoding and baseline dynamics may differ within matched cells.",
                "Results are descriptive and cannot identify causal effects of topology.",
                "Never treat smoke results as representative network performance.",
            ],
            "output_sha256": {p.name: sha256_file(p) for p in stage.iterdir() if p.is_file()},
        }
        receipt = stage / "comparison_summary.json"
        receipt.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in stage.iterdir():
            if path != receipt:
                os.replace(path, output / path.name)
        os.replace(receipt, output / receipt.name)
    print("\nResults:", output)
    print("WDN comparison PASSED.")


if __name__ == "__main__":
    run(parse_args())
