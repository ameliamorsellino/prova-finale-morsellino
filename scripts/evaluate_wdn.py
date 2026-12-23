"""WDN evaluation using the original Net1 metric definitions.

The same set of tasks is scored for all four models. Smoke/limited evaluations
are saved separately from complete results. No model is loaded or trained.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_wdn_inference import dataset_info, selection_plan, sha256_file, GRIDS
from src.models.common import load_task_inputs
from src.models.naive_adapter import predict_naive
from src.generator.layout import build_layout
from src.evaluation.metrics import QUANTILES, evaluate_forecast, skill_score

MODELS = ("t0", "chronos2", "tirex2", "naive")
TOPOLOGY_FIELDS = (
    "entity_kind", "entity_type", "entity_id", "variable", "unit",
    "selection_stratum", "stratum_count", "centrality_rank_fraction",
    "topology_degree", "topology_betweenness", "topology_closeness",
    "topology_source_distance_hops", "baseline_std", "baseline_relative_std",
    "baseline_zero_fraction",
)
TASK_FIELDS = [
    "network", "dataset_mode", "scope", "task_id", "pair_id", "model",
    "target_name", "scenario", "configuration", "nominal_context_length",
    "context_length", "prediction_length", "n_covariates", "event_length",
    "n_events", "regime", "duplicate_regime", *TOPOLOGY_FIELDS,
    "target_scale", "minimum_effect", "factor_encoded", "wql", "wape",
    "naive_wql", "naive_wape", "skill_wql_task", "skill_wape_task",
    "inference_seconds", "quantile_crossings",
]
METRIC_FIELDS = [
    "n_tasks", "mean_wql", "mean_wape", "skill_wql", "skill_wape",
    "skill_wql_pct", "skill_wape_pct", "mean_inference_seconds",
    "total_quantile_crossings", "tasks_with_crossings",
]
AGGREGATIONS = {
    "overall_metrics.csv": (),
    "scenario_metrics.csv": ("scenario",),
    "covariate_metrics.csv": ("scenario", "n_covariates"),
    "configuration_metrics.csv": ("scenario", "configuration"),
    "event_length_metrics.csv": ("scenario", "event_length"),
    "history_events_metrics.csv": ("scenario", "n_events"),
    "regime_metrics.csv": ("scenario", "regime"),
    "target_metrics.csv": ("scenario", "target_name"),
    "variable_metrics.csv": ("scenario", "variable"),
    "component_metrics.csv": ("scenario", "variable", "entity_type"),
    "stratum_metrics.csv": ("scenario", "variable", "entity_type", "selection_stratum"),
    "configuration_covariate_metrics.csv": ("scenario", "configuration", "n_covariates"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", required=True, choices=["Net1", "Net3", "Net6"])
    parser.add_argument("--mode", default="reduced", choices=list(GRIDS))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--limit-tasks", type=int)
    parser.add_argument("--allow-full", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()
    if args.limit_tasks is not None and (args.limit_tasks < 2 or args.limit_tasks % 2):
        parser.error("--limit-tasks must be a positive even number")
    if args.progress_every < 1:
        parser.error("--progress-every must be positive")
    if args.mode == "full" and not (args.allow_full or args.smoke or args.limit_tasks):
        parser.error("Full mode requires --allow-full, --smoke or --limit-tasks")
    return args


def input_fingerprint(*arrays):
    # Identical to the original and general WDN inference scripts.
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_target_metadata(selection, network, names, mode):
    with selection.open(newline="", encoding="utf-8") as file:
        records = {row["target_name"]: row for row in csv.DictReader(file)
                   if row["network"] == network and row["eligible"].lower() == "true"}
    if set(records) != names:
        raise ValueError("Target selection changed or has inconsistent metadata")
    required = set(TOPOLOGY_FIELDS) - {"selection_stratum", "stratum_count",
                                       "centrality_rank_fraction"}
    if mode != "full":
        required = set(TOPOLOGY_FIELDS)
    for target, row in records.items():
        missing = required - set(row)
        if missing:
            raise ValueError(f"{target}: missing target metadata {sorted(missing)}")
        if row["variable"] != target.partition("_")[0]:
            raise ValueError(f"Target variable mismatch: {target}")
    return records


def verify_configs(args, base, manifest, selection, dataset_metadata):
    expected = {
        "network": args.network,
        "dataset_mode": args.mode,
        "manifest_sha256": sha256_file(manifest),
        "target_selection_sha256": sha256_file(selection),
        "dataset_metadata_sha256": (sha256_file(dataset_metadata)
                                    if dataset_metadata else None),
        "common_sha256": sha256_file(ROOT / "src/models/common.py"),
    }
    hashes = {}
    for model in MODELS:
        path = base / model / "run_config.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing inference configuration: {path}")
        config = read_json(path)
        fields = {**expected, "model": model,
                  "adapter_sha256": sha256_file(ROOT / "src/models" / f"{model}_adapter.py")}
        for key, value in fields.items():
            if config.get(key) != value:
                raise RuntimeError(f"{model}: prediction configuration mismatch: {key}")
        levels = np.asarray(config["quantiles"], dtype=float)
        if levels.shape != QUANTILES.shape or not np.allclose(levels, QUANTILES):
            raise ValueError(f"{model}: mismatched quantile levels")
        hashes[model] = sha256_file(path)
    return hashes, expected


def load_prediction(path, task_id, fingerprint, horizon):
    with np.load(path, allow_pickle=False) as data:
        if data["task_id"].item() != task_id:
            raise ValueError(f"Task ID mismatch: {path}")
        if data["input_sha256"].item() != fingerprint:
            raise ValueError(f"Task input changed: {path}")
        levels = np.asarray(data["quantiles"], dtype=float)
        if levels.shape != QUANTILES.shape or not np.allclose(levels, QUANTILES):
            raise ValueError(f"Incorrect forecast quantiles: {path}")
        forecast = data["forecast"]
        elapsed = float(data["inference_seconds"].item())
    if forecast.shape != (horizon, QUANTILES.size) or not np.isfinite(forecast).all():
        raise ValueError(f"Invalid forecast shape or values: {path}")
    if not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"Invalid inference duration: {path}")
    return forecast, elapsed


class Group:
    """Online equivalent of legacy aggregation, with bounded memory.

    Per-task skill is computed by the original skill_score, including the
    original zero-baseline convention and clipping. Therefore 1-skill is
    the clipped relative error. Aggregate in log-space, exactly the same
    geometric-mean definition, up to floating-point rounding.
    """
    __slots__ = ("n", "wql", "wape", "log_wql", "log_wape",
                 "time", "n_time", "crossings", "n_crossings")

    def __init__(self):
        self.n = self.n_time = self.crossings = self.n_crossings = 0
        self.wql = self.wape = self.log_wql = self.log_wape = self.time = 0.0

    def add(self, row, log_wql, log_wape):
        self.n += 1
        self.wql += row["wql"]
        self.wape += row["wape"]
        self.log_wql += log_wql
        self.log_wape += log_wape
        if row["inference_seconds"] != "":
            self.n_time += 1
            self.time += row["inference_seconds"]
        self.crossings += row["quantile_crossings"]
        self.n_crossings += int(row["quantile_crossings"] > 0)

    def result(self):
        q = 1.0 - math.exp(self.log_wql / self.n)
        a = 1.0 - math.exp(self.log_wape / self.n)
        return {
            "n_tasks": self.n,
            "mean_wql": self.wql / self.n,
            "mean_wape": self.wape / self.n,
            "skill_wql": q,
            "skill_wape": a,
            "skill_wql_pct": 100.0 * q,
            "skill_wape_pct": 100.0 * a,
            "mean_inference_seconds": self.time / self.n_time if self.n_time else "",
            "total_quantile_crossings": self.crossings,
            "tasks_with_crossings": self.n_crossings,
        }


def add_aggregates(groups, fields_by_file, record):
    qlog = math.log1p(-record["skill_wql_task"])
    alog = math.log1p(-record["skill_wape_task"])
    for filename, fields in fields_by_file.items():
        key = tuple(record[field] for field in fields) + (record["model"],)
        group = groups[filename].get(key)
        if group is None:
            group = groups[filename][key] = Group()
        group.add(record, qlog, alog)


def write_aggregate(path, groups, fields, prefix):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[*prefix, *fields, "model", *METRIC_FIELDS])
        writer.writeheader()
        for key, group in sorted(groups.items()):
            writer.writerow({**prefix, **dict(zip((*fields, "model"), key)), **group.result()})


def run(args, output, scope):
    start = perf_counter()
    directory, manifest, targets, selection, metadata, summary = dataset_info(args)
    all_count, grid_count, selected_count, row_iter = selection_plan(
        manifest, directory, args, targets, summary)
    target_meta = load_target_metadata(selection, args.network, targets, args.mode)
    base = ROOT / "results/predictions/wdn" / args.network.lower() / args.mode
    config_hashes, expected = verify_configs(args, base, manifest, selection, metadata)

    # Check every selected prediction before writing new evaluation outputs.
    # The generator is re-created afterwards, avoiding a huge full-mode list.
    available = dict.fromkeys(MODELS, 0)
    missing_first = {}
    for row in row_iter:
        for model in MODELS:
            path = base / model / f"{row['task_id']}.npz"
            if path.is_file():
                available[model] += 1
            else:
                missing_first.setdefault(model, row["task_id"])
    prefix = {"network": args.network, "dataset_mode": args.mode, "scope": scope}
    print(f"Network: {args.network} | Mode: {args.mode} | Scope: {scope}")
    print(f"Manifest tasks: {all_count} | Grid tasks: {grid_count} | Selected: {selected_count}")
    for model in MODELS:
        print(f"{model}: {available[model]}/{selected_count} predictions present")
    if missing_first:
        raise RuntimeError(f"Missing predictions: {missing_first}. "
                           "Evaluation requires the same tasks for all models.")
    _, _, _, row_iter = selection_plan(manifest, directory, args, targets, summary)

    fields_by_file = dict(AGGREGATIONS)
    if args.mode == "full":
        # Without stratified target sampling, stratum-based comparability is
        # undefined; use component and variable groups instead.
        del fields_by_file["stratum_metrics.csv"]
    groups = {name: {} for name in fields_by_file}
    evaluated = excluded = visited = 0

    # Stage all result files before publishing a successful evaluation.
    with tempfile.TemporaryDirectory(prefix=".evaluation_", dir=output) as temp:
        stage = Path(temp)
        with (stage / "task_metrics.csv").open("w", newline="", encoding="utf-8") as tf, \
             (stage / "excluded_tasks.csv").open("w", newline="", encoding="utf-8") as ef:
            task_writer = csv.DictWriter(tf, fieldnames=TASK_FIELDS)
            task_writer.writeheader()
            excluded_writer = csv.DictWriter(ef, fieldnames=[
                *prefix, "task_id", "pair_id", "target_name", "scenario", "reason",
            ])
            excluded_writer.writeheader()

            for row in row_iter:
                visited += 1
                task_id = row["task_id"]
                target_name = row["target_name"]
                task_file = (ROOT / row["data_file"]).resolve()
                if not task_file.is_relative_to(directory.resolve()) or not task_file.is_file():
                    raise RuntimeError(f"Invalid task data path: {task_file}")
                target, past, future = load_task_inputs(ROOT, row)
                T, H, K = len(target), future.shape[-1], past.shape[0]
                fingerprint = input_fingerprint(target, past, future)
                with np.load(task_file, allow_pickle=False) as data:
                    truth = np.asarray(data["target_future"], dtype=np.float64)
                if truth.shape != (H,) or not np.isfinite(truth).all():
                    raise ValueError(f"Invalid ground truth: {task_id}")

                predictions = {}
                elapsed = {}
                for model in MODELS:
                    predictions[model], elapsed[model] = load_prediction(
                        base / model / f"{task_id}.npz", task_id, fingerprint, H)
                naive = predictions["naive"]
                if not np.array_equal(naive, predict_naive(target, H)):
                    raise ValueError(f"Naive prediction differs from persistence: {task_id}")

                # Preserve the original denominator-exclusion policy for
                # every model, rather than silently adding an epsilon.
                scale = float(np.sum(np.abs(truth)))
                if scale == 0:
                    excluded_writer.writerow({
                        **prefix, "task_id": task_id, "pair_id": row["pair_id"],
                        "target_name": target_name, "scenario": row["scenario"],
                        "reason": "zero_target_denominator",
                    })
                    excluded += 1
                    continue
                naive_scores = evaluate_forecast(truth, naive)
                if not np.isclose(naive_scores["wql"], 0.5 * naive_scores["wape"]):
                    raise ValueError(f"Naive wQL/WAPE identity failed: {task_id}")
                length = int(row["event_length"])
                cfg = row["configuration"]
                duplicate = (row["regime"] == "many"
                             and build_layout(cfg, length, "few")["n_events"]
                             == build_layout(cfg, length, "many")["n_events"])
                target_info = {key: target_meta[target_name].get(key, "") for key in TOPOLOGY_FIELDS}
                for model in MODELS:
                    forecast = predictions[model]
                    scores = evaluate_forecast(truth, forecast)
                    if not all(np.isfinite(v) and v >= 0 for v in scores.values()):
                        raise ValueError(f"Invalid normalized error: {task_id}/{model}")
                    record = {
                        **prefix, "task_id": task_id, "pair_id": row["pair_id"],
                        "model": model, "target_name": target_name,
                        "scenario": row["scenario"], "configuration": cfg,
                        "nominal_context_length": int(row["nominal_context_length"]),
                        "context_length": T, "prediction_length": H, "n_covariates": K,
                        "event_length": length, "n_events": int(row["n_events"]),
                        "regime": row["regime"], "duplicate_regime": duplicate,
                        **target_info, "target_scale": scale,
                        "minimum_effect": row.get("minimum_effect", ""),
                        "factor_encoded": row.get("factor_encoded", ""),
                        **scores, "naive_wql": naive_scores["wql"],
                        "naive_wape": naive_scores["wape"],
                        "skill_wql_task": skill_score([scores["wql"]], [naive_scores["wql"]]),
                        "skill_wape_task": skill_score([scores["wape"]], [naive_scores["wape"]]),
                        # The original evaluator leaves naive timing blank.
                        "inference_seconds": elapsed[model] if model != "naive" else "",
                        "quantile_crossings": int(np.sum(np.diff(forecast, axis=1) < 0)),
                    }
                    task_writer.writerow(record)
                    add_aggregates(groups, fields_by_file, record)
                evaluated += 1
                if visited % args.progress_every == 0 or visited == selected_count:
                    print(f"Processed: {visited}/{selected_count} | Evaluated: {evaluated}",
                          flush=True)

        if visited != selected_count or evaluated + excluded != selected_count or not evaluated:
            raise RuntimeError("Evaluation ended with inconsistent counts or no valid tasks")
        overall = groups["overall_metrics.csv"]
        if set(overall) != {(m,) for m in MODELS} or any(g.n != evaluated for g in overall.values()):
            raise ValueError("Unequal evaluation task counts")
        baseline = overall[("naive",)].result()
        if not np.isclose(baseline["skill_wql"], 0) or not np.isclose(baseline["skill_wape"], 0):
            raise ValueError("Naive skill must be zero")
        for filename, fields in fields_by_file.items():
            write_aggregate(stage / filename, groups[filename], fields, prefix)
            print(f"Saved {filename}: {len(groups[filename])} rows")

        elapsed_time = perf_counter() - start
        result_metadata = {
            **prefix, "complete": True, "represents_complete_grid": scope == "complete",
            "manifest_tasks": all_count, "grid_tasks": grid_count,
            "selected_tasks": selected_count, "evaluated_tasks": evaluated,
            "excluded_tasks": excluded, "task_model_rows": evaluated * len(MODELS),
            "models": list(MODELS), "quantiles": QUANTILES.tolist(),
            "metrics_sha256": sha256_file(ROOT / "src/evaluation/metrics.py"),
            "evaluator_sha256": sha256_file(Path(__file__)),
            "inference_script_sha256": sha256_file(ROOT / "scripts/run_wdn_inference.py"),
            "prediction_config_sha256": config_hashes,
            "manifest_sha256": expected["manifest_sha256"],
            "target_selection_sha256": expected["target_selection_sha256"],
            "dataset_metadata_sha256": expected["dataset_metadata_sha256"],
            "numpy_version": np.__version__, "elapsed_seconds": elapsed_time,
            "aggregation": "mean normalized per-task losses; geometric clipped relative error via original skill_score",
            "output_sha256": {p.name: sha256_file(p) for p in stage.glob("*.csv")},
        }
        receipt = stage / "evaluation_summary.json"
        receipt.write_text(json.dumps(result_metadata, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
        # Commit metadata last; its CSV hashes identify this evaluation.
        for path in sorted(stage.glob("*.csv")):
            os.replace(path, output / path.name)
        os.replace(receipt, output / receipt.name)

    print("\nOverall results:")
    print(f"{'Model':<12}{'Tasks':>8}{'wQL skill':>14}{'WAPE skill':>14}")
    for model in MODELS:
        result = overall[(model,)].result()
        print(f"{model:<12}{result['n_tasks']:>8}{result['skill_wql_pct']:>13.2f}%"
              f"{result['skill_wape_pct']:>13.2f}%")
    print("\nReplay vs Novel:")
    for key, group in sorted(groups["scenario_metrics.csv"].items()):
        result = group.result()
        print(f"{key[0]:<8} {key[1]:<10} {result['n_tasks']:>5} tasks | "
              f"wQL skill {result['skill_wql_pct']:>8.2f}% | WAPE skill {result['skill_wape_pct']:>8.2f}%")
    print(f"Evaluated tasks: {evaluated} | Excluded: {excluded}")
    print(f"Task/model rows: {evaluated * len(MODELS)}")
    print(f"Evaluation time: {elapsed_time:.3f}s")
    print("Results:", output)
    if scope != "complete":
        print("Preview only: do not interpret as representative network performance.")
    print("WDN evaluation PASSED.")


def main():
    args = parse_args()
    scope = ("smoke" if args.smoke else f"preview_{args.limit_tasks}"
             if args.limit_tasks else "complete")
    output = (ROOT / "results/evaluation/wdn" / args.network.lower() /
              args.mode / scope)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".evaluation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This evaluation is already running") from exc
        run(args, output, scope)


if __name__ == "__main__":
    main()
