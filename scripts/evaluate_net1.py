import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.models.common import (
    read_manifest,
    load_task_inputs,
)

from src.models.naive_adapter import predict_naive

from src.evaluation.metrics import (
    QUANTILES,
    evaluate_forecast,
    skill_score,
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit-tasks",
    type=int,
    default=None,
)

args = parser.parse_args()


MODELS = [
    "t0",
    "chronos2",
    "tirex2",
]

PREDICTIONS_DIR = (
    ROOT
    / "results"
    / "predictions"
    / "full"
)

DATASET_DIR = (
    ROOT
    / "data"
    / "tasks"
    / "full"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "evaluation"
    / (
        f"preview_{args.limit_tasks}"
        if args.limit_tasks is not None
        else "full"
    )
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# Utility functions

def read_csv(path):

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        return list(
            csv.DictReader(file)
        )


def write_csv(path, rows, fieldnames=None):

    if fieldnames is None:

        if not rows:
            raise ValueError(
                f"No rows for {path}"
            )

        fieldnames = list(rows[0].keys())

    temporary_path = path.with_suffix(
        ".tmp"
    )

    with temporary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    os.replace(
        temporary_path,
        path,
    )


def input_fingerprint(*arrays):

    digest = hashlib.sha256()

    for array in arrays:

        array = np.ascontiguousarray(array)

        digest.update(
            str(array.shape).encode()
        )

        digest.update(
            str(array.dtype).encode()
        )

        digest.update(array.tobytes())

    return digest.hexdigest()


def resolve_data_file(row):

    path = Path(row["data_file"])

    candidates = [
        ROOT / path,
        DATASET_DIR / path,
        DATASET_DIR / "accepted" / path,
    ]

    existing = {
        candidate.resolve()
        for candidate in candidates
        if candidate.is_file()
    }

    if len(existing) != 1:

        raise ValueError(
            f"Cannot uniquely resolve task file: "
            f"{path}"
        )

    return existing.pop()


# Load dataset manifest

all_rows = read_manifest(ROOT)

rows = (
    all_rows[:args.limit_tasks]
    if args.limit_tasks is not None
    else all_rows
)

assert len(rows) > 0

task_ids = [
    row["task_id"]
    for row in rows
]

assert len(task_ids) == len(set(task_ids))

print("Dataset tasks:", len(all_rows))
print("Selected tasks:", len(rows))


# Load naive baseline

naive_rows = read_csv(
    PREDICTIONS_DIR
    / "naive"
    / "summary.csv"
)

naive_predictions = {
    row["task_id"]: row
    for row in naive_rows
}

assert (
    len(naive_predictions)
    == len(naive_rows)
)

assert all(
    task_id in naive_predictions
    for task_id in task_ids
)


# Verify experimental configurations

manifest_sha256 = hashlib.sha256(
    (DATASET_DIR / "tasks.csv").read_bytes()
).hexdigest()

for model in MODELS:

    config_file = (
        PREDICTIONS_DIR
        / model
        / "run_config.json"
    )

    config = json.loads(
        config_file.read_text(
            encoding="utf-8"
        )
    )

    assert config["model"] == model

    assert (
        config["manifest_sha256"]
        == manifest_sha256
    )

    assert np.allclose(
        config["quantiles"],
        QUANTILES,
    )


# Verify that every selected prediction exists

for model in MODELS:

    missing = [
        task_id
        for task_id in task_ids
        if not (
            PREDICTIONS_DIR
            / model
            / f"{task_id}.npz"
        ).exists()
    ]

    print(
        f"{model}: "
        f"{len(rows) - len(missing)}"
        f"/{len(rows)} predictions present"
    )

    if missing:

        raise RuntimeError(
            f"{model}: "
            f"{len(missing)} predictions missing. "
            f"First missing task: {missing[0]}"
        )


# Load and validate model prediction

def load_model_prediction(
    model,
    task_id,
    fingerprint,
    H,
):

    path = (
        PREDICTIONS_DIR
        / model
        / f"{task_id}.npz"
    )

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        assert data["task_id"].item() == task_id

        assert (
            data["input_sha256"].item()
            == fingerprint
        )

        assert np.allclose(
            data["quantiles"],
            QUANTILES,
        )

        forecast = data["forecast"]

        elapsed = float(
            data["inference_seconds"].item()
        )

    assert forecast.shape == (H, 9)
    assert np.isfinite(forecast).all()
    assert np.isfinite(elapsed)
    assert elapsed >= 0

    return forecast, elapsed


# Per-task scoring

task_results = []

excluded_tasks = []

start = perf_counter()

print("\nEvaluating forecasts...", flush=True)


for index, row in enumerate(
    rows,
    start=1,
):

    task_id = row["task_id"]

    target, z_past, z_future = (
        load_task_inputs(ROOT, row)
    )

    H = z_future.shape[-1]

    fingerprint = input_fingerprint(
        target,
        z_past,
        z_future,
    )

    task_file = resolve_data_file(row)

    with np.load(
        task_file,
        allow_pickle=False,
    ) as data:

        y_true = np.asarray(
            data["target_future"],
            dtype=np.float64,
        )

    assert y_true.shape == (H,)
    assert np.isfinite(y_true).all()


    # Validate all predictions

    predictions = {}

    inference_times = {}

    for model in MODELS:

        forecast, elapsed = (
            load_model_prediction(
                model,
                task_id,
                fingerprint,
                H,
            )
        )

        predictions[model] = forecast

        inference_times[model] = elapsed


    # Reconstruct naive baseline

    naive_row = naive_predictions[task_id]

    assert int(
        naive_row["prediction_length"]
    ) == H

    assert float(
        naive_row["naive_value"]
    ) == float(target[-1])

    naive_forecast = predict_naive(
        target,
        H,
    )

    predictions["naive"] = naive_forecast

    inference_times["naive"] = ""


    # Undefined target normalization

    if np.sum(np.abs(y_true)) == 0:

        excluded_tasks.append({
            "task_id": task_id,
            "reason": "zero_target_denominator",
        })

        continue


    # Baseline metrics

    naive_scores = evaluate_forecast(
        y_true,
        naive_forecast,
    )

    assert np.isclose(
        naive_scores["wql"],
        0.5 * naive_scores["wape"],
    )


    # Evaluate all models

    for model, forecast in predictions.items():

        scores = evaluate_forecast(
            y_true,
            forecast,
        )

        crossings = int(
            np.sum(
                np.diff(
                    forecast,
                    axis=1,
                ) < 0
            )
        )

        task_results.append({
            "task_id": task_id,
            "pair_id": row["pair_id"],
            "model": model,
            "target_name": row["target_name"],
            "scenario": row["scenario"].lower(),
            "configuration": row["configuration"],
            "context_length": len(target),
            "prediction_length": H,
            "n_covariates": int(
                row["n_covariates"]
            ),
            "event_length": int(
                row["event_length"]
            ),
            "n_events": int(
                row["n_events"]
            ),
            "regime": row["regime"],
            "wql": scores["wql"],
            "wape": scores["wape"],
            "naive_wql": naive_scores["wql"],
            "naive_wape": naive_scores["wape"],
            "inference_seconds": (
                inference_times[model]
            ),
            "quantile_crossings": crossings,
        })


    if (
        index % 1000 == 0
        or index == len(rows)
    ):

        print(
            f"Completed: {index}/{len(rows)}",
            flush=True,
        )


# Validate completeness

evaluated_tasks = (
    len(rows) - len(excluded_tasks)
)

assert evaluated_tasks > 0

assert len(task_results) == (
    evaluated_tasks * 4
)

print("\nEvaluated tasks:", evaluated_tasks)
print("Excluded tasks:", len(excluded_tasks))
print("Task/model results:", len(task_results))


# Save individual task metrics

write_csv(
    OUTPUT_DIR / "task_metrics.csv",
    task_results,
)

write_csv(
    OUTPUT_DIR / "excluded_tasks.csv",
    excluded_tasks,
    fieldnames=[
        "task_id",
        "reason",
    ],
)


# Aggregate metrics

def aggregate_results(
    records,
    group_fields,
):

    groups = defaultdict(list)

    for record in records:

        key = tuple(
            record[field]
            for field in group_fields
        ) + (record["model"],)

        groups[key].append(record)

    aggregated = []

    for key, group in sorted(
        groups.items()
    ):

        result = dict(
            zip(
                group_fields + ["model"],
                key,
            )
        )

        wql_values = [
            row["wql"]
            for row in group
        ]

        wape_values = [
            row["wape"]
            for row in group
        ]

        naive_wql = [
            row["naive_wql"]
            for row in group
        ]

        naive_wape = [
            row["naive_wape"]
            for row in group
        ]

        times = [
            row["inference_seconds"]
            for row in group
            if row["inference_seconds"] != ""
        ]

        result.update({
            "n_tasks": len(group),

            "mean_wql": float(
                np.mean(wql_values)
            ),

            "mean_wape": float(
                np.mean(wape_values)
            ),

            "skill_wql": skill_score(
                wql_values,
                naive_wql,
            ),

            "skill_wape": skill_score(
                wape_values,
                naive_wape,
            ),

            "skill_wql_pct": 100 * skill_score(
                wql_values,
                naive_wql,
            ),

            "skill_wape_pct": 100 * skill_score(
                wape_values,
                naive_wape,
            ),

            "mean_inference_seconds": (
                float(np.mean(times))
                if times
                else ""
            ),

            "total_quantile_crossings": sum(
                row["quantile_crossings"]
                for row in group
            ),

            "tasks_with_crossings": sum(
                row["quantile_crossings"] > 0
                for row in group
            ),
        })

        aggregated.append(result)

    return aggregated


# Generate all tables

AGGREGATIONS = {
    "overall_metrics.csv": [],

    "scenario_metrics.csv": [
        "scenario",
    ],

    "covariate_metrics.csv": [
        "scenario",
        "n_covariates",
    ],

    "configuration_metrics.csv": [
        "scenario",
        "configuration",
    ],

    "event_length_metrics.csv": [
        "scenario",
        "event_length",
    ],

    "history_events_metrics.csv": [
        "scenario",
        "n_events",
    ],

    "regime_metrics.csv": [
        "scenario",
        "regime",
    ],

    "target_metrics.csv": [
        "scenario",
        "target_name",
    ],
}


for filename, group_fields in (
    AGGREGATIONS.items()
):

    aggregated = aggregate_results(
        task_results,
        group_fields,
    )

    write_csv(
        OUTPUT_DIR / filename,
        aggregated,
    )

    print(
        f"Saved {filename}: "
        f"{len(aggregated)} rows"
    )


# Print overall results

overall = aggregate_results(
    task_results,
    [],
)

print("\nOverall results:\n")

print(
    f"{'Model':<12}"
    f"{'Tasks':>8}"
    f"{'wQL skill':>14}"
    f"{'WAPE skill':>14}"
)

for row in sorted(
    overall,
    key=lambda item: item["skill_wql"],
    reverse=True,
):

    print(
        f"{row['model']:<12}"
        f"{row['n_tasks']:>8}"
        f"{row['skill_wql_pct']:>13.2f}%"
        f"{row['skill_wape_pct']:>13.2f}%"
    )

    if row["model"] == "naive":

        assert np.isclose(
            row["skill_wql"],
            0.0,
        )

        assert np.isclose(
            row["skill_wape"],
            0.0,
        )


# Print results by scenario

scenario_results = aggregate_results(
    task_results,
    ["scenario"],
)

print("\nReplay vs Novel:\n")

print(
    f"{'Scenario':<10}"
    f"{'Model':<12}"
    f"{'Tasks':>8}"
    f"{'wQL skill':>14}"
    f"{'WAPE skill':>14}"
)

for row in scenario_results:

    print(
        f"{row['scenario']:<10}"
        f"{row['model']:<12}"
        f"{row['n_tasks']:>8}"
        f"{row['skill_wql_pct']:>13.2f}%"
        f"{row['skill_wape_pct']:>13.2f}%"
    )


elapsed = perf_counter() - start

print(f"\nEvaluation time: {elapsed:.3f} s")

print("Results saved to:", OUTPUT_DIR)

print("\nNet1 evaluation PASSED.")