import csv
import os
import sys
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


OUTPUT_DIR = (
    ROOT
    / "results"
    / "predictions"
    / "full"
    / "naive"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

rows = read_manifest(ROOT)

print("Dataset tasks:", len(rows))

results = []

pairs = {}

start = perf_counter()


for index, row in enumerate(rows, start=1):

    target, _, z_future = load_task_inputs(
        ROOT,
        row,
    )

    H = z_future.shape[-1]

    forecast = predict_naive(
        target,
        H,
    )

    assert forecast.shape == (H, 9)
    assert np.isfinite(forecast).all()
    assert np.all(forecast == target[-1])

    assert np.all(
        np.diff(forecast, axis=1) == 0
    )

    pair_id = row["pair_id"]

    scenario = row["scenario"].lower()

    pair = pairs.setdefault(
        pair_id,
        {},
    )

    assert scenario not in pair

    pair[scenario] = (
        H,
        float(target[-1]),
    )

    results.append({
        "task_id": row["task_id"],
        "pair_id": pair_id,
        "target_name": row["target_name"],
        "scenario": row["scenario"],
        "configuration": row["configuration"],
        "prediction_length": H,
        "naive_value": float(target[-1]),
    })

    if index % 1000 == 0:

        print(
            f"Completed: {index}/{len(rows)}",
            flush=True,
        )


# Validate Replay/Novel forecasts

for pair_id, pair in pairs.items():

    assert set(pair) == {
        "replay",
        "novel",
    }, pair_id

    assert (
        pair["replay"] == pair["novel"]
    ), pair_id


# Save all predictions

output_file = OUTPUT_DIR / "summary.csv"

temporary_file = OUTPUT_DIR / "summary.tmp"

with temporary_file.open(
    "w",
    newline="",
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(
            results[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(results)

os.replace(
    temporary_file,
    output_file,
)

elapsed = perf_counter() - start

print("\nNaive baseline summary")

print("Completed tasks:", len(results))
print("Verified pairs:", len(pairs))
print("Quantile crossings: 0")

print(f"Elapsed time: {elapsed:.3f} s")

print("Results saved to:", output_file)

print("\nNaive baseline generation PASSED.")