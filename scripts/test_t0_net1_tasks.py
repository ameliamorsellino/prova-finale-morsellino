import sys
import csv
import inspect
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.models.common import (
    QUANTILES,
    read_manifest,
    select_pilot_tasks,
    load_task_inputs,
)

from src.models.t0_adapter import T0Adapter


MODEL_DIR = ROOT / "checkpoints" / "t0-gamma"

OUTPUT_DIR = (
    ROOT
    / "results"
    / "predictions"
    / "pilot"
    / "t0"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# --------------------------------------------------
# 1. Load model and task manifest
# --------------------------------------------------

rows = read_manifest(ROOT)

pilots = select_pilot_tasks(rows)

print("Total dataset tasks:", len(rows))
print("Pilot tasks:", len(pilots))

print("\nLoading t0-gamma...")

start = perf_counter()

adapter = T0Adapter(
    MODEL_DIR,
    n_threads=14,
)

model = adapter.model

print(f"Loading time: {perf_counter() - start:.3f} s")

print("CPU threads:", torch.get_num_threads())

print("Model configuration:")

print(model.config)

print("\nPredict step source:")

print(
    inspect.getsource(model._predict_step)
)


# --------------------------------------------------
# 2. Diagnostic hook
# --------------------------------------------------

current_target = None
diagnostics = []


def inspect_backbone_input(module, args):

    if not args:
        return

    model_input = args[0]

    values = getattr(
        model_input,
        "variates",
        None,
    )

    if values is None:

        diagnostics.append({
            "input_type": type(model_input).__name__,
            "shape": None,
            "full_history_found": False,
        })

        return

    if isinstance(values, torch.Tensor):

        values = (
            values.detach()
            .cpu()
            .numpy()
        )

    values = np.asarray(values)

    # Target rows are first in the t0 TimeSeries
    # constructed from the input arrays.
    target_row = values[0].reshape(-1)

    T = len(current_target)

    full_history_found = False

    candidates = np.flatnonzero(
        target_row == current_target[0]
    )

    for position in candidates:

        if position + T > len(target_row):
            continue

        if np.array_equal(
            target_row[position:position + T],
            current_target,
        ):

            full_history_found = True
            break

    diagnostics.append({
        "input_type": type(model_input).__name__,
        "shape": tuple(values.shape),
        "full_history_found": full_history_found,
    })


original_predict_step = model._predict_step


def traced_predict_step(window, horizon):

    inspect_backbone_input(None, (window,))

    diagnostics[-1]["window_seq_len"] = int(window.seq_len)

    diagnostics[-1]["internal_horizon"] = int(horizon)

    diagnostics[-1]["context_slots"] = (
        int(window.seq_len) - int(horizon)
    )

    return original_predict_step(window, horizon)


model._predict_step = traced_predict_step


# --------------------------------------------------
# 3. Run pilot inference
# --------------------------------------------------

measurements = []

try:

    for row in pilots:

        task_id = row["task_id"]

        target, z_past, z_future = load_task_inputs(
            ROOT,
            row,
        )

        current_target = target

        diagnostics.clear()

        T = len(target)
        H = z_future.shape[-1]
        K = z_past.shape[0]

        print(f"\n{task_id}")

        print(f"T={T} | H={H} | K={K}")

        start = perf_counter()

        forecast = adapter.predict(
            target,
            z_past,
            z_future,
        )

        elapsed = perf_counter() - start

        # Diagnostic evidence of full raw history.
        full_history_found = any(
            item["full_history_found"]
            for item in diagnostics
        )

        print("Backbone diagnostic:", diagnostics)

        print(
            "Full raw history found:",
            full_history_found,
        )

        print(
            "Forecast shape:",
            forecast.shape,
        )

        print(
            f"Inference time: {elapsed:.3f} s"
        )

        crossings = int(
            np.sum(
                np.diff(forecast, axis=1) < 0
            )
        )

        print(
            "Quantile crossings:",
            crossings,
        )

        np.savez_compressed(
            OUTPUT_DIR / f"{task_id}.npz",
            forecast=forecast,
            quantiles=np.array(QUANTILES),
        )

        measurements.append({
            "task_id": task_id,
            "context_length": T,
            "prediction_length": H,
            "n_covariates": K,
            "inference_seconds": elapsed,
            "full_history_found": full_history_found,
            "quantile_crossings": crossings,
        })

finally:
    model._predict_step = original_predict_step


# --------------------------------------------------
# 4. Save diagnostic results
# --------------------------------------------------

csv_file = OUTPUT_DIR / "pilot_inference.csv"

with csv_file.open("w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(
            measurements[0].keys()
        ),
    )

    writer.writeheader()

    writer.writerows(measurements)


verified = sum(
    row["full_history_found"]
    for row in measurements
)

print("\nPilot forecasts:", len(measurements))

print(
    "Raw history verified:",
    verified,
    "/",
    len(measurements),
)

print("Results saved to:", OUTPUT_DIR)

print("\nt0-gamma pilot inference PASSED.")

if verified != len(measurements):

    print(
        "WARNING: full history requires "
        "additional verification."
    )