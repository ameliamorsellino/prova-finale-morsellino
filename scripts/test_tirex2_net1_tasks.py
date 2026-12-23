import csv
import inspect
import sys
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

from src.models.tirex2_adapter import TiRex2Adapter


MODEL_DIR = ROOT / "checkpoints" / "tirex-2"

OUTPUT_DIR = (
    ROOT
    / "results"
    / "predictions"
    / "pilot"
    / "tirex2"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# Load pilot tasks

rows = read_manifest(ROOT)

pilot_rows = select_pilot_tasks(rows)

print("Total dataset tasks:", len(rows))
print("Pilot tasks:", len(pilot_rows))

assert len(pilot_rows) == 14


# Load model

print("\nLoading TiRex-2...", flush=True)

start = perf_counter()

adapter = TiRex2Adapter(
    MODEL_DIR,
    n_threads=14,
)

loading_time = perf_counter() - start

model = adapter.model

print(f"Loading time: {loading_time:.3f} s")
print("CPU threads:", torch.get_num_threads())

print("Native context:", adapter.native_context)
print("Native future:", adapter.native_future)
print("Patch size:", adapter.patch_size)

print("\nForward signature:")
print(inspect.signature(model.forward))


# Diagnostic variables

current_target = None
current_z_past = None
current_z_future = None

diagnostics = []


# Inspect actual model input

def inspect_model_input(module, args, kwargs):

    batch = (
        args[0]
        if args
        else kwargs.get("batch")
    )

    if batch is None:
        raise RuntimeError(
            "Cannot inspect TiRex-2 batch"
        )

    values = (
        batch["x"]
        .detach()
        .cpu()
        .numpy()
    )

    T = len(current_target)
    H = current_z_future.shape[-1]

    runtime_context = int(
        module.context_len
    )

    runtime_future = int(
        module.future_len
    )

    # Actual boundary between history and future

    context_end = (
        values.shape[-1] - runtime_future
    )

    historical_values = values[
        ..., :context_end
    ]

    future_values = values[
        ..., context_end:context_end + H
    ]

    full_history_found = False

    full_covariate_history_found = False

    full_future_covariates_found = False

    if historical_values.shape[-1] >= T:

        full_history_found = any(
            np.array_equal(
                observed_row[-T:],
                current_target,
            )
            for observed_row in historical_values
        )

        full_covariate_history_found = all(
            any(
                np.array_equal(
                    observed_row[-T:],
                    covariate,
                )
                for observed_row in historical_values
            )
            for covariate in current_z_past
        )

        full_future_covariates_found = all(
            any(
                np.array_equal(
                    historical_values[i, -T:],
                    current_z_past[k],
                )
                and np.array_equal(
                    future_values[i],
                    current_z_future[k],
                )
                for i in range(values.shape[0])
            )
            for k in range(
                current_z_past.shape[0]
            )
        )

    diagnostics.append({
        "input_shape": tuple(values.shape),
        "runtime_context": runtime_context,
        "runtime_future": runtime_future,
        "context_slots": context_end,
        "full_history_found": (
            full_history_found
        ),
        "full_covariate_history_found": (
            full_covariate_history_found
        ),
        "full_future_covariates_found": (
            full_future_covariates_found
        ),
    })


handle = model.register_forward_pre_hook(
    inspect_model_input,
    with_kwargs=True,
)


# Pilot inference

results = []

try:

    for row in pilot_rows:

        task_id = row["task_id"]

        target, z_past, z_future = (
            load_task_inputs(ROOT, row)
        )

        T = target.shape[0]
        H = z_future.shape[-1]
        K = z_past.shape[0]

        runtime_context, runtime_future, mode = (
            adapter.runtime_configuration(T, H)
        )

        current_target = target

        current_z_past = z_past

        current_z_future = z_future

        diagnostics.clear()

        print(f"\n{task_id}", flush=True)

        print(
            f"T={T} | H={H} | K={K}",
            flush=True,
        )

        print("Mode:", mode)
        print("Runtime context:", runtime_context)
        print("Runtime future:", runtime_future)

        start = perf_counter()

        forecast = adapter.predict(
            target,
            z_past,
            z_future,
        )

        elapsed = perf_counter() - start

        assert forecast.shape == (H, 9)
        assert np.isfinite(forecast).all()

        full_history_found = any(
            item["full_history_found"]
            for item in diagnostics
        )

        full_covariates_found = any(
            item["full_covariate_history_found"]
            for item in diagnostics
        )

        full_future_found = any(
            item["full_future_covariates_found"]
            for item in diagnostics
        )

        crossings = int(
            np.sum(
                np.diff(forecast, axis=1) < 0
            )
        )

        print("Model diagnostic:", diagnostics)

        print(
            "Full raw history found:",
            full_history_found,
        )

        print(
            "Full covariate history found:",
            full_covariates_found,
        )

        print(
            "Full future covariates found:",
            full_future_found,
        )

        print("Forecast shape:", forecast.shape)

        print(
            f"Inference time: {elapsed:.3f} s"
        )

        print("Quantile crossings:", crossings)

        assert full_history_found, (
            f"Incomplete target history: {task_id}"
        )

        assert full_covariates_found, (
            f"Incomplete covariate history: {task_id}"
        )

        assert full_future_found, (
            f"Incomplete future covariates: {task_id}"
        )

        # Verify original configuration restored

        assert (
            model.context_len
            == adapter.native_context
        )

        assert (
            model.future_len
            == adapter.native_future
        )

        # Save predictions

        np.savez_compressed(
            OUTPUT_DIR / f"{task_id}.npz",
            forecast=forecast,
            quantiles=np.asarray(
                QUANTILES,
                dtype=np.float32,
            ),
        )

        results.append({
            "task_id": task_id,
            "context_length": T,
            "prediction_length": H,
            "n_covariates": K,
            "mode": mode,
            "runtime_context": runtime_context,
            "runtime_future": runtime_future,
            "inference_seconds": round(
                elapsed,
                6,
            ),
            "full_history_found": (
                full_history_found
            ),
            "full_covariate_history_found": (
                full_covariates_found
            ),
            "full_future_covariates_found": (
                full_future_found
            ),
            "quantile_crossings": crossings,
        })

finally:

    handle.remove()


# Save summary

summary_file = OUTPUT_DIR / "summary.csv"

with summary_file.open("w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys()),
    )

    writer.writeheader()
    writer.writerows(results)


# Final summary

verified_target = sum(
    result["full_history_found"]
    for result in results
)

verified_covariates = sum(
    result["full_covariate_history_found"]
    for result in results
)

verified_future = sum(
    result["full_future_covariates_found"]
    for result in results
)

native_tasks = sum(
    result["mode"] == "native"
    for result in results
)

extended_tasks = sum(
    result["mode"] == "extended"
    for result in results
)

total_crossings = sum(
    result["quantile_crossings"]
    for result in results
)

print("\nPilot forecasts:", len(results))

print("Native tasks:", native_tasks)
print("Extended tasks:", extended_tasks)

print(
    f"Raw history verified: "
    f"{verified_target} / {len(results)}"
)

print(
    f"Covariate history verified: "
    f"{verified_covariates} / {len(results)}"
)

print(
    f"Future covariates verified: "
    f"{verified_future} / {len(results)}"
)

print("Total quantile crossings:", total_crossings)

print("Original configuration restored.")

print("Results saved to:", OUTPUT_DIR)

print("\nTiRex-2 pilot inference PASSED.")