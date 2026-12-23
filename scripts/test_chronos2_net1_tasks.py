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

from src.models.chronos2_adapter import Chronos2Adapter


MODEL_DIR = ROOT / "checkpoints" / "chronos-2"

OUTPUT_DIR = (
    ROOT
    / "results"
    / "predictions"
    / "pilot"
    / "chronos2"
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

print("\nLoading Chronos-2...", flush=True)

start = perf_counter()

adapter = Chronos2Adapter(
    MODEL_DIR,
    n_threads=14,
)

loading_time = perf_counter() - start

model = adapter.model

print(f"Loading time: {loading_time:.3f} s")
print("CPU threads:", torch.get_num_threads())

print("\nModel configuration:")
print(model.chronos_config)

native_context = int(
    model.chronos_config.context_length
)

print("\nNative context:", native_context)

print("\nForward signature:")
print(inspect.signature(model.forward))


# Diagnostic variables

current_target = None
current_covariates = None

diagnostics = []


# Inspect actual model inputs

def inspect_model_input(module, args, kwargs):

    bound = inspect.signature(
        module.forward
    ).bind_partial(*args, **kwargs)

    context = bound.arguments.get("context")

    if context is None:
        raise RuntimeError(
            "Cannot inspect Chronos-2 context"
        )

    values = (
        context.detach()
        .cpu()
        .numpy()
    )

    T = len(current_target)

    # Respect the internal context limit
    effective_values = values[
        ..., -native_context:
    ]

    full_history_found = False

    if effective_values.shape[-1] >= T:

        full_history_found = any(
            np.array_equal(
                observed_row[-T:],
                current_target,
            )
            for observed_row in effective_values
        )

    full_covariate_history_found = False

    if effective_values.shape[-1] >= T:

        full_covariate_history_found = all(
            any(
                np.array_equal(
                    observed_row[-T:],
                    covariate,
                )
                for observed_row in effective_values
            )
            for covariate in current_covariates
        )

    future_covariates = bound.arguments.get(
        "future_covariates"
    )

    future_shape = (
        tuple(future_covariates.shape)
        if future_covariates is not None
        else None
    )

    diagnostics.append({
        "context_shape": tuple(values.shape),
        "effective_context_shape": tuple(
            effective_values.shape
        ),
        "future_covariates_shape": future_shape,
        "full_history_found": full_history_found,
        "full_covariate_history_found": (
            full_covariate_history_found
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

        assert T <= native_context, (
            f"Context {T} exceeds native "
            f"context {native_context}"
        )

        current_target = target
        current_covariates = z_past

        diagnostics.clear()

        print(f"\n{task_id}", flush=True)

        print(
            f"T={T} | H={H} | K={K}",
            flush=True,
        )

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
            "inference_seconds": round(elapsed, 6),
            "full_history_found": full_history_found,
            "full_covariate_history_found": (
                full_covariates_found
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


verified = sum(
    result["full_history_found"]
    for result in results
)

verified_covariates = sum(
    result["full_covariate_history_found"]
    for result in results
)

print("\nPilot forecasts:", len(results))

print(
    f"Raw history verified: "
    f"{verified} / {len(results)}"
)

print(
    f"Covariate history verified: "
    f"{verified_covariates} / {len(results)}"
)

print("Results saved to:", OUTPUT_DIR)

print("\nChronos-2 pilot inference PASSED.")