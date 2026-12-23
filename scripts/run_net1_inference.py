import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=["t0", "chronos2", "tirex2"],
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=14,
    )

    parser.add_argument(
        "--limit-tasks",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
    )

    return parser.parse_args()


args = parse_args()

assert args.threads > 0
assert args.progress_every > 0

if args.limit_tasks is not None:
    assert args.limit_tasks > 0


# Disable PyTorch compilation for TiRex-2

if args.model == "tirex2":

    os.environ["TORCH_COMPILE_DISABLE"] = "1"


import numpy as np
import torch

from src.models.common import (
    QUANTILES,
    read_manifest,
    load_task_inputs,
)


MODEL_DIRECTORIES = {
    "t0": "t0-gamma",
    "chronos2": "chronos-2",
    "tirex2": "tirex-2",
}

MODEL_DIR = (
    ROOT
    / "checkpoints"
    / MODEL_DIRECTORIES[args.model]
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "predictions"
    / "full"
    / args.model
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

MANIFEST_FILE = (
    ROOT
    / "data"
    / "tasks"
    / "full"
    / "tasks.csv"
)


# Reproducibility helpers

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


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


def save_json_atomic(path, data):

    temporary_path = path.with_suffix(
        ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    os.replace(
        temporary_path,
        path,
    )


# Load manifest

all_rows = read_manifest(ROOT)

task_ids = [
    row["task_id"]
    for row in all_rows
]

assert len(task_ids) == len(set(task_ids))

rows = (
    all_rows[:args.limit_tasks]
    if args.limit_tasks is not None
    else all_rows
)

assert len(rows) > 0

print("Model:", args.model)
print("Dataset tasks:", len(all_rows))
print("Selected tasks:", len(rows))
print("CPU threads:", args.threads)
print("Output directory:", OUTPUT_DIR)


# Store and verify run configuration

print("\nChecking experiment configuration...")

run_config = {
    "model": args.model,
    "python": sys.version,
    "torch": str(torch.__version__),
    "numpy": np.__version__,
    "threads": args.threads,
    "quantiles": list(QUANTILES),
    "manifest_sha256": sha256_file(
        MANIFEST_FILE
    ),
    "checkpoint_sha256": sha256_file(
        MODEL_DIR / "model.safetensors"
    ),
    "checkpoint_config_sha256": sha256_file(
        MODEL_DIR / "config.json"
    ),
    "adapter_sha256": sha256_file(
        ROOT
        / "src"
        / "models"
        / f"{args.model}_adapter.py"
    ),
    "common_sha256": sha256_file(
        ROOT
        / "src"
        / "models"
        / "common.py"
    ),
    "packages": sorted(
        subprocess.check_output(
            [
                sys.executable,
                "-m",
                "pip",
                "freeze",
            ],
            text=True,
        ).splitlines()
    ),
}

config_file = OUTPUT_DIR / "run_config.json"

if config_file.exists():

    previous_config = json.loads(
        config_file.read_text(
            encoding="utf-8"
        )
    )

    if previous_config != run_config:

        raise RuntimeError(
            "Experiment configuration changed. "
            "Cannot safely resume."
        )

else:

    if any(OUTPUT_DIR.glob("*.npz")):

        raise RuntimeError(
            "Predictions exist without "
            "experiment configuration."
        )

    save_json_atomic(
        config_file,
        run_config,
    )

print("Experiment configuration verified.")


# Load selected adapter

print("\nLoading model...", flush=True)

loading_start = perf_counter()

if args.model == "t0":

    from src.models.t0_adapter import T0Adapter

    adapter = T0Adapter(
        MODEL_DIR,
        n_threads=args.threads,
    )

elif args.model == "chronos2":

    from src.models.chronos2_adapter import (
        Chronos2Adapter,
    )

    adapter = Chronos2Adapter(
        MODEL_DIR,
        n_threads=args.threads,
    )

else:

    from src.models.tirex2_adapter import (
        TiRex2Adapter,
    )

    adapter = TiRex2Adapter(
        MODEL_DIR,
        n_threads=args.threads,
    )

loading_time = (
    perf_counter() - loading_start
)

print(f"Loading time: {loading_time:.3f} s")


# Prediction validation

def check_forecast(forecast, H):

    if forecast.shape != (
        H,
        len(QUANTILES),
    ):

        raise ValueError(
            f"Invalid forecast shape: "
            f"{forecast.shape}"
        )

    if not np.isfinite(forecast).all():

        raise ValueError(
            "Forecast contains NaN or Inf"
        )


def save_prediction(
    path,
    task_id,
    fingerprint,
    forecast,
    elapsed,
):

    temporary_path = path.with_suffix(
        ".tmp"
    )

    with temporary_path.open("wb") as file:

        np.savez_compressed(
            file,
            task_id=np.asarray(task_id),
            input_sha256=np.asarray(
                fingerprint
            ),
            forecast=forecast,
            quantiles=np.asarray(
                QUANTILES,
                dtype=np.float32,
            ),
            inference_seconds=np.asarray(
                elapsed,
                dtype=np.float64,
            ),
        )

    os.replace(
        temporary_path,
        path,
    )


def load_prediction(
    path,
    task_id,
    fingerprint,
    H,
):

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        if data["task_id"].item() != task_id:

            raise ValueError(
                f"Task ID mismatch: {path}"
            )

        if (
            data["input_sha256"].item()
            != fingerprint
        ):

            raise ValueError(
                f"Task input changed: {task_id}"
            )

        if not np.allclose(
            data["quantiles"],
            QUANTILES,
        ):

            raise ValueError(
                f"Quantile mismatch: {path}"
            )

        forecast = data["forecast"]

        elapsed = float(
            data["inference_seconds"].item()
        )

    check_forecast(forecast, H)

    return forecast, elapsed


def format_duration(seconds):

    seconds = int(seconds)

    hours, seconds = divmod(
        seconds,
        3600,
    )

    minutes, seconds = divmod(
        seconds,
        60,
    )

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds:02d}"
    )


# Inference

results = []

new_predictions = 0

skipped_predictions = 0

new_inference_seconds = 0.0

run_start = perf_counter()


try:

    for index, row in enumerate(
        rows,
        start=1,
    ):

        task_id = row["task_id"]

        target, z_past, z_future = (
            load_task_inputs(ROOT, row)
        )

        T = target.shape[0]
        H = z_future.shape[-1]
        K = z_past.shape[0]

        fingerprint = input_fingerprint(
            target,
            z_past,
            z_future,
        )

        prediction_file = (
            OUTPUT_DIR / f"{task_id}.npz"
        )

        mode = "native"

        tirex_context = ""
        tirex_future = ""

        if args.model == "tirex2":

            (
                tirex_context,
                tirex_future,
                mode,
            ) = adapter.runtime_configuration(
                T,
                H,
            )

        if args.model == "chronos2":

            native_context = int(
                adapter.model
                .chronos_config
                .context_length
            )

            if T > native_context:

                raise ValueError(
                    f"Context exceeds model limit: "
                    f"{task_id}"
                )

        # Resume previously saved inference

        if prediction_file.exists():

            forecast, elapsed = (
                load_prediction(
                    prediction_file,
                    task_id,
                    fingerprint,
                    H,
                )
            )

            skipped_predictions += 1

        else:

            start = perf_counter()

            forecast = adapter.predict(
                target,
                z_past,
                z_future,
            )

            elapsed = (
                perf_counter() - start
            )

            forecast = np.asarray(
                forecast,
                dtype=np.float32,
            )

            check_forecast(forecast, H)

            save_prediction(
                prediction_file,
                task_id,
                fingerprint,
                forecast,
                elapsed,
            )

            new_predictions += 1

            new_inference_seconds += elapsed

        # Preserve original quantiles

        crossings = int(
            np.sum(
                np.diff(
                    forecast,
                    axis=1,
                ) < 0
            )
        )

        results.append({
            "task_id": task_id,
            "model": args.model,
            "target_name": row["target_name"],
            "scenario": row["scenario"],
            "configuration": row["configuration"],
            "context_length": T,
            "prediction_length": H,
            "n_covariates": K,
            "mode": mode,
            "tirex_runtime_context": (
                tirex_context
            ),
            "tirex_runtime_future": (
                tirex_future
            ),
            "inference_seconds": round(
                elapsed,
                6,
            ),
            "quantile_crossings": crossings,
        })

        # Progress and estimated remaining time

        if (
            index % args.progress_every == 0
            or index == len(rows)
        ):

            percentage = (
                100 * index / len(rows)
            )

            remaining = len(rows) - index

            if new_predictions > 0:

                average_time = (
                    new_inference_seconds
                    / new_predictions
                )

                eta = format_duration(
                    remaining * average_time
                )

            else:

                eta = "estimating"

            print(
                f"Completed: {index}/{len(rows)} "
                f"({percentage:.2f}%) | "
                f"New: {new_predictions} | "
                f"Skipped: {skipped_predictions} | "
                f"ETA: {eta}",
                flush=True,
            )

except KeyboardInterrupt:

    print(
        "\nInference interrupted by user.",
        flush=True,
    )

    print(
        "Saved predictions can be resumed."
    )

finally:

    # Save summary, including partial executions

    if results:

        summary_name = (
            f"summary_limit_{args.limit_tasks}.csv"
            if args.limit_tasks is not None
            else "summary.csv"
        )

        summary_file = (
            OUTPUT_DIR / summary_name
        )

        temporary_summary = (
            summary_file.with_suffix(".tmp")
        )

        with temporary_summary.open(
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
            temporary_summary,
            summary_file,
        )

    total_elapsed = (
        perf_counter() - run_start
    )

    print("\nInference summary")
    print("Selected tasks:", len(rows))
    print("Completed tasks:", len(results))
    print("New predictions:", new_predictions)
    print("Skipped predictions:", skipped_predictions)

    print(
        "Wall time:",
        format_duration(total_elapsed),
    )

    print(
        "Total quantile crossings:",
        sum(
            row["quantile_crossings"]
            for row in results
        ),
    )

    print("Results saved to:", OUTPUT_DIR)

    if len(results) == len(rows):

        print("\nInference PASSED.")

    else:

        print("\nInference incomplete.")
        print("Rerun the same command to resume.")