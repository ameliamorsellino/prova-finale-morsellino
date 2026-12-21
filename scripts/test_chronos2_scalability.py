
import csv
import resource
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from chronos import Chronos2Pipeline


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "checkpoints" / "chronos-2"
OUTPUT_DIR = ROOT / "results" / "smoke_tests"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIGURATIONS = [
    ("C1", 1024, 128),
    ("C2", 2048, 256),
    ("C3", 4096, 384),
    ("C4", 8192, 512),
]

COVARIATE_COUNTS = [1, 5]
QUANTILES = [i / 10 for i in range(1, 10)]
REPETITIONS = 3

print("Loading Chronos-2...", flush=True)

pipeline = Chronos2Pipeline.from_pretrained(
    str(MODEL_DIR),
    device_map="cpu",
    local_files_only=True,
)

pipeline.model.float().eval()

print("CPU threads:", torch.get_num_threads())

output_file = OUTPUT_DIR / "chronos2_scalability.csv"

with output_file.open("w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "configuration",
            "context_length",
            "prediction_length",
            "n_covariates",
            "median_inference_seconds",
            "peak_process_ram_gib",
        ],
    )

    writer.writeheader()

    for name, T, H in CONFIGURATIONS:

        for K in COVARIATE_COUNTS:

            print(
                f"\n{name} | T={T} | H={H} | K={K}",
                flush=True,
            )

            rng = np.random.default_rng(42)

            t = np.arange(T + H)

            # Same synthetic covariates used for t0-gamma
            n_blocks = (T + H + 63) // 64

            blocks = rng.integers(
                1, 4,
                size=(K, n_blocks),
            )

            z = np.repeat(
                blocks, 64, axis=1
            )[:, :T + H].astype(np.float32)

            # Novel future covariates
            z[:, T:] = 5.0

            # Same synthetic target
            y = (
                50
                + 5 * np.sin(2 * np.pi * t / 64)
                + np.sum(10 * (z - 1), axis=0)
            ).astype(np.float32)

            # Prepare Chronos-2 inputs
            inputs = [
                {
                    "target": y[:T],
                    "past_covariates": {
                        f"covariate_{i}": z[i, :T]
                        for i in range(K)
                    },
                    "future_covariates": {
                        f"covariate_{i}": z[i, T:]
                        for i in range(K)
                    },
                }
            ]

            durations = []

            # First execution is a warm-up
            for run in range(REPETITIONS + 1):

                start = perf_counter()

                with torch.inference_mode():
                    quantiles, _ = pipeline.predict_quantiles(
                        inputs,
                        prediction_length=H,
                        quantile_levels=QUANTILES,
                        context_length=T,
                        batch_size=K + 1,
                    )

                elapsed = perf_counter() - start

                predictions = quantiles[0]

                assert predictions.shape == (1, H, 9)
                assert torch.isfinite(predictions).all()

                if run > 0:
                    durations.append(elapsed)

                print(
                    f"Run {run}: {elapsed:.3f} s",
                    flush=True,
                )

            median_time = median(durations)

            # Linux maximum RSS in KiB
            peak_ram = (
                resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss / 1024**2
            )

            print(f"Median inference: {median_time:.3f} s")
            print(f"Peak process RAM: {peak_ram:.2f} GiB")

            writer.writerow({
                "configuration": name,
                "context_length": T,
                "prediction_length": H,
                "n_covariates": K,
                "median_inference_seconds": round(median_time, 4),
                "peak_process_ram_gib": round(peak_ram, 4),
            })

            file.flush()

print("\nScalability test PASSED.")
