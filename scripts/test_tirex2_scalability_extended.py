import csv
import resource
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from tirex2 import TimeseriesType, load_model


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "checkpoints" / "tirex-2"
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

torch.set_num_threads(14)

print("Loading TiRex-2...", flush=True)

model = load_model(
    MODEL_DIR,
    device="cpu",
    compile=False,
)

backbone = model.model
backbone.float().eval()

# Preserve native checkpoint configuration
native_context = backbone.context_len
native_future = backbone.future_len

print("CPU threads:", torch.get_num_threads())
print("Native context:", native_context)
print("Native future:", native_future)
print("Patch size:", backbone.input_patch_size)

output_file = OUTPUT_DIR / "tirex2_scalability_extended.csv"

# Record actual input widths during warm-up
input_widths = []


def inspect_input(module, args):
    batch = args[0]
    input_widths.append(batch["x"].shape[-1])


try:

    with output_file.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "configuration",
                "context_length",
                "prediction_length",
                "n_covariates",
                "runtime_context_length",
                "runtime_future_length",
                "model_input_width",
                "mode",
                "median_inference_seconds",
                "peak_process_ram_gib",
            ],
        )

        writer.writeheader()

        for name, T, H in CONFIGURATIONS:

            # Extend configuration only when necessary
            backbone.context_len = max(native_context, T)
            backbone.future_len = max(native_future, H)

            mode = (
                "extended"
                if T > native_context or H > native_future
                else "native"
            )

            expected_width = (
                backbone.context_len + backbone.future_len
            )

            assert backbone.future_len % backbone.input_patch_size == 0

            for K in COVARIATE_COUNTS:

                print(
                    f"\n{name} | T={T} | H={H} | K={K}",
                    flush=True,
                )

                print("Mode:", mode)
                print("Runtime context:", backbone.context_len)
                print("Runtime future:", backbone.future_len)

                rng = np.random.default_rng(42)

                t = np.arange(T + H)

                # Same synthetic covariates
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

                context = torch.from_numpy(
                    y[:T]
                ).reshape(1, T)

                covariates = torch.from_numpy(z)

                # TiRex-2 input format
                ts = TimeseriesType(
                    target=context,
                    past_covariates=None,
                    future_covariates=covariates,
                )

                durations = []

                # First execution is a warm-up
                for run in range(REPETITIONS + 1):

                    hook = None

                    if run == 0:
                        input_widths.clear()
                        hook = backbone.register_forward_pre_hook(
                            inspect_input
                        )

                    try:
                        start = perf_counter()

                        with torch.inference_mode():
                            forecast = model.forecast(
                                [ts],
                                prediction_length=H,
                                output_type="numpy",
                                batch_size=1,
                                pad_context=True,
                            )[0]

                        elapsed = perf_counter() - start

                    finally:
                        if hook is not None:
                            hook.remove()

                    # Verify output shape and numerical validity
                    assert forecast.shape == (
                        1, len(QUANTILES), H
                    ), f"Unexpected output shape: {forecast.shape}"

                    assert np.isfinite(forecast).all()

                    # Verify actual model input width
                    if run == 0:
                        assert input_widths

                        assert all(
                            width == expected_width
                            for width in input_widths
                        ), (
                            f"Unexpected input widths: {input_widths}, "
                            f"expected {expected_width}"
                        )

                        print(
                            "Model input widths:",
                            input_widths,
                        )

                    if run > 0:
                        durations.append(elapsed)

                    print(
                        f"Run {run}: {elapsed:.3f} s",
                        flush=True,
                    )

                median_time = median(durations)

                # Linux cumulative maximum RSS in KiB
                peak_ram = (
                    resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss / 1024**2
                )

                print(
                    f"Median inference: {median_time:.3f} s"
                )

                print(
                    f"Peak process RAM: {peak_ram:.2f} GiB"
                )

                writer.writerow({
                    "configuration": name,
                    "context_length": T,
                    "prediction_length": H,
                    "n_covariates": K,
                    "runtime_context_length": backbone.context_len,
                    "runtime_future_length": backbone.future_len,
                    "model_input_width": input_widths[0],
                    "mode": mode,
                    "median_inference_seconds": round(median_time, 4),
                    "peak_process_ram_gib": round(peak_ram, 4),
                })

                file.flush()

finally:

    # Restore native configuration without modifying checkpoint files
    backbone.context_len = native_context
    backbone.future_len = native_future

    print("\nOriginal configuration restored.")

print("Results saved to:", output_file)
print("\nExtended scalability test PASSED.")