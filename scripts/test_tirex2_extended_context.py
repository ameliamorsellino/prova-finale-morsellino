
from pathlib import Path
import time

import numpy as np
import torch

from tirex2 import TimeseriesType, load_model


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "checkpoints" / "tirex-2"

torch.set_num_threads(14)

print("Loading TiRex-2...")

model = load_model(
    MODEL_DIR,
    device="cpu",
    compile=False,
)

backbone = model.model
backbone.float().eval()

native_context = backbone.context_len
native_future = backbone.future_len

print("Native context length:", native_context)
print("Native future length:", native_future)
print("Patch size:", backbone.input_patch_size)

# Record the actual input width reaching the model.
input_widths = []


def inspect_input(module, args):
    batch = args[0]
    input_widths.append(batch["x"].shape[-1])


hook = backbone.register_forward_pre_hook(inspect_input)


def run_test(name, T, H, extended=False):
    print(f"\n{name} | T={T} | H={H}")

    if extended:
        backbone.context_len = T
        backbone.future_len = H
    else:
        backbone.context_len = native_context
        backbone.future_len = native_future

    print("Configured context:", backbone.context_len)
    print("Configured future:", backbone.future_len)

    # Synthetic target and known-future covariate.
    t = torch.arange(T + H, dtype=torch.float32)

    z = ((t // 64) % 3) + 1
    z[T:] = 5

    y = (
        50
        + 5 * torch.sin(2 * torch.pi * t / 64)
        + 10 * (z - 1)
    )

    ts = TimeseriesType(
        target=y[:T].unsqueeze(0),
        past_covariates=None,
        future_covariates=z.unsqueeze(0),
    )

    input_widths.clear()

    start = time.perf_counter()

    forecast = model.forecast(
        [ts],
        prediction_length=H,
        output_type="numpy",
        batch_size=1,
    )[0]

    elapsed = time.perf_counter() - start

    print("Model input widths:", input_widths)
    print("Output shape:", forecast.shape)
    print(f"Inference time: {elapsed:.3f} s")
    print("Finite predictions:", np.isfinite(forecast).all())

    assert np.isfinite(forecast).all()

    if extended:
        assert forecast.shape == (1, 9, H)
        assert input_widths
        assert all(w == T + H for w in input_widths)

        median = forecast[0, 4, :]
        truth = y[T:T + H].numpy()

        mae = np.mean(np.abs(median - truth))
        wape = (
            np.sum(np.abs(median - truth))
            / np.sum(np.abs(truth))
        ) * 100

        print(f"MAE: {mae:.4f}")
        print(f"WAPE: {wape:.4f}%")
        print("Extended test PASSED.")


try:
    run_test("C3 Native", 4096, 384)

    run_test("C3 Extended", 4096, 384, extended=True)

    run_test("C4 Extended", 8192, 512, extended=True)

finally:
    backbone.context_len = native_context
    backbone.future_len = native_future
    hook.remove()

print("\nOriginal configuration restored.")
print("All extended tests PASSED.")
