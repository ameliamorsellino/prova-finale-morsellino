
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from tirex2 import TimeseriesType, load_model


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "checkpoints" / "tirex-2"
OUTPUT_DIR = ROOT / "results" / "smoke_tests"

T = 512
H = 64
QUANTILES = [i / 10 for i in range(1, 10)]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Generate the same synthetic series
t = np.arange(T + H)

series = (
    50 + 10 * np.sin(2 * np.pi * t / 64)
).astype(np.float32)

history = series[:T]
ground_truth = series[T:]

context = torch.from_numpy(history).reshape(1, T)

# Prepare TiRex-2 input
ts = TimeseriesType(
    target=context,
    past_covariates=None,
    future_covariates=None,
)

# Load local pretrained model
print("Loading TiRex-2...", flush=True)

start = perf_counter()

model = load_model(
    MODEL_DIR,
    device="cpu",
    compile=False,
)

model.model.float().eval()

loading_time = perf_counter() - start

print(f"Loading time: {loading_time:.3f} s")
print("Device:", next(model.parameters()).device)
print("Dtype:", next(model.parameters()).dtype)
print("CPU threads:", torch.get_num_threads())

print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)

print("Input shape:", tuple(context.shape))

# Verify native quantile levels
model_quantiles = [
    round(float(q), 6)
    for q in model.quantiles
]

print("Quantiles:", model_quantiles)

assert np.allclose(model_quantiles, QUANTILES)

# Zero-shot inference
print("Running inference...", flush=True)

start = perf_counter()

with torch.inference_mode():
    forecast = model.forecast(
        [ts],
        prediction_length=H,
        output_type="numpy",
        batch_size=1,
    )[0]

inference_time = perf_counter() - start

print("Native output shape:", forecast.shape)

assert forecast.shape == (1, 9, H)

# Convert output to the standard (horizon, quantiles)
predictions = forecast[0].T

assert predictions.shape == (H, 9)
assert np.isfinite(predictions).all()

median = predictions[:, 4]
lower = predictions[:, 0]
upper = predictions[:, 8]

mae = np.mean(np.abs(ground_truth - median))

wape = (
    np.sum(np.abs(ground_truth - median))
    / np.sum(np.abs(ground_truth))
)

print("Output shape:", predictions.shape)
print(f"Inference time: {inference_time:.3f} s")
print(f"MAE: {mae:.4f}")
print(f"WAPE: {100 * wape:.4f}%")

# Save predictions
np.save(
    OUTPUT_DIR / "tirex2_univariate_predictions.npy",
    predictions,
)

# Plot
plt.figure(figsize=(13, 5))

plt.plot(
    t[:T],
    history,
    label="History",
    color="steelblue",
)

plt.plot(
    t[T:],
    ground_truth,
    label="Ground truth",
    color="black",
    linestyle="--",
)

plt.plot(
    t[T:],
    median,
    label="Median forecast",
    color="darkorange",
)

plt.fill_between(
    t[T:],
    lower,
    upper,
    alpha=0.25,
    color="darkorange",
    label="80% prediction interval",
)

plt.axvline(T - 1, color="gray", linestyle=":")

plt.title("TiRex-2 - Univariate zero-shot forecasting")
plt.xlabel("Timestep")
plt.ylabel("Target")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "tirex2_univariate.png",
    dpi=150,
)

plt.close()

print("Univariate test PASSED.")
