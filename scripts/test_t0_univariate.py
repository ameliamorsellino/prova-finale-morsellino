
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from t0 import T0Forecaster


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "checkpoints" / "t0-gamma"
OUTPUT_DIR = ROOT / "results" / "smoke_tests"

CONTEXT_LENGTH = 512
PREDICTION_LENGTH = 64
QUANTILES = [i / 10 for i in range(1, 10)]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Generate synthetic time series
t = np.arange(CONTEXT_LENGTH + PREDICTION_LENGTH)

series = (
    50 + 10 * np.sin(2 * np.pi * t / 64)
).astype(np.float32)

# Split historical data and ground truth
history = series[:CONTEXT_LENGTH]
ground_truth = series[CONTEXT_LENGTH:]

context = torch.from_numpy(history).unsqueeze(0)

# Load the local pretrained model
print("Loading t0-gamma...", flush=True)

start = perf_counter()

model = T0Forecaster.from_pretrained(
    str(MODEL_DIR)
).to("cpu").float().eval()

loading_time = perf_counter() - start

print(f"Loading time: {loading_time:.3f} s")
print("Device:", next(model.parameters()).device)
print("CPU threads:", torch.get_num_threads())
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("Input shape:", tuple(context.shape))

# Zero-shot inference
print("Running inference...", flush=True)

start = perf_counter()

with torch.inference_mode():
    forecast = model.predict(
        context,
        horizon=PREDICTION_LENGTH,
        quantile_levels=QUANTILES,
    )

inference_time = perf_counter() - start

predictions = forecast.quantiles.detach().cpu().float().numpy()[0]

# Validate predictions
assert predictions.shape == (64, 9)
assert np.isfinite(predictions).all()

median = predictions[:, 4]
lower = predictions[:, 0]
upper = predictions[:, 8]

mae = np.mean(np.abs(ground_truth - median))

print("Output shape:", predictions.shape)
print(f"Inference time: {inference_time:.3f} s")
print(f"MAE: {mae:.4f}")

# Save predictions
np.save(
    OUTPUT_DIR / "t0_univariate_predictions.npy",
    predictions,
)

# Plot
future_t = t[CONTEXT_LENGTH:]

plt.figure(figsize=(13, 5))

plt.plot(
    t[:CONTEXT_LENGTH],
    history,
    label="History",
    color="steelblue",
)

plt.plot(
    future_t,
    ground_truth,
    label="Ground truth",
    color="black",
    linestyle="--",
)

plt.plot(
    future_t,
    median,
    label="Median forecast",
    color="darkorange",
)

plt.fill_between(
    future_t,
    lower,
    upper,
    alpha=0.25,
    color="darkorange",
    label="80% prediction interval",
)

plt.axvline(
    CONTEXT_LENGTH - 1,
    color="gray",
    linestyle=":",
)

plt.title("t0-gamma - Univariate zero-shot forecasting")
plt.xlabel("Timestep")
plt.ylabel("Target")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "t0_univariate.png",
    dpi=150,
)

plt.close()

print("Univariate test PASSED.")
