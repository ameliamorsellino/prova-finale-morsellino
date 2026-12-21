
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

T = 512
H = 64
QUANTILES = [i / 10 for i in range(1, 10)]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Generate baseline time series
t = np.arange(T + H)

baseline = (
    50 + 5 * np.sin(2 * np.pi * t / 64)
).astype(np.float32)

# Historical covariate
z_history = np.ones(T, dtype=np.float32)

z_history[128:192] = 2.0
z_history[256:320] = 3.0
z_history[384:448] = 2.0

# Historical target
history = baseline[:T] + 10 * (z_history - 1)

context = torch.from_numpy(history).unsqueeze(0)

# Load pretrained model
print("Loading t0-gamma...", flush=True)

model = T0Forecaster.from_pretrained(
    str(MODEL_DIR)
).to("cpu").float().eval()

scenarios = {
    "Replay": 2.0,
    "Novel": 5.0,
}

results = {}

for scenario, future_value in scenarios.items():

    print(f"\nScenario: {scenario}", flush=True)

    # Known future covariate
    z_future = np.full(
        H,
        future_value,
        dtype=np.float32,
    )

    z_full = np.concatenate(
        [z_history, z_future]
    )

    # Shape: batch, covariates, context + horizon
    covariates = torch.from_numpy(
        z_full
    ).reshape(1, 1, -1)

    # Ground truth, not provided to the model
    ground_truth = (
        baseline[T:] + 10 * (z_future - 1)
    )

    start = perf_counter()

    with torch.inference_mode():
        forecast = model.predict(
            context,
            horizon=H,
            quantile_levels=QUANTILES,
            future_covariates=covariates,
        )

    elapsed = perf_counter() - start

    predictions = (
        forecast.quantiles.detach()
        .cpu().float().numpy()[0]
    )

    # Validate predictions
    assert predictions.shape == (H, 9)
    assert np.isfinite(predictions).all()

    median = predictions[:, 4]

    mae = np.mean(np.abs(ground_truth - median))

    wape = (
        np.sum(np.abs(ground_truth - median))
        / np.sum(np.abs(ground_truth))
    )

    print("Input shape:", tuple(context.shape))
    print("Covariate shape:", tuple(covariates.shape))
    print("Output shape:", predictions.shape)
    print(f"Inference time: {elapsed:.3f} s")
    print(f"True mean: {ground_truth.mean():.4f}")
    print(f"Predicted mean: {median.mean():.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"WAPE: {100 * wape:.4f}%")

    results[scenario] = {
        "predictions": predictions,
        "ground_truth": ground_truth,
        "covariate": z_full,
    }

    np.save(
        OUTPUT_DIR / f"t0_{scenario.lower()}_predictions.npy",
        predictions,
    )

# Compare predicted intervention effects
replay = results["Replay"]["predictions"][:, 4]
novel = results["Novel"]["predictions"][:, 4]

predicted_effect = np.mean(novel - replay)

print("\nExpected mean difference: 30.0")
print(f"Predicted mean difference: {predicted_effect:.4f}")

# Create plots
fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=(13, 8),
    sharex=True,
    gridspec_kw={"height_ratios": [1, 2]},
)

colors = {
    "Replay": "seagreen",
    "Novel": "darkorange",
}

ax1.step(
    t[:T],
    z_history,
    where="post",
    color="steelblue",
    label="Historical covariate",
)

ax2.plot(
    t[:T],
    history,
    color="steelblue",
    label="Historical target",
)

for scenario, result in results.items():

    color = colors[scenario]
    predictions = result["predictions"]

    ax1.step(
        t[T-1:],
        result["covariate"][T-1:],
        where="post",
        color=color,
        label=f"{scenario} covariate",
    )

    ax2.plot(
        t[T:],
        result["ground_truth"],
        color=color,
        linestyle="--",
        label=f"{scenario} ground truth",
    )

    ax2.plot(
        t[T:],
        predictions[:, 4],
        color=color,
        label=f"{scenario} forecast",
    )

    ax2.fill_between(
        t[T:],
        predictions[:, 0],
        predictions[:, 8],
        color=color,
        alpha=0.15,
    )

for ax in (ax1, ax2):
    ax.axvline(T - 0.5, color="gray", linestyle=":")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.15)

ax1.set_ylabel("Covariate")
ax2.set_ylabel("Target")
ax2.set_xlabel("Timestep")

fig.suptitle("t0-gamma - Replay vs Novel forecasting")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "t0_covariates.png",
    dpi=150,
)

plt.close()

print("\nCovariate inference test PASSED.")

