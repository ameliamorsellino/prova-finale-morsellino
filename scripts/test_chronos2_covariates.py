
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from chronos import Chronos2Pipeline


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "checkpoints" / "chronos-2"
OUTPUT_DIR = ROOT / "results" / "smoke_tests"

T = 512
H = 64
QUANTILES = [i / 10 for i in range(1, 10)]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Generate the same baseline used for t0-gamma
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

# Load Chronos-2
print("Loading Chronos-2...", flush=True)

pipeline = Chronos2Pipeline.from_pretrained(
    str(MODEL_DIR),
    device_map="cpu",
    local_files_only=True,
)

pipeline.model.float().eval()

scenarios = {
    "Replay": 2.0,
    "Novel": 5.0,
}

results = {}

for scenario, future_value in scenarios.items():

    print(f"\nScenario: {scenario}", flush=True)

    z_future = np.full(
        H,
        future_value,
        dtype=np.float32,
    )

    # Chronos-2 input format
    inputs = [
        {
            "target": history,
            "past_covariates": {
                "z": z_history,
            },
            "future_covariates": {
                "z": z_future,
            },
        }
    ]

    # Ground truth, not passed to Chronos-2
    ground_truth = (
        baseline[T:] + 10 * (z_future - 1)
    )

    start = perf_counter()

    with torch.inference_mode():
        quantiles, _ = pipeline.predict_quantiles(
            inputs,
            prediction_length=H,
            quantile_levels=QUANTILES,
            context_length=T,
            batch_size=2,
        )

    elapsed = perf_counter() - start

    predictions = (
        quantiles[0][0].detach()
        .cpu().float().numpy()
    )

    assert predictions.shape == (H, 9)
    assert np.isfinite(predictions).all()

    median = predictions[:, 4]

    mae = np.mean(np.abs(ground_truth - median))

    wape = (
        np.sum(np.abs(ground_truth - median))
        / np.sum(np.abs(ground_truth))
    )

    print("Target shape:", history.shape)
    print("Past covariate shape:", z_history.shape)
    print("Future covariate shape:", z_future.shape)
    print("Output shape:", predictions.shape)
    print(f"Inference time: {elapsed:.3f} s")
    print(f"True mean: {ground_truth.mean():.4f}")
    print(f"Predicted mean: {median.mean():.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"WAPE: {100 * wape:.4f}%")

    results[scenario] = {
        "predictions": predictions,
        "ground_truth": ground_truth,
        "covariate": np.concatenate(
            [z_history, z_future]
        ),
    }

    np.save(
        OUTPUT_DIR / f"chronos2_{scenario.lower()}_predictions.npy",
        predictions,
    )

# Compare intervention effects
replay = results["Replay"]["predictions"][:, 4]
novel = results["Novel"]["predictions"][:, 4]

predicted_effect = np.mean(novel - replay)

print("\nExpected mean difference: 30.0")
print(f"Predicted mean difference: {predicted_effect:.4f}")

# Plot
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

fig.suptitle("Chronos-2 - Replay vs Novel forecasting")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "chronos2_covariates.png",
    dpi=150,
)

plt.close()

print("\nCovariate inference test PASSED.")
