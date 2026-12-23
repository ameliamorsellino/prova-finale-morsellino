import sys
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.generator.tasks import generate_pair


BASELINE_DIR = ROOT / "data" / "baseline"

TASK_DIR = ROOT / "data" / "tasks" / "pilot"

OUTPUT_DIR = ROOT / "results" / "net1"

TASK_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. Load baseline and covariates
# --------------------------------------------------

with np.load(
    BASELINE_DIR / "net1_baseline.npz",
    allow_pickle=False,
) as file:

    values = file["values"]
    target_names = file["target_names"].tolist()


with (BASELINE_DIR / "net1_covariates.json").open() as file:

    covariates = json.load(file)


# --------------------------------------------------
# 2. Pilot configurations
# --------------------------------------------------

PILOTS = [
    ("pressure_22", "C1", 1, 64, "few"),
    ("pressure_22", "C1", 3, 64, "few"),
    ("demand_9", "C2", 1, 128, "few"),
    ("pressure_10", "C1", 1, 64, "few"),
    ("velocity_112", "C1", 3, 512, "few"),
    ("flowrate_112", "C4", 5, 64, "many"),
]


# --------------------------------------------------
# 3. Validate a generated pair
# --------------------------------------------------

def validate_pair(replay, novel):

    r = replay["arrays"]
    n = novel["arrays"]

    metadata = replay["metadata"]

    T = metadata["context_length"]
    H = metadata["prediction_length"]
    K = metadata["n_covariates"]

    expected_shapes = {
        "target_history": (T,),
        "target_future": (H,),
        "covariates_history": (K, T),
        "covariates_future": (K, H),
        "factors_history": (K, T),
        "factors_future": (K, H),
        "baseline_history": (T,),
        "baseline_future": (H,),
    }

    for task in [r, n]:

        for key, shape in expected_shapes.items():

            assert task[key].shape == shape

            assert np.isfinite(task[key]).all()


    # Identical shared history
    for key in [
        "target_history",
        "covariates_history",
        "factors_history",
        "baseline_history",
        "baseline_future",
    ]:

        np.testing.assert_array_equal(
            r[key],
            n[key],
        )


    # Replay must reproduce a historical factor vector.
    replay_peaks = np.array(
        replay["metadata"]["future_event"]["peak_factors"]
    )

    historical_peaks = np.array([
        event["peak_factors"]
        for event in metadata["history_events"]
    ])

    assert np.any(
        np.all(
            historical_peaks == replay_peaks,
            axis=1,
        )
    )


    # Novel factors and encoded covariates must
    # exceed their historical maxima.
    assert np.all(
        n["factors_future"].max(axis=1)
        > n["factors_history"].max(axis=1)
    )

    assert np.all(
        n["covariates_future"].max(axis=1)
        > n["covariates_history"].max(axis=1)
    )


    # Outside the future event, target and covariates
    # must return to baseline conditions.
    for task in [replay, novel]:

        arrays = task["arrays"]

        event = task["metadata"]["future_event"]

        start = event["start"]
        end = event["end"]

        mask = np.ones(H, dtype=bool)

        mask[start:end] = False

        np.testing.assert_array_equal(
            arrays["target_future"][mask],
            arrays["baseline_future"][mask],
        )

        assert np.all(
            arrays["factors_future"][:, mask] == 1
        )


# --------------------------------------------------
# 4. Save generated task
# --------------------------------------------------

def save_task(task):

    task_id = task["metadata"]["task_id"]

    np.savez_compressed(
        TASK_DIR / f"{task_id}.npz",
        **task["arrays"],
    )

    with (TASK_DIR / f"{task_id}.json").open("w") as file:

        json.dump(
            task["metadata"],
            file,
            indent=4,
        )


# --------------------------------------------------
# 5. Plot representative Replay/Novel pair
# --------------------------------------------------

def plot_pair(replay, novel):

    r = replay["arrays"]
    n = novel["arrays"]

    metadata = replay["metadata"]

    T = metadata["context_length"]
    H = metadata["prediction_length"]

    history_t = np.arange(T)
    future_t = np.arange(T, T + H)

    fig, axes = plt.subplots(
        2, 1,
        figsize=(14, 8),
        sharex=True,
    )

    axes[0].step(
        history_t,
        r["factors_history"][0],
        where="post",
        label="Historical factor",
        color="steelblue",
    )

    axes[0].step(
        future_t,
        r["factors_future"][0],
        where="post",
        label="Replay factor",
        color="seagreen",
    )

    axes[0].step(
        future_t,
        n["factors_future"][0],
        where="post",
        label="Novel factor",
        color="darkorange",
    )

    axes[0].set_ylabel("Primary covariate factor")

    axes[1].plot(
        history_t,
        r["target_history"],
        label="Historical target",
        color="steelblue",
    )

    axes[1].plot(
        future_t,
        r["baseline_future"],
        label="Future baseline",
        color="gray",
        linestyle="--",
    )

    axes[1].plot(
        future_t,
        r["target_future"],
        label="Replay ground truth",
        color="seagreen",
    )

    axes[1].plot(
        future_t,
        n["target_future"],
        label="Novel ground truth",
        color="darkorange",
    )

    axes[1].set_ylabel("Target")
    axes[1].set_xlabel("Timestep")

    for ax in axes:

        ax.axvline(
            T,
            color="gray",
            linestyle=":",
        )

        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"Net1 - {metadata['target_name']} - "
        f"K={metadata['n_covariates']}"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "net1_replay_novel_pilot.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


# --------------------------------------------------
# 6. Generate pilot task pairs
# --------------------------------------------------

for i, pilot in enumerate(PILOTS):

    target, config, K, length, regime = pilot

    target_idx = target_names.index(target)

    baseline = values[:, target_idx]

    replay, novel = generate_pair(
        baseline=baseline,
        target_name=target,
        covariates=covariates,
        configuration=config,
        K=K,
        event_length=length,
        regime=regime,
        seed=42,
    )

    validate_pair(replay, novel)

    # Reproducibility check
    replay_check, novel_check = generate_pair(
        baseline=baseline,
        target_name=target,
        covariates=covariates,
        configuration=config,
        K=K,
        event_length=length,
        regime=regime,
        seed=42,
    )

    for task, repeated in [
        (replay, replay_check),
        (novel, novel_check),
    ]:

        assert task["metadata"] == repeated["metadata"]

        for key in task["arrays"]:

            np.testing.assert_array_equal(
                task["arrays"][key],
                repeated["arrays"][key],
            )

    save_task(replay)
    save_task(novel)

    metadata = replay["metadata"]

    print(f"\n{target} | {config} | K={K}")

    print("Nominal context:",
          metadata["nominal_context_length"])

    print("Actual context:",
          metadata["context_length"])

    print("Prediction length:",
          metadata["prediction_length"])

    print("History events:",
          metadata["n_events"])

    print("Historical covariates:",
          replay["arrays"]["covariates_history"].shape)

    print("Future covariates:",
          novel["arrays"]["covariates_future"].shape)

    print("Replay peak factors:",
          replay["metadata"]["future_event"]["peak_factors"])

    print("Novel peak factors:",
          novel["metadata"]["future_event"]["peak_factors"])

    print("Covariate encodings:",
          [x["encoding"] for x in metadata["covariate_encodings"]])

    print("Pair validation PASSED.")

    if i == 1:

        plot_pair(replay, novel)


print("\nGenerated pairs:", len(PILOTS))
print("Generated tasks:", 2 * len(PILOTS))

print("\nPilot task generation PASSED.")