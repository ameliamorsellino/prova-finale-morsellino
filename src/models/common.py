import csv
from pathlib import Path

import numpy as np


QUANTILES = [i / 10 for i in range(1, 10)]


PILOT_PAIRS = [
    "pressure_22_C1_K1_L64_few_S42",
    "pressure_22_C1_K3_L64_few_S42",
    "demand_9_C2_K1_L128_few_S42",
    "pressure_10_C1_K1_L64_few_S42",
    "velocity_112_C1_K3_L512_few_S42",
    "pressure_22_C3_K5_L64_few_S42",
    "flowrate_112_C4_K5_L64_many_S42",
]


def read_manifest(root):

    manifest = (
        root / "data" / "tasks" / "full" / "tasks.csv"
    )

    with manifest.open(newline="") as file:

        rows = list(csv.DictReader(file))

    task_ids = [
        row["task_id"]
        for row in rows
    ]

    assert len(task_ids) == len(set(task_ids))

    return rows


def select_pilot_tasks(rows):

    lookup = {
        row["task_id"]: row
        for row in rows
    }

    selected = []

    for pair_id in PILOT_PAIRS:

        for scenario in ["replay", "novel"]:

            task_id = f"{pair_id}_{scenario}"

            selected.append(lookup[task_id])

    return selected


def load_task_inputs(root, row):

    data_file = root / Path(row["data_file"])

    # Access only the three arrays required
    # for inference. Never load the future target.

    with np.load(
        data_file,
        allow_pickle=False,
    ) as file:

        target = file["target_history"].astype(
            np.float32
        )

        past_covariates = file[
            "covariates_history"
        ].astype(np.float32)

        future_covariates = file[
            "covariates_future"
        ].astype(np.float32)

    T = int(row["context_length"])
    H = int(row["prediction_length"])
    K = int(row["n_covariates"])

    assert target.shape == (T,)

    assert past_covariates.shape == (K, T)

    assert future_covariates.shape == (K, H)

    for array in [
        target,
        past_covariates,
        future_covariates,
    ]:

        assert np.isfinite(array).all()

    assert np.all(
        np.ptp(past_covariates, axis=1) > 0
    ), "Constant historical covariate detected"

    return (
        target,
        past_covariates,
        future_covariates,
    )


def validate_forecast(forecast, horizon):

    forecast = np.asarray(
        forecast,
        dtype=np.float32,
    )

    assert forecast.shape == (
        horizon,
        len(QUANTILES),
    )

    assert np.isfinite(forecast).all()

    return forecast