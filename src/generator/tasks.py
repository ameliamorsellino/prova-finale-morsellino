import hashlib

import numpy as np

from .events import (
    HISTORY_FACTORS,
    apply_event,
    encode_covariates,
)

from .layout import (
    build_layout,
    MAX_EVENTS,
)

from .relationships import (
    get_primary_relationship,
    apply_relationships,
)


def select_covariates(
    target_name,
    K,
    covariates,
):

    if not 1 <= K <= 5:
        raise ValueError("K must be between 1 and 5")

    primary = get_primary_relationship(
        target_name
    ).covariate

    if primary not in covariates:
        raise ValueError("Primary covariate not found")

    remaining = [
        name for name in covariates
        if name != primary
    ]

    # Prioritize nonzero physical base values.
    remaining.sort(
        key=lambda name:
        covariates[name]["base_value"] == 0
    )

    return [
        primary,
        *remaining[:K - 1],
    ]


def stable_seed(root_seed, target_name):

    key = f"{root_seed}:{target_name}"

    digest = hashlib.sha256(
        key.encode("utf-8")
    ).digest()

    return int.from_bytes(
        digest[:8],
        byteorder="little",
    )


def generate_pair(
    baseline,
    target_name,
    covariates,
    configuration,
    K,
    event_length,
    regime,
    seed=42,
    baseline_start=0,
):

    # --------------------------------------------------
    # 1. Build temporal layout
    # --------------------------------------------------

    layout = build_layout(
        configuration,
        event_length,
        regime,
    )

    T = layout["context_length"]
    H = layout["prediction_length"]
    E = layout["n_events"]

    baseline = np.asarray(
        baseline,
        dtype=np.float64,
    )

    if baseline_start < 0:
        raise ValueError("Invalid baseline start")

    if baseline_start + T + H > len(baseline):
        raise ValueError("Insufficient baseline length")

    window = baseline[
        baseline_start:baseline_start + T + H
    ]

    baseline_history = window[:T]
    baseline_future = window[T:]


    # --------------------------------------------------
    # 2. Select covariates
    # --------------------------------------------------

    names = select_covariates(
        target_name,
        K,
        covariates,
    )

    all_names = list(covariates)

    columns = [
        all_names.index(name)
        for name in names
    ]


    # --------------------------------------------------
    # 3. Reproducible event factors
    # --------------------------------------------------

    actual_seed = stable_seed(
        seed,
        target_name,
    )

    rng = np.random.default_rng(actual_seed)

    all_history_peaks = rng.choice(
        HISTORY_FACTORS,
        size=(MAX_EVENTS, len(all_names)),
    )

    all_novel_offsets = rng.uniform(
        5.0,
        12.0,
        size=len(all_names),
    )

    # Use the same most recent event factors
    # across different configurations.
    history_peaks = all_history_peaks[
        -E:, columns
    ]

    novel_offsets = all_novel_offsets[columns]


    # --------------------------------------------------
    # 4. Generate shared history
    # --------------------------------------------------

    factor_history = np.ones(
        (K, T),
        dtype=np.float64,
    )

    history_events = []

    for i, event in enumerate(
        layout["history_events"]
    ):

        start = event["start"]

        apply_event(
            factor_history,
            start,
            event_length,
            history_peaks[i],
            names,
            covariates,
        )

        history_events.append({
            **event,
            "peak_factors": history_peaks[i].tolist(),
        })

    target_history = apply_relationships(
        baseline_history,
        target_name,
        names,
        factor_history,
    )

    covariates_history, encodings = encode_covariates(
        factor_history,
        names,
        covariates,
    )


    # --------------------------------------------------
    # 5. Build Replay and Novel factors
    # --------------------------------------------------

    replay_peaks = history_peaks[-1].copy()

    novel_peaks = (
        history_peaks.max(axis=0)
        + novel_offsets
    )

    pair_id = (
        f"{target_name}_{configuration}"
        f"_K{K}_L{event_length}_{regime}"
        f"_S{seed}"
    )

    tasks = {}


    # --------------------------------------------------
    # 6. Generate each future
    # --------------------------------------------------

    for scenario, peaks in [
        ("replay", replay_peaks),
        ("novel", novel_peaks),
    ]:

        factor_future = np.ones(
            (K, H),
            dtype=np.float64,
        )

        apply_event(
            factor_future,
            layout["future_start"],
            layout["future_event_length"],
            peaks,
            names,
            covariates,
        )

        target_future = apply_relationships(
            baseline_future,
            target_name,
            names,
            factor_future,
        )

        covariates_future, _ = encode_covariates(
            factor_future,
            names,
            covariates,
        )

        arrays = {
            "target_history": target_history.copy(),
            "target_future": target_future,
            "covariates_history": covariates_history.copy(),
            "covariates_future": covariates_future,
            "factors_history": factor_history.copy(),
            "factors_future": factor_future,
            "baseline_history": baseline_history.copy(),
            "baseline_future": baseline_future.copy(),
        }

        metadata = {
            **layout,
            "task_id": f"{pair_id}_{scenario}",
            "pair_id": pair_id,
            "network": "Net1",
            "target_name": target_name,
            "scenario": scenario,
            "n_covariates": K,
            "covariate_names": names,
            "covariate_encodings": encodings,
            "primary_covariate": names[0],
            "secondary_covariates": names[1:],
            "baseline_start": baseline_start,
            "root_seed": seed,
            "actual_seed": actual_seed,
            "history_events": history_events,
            "future_event": {
                "start": layout["future_start"],
                "end": layout["future_end"],
                "peak_factors": peaks.tolist(),
            },
            "replay_reference_event": (
                E - 1 if scenario == "replay" else None
            ),
        }

        tasks[scenario] = {
            "arrays": arrays,
            "metadata": metadata,
        }

    return tasks["replay"], tasks["novel"]