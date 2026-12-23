"""Generate network-aware semi-synthetic Replay/Novel task pairs.

Uses the validated Net1 event profiles, layouts, ratio equations and seed.
The catalog-wide random draws are prepared once per target and reused.
"""
from dataclasses import dataclass

import numpy as np

from .events import HISTORY_FACTORS, apply_event, encode_covariates
from .layout import MAX_EVENTS, build_layout
from .tasks import stable_seed
from .wdn_relationships import select_covariates, apply_relationships


@dataclass(frozen=True)
class PreparedTarget:
    network: str
    target_name: str
    baseline: np.ndarray
    covariates: dict
    covariate_names: tuple
    history_peaks: np.ndarray
    novel_offsets: np.ndarray
    root_seed: int
    actual_seed: int


def prepare_target(network, target_name, baseline, covariates, seed=42):
    if network not in ("Net1", "Net3", "Net6"):
        raise ValueError(f"Unknown network: {network}")

    baseline = np.array(baseline, dtype=np.float64, copy=True)
    if baseline.ndim != 1 or not np.isfinite(baseline).all():
        raise ValueError(f"Invalid annual baseline for {target_name}")

    # The legacy catalog selection is nested in K.
    names = tuple(select_covariates(target_name, 5, covariates))
    all_names = list(covariates)
    indices = [all_names.index(name) for name in names]

    actual_seed = stable_seed(seed, target_name)
    rng = np.random.default_rng(actual_seed)

    # Keep the original shapes and order of RNG draws. Changing the number of
    # columns here would change the legacy sequence and break reproducibility.
    all_peaks = rng.choice(HISTORY_FACTORS, size=(MAX_EVENTS, len(all_names)))
    offsets = rng.uniform(5.0, 12.0, size=len(all_names))

    # Retain only the five relevant columns, not the entire network-wide draws.
    peaks = np.array(all_peaks[:, indices], copy=True)
    selected_offsets = np.array(offsets[indices], copy=True)
    for array in (baseline, peaks, selected_offsets):
        array.setflags(write=False)

    return PreparedTarget(
        network, target_name, baseline, covariates, names,
        peaks, selected_offsets, seed, actual_seed
    )


def make_pair_id(network, target_name, configuration, K, event_length, regime, seed):
    legacy_id = (
        f"{target_name}_{configuration}_K{K}_L{event_length}_{regime}_S{seed}"
    )
    # Net1 IDs are identical to the already-existing dataset.
    return legacy_id if network == "Net1" else f"{network}_{legacy_id}"


def generate_pair(prepared, configuration, K, event_length, regime, baseline_start=0):
    if not 1 <= K <= 5:
        raise ValueError("K must be between 1 and 5")

    layout = build_layout(configuration, event_length, regime)
    T = layout["context_length"]
    H = layout["prediction_length"]
    E = layout["n_events"]

    if baseline_start < 0 or baseline_start + T + H > len(prepared.baseline):
        raise ValueError("Insufficient baseline window")

    window = prepared.baseline[baseline_start:baseline_start + T + H]
    baseline_history = window[:T]
    baseline_future = window[T:]
    names = list(prepared.covariate_names[:K])

    # The same most recent event factors are reused across configurations.
    history_peaks = prepared.history_peaks[-E:, :K]
    novel_offsets = prepared.novel_offsets[:K]

    factor_history = np.ones((K, T), dtype=np.float64)
    history_events = []
    for i, event in enumerate(layout["history_events"]):
        apply_event(
            factor_history, event["start"], event_length,
            history_peaks[i], names, prepared.covariates,
        )
        history_events.append({**event, "peak_factors": history_peaks[i].tolist()})

    target_history = apply_relationships(
        baseline_history, prepared.target_name, names,
        factor_history, prepared.covariates,
    )
    covariates_history, encodings = encode_covariates(
        factor_history, names, prepared.covariates
    )

    replay_peaks = history_peaks[-1].copy()
    novel_peaks = history_peaks.max(axis=0) + novel_offsets
    pair_id = make_pair_id(
        prepared.network, prepared.target_name, configuration, K,
        event_length, regime, prepared.root_seed,
    )

    tasks = {}
    for scenario, peaks in (("replay", replay_peaks), ("novel", novel_peaks)):
        factor_future = np.ones((K, H), dtype=np.float64)
        apply_event(
            factor_future, layout["future_start"], layout["future_event_length"],
            peaks, names, prepared.covariates,
        )
        target_future = apply_relationships(
            baseline_future, prepared.target_name, names,
            factor_future, prepared.covariates,
        )
        covariates_future, _ = encode_covariates(
            factor_future, names, prepared.covariates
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
            "network": prepared.network,
            "target_name": prepared.target_name,
            "scenario": scenario,
            "n_covariates": K,
            "covariate_names": names,
            "covariate_encodings": encodings,
            "primary_covariate": names[0],
            "secondary_covariates": names[1:],
            "baseline_start": baseline_start,
            "root_seed": prepared.root_seed,
            "actual_seed": prepared.actual_seed,
            "history_events": history_events,
            "future_event": {
                "start": layout["future_start"],
                "end": layout["future_end"],
                "peak_factors": peaks.tolist(),
            },
            "replay_reference_event": E - 1 if scenario == "replay" else None,
        }
        tasks[scenario] = {"arrays": arrays, "metadata": metadata}

    return tasks["replay"], tasks["novel"]


def validate_pair_structure(replay, novel):
    """Check all paired-input invariants independently of the 10% filter."""
    r, n = replay["metadata"], novel["metadata"]
    assert r["scenario"] == "replay" and n["scenario"] == "novel"
    for field in ("pair_id", "network", "target_name", "covariate_names",
                  "context_length", "prediction_length", "n_covariates",
                  "history_events", "baseline_start", "actual_seed"):
        assert r[field] == n[field], f"Pair metadata mismatch: {field}"

    T, H, K = r["context_length"], r["prediction_length"], r["n_covariates"]
    shapes = {
        "target_history": (T,), "target_future": (H,),
        "covariates_history": (K, T), "covariates_future": (K, H),
        "factors_history": (K, T), "factors_future": (K, H),
        "baseline_history": (T,), "baseline_future": (H,),
    }

    for task in (replay, novel):
        for name, shape in shapes.items():
            array = task["arrays"][name]
            assert array.shape == shape, (name, array.shape, shape)
            assert np.isfinite(array).all(), name
        assert np.all(task["arrays"]["factors_history"] >= 1)
        assert np.all(task["arrays"]["factors_future"] >= 1)

    for name in (
        "target_history", "covariates_history", "factors_history",
        "baseline_history", "baseline_future",
    ):
        np.testing.assert_array_equal(replay["arrays"][name], novel["arrays"][name])

    history_peaks = np.asarray([event["peak_factors"] for event in r["history_events"]])
    replay_peaks = np.asarray(r["future_event"]["peak_factors"])
    novel_peaks = np.asarray(n["future_event"]["peak_factors"])
    np.testing.assert_array_equal(replay_peaks, history_peaks[-1])
    offsets = novel_peaks - history_peaks.max(axis=0)
    assert np.all(offsets >= 5.0 - 1e-12)
    assert np.all(offsets <= 12.0 + 1e-12)
    assert r["future_event"]["start"] == n["future_event"]["start"]
    assert r["future_event"]["end"] == n["future_event"]["end"]
