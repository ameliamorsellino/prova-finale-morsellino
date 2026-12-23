import numpy as np


MINIMUM_EFFECT = 0.10
NUMERICAL_TOLERANCE = 1e-12


def event_effect(baseline, modified):

    baseline = np.asarray(
        baseline,
        dtype=np.float64,
    )

    modified = np.asarray(
        modified,
        dtype=np.float64,
    )

    if baseline.shape != modified.shape:
        raise ValueError("Different array shapes")

    if baseline.size == 0:
        raise ValueError("Empty event")

    if not np.isfinite(baseline).all():
        raise ValueError("Invalid baseline")

    if not np.isfinite(modified).all():
        raise ValueError("Invalid modified target")

    denominator = np.sum(np.abs(baseline))

    if denominator == 0:

        # No meaningful relative effect can be computed.
        return None

    numerator = np.sum(
        np.abs(modified - baseline)
    )

    return float(numerator / denominator)


def verify_event(
    baseline,
    modified,
    start,
    end,
    threshold=MINIMUM_EFFECT,
):

    if not 0 <= start < end <= len(baseline):
        raise ValueError("Invalid event interval")

    effect = event_effect(
        baseline[start:end],
        modified[start:end],
    )

    if effect is None:

        passed = False
        reason = "zero_baseline"

    elif effect + NUMERICAL_TOLERANCE < threshold:

        passed = False
        reason = "effect_below_threshold"

    else:

        passed = True
        reason = None

    return {
        "start": int(start),
        "end": int(end),
        "effect": effect,
        "passed": passed,
        "reason": reason,
    }


def verify_pair(
    replay,
    novel,
    threshold=MINIMUM_EFFECT,
):

    r = replay["arrays"]
    n = novel["arrays"]

    r_meta = replay["metadata"]
    n_meta = novel["metadata"]

    assert r_meta["pair_id"] == n_meta["pair_id"]

    # Both tasks must share the same history.
    for key in [
        "target_history",
        "covariates_history",
        "baseline_history",
        "baseline_future",
    ]:

        np.testing.assert_array_equal(
            r[key],
            n[key],
        )

    checks = []

    # --------------------------------------------------
    # Historical events: only verify once
    # --------------------------------------------------

    for event_id, event in enumerate(
        r_meta["history_events"]
    ):

        result = verify_event(
            r["baseline_history"],
            r["target_history"],
            event["start"],
            event["end"],
            threshold,
        )

        checks.append({
            "event_type": "history",
            "event_id": event_id,
            **result,
        })

    # --------------------------------------------------
    # Replay future
    # --------------------------------------------------

    replay_event = r_meta["future_event"]

    result = verify_event(
        r["baseline_future"],
        r["target_future"],
        replay_event["start"],
        replay_event["end"],
        threshold,
    )

    checks.append({
        "event_type": "replay",
        "event_id": 0,
        **result,
    })

    # --------------------------------------------------
    # Novel future
    # --------------------------------------------------

    novel_event = n_meta["future_event"]

    result = verify_event(
        n["baseline_future"],
        n["target_future"],
        novel_event["start"],
        novel_event["end"],
        threshold,
    )

    checks.append({
        "event_type": "novel",
        "event_id": 0,
        **result,
    })

    # --------------------------------------------------
    # Final pair decision
    # --------------------------------------------------

    failures = [
        check for check in checks
        if not check["passed"]
    ]

    valid_effects = [
        check["effect"]
        for check in checks
        if check["effect"] is not None
    ]

    return {
        "pair_id": r_meta["pair_id"],
        "accepted": len(failures) == 0,
        "threshold": threshold,
        "minimum_effect": (
            min(valid_effects)
            if valid_effects else None
        ),
        "checked_events": len(checks),
        "failed_events": len(failures),
        "checks": checks,
    }
