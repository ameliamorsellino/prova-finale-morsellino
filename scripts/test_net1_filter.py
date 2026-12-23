import sys
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.generator.validation import (
    event_effect,
    verify_event,
    verify_pair,
)


TASK_DIR = ROOT / "data" / "tasks" / "pilot"


# --------------------------------------------------
# 1. Analytical tests
# --------------------------------------------------

print("Testing verification formula...")

assert np.isclose(
    event_effect([100], [110]),
    0.10,
)

assert np.isclose(
    event_effect([100], [109]),
    0.09,
)

assert np.isclose(
    event_effect([-100], [-110]),
    0.10,
)

assert event_effect([0, 0], [0, 0]) is None

assert verify_event(
    np.array([100]),
    np.array([110]),
    0, 1,
)["passed"]

assert not verify_event(
    np.array([100]),
    np.array([109]),
    0, 1,
)["passed"]

print("Analytical tests PASSED.")


# --------------------------------------------------
# 2. Load a previously generated task
# --------------------------------------------------

def load_task(task_id):

    with (TASK_DIR / f"{task_id}.json").open() as file:

        metadata = json.load(file)

    with np.load(
        TASK_DIR / f"{task_id}.npz",
        allow_pickle=False,
    ) as file:

        arrays = {
            key: file[key]
            for key in file.files
        }

    return {
        "metadata": metadata,
        "arrays": arrays,
    }


# --------------------------------------------------
# 3. Verify all pilot pairs
# --------------------------------------------------

accepted = 0
rejected = 0

for file in sorted(TASK_DIR.glob("*_replay.json")):

    pair_id = file.stem.removesuffix("_replay")

    replay = load_task(f"{pair_id}_replay")
    novel = load_task(f"{pair_id}_novel")

    result = verify_pair(replay, novel)

    print(f"\n{pair_id}")

    for check in result["checks"]:

        effect = check["effect"]

        effect_str = (
            f"{effect * 100:.2f}%"
            if effect is not None
            else "undefined"
        )

        print(
            check["event_type"],
            check["event_id"],
            "| Effect:", effect_str,
            "| Passed:", check["passed"],
        )

    if result["accepted"]:

        accepted += 1
        print("Pair ACCEPTED")

    else:

        rejected += 1
        print("Pair REJECTED")


print("\nAccepted pairs:", accepted)
print("Rejected pairs:", rejected)
print("Accepted tasks:", accepted * 2)

assert accepted + rejected == 6

print("\nFilter test PASSED.")