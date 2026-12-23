import sys
import json
import hashlib
import argparse

from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.generator.tasks import generate_pair
from src.generator.layout import (
    CONFIGURATIONS,
    EVENT_LENGTHS,
    build_layout,
)
from src.generator.validation import verify_pair


BASELINE_DIR = ROOT / "data" / "baseline"

DATASET_DIR = ROOT / "data" / "tasks" / "full"

ACCEPTED_DIR = DATASET_DIR / "accepted"
AUDIT_DIR = DATASET_DIR / "audit"

OUTPUT_DIR = ROOT / "results" / "net1"

for directory in [
    ACCEPTED_DIR,
    AUDIT_DIR,
    OUTPUT_DIR,
]:

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


SEED = 42

REGIMES = ["few", "many"]

COVARIATE_COUNTS = [1, 2, 3, 4, 5]


# --------------------------------------------------
# 1. Command-line options
# --------------------------------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit-pairs",
    type=int,
    default=None,
    help="Maximum number of new pairs to process",
)

args = parser.parse_args()

if args.limit_pairs is not None and args.limit_pairs < 1:
    raise ValueError("Invalid pair limit")


# --------------------------------------------------
# 2. Reproducibility fingerprint
# --------------------------------------------------

def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def write_json_atomic(path, data):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open("w") as file:

        json.dump(data, file, indent=2)

    temporary.replace(path)


fingerprint_files = [
    BASELINE_DIR / "net1_baseline.npz",
    BASELINE_DIR / "net1_covariates.json",
    ROOT / "src/generator/events.py",
    ROOT / "src/generator/layout.py",
    ROOT / "src/generator/tasks.py",
    ROOT / "src/generator/relationships.py",
    ROOT / "src/generator/validation.py",
    Path(__file__).resolve(),
]

fingerprint = {
    str(path.relative_to(ROOT)): sha256(path)
    for path in fingerprint_files
}

dataset_metadata = {
    "network": "Net1",
    "seed": SEED,
    "expected_pairs": 7400,
    "expected_candidate_tasks": 14800,
    "fingerprint": fingerprint,
}

metadata_file = DATASET_DIR / "dataset_metadata.json"

if metadata_file.exists():

    with metadata_file.open() as file:

        previous_metadata = json.load(file)

    if previous_metadata != dataset_metadata:

        raise RuntimeError(
            "Dataset configuration changed. "
            "Use a new dataset directory."
        )

else:

    write_json_atomic(
        metadata_file,
        dataset_metadata,
    )


# --------------------------------------------------
# 3. Load baseline
# --------------------------------------------------

with np.load(
    BASELINE_DIR / "net1_baseline.npz",
    allow_pickle=False,
) as file:

    values = file["values"]
    targets = file["target_names"].tolist()


with (BASELINE_DIR / "net1_covariates.json").open() as file:

    covariates = json.load(file)


assert len(targets) == 37

target_indices = {
    name: i
    for i, name in enumerate(targets)
}


# --------------------------------------------------
# 4. Define experimental grid
# --------------------------------------------------

grid = list(product(
    targets,
    COVARIATE_COUNTS,
    CONFIGURATIONS,
    EVENT_LENGTHS,
    REGIMES,
))

assert len(grid) == 7400


# --------------------------------------------------
# 5. Save accepted task
# --------------------------------------------------

def save_task(task, audit_file, verification):

    metadata = task["metadata"]

    task_id = metadata["task_id"]

    data_file = ACCEPTED_DIR / f"{task_id}.npz"

    info_file = ACCEPTED_DIR / f"{task_id}.json"

    temporary = data_file.with_suffix(".npz.tmp")

    with temporary.open("wb") as file:

        np.savez_compressed(
            file,
            **task["arrays"],
        )

    temporary.replace(data_file)

    metadata = {
        **metadata,
        "minimum_effect": verification["minimum_effect"],
        "verification_file": str(
            audit_file.relative_to(ROOT)
        ),
    }

    write_json_atomic(
        info_file,
        metadata,
    )

    return {
        "task_id": task_id,
        "pair_id": metadata["pair_id"],
        "target_name": metadata["target_name"],
        "scenario": metadata["scenario"],
        "configuration": metadata["configuration"],
        "context_length": metadata["context_length"],
        "prediction_length": metadata["prediction_length"],
        "n_covariates": metadata["n_covariates"],
        "event_length": metadata["event_length"],
        "regime": metadata["regime"],
        "n_events": metadata["n_events"],
        "factor_encoded": any(
            x["encoding"] == "factor"
            for x in metadata["covariate_encodings"]
        ),
        "minimum_effect": verification["minimum_effect"],
        "data_file": str(data_file.relative_to(ROOT)),
        "metadata_file": str(info_file.relative_to(ROOT)),
    }


# --------------------------------------------------
# 6. Generate and verify all candidate pairs
# --------------------------------------------------

processed_new = 0
skipped = 0

start_time = perf_counter()

print("Candidate pairs:", len(grid), flush=True)

for target, K, config, length, regime in grid:

    pair_id = (
        f"{target}_{config}"
        f"_K{K}_L{length}_{regime}"
        f"_S{SEED}"
    )

    audit_file = AUDIT_DIR / f"{pair_id}.json"

    # Existing audit record means the pair has
    # completed generation and verification.
    if audit_file.exists():

        skipped += 1
        continue

    if (
        args.limit_pairs is not None
        and processed_new >= args.limit_pairs
    ):

        break

    baseline = values[:, target_indices[target]]

    replay, novel = generate_pair(
        baseline=baseline,
        target_name=target,
        covariates=covariates,
        configuration=config,
        K=K,
        event_length=length,
        regime=regime,
        seed=SEED,
    )

    verification = verify_pair(
        replay,
        novel,
    )

    assert verification["pair_id"] == pair_id

    # Identify configurations where few and many
    # have the same number of historical events.
    few_layout = build_layout(
        config, length, "few"
    )

    many_layout = build_layout(
        config, length, "many"
    )

    duplicate_regime = (
        regime == "many"
        and few_layout["n_events"]
        == many_layout["n_events"]
    )

    task_rows = []

    if verification["accepted"]:

        for task in [replay, novel]:

            row = save_task(
                task,
                audit_file,
                verification,
            )

            row["duplicate_regime"] = duplicate_regime

            task_rows.append(row)

    # The audit is written last, allowing safe restart.
    audit = {
        "pair_id": pair_id,
        "target_name": target,
        "configuration": config,
        "n_covariates": K,
        "event_length": length,
        "regime": regime,
        "duplicate_regime": duplicate_regime,
        "verification": verification,
        "accepted_tasks": task_rows,
    }

    write_json_atomic(
        audit_file,
        audit,
    )

    processed_new += 1

    if processed_new % 100 == 0:

        completed = len(
            list(AUDIT_DIR.glob("*.json"))
        )

        print(
            f"Completed: {completed}/{len(grid)} pairs",
            flush=True,
        )


# --------------------------------------------------
# 7. Build dataset manifests from completed audits
# --------------------------------------------------

pair_rows = []
task_rows = []

for path in sorted(AUDIT_DIR.glob("*.json")):

    with path.open() as file:

        audit = json.load(file)

    verification = audit["verification"]

    pair_rows.append({
        "pair_id": audit["pair_id"],
        "target_name": audit["target_name"],
        "configuration": audit["configuration"],
        "n_covariates": audit["n_covariates"],
        "event_length": audit["event_length"],
        "regime": audit["regime"],
        "duplicate_regime": audit["duplicate_regime"],
        "accepted": verification["accepted"],
        "minimum_effect": verification["minimum_effect"],
        "failed_events": verification["failed_events"],
    })

    for row in audit["accepted_tasks"]:

        if not (ROOT / row["data_file"]).is_file():

            raise RuntimeError(
                f"Missing task: {row['task_id']}"
            )

        if not (ROOT / row["metadata_file"]).is_file():

            raise RuntimeError(
                f"Missing metadata: {row['task_id']}"
            )

        task_rows.append(row)


pairs_df = pd.DataFrame(pair_rows)
tasks_df = pd.DataFrame(task_rows)

pairs_df.to_csv(
    DATASET_DIR / "pairs.csv",
    index=False,
)

tasks_df.to_csv(
    DATASET_DIR / "tasks.csv",
    index=False,
)


# --------------------------------------------------
# 8. Aggregate generation statistics
# --------------------------------------------------

accepted_pairs = int(pairs_df["accepted"].sum())

rejected_pairs = len(pairs_df) - accepted_pairs

accepted_tasks = len(tasks_df)

assert accepted_tasks == accepted_pairs * 2

summary = {
    "expected_pairs": len(grid),
    "processed_pairs": len(pairs_df),
    "accepted_pairs": accepted_pairs,
    "rejected_pairs": rejected_pairs,
    "accepted_tasks": accepted_tasks,
    "rejected_tasks": rejected_pairs * 2,
    "acceptance_rate": accepted_pairs / len(pairs_df),
    "new_pairs": processed_new,
    "skipped_pairs": skipped,
    "complete": len(pairs_df) == len(grid),
}

write_json_atomic(
    OUTPUT_DIR / "net1_dataset_summary.json",
    summary,
)


target_summary = pairs_df.groupby(
    "target_name"
)["accepted"].agg(
    total_pairs="count",
    accepted_pairs="sum",
)

target_summary["rejected_pairs"] = (
    target_summary["total_pairs"]
    - target_summary["accepted_pairs"]
)

target_summary["accepted_tasks"] = (
    2 * target_summary["accepted_pairs"]
)

target_summary["acceptance_rate"] = (
    target_summary["accepted_pairs"]
    / target_summary["total_pairs"]
)

target_summary.to_csv(
    OUTPUT_DIR / "net1_dataset_summary_by_target.csv"
)


elapsed = perf_counter() - start_time

print("\nGeneration summary:")

print(json.dumps(summary, indent=2))

print("\nResults by target:")

print(target_summary.round(4).to_string())

print(f"\nElapsed time: {elapsed:.2f} s")

if summary["complete"]:

    print("\nFull dataset generation PASSED.")

else:

    print("\nPartial generation PASSED.")
    print("Rerun without --limit-pairs to continue.")