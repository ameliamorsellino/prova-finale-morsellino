"""Resumable multi-network generation of paired WhatIf-style tasks.

Pilot and Reduced are small experimental grids. Full is explicitly guarded.
Original Net1 files and predictions are never modified.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generator.layout import CONFIGURATIONS, EVENT_LENGTHS, build_layout
from src.generator.validation import verify_pair, MINIMUM_EFFECT
from src.generator.wdn_relationships import get_primary_relationship
from src.generator.wdn_tasks import (
    prepare_target, generate_pair, make_pair_id, validate_pair_structure,
)


BUDGETS = {
    "pilot": {
        "configurations": ["C1", "C2"],
        "covariate_counts": [1, 3],
        "event_lengths": [64],
        "regimes": ["few", "many"],
        "expected_targets": 4,
    },
    "reduced": {
        "configurations": list(CONFIGURATIONS),
        "covariate_counts": [1, 3, 5],
        "event_lengths": [64, 256],
        "regimes": ["few", "many"],
        "expected_targets": 12,
    },
    "full": {
        "configurations": list(CONFIGURATIONS),
        "covariate_counts": [1, 2, 3, 4, 5],
        "event_lengths": list(EVENT_LENGTHS),
        "regimes": ["few", "many"],
        "expected_targets": None,
    },
}

TASK_FIELDS = [
    "network", "task_id", "pair_id", "target_name", "scenario", "configuration",
    "nominal_context_length", "context_length", "prediction_length",
    "n_covariates", "event_length", "regime", "n_events", "factor_encoded",
    "duplicate_regime", "minimum_effect", "data_file", "metadata_file",
]
PAIR_FIELDS = [
    "network", "pair_id", "target_name", "configuration", "n_covariates",
    "event_length", "regime", "duplicate_regime", "accepted",
    "minimum_effect", "failed_events",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_filename(name):
    if not name or Path(name).name != name or name in (".", "..") or "\\" in name:
        raise ValueError(f"Unsafe task or component ID: {name}")
    return name


def candidate_grid(budget):
    # Only the small per-target grid is materialized, including in Full mode.
    return list(product(
        budget["covariate_counts"], budget["configurations"],
        budget["event_lengths"], budget["regimes"],
    ))


def get_target_names(selection, network, mode, budget):
    df = pd.read_csv(
        selection, dtype={"network": str, "target_name": str},
        keep_default_na=False,
    )
    df = df[df["network"] == network]
    if len(df) == 0 or df["target_name"].duplicated().any():
        raise ValueError(f"{network}: invalid or empty target selection")
    if not df["eligible"].astype(str).str.lower().eq("true").all():
        raise ValueError("Selection contains ineligible target")
    if len(df) != budget["expected_targets"] and budget["expected_targets"] is not None:
        raise ValueError(f"{network}/{mode}: unexpected selected target count")
    return df.to_dict("records")


def load_inputs(root, network, mode, budget):
    baseline_dir = root / "data" / "baseline"
    source_dir = baseline_dir / "wdn_relationships"
    stem = network.lower()
    baseline_path = baseline_dir / f"{stem}_baseline.npz"
    cov_path = (
        baseline_dir / "net1_covariates.json"
        if network == "Net1" else source_dir / f"{stem}_covariates.json"
    )
    mapping_path = source_dir / f"{stem}_target_mapping.json"
    metadata_path = source_dir / f"{stem}_relationships_metadata.json"
    selection_path = baseline_dir / "target_selection" / f"targets_{mode}.csv"

    records = get_target_names(selection_path, network, mode, budget)
    with np.load(baseline_path, allow_pickle=False) as data:
        values = data["values"]
        times = data["time_s"]
        names = data["target_names"].astype(str).tolist()

    if not np.array_equal(times, np.arange(8761, dtype=np.int64) * 3600):
        raise ValueError("Unexpected baseline time grid")
    if values.shape != (8761, len(names)) or len(names) != len(set(names)):
        raise ValueError("Invalid baseline dimensions")

    covariates = read_json(cov_path)
    mapping = read_json(mapping_path)
    relationship_metadata = read_json(metadata_path)

    sources = [
        baseline_path, cov_path, mapping_path, metadata_path, selection_path,
        root / "src" / "generator" / "wdn_tasks.py",
        root / "src" / "generator" / "wdn_relationships.py",
        root / "src" / "generator" / "tasks.py",
        root / "src" / "generator" / "relationships.py",
        root / "src" / "generator" / "events.py",
        root / "src" / "generator" / "layout.py",
        root / "src" / "generator" / "validation.py",
        root / "scripts" / "generate_wdn_tasks.py",
    ]
    fingerprint = {str(path.relative_to(root)): sha256_file(path) for path in sources}
    if fingerprint[str(baseline_path.relative_to(root))] != relationship_metadata["baseline_sha256"]:
        raise ValueError("Baseline changed after relationship preparation")
    if fingerprint[str(mapping_path.relative_to(root))] != relationship_metadata["target_mapping_sha256"]:
        raise ValueError("Target mapping changed after relationship preparation")
    if network != "Net1" and fingerprint[str(cov_path.relative_to(root))] != relationship_metadata["covariates_sha256"]:
        raise ValueError("Covariate catalog changed after relationship preparation")

    for row in records:
        target = require_filename(row["target_name"])
        col = int(row["baseline_column"])
        if not 0 <= col < len(names) or names[col] != target:
            raise ValueError(f"Selection baseline column mismatch: {target}")
        if mapping.get(target) != asdict(get_primary_relationship(target, covariates)):
            raise ValueError(f"Prepared target mapping differs: {target}")
    return values, covariates, records, fingerprint


def save_task(root, accepted_dir, task, audit_path, verification, duplicate):
    metadata = dict(task["metadata"])
    task_id = require_filename(metadata["task_id"])
    data_path = accepted_dir / f"{task_id}.npz"
    meta_path = accepted_dir / f"{task_id}.json"
    temp = data_path.with_suffix(".npz.tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **task["arrays"])
    temp.replace(data_path)

    metadata.update(
        minimum_effect=verification["minimum_effect"],
        duplicate_regime=duplicate,
        verification_file=str(audit_path.relative_to(root)),
    )
    write_json_atomic(meta_path, metadata)
    return {
        "network": metadata["network"],
        "task_id": task_id,
        "pair_id": metadata["pair_id"],
        "target_name": metadata["target_name"],
        "scenario": metadata["scenario"],
        "configuration": metadata["configuration"],
        "nominal_context_length": metadata["nominal_context_length"],
        "context_length": metadata["context_length"],
        "prediction_length": metadata["prediction_length"],
        "n_covariates": metadata["n_covariates"],
        "event_length": metadata["event_length"],
        "regime": metadata["regime"],
        "n_events": metadata["n_events"],
        "factor_encoded": any(
            x["encoding"] == "factor" for x in metadata["covariate_encodings"]
        ),
        "duplicate_regime": duplicate,
        "minimum_effect": verification["minimum_effect"],
        "data_file": str(data_path.relative_to(root)),
        "metadata_file": str(meta_path.relative_to(root)),
    }


def rebuild_manifests(root, dataset, grid, records, network, seed):
    """Rebuild CSVs from committed audits without retaining all rows in RAM."""
    pairs_tmp = dataset / "pairs.csv.tmp"
    tasks_tmp = dataset / "tasks.csv.tmp"
    counters = Counter()
    by_target = []

    with pairs_tmp.open("w", newline="", encoding="utf-8") as pfile, \
         tasks_tmp.open("w", newline="", encoding="utf-8") as tfile:
        pw = csv.DictWriter(pfile, fieldnames=PAIR_FIELDS)
        tw = csv.DictWriter(tfile, fieldnames=TASK_FIELDS)
        pw.writeheader()
        tw.writeheader()

        for row in records:
            name = row["target_name"]
            folder = dataset / "audit" / name
            if not folder.is_dir():
                continue
            target_counts = Counter()
            allowed = {
                make_pair_id(network, name, config, K, length, regime, seed):
                (K, config, length, regime)
                for K, config, length, regime in grid
            }
            for path in sorted(folder.glob("*.json")):
                audit = read_json(path)
                pair_id = audit["pair_id"]
                if (
                    pair_id not in allowed or path.stem != pair_id
                    or audit["network"] != network or audit["target_name"] != name
                ):
                    raise ValueError(f"Unexpected audit record: {path}")
                if allowed[pair_id] != (
                    audit["n_covariates"], audit["configuration"],
                    audit["event_length"], audit["regime"]
                ):
                    raise ValueError(f"Audit grid mismatch: {path}")

                verification = audit["verification"]
                rows = audit["accepted_tasks"]
                accepted = bool(verification["accepted"])
                if verification["pair_id"] != pair_id or len(rows) != (2 if accepted else 0):
                    raise ValueError(f"Incomplete pair audit: {path}")
                if accepted and {r["scenario"] for r in rows} != {"replay", "novel"}:
                    raise ValueError(f"Missing Replay or Novel: {path}")

                pair_row = {k: audit[k] for k in PAIR_FIELDS[:8]}
                pair_row.update(
                    accepted=accepted,
                    minimum_effect=verification["minimum_effect"],
                    failed_events=verification["failed_events"],
                )
                pw.writerow(pair_row)

                for task_row in rows:
                    if (
                        task_row["pair_id"] != pair_id
                        or task_row["network"] != network
                        or task_row["task_id"] != f"{pair_id}_{task_row['scenario']}"
                    ):
                        raise ValueError(f"Invalid task row: {pair_id}")
                    for field in ("data_file", "metadata_file"):
                        task_path = (root / task_row[field]).resolve()
                        if not task_path.is_relative_to(dataset.resolve()) or not task_path.is_file():
                            raise RuntimeError(f"Missing or invalid task file: {task_path}")
                    tw.writerow(task_row)

                target_counts["processed"] += 1
                target_counts["accepted"] += int(accepted)
                target_counts["tasks"] += len(rows)

            if target_counts["processed"]:
                by_target.append({
                    "target_name": name,
                    "total_pairs": target_counts["processed"],
                    "accepted_pairs": target_counts["accepted"],
                    "rejected_pairs": target_counts["processed"] - target_counts["accepted"],
                    "accepted_tasks": target_counts["tasks"],
                    "acceptance_rate": target_counts["accepted"] / target_counts["processed"],
                })
                counters.update(target_counts)

    assert counters["tasks"] == 2 * counters["accepted"]
    pairs_tmp.replace(dataset / "pairs.csv")
    tasks_tmp.replace(dataset / "tasks.csv")
    return counters, by_target


def run_locked(root, args, dataset):
    budget = BUDGETS[args.mode]
    values, covariates, records, fingerprint = load_inputs(
        root, args.network, args.mode, budget
    )
    grid = candidate_grid(budget)
    total = len(records) * len(grid)

    experiment = {
        "network": args.network,
        "mode": args.mode,
        "seed": args.seed,
        "budget": budget,
        "expected_pairs": total,
        "expected_candidate_tasks": 2 * total,
        "selected_target_count": len(records),
        "minimum_effect": MINIMUM_EFFECT,
        "factor_rng": "legacy full-catalog draws cached per target",
        "numpy_version": np.__version__,
        "fingerprint": fingerprint,
    }
    meta_path = dataset / "dataset_metadata.json"
    if meta_path.exists():
        if read_json(meta_path) != experiment:
            raise RuntimeError("Dataset configuration changed; use a different experiment directory")
    else:
        write_json_atomic(meta_path, experiment)

    start = perf_counter()
    new = skipped = 0
    interrupted = False

    print(f"Network: {args.network} | Mode: {args.mode}")
    print(f"Targets: {len(records)} | Candidate pairs: {total}")
    print(f"Candidate tasks: {2 * total}")
    print("Output:", dataset, flush=True)

    try:
        for row in records:
            target = row["target_name"]
            prepared = None
            audit_dir = dataset / "audit" / target
            accepted_dir = dataset / "accepted" / target
            audit_dir.mkdir(parents=True, exist_ok=True)
            accepted_dir.mkdir(parents=True, exist_ok=True)

            for K, config, length, regime in grid:
                pair_id = require_filename(make_pair_id(
                    args.network, target, config, K, length, regime, args.seed
                ))
                audit_path = audit_dir / f"{pair_id}.json"
                if audit_path.is_file():
                    skipped += 1
                    continue
                if args.limit_pairs is not None and new >= args.limit_pairs:
                    break
                if prepared is None:
                    prepared = prepare_target(
                        args.network, target, values[:, int(row["baseline_column"])],
                        covariates, args.seed,
                    )

                replay, novel = generate_pair(prepared, config, K, length, regime)
                validate_pair_structure(replay, novel)
                verification = verify_pair(replay, novel)
                assert verification["pair_id"] == pair_id
                duplicate = (
                    regime == "many"
                    and build_layout(config, length, "few")["n_events"]
                    == build_layout(config, length, "many")["n_events"]
                )
                task_rows = []
                if verification["accepted"]:
                    for task in (replay, novel):
                        task_rows.append(save_task(
                            root, accepted_dir, task, audit_path,
                            verification, duplicate,
                        ))

                # Commit the audit last, so a partially written pair can be retried.
                write_json_atomic(audit_path, {
                    "network": args.network,
                    "pair_id": pair_id,
                    "target_name": target,
                    "configuration": config,
                    "n_covariates": K,
                    "event_length": length,
                    "regime": regime,
                    "duplicate_regime": duplicate,
                    "verification": verification,
                    "accepted_tasks": task_rows,
                })
                new += 1
                if new % args.progress_every == 0:
                    print(f"Visited: {new + skipped}/{total} | New: {new} | Skipped: {skipped}", flush=True)

            if args.limit_pairs is not None and new >= args.limit_pairs:
                break

    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. Rebuilding manifests from committed pairs...", flush=True)

    counters, by_target = rebuild_manifests(
        root, dataset, grid, records, args.network, args.seed
    )

    processed = counters["processed"]
    accepted = counters["accepted"]
    assert processed <= total
    summary = {
        "network": args.network,
        "mode": args.mode,
        "expected_pairs": total,
        "processed_pairs": processed,
        "accepted_pairs": accepted,
        "rejected_pairs": processed - accepted,
        "accepted_tasks": counters["tasks"],
        "rejected_tasks": 2 * (processed - accepted),
        "acceptance_rate": accepted / processed if processed else None,
        "new_pairs": new,
        "skipped_pairs": skipped,
        "complete": processed == total,
        "interrupted": interrupted,
        "elapsed_seconds": perf_counter() - start,
    }

    results = root / "results" / "wdn" / args.network.lower() / args.mode
    results.mkdir(parents=True, exist_ok=True)
    write_json_atomic(results / "generation_summary.json", summary)
    table = pd.DataFrame(by_target, columns=[
        "target_name", "total_pairs", "accepted_pairs", "rejected_pairs",
        "accepted_tasks", "acceptance_rate",
    ])
    table.to_csv(results / "generation_summary_by_target.csv", index=False)

    print("\nGeneration summary:")
    print(json.dumps(summary, indent=2))
    if args.mode != "full":
        print("\nResults by target:")
        print(table.round(4).to_string(index=False))
    print("Manifests:", dataset)
    if summary["complete"]:
        print("Dataset generation PASSED.")
    else:
        print("Partial generation saved. Rerun the same configuration to resume.")
    if interrupted:
        raise SystemExit(130)


def run(root, args):
    dataset = root / "data" / "tasks" / "wdn" / args.network.lower() / args.mode
    dataset.mkdir(parents=True, exist_ok=True)
    # Prevent two writers from generating the same dataset simultaneously.
    with (dataset / ".generation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This dataset is already being generated") from exc
        run_locked(root, args, dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", required=True, choices=["Net1", "Net3", "Net6"])
    parser.add_argument("--mode", default="pilot", choices=list(BUDGETS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-pairs", type=int)
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--allow-full", action="store_true")
    args = parser.parse_args()
    if args.limit_pairs is not None and args.limit_pairs < 1:
        parser.error("--limit-pairs must be positive")
    if args.progress_every < 1:
        parser.error("--progress-every must be positive")
    if args.mode == "full" and not args.allow_full and args.limit_pairs is None:
        parser.error("Full mode requires --allow-full or an explicit --limit-pairs")
    run(ROOT, args)


if __name__ == "__main__":
    main()
