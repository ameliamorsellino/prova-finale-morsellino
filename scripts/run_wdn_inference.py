"""Resumable inference for the WDN pilot, reduced and full datasets.

The original Net1 adapters, float32 inputs, quantiles, and prediction file
format are preserved. Net1 is read from the original dataset and its existing
model predictions are reused when their recorded configuration and inputs
match. No future target is loaded.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from itertools import islice
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_DIRECTORIES = {
    "t0": "t0-gamma",
    "chronos2": "chronos-2",
    "tirex2": "tirex-2",
}
GRIDS = {
    "pilot": (("C1", "C2"), (1, 3), (64,)),
    "reduced": (("C1", "C2", "C3", "C4"), (1, 3, 5), (64, 256)),
    "full": (("C1", "C2", "C3", "C4"), (1, 2, 3, 4, 5), (32, 64, 128, 256, 512)),
}
FIELDS = [
    "network", "dataset_mode", "task_id", "pair_id", "model",
    "target_name", "scenario", "configuration", "nominal_context_length",
    "context_length", "prediction_length", "n_covariates", "event_length",
    "regime", "n_events", "mode", "tirex_runtime_context",
    "tirex_runtime_future", "inference_seconds", "quantile_crossings",
    "source",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", required=True, choices=["Net1", "Net3", "Net6"])
    parser.add_argument("--mode", default="reduced", choices=list(GRIDS))
    parser.add_argument("--model", required=True, choices=[*MODEL_DIRECTORIES, "naive"])
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--progress-every", type=int, default=100)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--limit-tasks", type=int)
    group.add_argument("--smoke", action="store_true",
                       help="One accepted Replay/Novel pair per configuration")
    parser.add_argument("--allow-full", action="store_true")
    parser.add_argument("--allow-net1-inference", action="store_true",
                        help="Calculate missing Net1 model forecasts instead of stopping")
    args = parser.parse_args()
    if args.threads < 1 or args.progress_every < 1:
        parser.error("Threads and progress interval must be positive")
    if args.limit_tasks is not None and (args.limit_tasks < 2 or args.limit_tasks % 2):
        parser.error("--limit-tasks must be a positive even number (complete pairs)")
    if args.mode == "full" and not (args.allow_full or args.smoke or args.limit_tasks):
        parser.error("Full mode requires --allow-full, --smoke or --limit-tasks")
    return args


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json_atomic(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def input_fingerprint(*arrays):
    # Identical to scripts/run_net1_inference.py.
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def require_id(value):
    if not value or Path(value).name != value or value in (".", "..") or "\\" in value:
        raise ValueError(f"Invalid ID: {value}")
    return value


def dataset_info(args):
    legacy = args.network == "Net1"
    if legacy:
        directory = ROOT / "data/tasks/full"
        summary_file = ROOT / "results/net1/net1_dataset_summary.json"
    else:
        directory = ROOT / "data/tasks/wdn" / args.network.lower() / args.mode
        summary_file = (ROOT / "results/wdn" / args.network.lower() / args.mode /
                        "generation_summary.json")
    manifest = directory / "tasks.csv"
    summary = read_json(summary_file)
    if not summary["complete"] or summary["processed_pairs"] != summary["expected_pairs"]:
        raise RuntimeError("Dataset generation is incomplete. Finish generation first.")
    if not legacy and (summary["network"] != args.network or summary["mode"] != args.mode):
        raise ValueError("Dataset summary does not match the requested experiment")
    if summary["accepted_tasks"] != 2 * summary["accepted_pairs"]:
        raise ValueError("Dataset summary has inconsistent pair/task counts")
    selection = ROOT / "data/baseline/target_selection" / f"targets_{args.mode}.csv"
    with selection.open(newline="", encoding="utf-8") as file:
        targets = [row["target_name"] for row in csv.DictReader(file)
                   if row["network"] == args.network and row["eligible"].lower() == "true"]
    if not targets or len(targets) != len(set(targets)):
        raise ValueError("Missing or repeated targets in target selection")
    if args.mode != "full" and len(targets) != {"pilot": 4, "reduced": 12}[args.mode]:
        raise ValueError("Unexpected target count in selection")
    meta_path = directory / "dataset_metadata.json"
    if not legacy:
        meta = read_json(meta_path)
        if meta["network"] != args.network or meta["mode"] != args.mode:
            raise ValueError("Dataset metadata does not match")
        if meta["expected_pairs"] != summary["expected_pairs"]:
            raise ValueError("Dataset metadata and summary disagree")
        key = str(selection.relative_to(ROOT))
        if meta["fingerprint"][key] != sha256_file(selection):
            raise ValueError("Target selection changed after generation")
    else:
        meta_path = None
    return directory, manifest, set(targets), selection, meta_path, summary


def pairs_from_manifest(manifest, directory, args, targets):
    """Stream complete adjacent pairs; at most one target's IDs retained."""
    configs, counts, lengths = GRIDS[args.mode]
    seen_targets = set()
    seen_pairs = set()
    current_target = None
    with manifest.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for first in reader:
            second = next(reader, None)
            if second is None:
                raise ValueError("Odd number of tasks in manifest")
            ordered = {row["scenario"]: row for row in (first, second)}
            if set(ordered) != {"replay", "novel"}:
                raise ValueError("Expected adjacent Replay/Novel records")
            r, n = ordered["replay"], ordered["novel"]
            for field in ("pair_id", "target_name", "configuration", "context_length",
                          "prediction_length", "n_covariates", "event_length",
                          "regime", "n_events"):
                if r[field] != n[field]:
                    raise ValueError(f"Pair mismatch: {field}")
            target = require_id(r["target_name"])
            pair_id = require_id(r["pair_id"])
            if target != current_target:
                if target in seen_targets:
                    raise ValueError(f"Noncontiguous target records: {target}")
                seen_targets.add(target)
                current_target = target
                seen_pairs.clear()
            if pair_id in seen_pairs:
                raise ValueError(f"Duplicate pair: {pair_id}")
            seen_pairs.add(pair_id)
            for row in (r, n):
                if row["task_id"] != f"{pair_id}_{row['scenario']}":
                    raise ValueError(f"Invalid task ID: {row['task_id']}")
                require_id(row["task_id"])
                if row.get("network", args.network) != args.network:
                    raise ValueError("Network mismatch")
                row["network"] = args.network
                row.setdefault("nominal_context_length",
                               {"C1": "1024", "C2": "2048", "C3": "4096", "C4": "8192"}[row["configuration"]])
            eligible = (target in targets and r["configuration"] in configs
                        and int(r["n_covariates"]) in counts
                        and int(r["event_length"]) in lengths
                        and r["regime"] in ("few", "many"))
            if not eligible and args.network != "Net1":
                raise ValueError("Unexpected task outside requested grid")
            yield (r, n), eligible


def selection_plan(manifest, directory, args, targets, summary):
    count = selected = 0
    smoke_pairs = {}
    desired_K = {"C1": 1, "C2": 3, "C3": 5, "C4": 5}
    for pair, eligible in pairs_from_manifest(manifest, directory, args, targets):
        count += 2
        if not eligible:
            continue
        selected += 2
        if args.smoke:
            row = pair[0]
            config = row["configuration"]
            rank = (abs(int(row["n_covariates"]) - desired_K[config]), row["pair_id"])
            previous = smoke_pairs.get(config)
            if previous is None or rank < previous[0]:
                smoke_pairs[config] = (rank, pair)
    if count != summary["accepted_tasks"]:
        raise ValueError("Manifest row count disagrees with dataset generation summary")
    if not selected:
        raise ValueError("No accepted tasks in the requested selection")
    if args.smoke:
        expected = set(GRIDS[args.mode][0])
        if set(smoke_pairs) != expected:
            raise ValueError(f"No accepted pair in configurations: {expected - set(smoke_pairs)}")
        rows = [row for config in GRIDS[args.mode][0]
                for row in smoke_pairs[config][1]]
        return count, selected, len(rows), iter(rows)
    rows = (row for pair, eligible in pairs_from_manifest(manifest, directory, args, targets)
            if eligible for row in pair)
    if args.limit_tasks:
        rows = islice(rows, args.limit_tasks)
    return count, selected, min(selected, args.limit_tasks or selected), rows


def check_forecast(forecast, horizon):
    if forecast.shape != (horizon, len(QUANTILES)) or not np.isfinite(forecast).all():
        raise ValueError(f"Invalid forecast shape or values: {forecast.shape}")


def save_prediction(path, task_id, fingerprint, forecast, elapsed):
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, task_id=np.asarray(task_id),
                            input_sha256=np.asarray(fingerprint),
                            forecast=forecast,
                            quantiles=np.asarray(QUANTILES, dtype=np.float32),
                            inference_seconds=np.asarray(elapsed, dtype=np.float64))
    os.replace(temporary, path)


def load_prediction(path, task_id, fingerprint, horizon):
    with np.load(path, allow_pickle=False) as data:
        if data["task_id"].item() != task_id:
            raise ValueError(f"Task ID mismatch: {path}")
        if data["input_sha256"].item() != fingerprint:
            raise ValueError(f"Task input changed: {task_id}")
        if not np.allclose(data["quantiles"], QUANTILES):
            raise ValueError(f"Quantile mismatch: {path}")
        forecast = data["forecast"]
        elapsed = float(data["inference_seconds"].item())
    check_forecast(forecast, horizon)
    if not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"Invalid recorded inference time: {path}")
    return forecast, elapsed


def get_model_config(args, model_dir, manifest):
    config = {
        "model": args.model,
        "python": sys.version,
        "numpy": np.__version__,
        "threads": args.threads,
        "quantiles": list(QUANTILES),
        "manifest_sha256": sha256_file(manifest),
        "adapter_sha256": sha256_file(ROOT / "src/models" / f"{args.model}_adapter.py"),
        "common_sha256": sha256_file(ROOT / "src/models/common.py"),
        "packages": sorted(subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True).splitlines()),
    }
    if args.model != "naive":
        config.update(torch=str(torch.__version__),
                      checkpoint_sha256=sha256_file(model_dir / "model.safetensors"),
                      checkpoint_config_sha256=sha256_file(model_dir / "config.json"))
    return config


def new_adapter(args, model_dir):
    if args.model == "t0":
        from src.models.t0_adapter import T0Adapter
        return T0Adapter(model_dir, n_threads=args.threads)
    if args.model == "chronos2":
        from src.models.chronos2_adapter import Chronos2Adapter
        return Chronos2Adapter(model_dir, n_threads=args.threads)
    if args.model == "tirex2":
        from src.models.tirex2_adapter import TiRex2Adapter
        return TiRex2Adapter(model_dir, n_threads=args.threads)
    from src.models.naive_adapter import predict_naive
    return predict_naive


def duration(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def run_locked(args, output):
    directory, manifest, targets, selection, meta_path, dataset_summary = dataset_info(args)
    all_count, grid_count, selected_count, rows = selection_plan(
        manifest, directory, args, targets, dataset_summary)
    model_dir = (ROOT / "checkpoints" / MODEL_DIRECTORIES[args.model]
                 if args.model != "naive" else None)
    model_config = get_model_config(args, model_dir, manifest)
    legacy_dir = None
    legacy_config_sha = None
    if args.network == "Net1" and args.model != "naive":
        legacy_dir = ROOT / "results/predictions/full" / args.model
        legacy_config_file = legacy_dir / "run_config.json"
        if legacy_config_file.exists():
            if read_json(legacy_config_file) != model_config:
                raise RuntimeError("Net1 legacy run configuration does not match. "
                                   "Do not reuse predictions from a different experiment.")
            legacy_config_sha = sha256_file(legacy_config_file)
        elif not args.allow_net1_inference:
            raise RuntimeError("Original Net1 run configuration not found")

    run_config = {
        **model_config,
        "network": args.network,
        "dataset_mode": args.mode,
        "dataset_metadata_sha256": sha256_file(meta_path) if meta_path else None,
        "target_selection_sha256": sha256_file(selection),
        "runner_sha256": sha256_file(Path(__file__)),
        "legacy_run_config_sha256": legacy_config_sha,
        "torch_compile_disable": os.environ.get("TORCH_COMPILE_DISABLE") if args.model == "tirex2" else None,
    }
    config_file = output / "run_config.json"
    if config_file.exists():
        if read_json(config_file) != run_config:
            raise RuntimeError("Experiment configuration changed. Cannot safely resume.")
    else:
        if any(output.glob("*.npz")):
            raise RuntimeError("Predictions exist without experiment configuration")
        save_json_atomic(config_file, run_config)
    print(f"Network: {args.network} | Dataset mode: {args.mode} | Model: {args.model}")
    print(f"Manifest tasks: {all_count} | Grid tasks: {grid_count} | Selected: {selected_count}")
    print(f"CPU threads: {args.threads} | Output: {output}", flush=True)

    # Model loading is deferred until a genuinely new forecast is required.
    adapter = None
    completed = new = skipped = reused = crossings_total = 0
    measured_seconds = 0.0
    started = perf_counter()
    summary_name = ("summary_smoke.csv" if args.smoke else
                    f"summary_limit_{args.limit_tasks}.csv" if args.limit_tasks else "summary.csv")
    summary_path = output / summary_name
    temporary_summary = summary_path.with_suffix(".csv.tmp")
    interrupted = False
    try:
        with temporary_summary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            for row in rows:
                task_id = row["task_id"]
                source_file = (ROOT / row["data_file"]).resolve()
                if not source_file.is_relative_to(directory.resolve()) or not source_file.is_file():
                    raise RuntimeError(f"Missing or invalid data file: {source_file}")
                target, z_past, z_future = load_task_inputs(ROOT, row)
                T, H, K = len(target), z_future.shape[-1], z_past.shape[0]
                fingerprint = input_fingerprint(target, z_past, z_future)
                path = output / f"{task_id}.npz"
                mode = "native" if args.model != "naive" else "naive"
                tirex_context = tirex_future = ""
                # For TiRex, the runtime settings are needed even for reused
                # forecasts; recover them from the unchanged checkpoint/adapter.
                if args.model == "tirex2":
                    if adapter is None:
                        t = perf_counter()
                        print("Loading TiRex-2...", flush=True)
                        adapter = new_adapter(args, model_dir)
                        print(f"Loading time: {perf_counter() - t:.3f} s")
                    tirex_context, tirex_future, mode = adapter.runtime_configuration(T, H)

                if path.exists():
                    forecast, elapsed = load_prediction(path, task_id, fingerprint, H)
                    source = "resume"
                    skipped += 1
                elif legacy_dir is not None and legacy_config_sha and (legacy_dir / path.name).is_file():
                    legacy_file = legacy_dir / path.name
                    forecast, elapsed = load_prediction(legacy_file, task_id, fingerprint, H)
                    # Write independent files in the new output tree, retaining
                    # the original prediction and recorded inference time.
                    save_prediction(path, task_id, fingerprint, forecast, elapsed)
                    source = "legacy_net1"
                    reused += 1
                else:
                    if args.network == "Net1" and args.model != "naive" and not args.allow_net1_inference:
                        raise RuntimeError(f"Missing original Net1 prediction: {task_id}. "
                                           "Finish Net1 inference or explicitly allow new inference.")
                    if adapter is None:
                        t = perf_counter()
                        print("Loading model/adapter...", flush=True)
                        adapter = new_adapter(args, model_dir)
                        print(f"Loading time: {perf_counter() - t:.3f} s")
                    if args.model == "chronos2" and T > int(adapter.model.chronos_config.context_length):
                        raise ValueError(f"Context exceeds Chronos-2 limit: {task_id}")
                    t = perf_counter()
                    forecast = (adapter(target, H) if args.model == "naive" else
                                adapter.predict(target, z_past, z_future))
                    elapsed = perf_counter() - t
                    forecast = np.asarray(forecast, dtype=np.float32)
                    check_forecast(forecast, H)
                    save_prediction(path, task_id, fingerprint, forecast, elapsed)
                    source = "new"
                    new += 1
                    measured_seconds += elapsed

                crossings = int(np.sum(np.diff(forecast, axis=1) < 0))
                crossings_total += crossings
                writer.writerow({
                    "network": args.network, "dataset_mode": args.mode,
                    "task_id": task_id, "pair_id": row["pair_id"], "model": args.model,
                    "target_name": row["target_name"], "scenario": row["scenario"],
                    "configuration": row["configuration"],
                    "nominal_context_length": row["nominal_context_length"],
                    "context_length": T, "prediction_length": H, "n_covariates": K,
                    "event_length": row["event_length"], "regime": row["regime"],
                    "n_events": row["n_events"], "mode": mode,
                    "tirex_runtime_context": tirex_context, "tirex_runtime_future": tirex_future,
                    "inference_seconds": round(elapsed, 6), "quantile_crossings": crossings,
                    "source": source,
                })
                completed += 1
                if args.smoke:
                    runtime = (f" | Runtime T={tirex_context} H={tirex_future}"
                               if args.model == "tirex2" else "")
                    print(f"{task_id} | T={T} H={H} K={K} | {mode}{runtime} | "
                          f"Shape={forecast.shape} | {elapsed:.3f}s | "
                          f"Crossings={crossings} | {source}", flush=True)
                if completed % args.progress_every == 0 or completed == selected_count:
                    file.flush()
                    remaining = selected_count - completed
                    eta = duration(remaining * measured_seconds / new) if new else (
                        "00:00:00" if not remaining else "estimating")
                    print(f"Completed: {completed}/{selected_count} | New: {new} | "
                          f"Skipped: {skipped} | Reused Net1: {reused} | ETA: {eta}",
                          flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. Saved predictions can be resumed.", flush=True)
    finally:
        if completed == selected_count and not interrupted:
            os.replace(temporary_summary, summary_path)
        elif temporary_summary.exists():
            os.replace(temporary_summary, summary_path.with_suffix(".partial.csv"))
        print("\nInference summary")
        print(f"Selected: {selected_count} | Completed: {completed} | New: {new} | "
              f"Skipped: {skipped} | Reused Net1: {reused}")
        print(f"Total quantile crossings: {crossings_total}")
        print("Wall time:", duration(perf_counter() - started))
        print("Results:", output)
    if interrupted:
        raise SystemExit(130)
    if completed != selected_count:
        raise RuntimeError("Inference incomplete")
    print("Inference PASSED.")


def main():
    args = parse_args()
    if args.model == "tirex2":
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
    global np, torch, QUANTILES, load_task_inputs
    import numpy as np
    if args.model != "naive":
        import torch
    from src.models.common import QUANTILES, load_task_inputs
    output = (ROOT / "results/predictions/wdn" / args.network.lower() /
              args.mode / args.model)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".inference.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This model/dataset is already being processed") from exc
        run_locked(args, output)


if __name__ == "__main__":
    main()
