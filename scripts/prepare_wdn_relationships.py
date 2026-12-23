"""Extract and validate general WDN covariate catalogs and primary mappings."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import wntr


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generator import relationships as legacy_relationships
from src.generator import wdn_relationships as general
from src.generator.events import encode_covariates
from src.generator.tasks import select_covariates as legacy_select_covariates


NETWORKS = ("Net1", "Net3", "Net6")
EXPECTED_COVARIATES = {"Net1": 36, "Net3": 333, "Net6": 11075}
EXPECTED_TARGETS = {"Net1": 37, "Net3": 336, "Net6": 11107}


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


def load_target_names(root, network):
    path = root / "data" / "baseline" / f"{network.lower()}_baseline.npz"
    with np.load(path, allow_pickle=False) as data:
        names = data["target_names"].astype(str).tolist()
    if len(names) != EXPECTED_TARGETS[network] or len(names) != len(set(names)):
        raise ValueError(f"{network}: unexpected target catalog")
    return names, path


def test_relationship_math(target_name, covariates, K):
    names = general.select_covariates(target_name, K, covariates)
    base = np.array([-3.0, -0.5, 0.0, 0.5, 3.0], dtype=np.float64)
    neutral = np.ones((K, len(base)), dtype=np.float64)
    factors = np.broadcast_to(np.array([2.0, 4.0, 1.0, 6.0, 8.0]), (K, len(base))).copy()

    neutral_y = general.apply_relationships(base, target_name, names, neutral, covariates)
    np.testing.assert_array_equal(neutral_y, base)
    modified = general.apply_relationships(base, target_name, names, factors, covariates)
    assert np.isfinite(modified).all()
    assert np.array_equal(np.sign(modified), np.sign(base))
    assert np.all(np.abs(modified) >= np.abs(base))
    encoded, encodings = encode_covariates(factors, names, covariates)
    assert encoded.shape == factors.shape
    for i, entry in enumerate(encodings):
        value = covariates[names[i]]["base_value"]
        if value == 0:
            assert entry["encoding"] == "factor"
            np.testing.assert_array_equal(encoded[i], factors[i])
        else:
            assert entry["encoding"] == "physical"
            np.testing.assert_array_equal(encoded[i], factors[i] * value)
    return names, base, factors, modified


def validate_net1(root, covariates, targets):
    """Check catalog order, parameters and exact numerical legacy compatibility."""
    legacy_path = root / "data" / "baseline" / "net1_covariates.json"
    old = json.loads(legacy_path.read_text(encoding="utf-8"))

    if list(old) != list(covariates):
        raise ValueError(
            "Net1 catalog differs in keys or order. Review before changing the "
            "experimental procedure; the original catalog was not modified."
        )
    for name, info in old.items():
        new = covariates[name]
        if info["shape"] != new["shape"] or info["unit"] != new["unit"]:
            raise ValueError(f"Net1 shape/unit mismatch: {name}")
        if not np.isclose(info["base_value"], new["base_value"], rtol=1e-7, atol=1e-10):
            raise ValueError(f"Net1 base value mismatch: {name}")

    tested = 0
    for target in targets:
        assert general.get_primary_relationship(target, old) == legacy_relationships.get_primary_relationship(target)
        for K in (1, 3, 5):
            names, base, factors, modified = test_relationship_math(target, old, K)
            assert names == legacy_select_covariates(target, K, old)
            expected = legacy_relationships.apply_relationships(base, target, names, factors)
            np.testing.assert_array_equal(modified, expected)
            tested += 1
    return tested


def prepare(root, networks):
    output = root / "data" / "baseline" / "wdn_relationships"
    output.mkdir(parents=True, exist_ok=True)
    reduced = pd.read_csv(
        root / "data" / "baseline" / "target_selection" / "targets_reduced.csv",
        dtype={"network": str, "target_name": str},
        keep_default_na=False,
    )
    if reduced.duplicated(["network", "target_name"]).any():
        raise ValueError("Duplicate selected targets")
    start = perf_counter()
    reports = []

    for network in networks:
        inp = root / "data" / "networks" / f"{network}.inp"
        targets, baseline_path = load_target_names(root, network)
        wn = wntr.network.WaterNetworkModel(str(inp))
        covariates = general.extract_covariates(wn)
        if len(covariates) != EXPECTED_COVARIATES[network]:
            raise ValueError(f"{network}: unexpected number of covariates: {len(covariates)}")

        relationships = {}
        for target in targets:
            relationship = general.get_primary_relationship(target, covariates)
            relationships[target] = asdict(relationship)

        counts = dict(Counter(info["entity_type"] for info in covariates.values()))
        zero_count = sum(info["base_value"] == 0 for info in covariates.values())

        print(f"\nNetwork: {network}", flush=True)
        print("Covariates:", len(covariates))
        print("By component family:", counts)
        print("Zero-base covariates:", zero_count)
        print("Mapped candidate targets:", len(relationships))

        selection = reduced[reduced["network"] == network]["target_name"].tolist()
        assert len(selection) == 12 and len(set(selection)) == 12
        if not set(selection).issubset(relationships):
            raise ValueError(f"{network}: selected target missing from mapping")

        for target in selection:
            relationship = relationships[target]
            name = relationship["covariate"]
            print(
                f"  {target} -> {name} | "
                f"a={relationship['a']:.2f} c={relationship['c']:.2f} | "
                f"base={covariates[name]['base_value']:.8g} | {covariates[name]['shape']}",
                flush=True,
            )

        if network == "Net1":
            tests = validate_net1(root, covariates, targets)
            print(f"Legacy Net1 numerical regression: {tests} / {tests} PASSED.")
            # Keep original Net1 data immutable. Net1 outputs here are a separate audit.
        else:
            tests = 0
            for target in selection:
                for K in (1, 3, 5):
                    test_relationship_math(target, covariates, K)
                    tests += 1
            print(f"Reduced target mathematical checks: {tests} / {tests} PASSED.")

        stem = network.lower()
        cov_path = output / f"{stem}_covariates.json"
        mapping_path = output / f"{stem}_target_mapping.json"
        write_json_atomic(cov_path, covariates)
        write_json_atomic(mapping_path, relationships)

        metadata = {
            "network": network,
            "wntr_version": wntr.__version__,
            "numpy_version": np.__version__,
            "inp_sha256": sha256_file(inp),
            "baseline_file": str(baseline_path.relative_to(root)),
            "baseline_sha256": sha256_file(baseline_path),
            "covariates": len(covariates),
            "zero_base_covariates": zero_count,
            "candidate_targets_mapped": len(relationships),
            "mathematical_tests": tests,
            "covariates_sha256": sha256_file(cov_path),
            "target_mapping_sha256": sha256_file(mapping_path),
            "junction_base_demand": "sum of static base demands across categories",
            "pump_setting": "static base speed multiplier",
            "zero_baseline_covariate_encoding": "dimensionless event factors",
            "identifier_coefficient": "last digit when present; sum of character codepoints mod 10 otherwise",
            "secondary_selection": "primary followed by first nonzero covariates in catalog order, legacy policy",
            "headloss_model": "H-W",
            "interpretation": "semi-synthetic benchmark only; static parameters read, no hydraulic interventions applied",
        }
        write_json_atomic(output / f"{stem}_relationships_metadata.json", metadata)
        reports.append(metadata)

    print("\nSummary:")
    print(pd.DataFrame(reports)[[
        "network", "covariates", "zero_base_covariates",
        "candidate_targets_mapped", "mathematical_tests",
    ]].to_string(index=False))
    print(f"\nElapsed: {perf_counter() - start:.2f} s")
    print("Output:", output)
    print("WDN relationship preparation PASSED.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", choices=["all", *NETWORKS], default="all")
    args = parser.parse_args()
    prepare(ROOT, NETWORKS if args.network == "all" else (args.network,))


if __name__ == "__main__":
    main()
