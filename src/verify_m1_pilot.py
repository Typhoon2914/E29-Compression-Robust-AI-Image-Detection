#!/usr/bin/env python3
"""Audit recorded E29 M1 pilot outputs without accessing or modifying raw images.

Usage:
    python src/verify_m1_pilot.py
    python src/verify_m1_pilot.py --result-dir results/defactify_pilot

This checks file consistency, not the authenticity of image contents.
For true reproducibility, rerun run_defactify_dct_pilot.py with a different
--out-dir and compare results.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def require(test, message):
    if not test:
        raise AssertionError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=Path("results/defactify_pilot"))
    args = parser.parse_args()
    root = args.result_dir
    config_path = root / "experiment.json"
    metrics_path = root / "metrics.csv"
    manifest_path = root / "selected_manifest.csv"
    plot_path = root / "accuracy_vs_qf.png"
    for path in (config_path, metrics_path, manifest_path, plot_path):
        require(path.is_file(), f"Missing output: {path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    metrics = load_csv(metrics_path)
    manifest = load_csv(manifest_path)
    require(len(metrics) == 2 * (1 + len(config["jpeg_quality_factors"])), "Unexpected number of metric rows")

    counts = Counter((r["split"], r["label_a"]) for r in manifest)
    samples = config["per_class_counts"]
    for split, name in (("train", "train"), ("validation", "validation"), ("test", "test")):
        for label in ("0", "1"):
            actual = counts[(split, label)]
            require(actual == int(samples[name]), f"Sample count mismatch for {split}, label {label}: {actual}")
    print("PASS: declared balanced sample counts match manifest")
    print("  " + ", ".join(f"{split}: {int(samples[split]) * 2}" for split in ("train", "validation", "test")))

    per_split_pairs = set()
    captions = {}
    pixels = {}
    for r in manifest:
        sample_key = (r["split"], r["parquet_file"], r["parquet_row_0based"])
        require(sample_key not in per_split_pairs, f"Repeated source row: {sample_key}")
        per_split_pairs.add(sample_key)
        for name, bank in (("caption_sha256", captions), ("normalized_pixel_sha256", pixels)):
            digest = r[name]
            require(len(digest) == 64, f"Malformed {name} in {sample_key}")
            if digest in bank:
                require(bank[digest] == r["split"], f"Cross-split duplicate {name}: {sample_key}")
            else:
                bank[digest] = r["split"]
    print("PASS: no duplicate selected source rows or cross-split exact caption/pixel hashes")

    expected_conditions = {"clean"} | {str(x) for x in config["jpeg_quality_factors"]}
    seen = set()
    for row in metrics:
        key = (row["split"], row["qf"])
        require(row["split"] in {"validation", "test"}, f"Unexpected metric split: {key}")
        require(row["qf"] in expected_conditions, f"Unexpected QF: {key}")
        require(key not in seen, f"Duplicate metric row: {key}")
        seen.add(key)
        n = int(samples[row["split"]]) * 2
        confusion = sum(int(row[k]) for k in ("tn", "fp", "fn", "tp"))
        require(confusion == n, f"Confusion counts incorrect at {key}: {confusion} != {n}")
        require(int(row["n_real"]) == n // 2 and int(row["n_generated"]) == n // 2, f"Wrong class totals at {key}")
        recalculated = (int(row["tn"]) + int(row["tp"])) / n
        reported = float(row["accuracy"])
        require(math.isclose(recalculated, reported, abs_tol=1e-10), f"Accuracy mismatch at {key}")
        for metric in ("accuracy", "balanced_accuracy", "f1_generated", "roc_auc"):
            value = float(row[metric])
            require(math.isfinite(value) and 0 <= value <= 1, f"Invalid {metric} at {key}")
    require(len(seen) == 2 * len(expected_conditions), "Some QF/split combinations missing")
    print("PASS: metrics, QF conditions, class totals, and confusion-matrix arithmetic agree")
    print(f"PASS: graph exists ({plot_path.stat().st_size:,} bytes)")
    print(f"  Dataset: {config['dataset']} | seed: {config['seed']} | image size: {config['image_size']}")
    print("VERIFICATION STATUS: Recorded files are internally consistent.")
    print("NOTE: This is NOT independent verification of the raw images or model outputs.")
    print("Next: rerun the pilot with --out-dir results/defactify_recheck and compare metrics.")


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, FileNotFoundError, KeyError, ValueError, TypeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
