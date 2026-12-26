#!/usr/bin/env python3
"""Compare the DCT baselines with the DINOv2 detector on the same pairs.

Scores the saved DCT models on the 400 validation and 400 test pairs, using the
feature code they were trained with, then sets them beside the DINOv2 scores
saved by compare_test_vs_validation.py. Every model uses a 0.5 threshold.

It reports, for each JPEG quality factor:
  - accuracy, ROC-AUC and both error types of every model on both sets
  - the validation minus test gap of every model (selection bias)
  - DINOv2 minus each DCT model on the test pairs

  python src/compare_models.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_test_vs_validation import (SPLIT_ZIPS, SPLITS, bootstrap, check_no_overlap,
                                        interval, load_pairs, split_scores, summarize)
from run_bfree_dct_zip import feature_set
from train_bfree_dinov2_zip import save_csv

DCT_RUNS = {"DCT 128 (baseline)": "bfree_dct_10k", "DCT 512": "bfree_dct_10k_512",
            "DCT 512 + JPEG training": "bfree_dct_10k_512_jpeg_aug"}
DINO_NAME, DINO_RUN = "DINOv2", "bfree_dinov2_504_ft8_jpeg"
STYLES = {"DINOv2": ("#257de0", "o"), "DCT 128 (baseline)": ("#f47230", "s"),
          "DCT 512": ("#00b894", "^"), "DCT 512 + JPEG training": ("#f2a600", "D")}


def extract(task):
    """DCT features of one split at one quality level (runs in a worker process)."""
    zip_path, split, size, qf, limit = task
    ids, paths = load_pairs(zip_path, split, limit)
    with zipfile.ZipFile(zip_path) as archive:
        features, labels = feature_set(ids, {"real": archive, "generated": archive}, paths, size,
                                       None if qf == "clean" else int(qf))
    return ids, features, labels


def score_dct(args, qfs):
    configs = {name: json.loads((args.results_dir / run / "experiment.json").read_text("utf-8"))
               for name, run in DCT_RUNS.items()}
    ids = {split: load_pairs(args.data_dir / SPLIT_ZIPS[split], split, args.limit)[0]
           for split in SPLITS}
    for run in DCT_RUNS.values():
        check_no_overlap(args.results_dir / run, ids)
    sizes = sorted({config["image_size"] for config in configs.values()})
    keys = [(size, split, qf) for size in sizes for split in SPLITS for qf in qfs]
    tasks = [(args.data_dir / SPLIT_ZIPS[split], split, size, qf, args.limit)
             for size, split, qf in keys]
    with ProcessPoolExecutor(args.workers) as pool:
        features = dict(zip(keys, pool.map(extract, tasks)))
    rows = []
    for name, run in DCT_RUNS.items():
        model = joblib.load(args.results_dir / run / "bfree_dct_logreg.joblib")
        for split in SPLITS:
            for qf in qfs:
                source_ids, x, y = features[configs[name]["image_size"], split, qf]
                scores = model.predict_proba(x)[:, 1]
                rows.extend({"source_id": source_ids[i // 2], "label": int(y[i]), "split": split,
                             "qf": qf, "model_id": run, "seed": configs[name]["seed"],
                             "score": float(scores[i]), "prediction": int(scores[i] >= 0.5)}
                            for i in range(len(y)))
    return rows


def plot(metrics, qfs, path):
    figure, axis = plt.subplots(figsize=(8.5, 5), facecolor="#ffffff")
    for name, (color, marker) in STYLES.items():
        part = {row["qf"]: row["accuracy"] * 100 for row in metrics
                if row["model"] == name and row["split"] == "test"}
        axis.plot(range(len(qfs)), [part[qf] for qf in qfs], color=color, marker=marker,
                  linewidth=2, markersize=8, markeredgecolor="#ffffff", label=name)
    axis.axhline(50, color="#666666", linewidth=1, linestyle=":")
    axis.text(0, 50.7, "Guessing (50%)", color="#666666", fontsize=9)
    axis.set_xticks(range(len(qfs)), ["Clean" if qf == "clean" else f"JPEG {qf}" for qf in qfs])
    axis.set_ylim(45, 101)
    axis.set_ylabel("Accuracy (%)", color="#666666")
    axis.set_title("Accuracy on the 400 test pairs", loc="left", color="#191919", fontsize=12)
    axis.grid(axis="y", color="#efefef", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors="#666666", length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.legend(frameon=False, labelcolor="#666666", loc="upper center",
                bbox_to_anchor=(0.5, -0.08), ncols=4, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("DataSet"),
                        help="Folder holding test_400_pairs.zip and validation_400_pairs.zip")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/model_comparison"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Only the first N pairs of each split (quick check)")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=681)
    args = parser.parse_args(argv)

    dino_file = args.results_dir / DINO_RUN / "test_vs_validation" / "predictions.csv"
    with dino_file.open(newline="", encoding="utf-8") as handle:
        dino_rows = list(csv.DictReader(handle))
    qfs = list(dict.fromkeys(row["qf"] for row in dino_rows))
    dct_rows = score_dct(args, qfs)
    scored = {(row["split"], row["source_id"]) for row in dct_rows}
    dino_rows = [row for row in dino_rows if (row["split"], row["source_id"]) in scored]

    models = {DINO_NAME: dino_rows}
    for name, run in DCT_RUNS.items():
        models[name] = [row for row in dct_rows if row["model_id"] == run]
    metrics, bias, versus = [], [], []
    for qf in qfs:
        boot = {}
        for name, rows in models.items():
            point = {}
            for index, split in enumerate(SPLITS):
                scores = split_scores(rows, split, qf)
                point[split] = summarize(scores)
                # The same seed gives every model the same resampled pairs, so that
                # differences between models are paired.
                boot[name, split] = bootstrap(scores, args.bootstrap,
                                              np.random.default_rng([args.seed, index]))
                metrics.append({"model": name, "split": split, "qf": qf, "pairs": len(scores),
                                **point[split]})
            low, high = interval(boot[name, "validation"]["accuracy"] - boot[name, "test"]["accuracy"])
            gap = point["validation"]["accuracy"] - point["test"]["accuracy"]
            bias.append({"model": name, "qf": qf, "validation_accuracy": point["validation"]["accuracy"],
                         "test_accuracy": point["test"]["accuracy"], "gap": gap,
                         "gap_ci_low": low, "gap_ci_high": high})
        accuracy = {row["model"]: row["accuracy"] for row in metrics
                    if row["qf"] == qf and row["split"] == "test"}
        for name in DCT_RUNS:
            low, high = interval(boot[DINO_NAME, "test"]["accuracy"] - boot[name, "test"]["accuracy"])
            versus.append({"qf": qf, "compared_with": name, "dinov2_accuracy": accuracy[DINO_NAME],
                           "dct_accuracy": accuracy[name],
                           "difference": accuracy[DINO_NAME] - accuracy[name],
                           "ci_low": low, "ci_high": high})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.out_dir / "dct_predictions.csv", dct_rows)
    save_csv(args.out_dir / "metrics.csv", metrics)
    save_csv(args.out_dir / "validation_vs_test.csv", bias)
    save_csv(args.out_dir / "dinov2_vs_dct.csv", versus)
    plot(metrics, qfs, args.out_dir / "accuracy_by_model.png")

    print("model, split, quality: accuracy | AUC | real called generated | generated called real")
    for name in models:
        for row in metrics:
            if row["model"] == name:
                print(f"  {name:24} {row['split']:10} {row['qf']:>5}: {row['accuracy']:7.2%} | "
                      f"{row['roc_auc']:.4f} | {row['false_positive_rate']:7.2%} | "
                      f"{row['false_negative_rate']:7.2%}")
    print("\nValidation minus test accuracy (95% interval)")
    for name in models:
        for row in bias:
            if row["model"] == name:
                print(f"  {name:24} {row['qf']:>5}: {row['gap']:+7.2%} "
                      f"[{row['gap_ci_low']:+.2%}, {row['gap_ci_high']:+.2%}]")
    print("\nDINOv2 minus DCT accuracy on test (95% interval)")
    for name in DCT_RUNS:
        for row in versus:
            if row["compared_with"] == name:
                print(f"  {name:24} {row['qf']:>5}: {row['difference']:+7.2%} "
                      f"[{row['ci_low']:+.2%}, {row['ci_high']:+.2%}]")
    print(f"\nSaved to {args.out_dir}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
