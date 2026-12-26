#!/usr/bin/env python3
"""Score a trained DINOv2 detector on the 400 test pairs and compare the result
with the 400 validation pairs, to check whether the validation score is biased.

Two kinds of bias are reported for every JPEG quality factor:
  1. Selection bias: validation minus test accuracy and ROC-AUC, with a 95%
     bootstrap interval. An interval that includes 0 means no measurable gap.
  2. Class bias: how often real images are called generated (false positive rate)
     versus generated images called real (false negative rate).

Build the two input ZIPs once with src/build_eval_pairs.py, then run:

  python src/compare_test_vs_validation.py

Preprocessing, head type and quality factors come from the run's experiment.json,
and images are read by the same class used in training. Pass --run-dir to check
another DINOv2 run. The test set should be used to report a final model, not to
choose between models: picking a model by its test score makes that score biased.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train_bfree_dinov2_zip import PairedZipImages, create_model, evaluate, save_csv

SPLITS = ("validation", "test")
SPLIT_ZIPS = {"validation": "validation_400_pairs.zip", "test": "test_400_pairs.zip"}
COLORS = {"validation": "#257de0", "test": "#f47230"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=Path("results/bfree_dinov2_504_ft8_jpeg"))
    parser.add_argument("--data-dir", type=Path, default=Path("DataSet"),
                        help="Folder holding test_400_pairs.zip and validation_400_pairs.zip")
    parser.add_argument("--out-dir", type=Path, help="Default: <run-dir>/test_vs_validation")
    parser.add_argument("--qfs", nargs="+", help="For example: clean 95 50 (default: as trained)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--hub-repo", help="PyTorch Hub repo for the DINOv2 code, optionally "
                        "with :ref (default: the one recorded in experiment.json)")
    parser.add_argument("--limit", type=int, help="Only the first N pairs of each split (quick check)")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--report-only", action="store_true",
                        help="Rebuild the comparison from an existing predictions.csv")
    args = parser.parse_args(argv)
    args.out_dir = args.out_dir or args.run_dir / "test_vs_validation"
    return args


def load_pairs(zip_path, split, limit=None):
    """Return (ids, paths) for one packaged split, checking that pairs are complete."""
    paths = {"real": {}, "generated": {}}
    with zipfile.ZipFile(zip_path) as archive:
        text = io.TextIOWrapper(archive.open("pairs.csv"), encoding="utf-8")
        for row in csv.DictReader(text):
            if row["split"] != split:
                raise ValueError(f"{zip_path} holds {row['split']!r} pairs, expected {split!r}")
            kind = "generated" if row["label"] == "1" else "real"
            paths[kind][row["source_id"]] = row["zip_member"]
    if set(paths["real"]) != set(paths["generated"]):
        raise ValueError(f"{zip_path}: incomplete real/generated pairs")
    return sorted(paths["real"])[:limit], paths


def check_no_overlap(run_dir, ids):
    """The scored IDs must match the model's own manifest and never meet its training IDs."""
    known = {}
    with (run_dir / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            known.setdefault(row["split"], set()).add(row["source_id"])
    for split in SPLITS:
        if set(ids[split]) & known["train"]:
            raise ValueError(f"{split} pairs were used to train this model")
        if not set(ids[split]) <= known[split]:
            raise ValueError(f"{split} pairs differ from the {split} split of this run")
    if set(ids["validation"]) & set(ids["test"]):
        raise ValueError("Validation and test share source IDs")


def pick_device(name):
    import torch
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def load_model(run_dir, config, device, hub_repo=None):
    import torch
    # Only the architecture comes from the hub: the checkpoint has every weight.
    backbone = torch.hub.load(hub_repo or config["hub_repository"], config["hub_model"],
                              pretrained=False, trust_repo=True)
    model = create_model(backbone, 0, head=config["head_type"])
    state = torch.load(run_dir / config["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def predict(args, config, qfs):
    from torch.utils.data import DataLoader

    zips = {split: args.data_dir / SPLIT_ZIPS[split] for split in SPLITS}
    pairs = {split: load_pairs(zips[split], split, args.limit) for split in SPLITS}
    check_no_overlap(args.run_dir, {split: pairs[split][0] for split in SPLITS})
    device = pick_device(args.device)
    model = load_model(args.run_dir, config, device, args.hub_repo)
    print(f"Model: {args.run_dir.name} on {device}. Pairs: "
          + ", ".join(f"{split}={len(pairs[split][0])}" for split in SPLITS), flush=True)
    rows = []
    for qf in qfs:
        for split in SPLITS:
            start = time.perf_counter()
            ids, paths = pairs[split]
            data = PairedZipImages(ids, paths, zips[split], zips[split], config["image_size"],
                                   config["seed"], qf=None if qf == "clean" else int(qf),
                                   preprocess=config["preprocess"])
            try:
                metrics, targets, scores = evaluate(
                    model, DataLoader(data, batch_size=args.batch_size), device)
            finally:
                data.close()
            for (source_id, label, _, _), truth, score in zip(data.samples, targets, scores):
                if label != int(truth):
                    raise RuntimeError("Prediction order does not match dataset labels")
                rows.append({"source_id": source_id, "label": label, "split": split, "qf": qf,
                             "model_id": args.run_dir.name, "seed": config["seed"],
                             "score": float(score), "prediction": int(score >= 0.5)})
            print(f"  {split:10} QF={qf:5} accuracy={metrics['accuracy']:.4f} "
                  f"AUC={metrics['roc_auc']:.4f} ({time.perf_counter() - start:.0f}s)", flush=True)
    return rows


def auc(real, generated):
    """ROC-AUC along the last axis: P(generated > real), counting ties as half."""
    ordered = np.sort(real)
    below = np.searchsorted(ordered, generated, side="left")
    not_above = np.searchsorted(ordered, generated, side="right")
    return float((below + not_above).sum() / (2 * len(real) * len(generated)))


def split_scores(rows, split, qf):
    """Scores as an array of shape (pairs, 2): column 0 real, column 1 generated."""
    pairs = {}
    for row in rows:
        if row["split"] == split and str(row["qf"]) == qf:
            pairs.setdefault(row["source_id"], {})[int(row["label"])] = float(row["score"])
    return np.array([[pairs[key][0], pairs[key][1]] for key in sorted(pairs)])


def summarize(scores):
    fpr = float((scores[:, 0] >= 0.5).mean())
    fnr = float((scores[:, 1] < 0.5).mean())
    return {"accuracy": 1 - (fpr + fnr) / 2, "roc_auc": auc(scores[:, 0], scores[:, 1]),
            "false_positive_rate": fpr, "false_negative_rate": fnr}


def bootstrap(scores, repeats, rng):
    """Resample whole pairs, because a real image and its generated twin are related."""
    samples = [scores[rng.integers(0, len(scores), len(scores))] for _ in range(repeats)]
    return {"accuracy": np.array([((s[:, 0] < 0.5).mean() + (s[:, 1] >= 0.5).mean()) / 2
                                  for s in samples]),
            "roc_auc": np.array([auc(s[:, 0], s[:, 1]) for s in samples])}


def interval(values):
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def compare(rows, qfs, repeats, seed):
    rng = np.random.default_rng(seed)
    metrics, gaps = [], []
    for qf in qfs:
        point, boot = {}, {}
        for split in SPLITS:
            scores = split_scores(rows, split, qf)
            point[split] = summarize(scores)
            boot[split] = bootstrap(scores, repeats, rng)
            low, high = interval(boot[split]["accuracy"])
            metrics.append({"split": split, "qf": qf, "pairs": len(scores), **point[split],
                            "accuracy_ci_low": low, "accuracy_ci_high": high})
        for name in ("accuracy", "roc_auc"):
            low, high = interval(boot["validation"][name] - boot["test"][name])
            gaps.append({"qf": qf, "metric": name, "validation": point["validation"][name],
                         "test": point["test"][name],
                         "gap_validation_minus_test": point["validation"][name] - point["test"][name],
                         "gap_ci_low": low, "gap_ci_high": high,
                         "gap_excludes_zero": low > 0 or high < 0})
    return metrics, gaps


def plot(metrics, qfs, path, title):
    figure, axis = plt.subplots(figsize=(8, 4.8), facecolor="#ffffff")
    axis.set_facecolor("#ffffff")
    for split, offset in zip(SPLITS, (-0.06, 0.06)):
        part = [row for row in metrics if row["split"] == split]
        x = np.arange(len(qfs)) + offset
        y = np.array([row["accuracy"] for row in part]) * 100
        low = y - np.array([row["accuracy_ci_low"] for row in part]) * 100
        high = np.array([row["accuracy_ci_high"] for row in part]) * 100 - y
        axis.errorbar(x, y, yerr=np.clip([low, high], 0, None), color=COLORS[split], linewidth=2,
                      elinewidth=1.5, capsize=3, marker="o" if split == "validation" else "s",
                      markersize=8, markeredgecolor="#ffffff",
                      label=f"{split.capitalize()} ({part[0]['pairs']} pairs)")
    axis.set_xticks(range(len(qfs)), ["Clean" if qf == "clean" else f"JPEG {qf}" for qf in qfs])
    axis.set_ylabel("Accuracy (%)", color="#666666")
    axis.set_title(title, loc="left", color="#191919", fontsize=12)
    axis.grid(axis="y", color="#efefef", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors="#666666", length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.legend(frameon=False, labelcolor="#666666", loc="lower left")
    figure.text(0.99, 0.01, "Bars show 95% bootstrap intervals", ha="right",
                fontsize=8, color="#666666")
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def print_report(metrics, gaps):
    print("\nValidation vs test (gap = validation - test, 95% interval)")
    print(f"{'QF':>6} {'metric':>9} {'val':>7} {'test':>7} {'gap':>8}  interval")
    for row in gaps:
        flag = "  <-- gap" if row["gap_excludes_zero"] else ""
        print(f"{row['qf']:>6} {row['metric']:>9} {row['validation']:7.4f} {row['test']:7.4f} "
              f"{row['gap_validation_minus_test']:+8.4f}  "
              f"[{row['gap_ci_low']:+.4f}, {row['gap_ci_high']:+.4f}]{flag}")
    print("\nClass bias (real called generated / generated called real)")
    for row in metrics:
        print(f"{row['qf']:>6} {row['split']:>10}  {row['false_positive_rate']:6.2%} / "
              f"{row['false_negative_rate']:6.2%}")


def main(argv=None):
    args = parse_args(argv)
    config = json.loads((args.run_dir / "experiment.json").read_text(encoding="utf-8"))
    predictions = args.out_dir / "predictions.csv"
    if args.report_only:
        with predictions.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        qfs = list(dict.fromkeys(row["qf"] for row in rows))
    else:
        qfs = args.qfs or ["clean"] + [str(qf) for qf in config["jpeg_quality_factors"]]
        rows = predict(args, config, qfs)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        save_csv(predictions, rows)
    metrics, gaps = compare(rows, qfs, args.bootstrap, config["seed"])
    save_csv(args.out_dir / "metrics.csv", metrics)
    save_csv(args.out_dir / "comparison.csv", gaps)
    plot(metrics, qfs, args.out_dir / "accuracy_test_vs_validation.png",
         f"Accuracy on validation and test pairs\n{args.run_dir.name}")
    print_report(metrics, gaps)
    print(f"\nSaved to {args.out_dir}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
