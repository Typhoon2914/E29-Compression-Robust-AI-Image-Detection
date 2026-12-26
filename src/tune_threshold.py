#!/usr/bin/env python3
"""Choose a decision threshold on the validation pairs, then check it on the test pairs.

An image is called generated when its score is at or above the threshold. Two
choices are compared with the default of 0.5:

  single       one threshold for every image, maximising validation accuracy
               averaged over all quality levels (use when the JPEG quality is unknown)
  per_quality  a separate threshold for each quality level (needs the quality known)

Test scores are only used to report results, never to choose a threshold. The
script reads the predictions.csv saved by compare_test_vs_validation.py, so it
does not run the model:

  python src/tune_threshold.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from compare_test_vs_validation import interval, split_scores
from train_bfree_dinov2_zip import save_csv

DEFAULT = 0.5


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path,
                        default=Path("results/bfree_dinov2_504_ft8_jpeg/test_vs_validation"),
                        help="Folder holding predictions.csv; the new files are saved here too")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=681)
    return parser.parse_args(argv)


def choose_threshold(score_sets):
    """Return the threshold with the best accuracy averaged over the score sets.

    Every cut between two neighbouring scores is tried. Several cuts can tie, in
    which case the middle one of the tied cuts is used.
    """
    values = np.unique(np.concatenate([scores.ravel() for scores in score_sets]))
    cuts = (values[:-1] + values[1:]) / 2
    accuracy = np.zeros(len(cuts))
    for scores in score_sets:
        real, generated = np.sort(scores[:, 0]), np.sort(scores[:, 1])
        real_correct = np.searchsorted(real, cuts, side="left") / len(real)
        generated_correct = 1 - np.searchsorted(generated, cuts, side="left") / len(generated)
        accuracy += (real_correct + generated_correct) / 2 / len(score_sets)
    best = np.flatnonzero(accuracy >= accuracy.max() - 1e-12)
    return float(cuts[best[len(best) // 2]]), float(accuracy.max())


def errors(scores, threshold):
    """Per-pair error flags: column 0 real called generated, column 1 generated called real."""
    return np.column_stack([scores[:, 0] >= threshold, scores[:, 1] < threshold]).astype(float)


def main(argv=None):
    args = parse_args(argv)
    with (args.results_dir / "predictions.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    qfs = list(dict.fromkeys(row["qf"] for row in rows))
    validation = {qf: split_scores(rows, "validation", qf) for qf in qfs}

    single, _ = choose_threshold(list(validation.values()))
    per_quality = {qf: choose_threshold([validation[qf]])[0] for qf in qfs}
    print(f"Chosen on validation only: single={single:.4f}, per quality="
          + ", ".join(f"{qf}:{value:.4f}" for qf, value in per_quality.items()))

    rng = np.random.default_rng(args.seed)
    methods = {"default": dict.fromkeys(qfs, DEFAULT), "single": dict.fromkeys(qfs, single),
               "per_quality": per_quality}
    table = []
    for split in ("validation", "test"):
        scores = {qf: split_scores(rows, split, qf) for qf in qfs}
        # The same source pairs appear at every quality level, so resample them together.
        n = len(scores[qfs[0]])
        draws = rng.integers(0, n, (args.bootstrap, n))
        for method, thresholds in methods.items():
            flags = {qf: errors(scores[qf], thresholds[qf]) for qf in qfs}
            change = {qf: errors(scores[qf], DEFAULT).mean(axis=1) - flags[qf].mean(axis=1)
                      for qf in qfs}
            flags["average"] = np.mean([flags[qf] for qf in qfs], axis=0)
            change["average"] = np.mean([change[qf] for qf in qfs], axis=0)
            for qf in qfs + ["average"]:
                low, high = interval(change[qf][draws].mean(axis=1))
                table.append({
                    "split": split, "method": method, "qf": qf,
                    "threshold": thresholds.get(qf, single if method == "single" else ""),
                    "accuracy": 1 - flags[qf].mean(),
                    "real_called_generated": flags[qf][:, 0].mean(),
                    "generated_called_real": flags[qf][:, 1].mean(),
                    "accuracy_change": change[qf].mean(),
                    "change_ci_low": low, "change_ci_high": high,
                })
    for row in table:
        if row["qf"] == "average" and row["method"] == "default":
            row["threshold"] = DEFAULT

    save_csv(args.results_dir / "threshold_comparison.csv", table)
    (args.results_dir / "threshold.json").write_text(json.dumps({
        "single_threshold": single, "per_quality_thresholds": per_quality,
        "chosen_on": "validation", "rule": "highest mean accuracy", "default": DEFAULT,
    }, indent=2) + "\n", encoding="utf-8")

    for split in ("validation", "test"):
        print(f"\n{split}: accuracy | real called generated | generated called real | "
              "accuracy change (95% interval)")
        for row in table:
            if row["split"] == split:
                print(f"  {row['method']:>11} {row['qf']:>7}  {row['accuracy']:7.2%} | "
                      f"{row['real_called_generated']:7.2%} | {row['generated_called_real']:7.2%} | "
                      f"{row['accuracy_change']:+7.2%} "
                      f"[{row['change_ci_low']:+.2%}, {row['change_ci_high']:+.2%}]")
    print(f"\nSaved to {args.results_dir}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
