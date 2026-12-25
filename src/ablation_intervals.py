#!/usr/bin/env python3
"""Paired bootstrap intervals for the validation-only ablations in the M3 report.

Reads the predictions.csv files that the training scripts already saved. No model
is run and no test pair is read. From the repository root:

  python src/ablation_intervals.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CONDITIONS = ["clean", "95", "75", "50", "30"]
# (question, setting without/before, setting with/after)
COMPARISONS = [
    ("JPEG augmentation, DINOv2 504 crop, 4 blocks", "bfree_dinov2_504_ft4", "bfree_dinov2_504_ft4_jpeg"),
    ("JPEG augmentation, DINOv2 224 resize, 4 blocks", "bfree_dinov2_ft4", "bfree_dinov2_ft4_jpeg"),
    ("JPEG augmentation, MobileNetV3 224, 8 blocks", "bfree_cnn_10k_ft8", "bfree_cnn_10k_ft8_jpeg"),
    ("Input: 224 resize to 504 crop, no JPEG aug.", "bfree_dinov2_ft4", "bfree_dinov2_504_ft4"),
    ("Input: 224 resize to 504 crop, JPEG aug.", "bfree_dinov2_ft4_jpeg", "bfree_dinov2_504_ft4_jpeg"),
    ("Depth: 4 to 8 blocks, 504 crop, JPEG aug.", "bfree_dinov2_504_ft4_jpeg", "bfree_dinov2_504_ft8_jpeg"),
    ("Head: linear to MLP, 224 resize", "bfree_dinov2_ft4", "bfree_dinov2_ft4_mlp"),
]


def correct_per_pair(results, run):
    """Return {condition: Series of mean correctness per source pair}."""
    table = pd.read_csv(results / run / "predictions.csv", dtype={"source_id": str, "qf": str})
    if set(table["split"]) != {"validation"}:
        raise ValueError(f"{run}: expected validation predictions only")
    table["correct"] = (table["prediction"] == table["label"]).astype(float)
    pairs = table.groupby(["qf", "source_id"])["correct"].mean()
    return {qf: pairs[qf].sort_index() for qf in CONDITIONS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/model_comparison/ablation_intervals.csv"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=681)
    args = parser.parse_args()

    rows = []
    for question, before, after in COMPARISONS:
        first, second = correct_per_pair(args.results, before), correct_per_pair(args.results, after)
        ids = first["clean"].index
        for scores in (first, second):
            if any(not scores[qf].index.equals(ids) for qf in CONDITIONS):
                raise ValueError(f"{question}: the runs do not share the same pairs")
        picks = np.random.default_rng(args.seed).integers(0, len(ids), (args.bootstrap, len(ids)))
        gains = {qf: (second[qf] - first[qf]).to_numpy() for qf in CONDITIONS}
        gains["mean_of_5"] = np.mean([gains[qf] for qf in CONDITIONS], axis=0)
        for qf, gain in gains.items():
            low, high = np.percentile(gain[picks].mean(axis=1), [2.5, 97.5])
            base = first[qf].mean() if qf in first else np.mean([first[q].mean() for q in CONDITIONS])
            rows.append({"question": question, "before": before, "after": after, "qf": qf,
                         "pairs": len(ids), "accuracy_before": base, "accuracy_after": base + gain.mean(),
                         "change": gain.mean(), "ci_low": low, "ci_high": high})
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.drop(columns=["before", "after"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
