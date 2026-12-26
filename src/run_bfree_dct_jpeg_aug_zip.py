#!/usr/bin/env python3
"""Train a JPEG-augmented B-Free DCT + logistic-regression detector.

Companion to ``src/run_bfree_dct_zip.py``. Keep the original clean-trained
script and checkpoint untouched. It imports the exact baseline feature
extractor, paired source-ID splitting, and evaluation protocol.

By default every *training* image contributes five 133-D feature vectors:
original decoded image (clean) and JPEG-recompressed QF95/75/50/30.
This trains one fixed classifier on all quality conditions. It does not
retrain one classifier per JPEG QF or use validation/test in fitting.

Quick example (after placing this file in src/):
  python src/run_bfree_dct_jpeg_aug_zip.py --data-dir DataSet \
    --n-train 10000 --n-val 400 --n-test 400 --image-size 512 \
    --out-dir results/bfree_dct_10k_512_jpeg_aug

For a faster pilot with one deterministically chosen quality per source pair,
use ``--jpeg-aug-mode single``. Both members of a pair receive the same QF,
so compression quality cannot directly reveal the class label.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import zipfile
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_bfree_dct_zip import (
    EXPECTED_MD5,
    choose_splits,
    dct_features,
    feature_set,
    index_images,
    jpeg_recompress,
    metrics,
    read_ids,
    samples_for,
    write_csv,
)


def train_features(ids, archives, paths, size, qfs, seed, aug_mode):
    """Features for clean + compressed views, never including eval IDs.

    'all' uses all requested JPEG qualities plus clean for each *source pair*;
    'single' assigns one uniformly sampled condition to each source pair.
    The quality assignment is class-independent and reproducible.
    """
    qualities = [None] + list(qfs)
    rng = random.Random(seed)
    selected_by_id = {image_id: rng.choice(qualities) for image_id in sorted(ids)}
    feature_rows = []
    labels = []
    condition_counts = {"clean" if quality is None else str(quality): 0 for quality in qualities}
    for i, (image_id, label, rgb) in enumerate(samples_for(ids, archives, paths, size), start=1):
        selected_qualities = qualities if aug_mode == "all" else [selected_by_id[image_id]]
        for qf in selected_qualities:
            converted = jpeg_recompress(rgb, qf)
            feature_rows.append(dct_features(converted))
            labels.append(label)
            key = "clean" if qf is None else str(qf)
            condition_counts[key] += 1
        if i % 2000 == 0:
            print(f"  Prepared {i:,} training images / {len(feature_rows):,} feature vectors", flush=True)
    if not feature_rows:
        raise ValueError("No training features were extracted")
    return np.stack(feature_rows), np.asarray(labels, dtype=int), condition_counts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("DataSet"))
    parser.add_argument("--real-zip", type=Path)
    parser.add_argument("--generated-zip", type=Path)
    parser.add_argument("--train-list", type=Path)
    parser.add_argument("--valid-list", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("results/bfree_dct_jpeg_aug"))
    parser.add_argument("--n-train", type=int, default=10000, help="Unique training source pairs")
    parser.add_argument("--n-val", type=int, default=400, help="Independent validation source pairs")
    parser.add_argument("--n-test", type=int, default=400, help="Reserved test source pairs")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=681)
    parser.add_argument("--qfs", type=int, nargs="*", default=[95, 75, 50, 30])
    parser.add_argument(
        "--jpeg-aug-mode", choices=["all", "single"], default="all",
        help="all: one clean+each-QF view per training image; single: one random view per source pair",
    )
    parser.add_argument(
        "--evaluate-test", action="store_true",
        help="Evaluate reserved test ONLY after model selection is finished",
    )
    args = parser.parse_args(argv)
    if min(args.n_train, args.n_val, args.n_test) < 1:
        parser.error("All source-pair counts must be positive")
    if args.image_size < 8 or args.image_size % 8:
        parser.error("--image-size must be a multiple of 8 and at least 8")
    if len(args.qfs) != len(set(args.qfs)) or any(q < 1 or q > 100 for q in args.qfs):
        parser.error("--qfs must contain unique integers from 1 to 100")
    if not args.qfs:
        parser.error("At least one QF is needed for a JPEG-augmentation experiment")
    return args


def main(argv=None):
    args = parse_args(argv)
    real_path = args.real_zip or args.data_dir / "COCO_real_512.zip"
    gen_path = args.generated_zip or args.data_dir / "SD2.1_selfconditioned.zip"
    train_path = args.train_list or args.data_dir / "train_list.csv"
    valid_path = args.valid_list or args.data_dir / "valid_list.csv"
    for path in (real_path, gen_path, train_path, valid_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required local file: {path.resolve()}")

    clock = time.perf_counter()
    official_train = read_ids(train_path)
    official_valid = read_ids(valid_path)
    print(
        f"Official manifests: train={len(official_train):,}, "
        f"valid={len(official_valid):,}, "
        f"overlap={len(official_train & official_valid):,}",
        flush=True,
    )
    with zipfile.ZipFile(real_path) as real_archive, zipfile.ZipFile(gen_path) as gen_archive:
        archives = {"real": real_archive, "generated": gen_archive}
        allowed = official_train | official_valid
        paths = {
            "real": index_images(real_archive, allowed, "COCO real"),
            "generated": index_images(gen_archive, allowed, "SD 2.1 generated"),
        }
        available = set(paths["real"]) & set(paths["generated"])
        selected = choose_splits(
            available, official_train, official_valid,
            args.seed, args.n_train, args.n_val, args.n_test,
        )
        n_train_images = 2 * len(selected["train"])
        print(
            f"JPEG-augmented fitting: {args.n_train:,} source pairs / "
            f"{n_train_images:,} unique images; mode={args.jpeg_aug_mode}; "
            f"train QFs=clean,{','.join(map(str,args.qfs))}",
            flush=True,
        )
        x_train, y_train, counts = train_features(
            selected["train"], archives, paths, args.image_size,
            args.qfs, args.seed, args.jpeg_aug_mode,
        )
        print(f"Training classifier on {len(y_train):,} feature vectors; conditions={counts}", flush=True)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed),
        )
        model.fit(x_train, y_train)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, args.out_dir / "bfree_dct_logreg.joblib")

        results = []
        evaluated = ("validation", "test") if args.evaluate_test else ("validation",)
        for split in evaluated:
            for quality in [None] + args.qfs:
                x, y = feature_set(selected[split], archives, paths, args.image_size, quality)
                probabilities = model.predict_proba(x)[:, 1]
                record = {
                    "split": split,
                    "qf": "clean" if quality is None else quality,
                    **metrics(y, probabilities),
                }
                results.append(record)
                print(
                    f"{split:10} QF={str(record['qf']):5} "
                    f"acc={record['accuracy']:.3f} "
                    f"balanced={record['balanced_accuracy']:.3f} "
                    f"AUC={record['roc_auc']:.3f}", flush=True,
                )

    metadata = {
        "dataset": "B-Free real COCO 512 and SD2.1 self-conditioned, GRIP-UNINA",
        "dataset_url": "https://grip-unina.github.io/B-Free/",
        "zip_files": [
            {"name": p.name, "bytes": p.stat().st_size,
             "published_md5": EXPECTED_MD5.get(p.name)}
            for p in (real_path, gen_path)
        ],
        "manifest_files": [train_path.name, valid_path.name],
        "seed": args.seed,
        "sample_pairs": {key: len(ids) for key, ids in selected.items()},
        "image_size": args.image_size,
        "n_features": int(x_train.shape[1]),
        "feature_protocol": "8x8 luminance DCT; 64 means + 64 stds + 5 intensity statistics",
        "training": "JPEG-augmented features; StandardScaler + class-balanced LogisticRegression",
        "jpeg_augmentation": True,
        "jpeg_augmentation_mode": args.jpeg_aug_mode,
        "jpeg_augmentation_quality_factors": ["clean"] + args.qfs,
        "jpeg_augmentation_sampling": (
            "All clean and compressed views per image"
            if args.jpeg_aug_mode == "all"
            else "One fixed seeded random quality per paired source ID; same QF for both labels"
        ),
        "training_feature_vectors": len(y_train),
        "training_conditions_counts": counts,
        "jpeg_quality_factors": args.qfs,
        "jpeg_subsampling": "4:4:4",
        "test_evaluated": args.evaluate_test,
        "elapsed_seconds": round(time.perf_counter() - clock, 2),
        "limitations": [
            "Same source pairs as clean-only baseline but augmented training has multiple image views.",
            "DCT is extracted from decoded pixels, not directly from JPEG bitstreams.",
            "File-format and processing shortcuts may remain; no cross-generator evaluation.",
            "Sealed test must not be evaluated during model selection.",
        ],
    }
    (args.out_dir / "experiment.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    records = []
    for split in ("train", "validation", "test"):
        for image_id in selected[split]:
            records.extend([
                {"split": split, "source_id": image_id, "label": label,
                 "zip_member": paths[kind][image_id]}
                for kind, label in (("real", 0), ("generated", 1))
            ])
    write_csv(args.out_dir / "manifest.csv", records)
    write_csv(args.out_dir / "metrics.csv", results)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for split in evaluated:
        rows = sorted(
            (r for r in results if r["split"] == split and r["qf"] != "clean"),
            key=lambda r: int(r["qf"]),
        )
        if rows:
            ax.plot(
                [int(r["qf"]) for r in rows],
                [r["balanced_accuracy"] * 100 for r in rows],
                marker="o", label=split,
            )
    ax.set(xlabel="JPEG quality factor", ylabel="Balanced accuracy (%)",
           title="B-Free DCT with JPEG-augmented training")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "accuracy_vs_qf.png", dpi=160)
    plt.close(fig)

    # An additional categorical chart includes the clean condition, unlike
    # the legacy QF-only plot whose horizontal axis is numeric.
    conditions = ["clean"] + [str(q) for q in args.qfs]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for split in evaluated:
        by_condition = {str(row["qf"]): row for row in results if row["split"] == split}
        ax.plot(
            conditions,
            [by_condition[condition]["balanced_accuracy"] * 100 for condition in conditions],
            marker="o", label=split,
        )
    ax.set(xlabel="Evaluation condition", ylabel="Balanced accuracy (%)",
           title="JPEG-augmented DCT: clean and recompressed evaluation")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "accuracy_by_condition.png", dpi=160)
    plt.close(fig)
    print(f"Saved model and results: {args.out_dir.resolve()}", flush=True)
    print(f"Elapsed: {metadata['elapsed_seconds']} seconds", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
