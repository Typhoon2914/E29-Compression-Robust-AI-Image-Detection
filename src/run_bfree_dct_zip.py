#!/usr/bin/env python3
"""Train/evaluate a DCT-based real-vs-generated detector directly from B-Free ZIPs.

No extraction and no network requests. Source image IDs are grouped across
real and generated classes. The published valid_list.csv is wholly contained
in train_list.csv: reserve those IDs for TEST, then construct an independent
training/validation split from the remaining IDs.

Example:
  python src/run_bfree_dct_zip.py --data-dir DataSet --n-train 2000 --n-val 400
  python src/run_bfree_dct_zip.py --data-dir DataSet --n-train 5000 --n-val 400

By default, TEST is never loaded or evaluated: --evaluate-test must be supplied
explicitly after model selection is complete.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Exactly the feature extractor used in the Defactify M1 pilot.
from run_defactify_dct_pilot import dct_features, jpeg_recompress


IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ID_RE = re.compile(r"(?<!\d)(\d{12})(?!\d)")
EXPECTED_MD5 = {
    "COCO_real_512.zip": "41741e8e81e61455d01455452fcf15ae",
    "SD2.1_selfconditioned.zip": "a96855ced782ce09b6139ba68af94dd0",
}


def read_ids(csv_path: Path) -> set[str]:
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "id" not in reader.fieldnames:
            raise ValueError(f"Expected an 'id' column in {csv_path}")
        ids: set[str] = set()
        for line, row in enumerate(reader, start=2):
            value = (row.get("id") or "").strip()
            if not value.isdecimal():
                raise ValueError(f"Invalid COCO ID at {csv_path}:{line}: {value!r}")
            key = value.zfill(12)
            if key in ids:
                raise ValueError(f"Duplicate COCO ID in {csv_path}: {key}")
            ids.add(key)
    return ids


def index_images(archive: zipfile.ZipFile, allowed_ids: set[str], label: str):
    """Index ZIP members in memory (no decompression and no extraction)."""
    result = {}
    duplicates = []
    skipped_examples = []
    total_images = 0
    for item in archive.infolist():
        if item.is_dir() or Path(item.filename).suffix.lower() not in IMAGE_TYPES:
            continue
        total_images += 1
        matches = set(ID_RE.findall(item.filename))
        candidate_ids = matches & allowed_ids
        if len(candidate_ids) != 1:
            if len(skipped_examples) < 6:
                skipped_examples.append(item.filename)
            continue
        image_id = next(iter(candidate_ids))
        if image_id in result:
            if len(duplicates) < 6:
                duplicates.append((image_id, result[image_id], item.filename))
            continue
        result[image_id] = item.filename
    print(
        f"{label}: {total_images:,} image members, "
        f"{len(result):,} unique official source IDs indexed.",
        flush=True,
    )
    if duplicates:
        examples = "\n".join(map(str, duplicates))
        raise ValueError(
            f"{label}: multiple image files match the same COCO ID. "
            "An unambiguous pairing rule is required before training.\n" + examples
        )
    if not result:
        raise ValueError(
            f"{label}: no 12-digit COCO IDs were matched in ZIP filenames. "
            "Run src/inspect_bfree_archives.py and inspect its member names. "
            "First unmatched examples:\n" + "\n".join(skipped_examples)
        )
    return result


def choose_splits(available, official_train, official_valid, seed, n_train, n_val, n_test):
    if not official_valid.issubset(official_train):
        raise ValueError("B-Free valid-list is not a subset of train-list; inspect manifests.")
    eligible = available & official_train
    test_pool = sorted(eligible & official_valid)
    develop_pool = sorted(eligible - official_valid)
    rng = random.Random(seed)
    rng.shuffle(develop_pool)
    rng.shuffle(test_pool)
    # Internal validation first, so scaling --n-train does not change evaluation IDs.
    if len(develop_pool) < n_val + n_train:
        raise ValueError(
            f"Not enough pairs outside held-out test for training+validation: "
            f"available={len(develop_pool):,}, requested={n_train + n_val:,}."
        )
    if len(test_pool) < n_test:
        raise ValueError(
            f"Not enough held-out test pairs: {len(test_pool):,} available, "
            f"{n_test:,} requested."
        )
    splits = {
        "train": sorted(develop_pool[n_val:n_val + n_train]),
        "validation": sorted(develop_pool[:n_val]),
        "test": sorted(test_pool[:n_test]),
    }
    assert not (set(splits["train"]) & set(splits["validation"]))
    assert not (set(splits["train"]) & set(splits["test"]))
    assert not (set(splits["validation"]) & set(splits["test"]))
    print(
        f"Available matched pairs: {len(eligible):,}; "
        f"development pool={len(develop_pool):,}; "
        f"reserved test pool={len(test_pool):,}.",
        flush=True,
    )
    return splits


def read_rgb(archive, member, size):
    with archive.open(member) as stream:
        encoded = stream.read()
    with Image.open(io.BytesIO(encoded)) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        return image.resize((size, size), Image.Resampling.BICUBIC).copy()


def samples_for(ids, archives, paths, size):
    for image_id in ids:
        for class_name, label in (("real", 0), ("generated", 1)):
            yield (
                image_id,
                label,
                read_rgb(archives[class_name], paths[class_name][image_id], size),
            )


def feature_set(ids, archives, paths, size, qf):
    xx, yy = [], []
    for image_id, label, rgb in samples_for(ids, archives, paths, size):
        image = jpeg_recompress(rgb, qf)
        xx.append(dct_features(image))
        yy.append(label)
    return np.stack(xx), np.asarray(yy, dtype=int)


def metrics(y, probabilities):
    predicted = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "f1_generated": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_real": int(sum(y == 0)),
        "n_generated": int(sum(y == 1)),
    }


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("DataSet"))
    parser.add_argument("--real-zip", type=Path)
    parser.add_argument("--generated-zip", type=Path)
    parser.add_argument("--train-list", type=Path)
    parser.add_argument("--valid-list", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("results/bfree_dct"))
    parser.add_argument("--n-train", type=int, default=2000, help="Number of source pairs for fitting")
    parser.add_argument("--n-val", type=int, default=400, help="Number of source pairs for validation")
    parser.add_argument("--n-test", type=int, default=400, help="Number of reserved test pairs")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=681)
    parser.add_argument("--qfs", type=int, nargs="*", default=[95, 75, 50, 30])
    parser.add_argument(
        "--evaluate-test", action="store_true",
        help="Explicitly evaluate the held-out test partition; use only for final assessment.",
    )
    args = parser.parse_args()
    if min(args.n_train, args.n_val, args.n_test) < 1:
        parser.error("All sample sizes must be positive")
    if args.image_size < 8 or args.image_size % 8:
        parser.error("--image-size must be a multiple of 8 and at least 8")
    if any(q < 1 or q > 100 for q in args.qfs):
        parser.error("JPEG quality factors must be between 1 and 100")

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
        f"valid={len(official_valid):,}, overlap={len(official_train & official_valid):,}",
        flush=True,
    )

    with zipfile.ZipFile(real_path, "r") as real_archive, zipfile.ZipFile(gen_path, "r") as gen_archive:
        archives = {"real": real_archive, "generated": gen_archive}
        allowed = official_train | official_valid
        paths = {
            "real": index_images(real_archive, allowed, "COCO real"),
            "generated": index_images(gen_archive, allowed, "SD 2.1 generated"),
        }
        available = set(paths["real"]) & set(paths["generated"])
        selected = choose_splits(
            available, official_train, official_valid, args.seed,
            args.n_train, args.n_val, args.n_test,
        )

        print(f"Training on {len(selected['train']):,} pairs ({2*len(selected['train']):,} images)", flush=True)
        x_train, y_train = feature_set(
            selected["train"], archives, paths, args.image_size, qf=None
        )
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
                    f"AUC={record['roc_auc']:.3f}",
                    flush=True,
                )

    metadata = {
        "dataset": "B-Free real COCO 512 and SD2.1 self-conditioned, GRIP-UNINA",
        "dataset_url": "https://grip-unina.github.io/B-Free/",
        "zip_files": [
            {"name": p.name, "bytes": p.stat().st_size, "published_md5": EXPECTED_MD5.get(p.name)}
            for p in (real_path, gen_path)
        ],
        "manifest_files": [train_path.name, valid_path.name],
        "seed": args.seed,
        "sample_pairs": {k: len(v) for k, v in selected.items()},
        "image_size": args.image_size,
        "n_features": int(x_train.shape[1]),
        "feature_protocol": "same as M1 Defactify: 8x8 Y DCT 64 means + 64 stds + 5 intensity statistics",
        "training": "clean images; StandardScaler + class-balanced LogisticRegression",
        "jpeg_quality_factors": args.qfs,
        "jpeg_subsampling": "4:4:4",
        "test_evaluated": args.evaluate_test,
        "elapsed_seconds": round(time.perf_counter() - clock, 2),
        "limitations": [
            "Dataset origin differs from Defactify; comparison requires equal evaluation data.",
            "Original file formats/encoding histories may remain detectable despite matching source content.",
            "DCT is computed from decoded pixels, not extracted from JPEG bitstreams.",
            "Use test only after model selection; do not repeatedly tune to test.",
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
           title="B-Free DCT baseline under JPEG compression")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "accuracy_vs_qf.png", dpi=160)
    plt.close(fig)
    print(f"Saved model and results: {args.out_dir.resolve()}", flush=True)
    print(f"Elapsed: {metadata['elapsed_seconds']} seconds", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
