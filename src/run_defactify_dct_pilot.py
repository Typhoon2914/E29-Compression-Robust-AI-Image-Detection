#!/usr/bin/env python3
"""Balanced real-data DCT/JPEG pilot using three Defactify Parquet shards.

From repository root:
    python src/run_defactify_dct_pilot.py --data-dir DataSet/Defactify

Creates results/defactify_pilot/metrics.csv, selected_manifest.csv,
experiment.json and accuracy_vs_qf.png. No images are uploaded or modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from scipy.fft import dctn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from joblib import dump


def normalize_caption(value):
    return " ".join((value or "").casefold().split())


def read_metadata(path):
    pf = pq.ParquetFile(path)
    required = {"Caption", "Image", "Label_A", "Label_B"}
    if not required.issubset(pf.schema_arrow.names):
        raise ValueError(f"{path}: missing columns {required - set(pf.schema_arrow.names)}")
    rows = []
    index = 0
    for batch in pf.iter_batches(batch_size=2048, columns=["Caption", "Label_A", "Label_B"]):
        data = batch.to_pydict()
        for caption, label, generator in zip(data["Caption"], data["Label_A"], data["Label_B"]):
            if label not in (0, 1) or not isinstance(generator, int):
                raise ValueError(f"{path}: unexpected label at row {index}")
            rows.append({
                "row": index, "label": label, "generator": generator,
                "caption": normalize_caption(caption),
            })
            index += 1
    return rows


def balanced_sample(rows, count, seed):
    """Select count real + count fake, approximately evenly across generators."""
    rng = random.Random(seed)
    real = [r for r in rows if r["label"] == 0]
    groups = {}
    for row in rows:
        if row["label"] == 1:
            groups.setdefault(row["generator"], []).append(row)
    if len(real) < count or sum(map(len, groups.values())) < count:
        raise ValueError(f"Too few usable examples to choose {count} per class")
    selected = rng.sample(real, count)
    generators = sorted(groups)
    for group in groups.values():
        rng.shuffle(group)
    chosen_fake = []
    while len(chosen_fake) < count:
        advanced = False
        for generator in generators:
            if groups[generator] and len(chosen_fake) < count:
                chosen_fake.append(groups[generator].pop())
                advanced = True
        if not advanced:
            raise RuntimeError("Unable to sample generated class")
    return sorted(selected + chosen_fake, key=lambda row: row["row"])


def load_images(path, selected, image_size):
    """Access selected embedded-image bytes with bounded memory."""
    selected_indices = {row["row"] for row in selected}
    images = {}
    index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["Image"]):
        for relative in range(batch.num_rows):
            if index in selected_indices:
                image_data = batch.column(0)[relative].as_py()
                if not isinstance(image_data, dict) or not image_data.get("bytes"):
                    raise ValueError(f"Missing embedded image bytes: {path}, row {index}")
                with Image.open(io.BytesIO(image_data["bytes"])) as raw:
                    rgb = ImageOps.exif_transpose(raw).convert("RGB")
                    images[index] = rgb.resize(
                        (image_size, image_size), Image.Resampling.BICUBIC
                    ).copy()
            index += 1
    if len(images) != len(selected_indices):
        raise RuntimeError(f"Missing image rows in {path}")
    return images


def jpeg_recompress(rgb, quality):
    if quality is None:
        return rgb
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality, subsampling=0)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


def dct_features(rgb):
    pixels = np.asarray(rgb.convert("YCbCr"), dtype=np.float32)[:, :, 0] / 255.0
    h, w = pixels.shape
    blocks = pixels.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    values = np.log1p(np.abs(dctn(blocks, axes=(-2, -1), type=2, norm="ortho")))
    features = values.reshape(-1, 64)
    intensity = np.array([
        pixels.mean(), pixels.std(),
        np.percentile(pixels, 5), np.percentile(pixels, 50),
        np.percentile(pixels, 95),
    ], dtype=np.float32)
    return np.concatenate([
        features.mean(axis=0), features.std(axis=0), intensity
    ]).astype(np.float32)


def metrics(labels, probabilities):
    predicted = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "f1_generated": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n_real": int(sum(labels == 0)),
        "n_generated": int(sum(labels == 1)),
    }


def save_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("DataSet/Defactify"))
    p.add_argument("--out-dir", type=Path, default=Path("results/defactify_pilot"))
    p.add_argument("--n-train", type=int, default=200, help="Per class")
    p.add_argument("--n-validation", type=int, default=100, help="Per class")
    p.add_argument("--n-test", type=int, default=100, help="Per class")
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=681)
    p.add_argument("--validation-only", action="store_true", help="Do not load or evaluate held-out test images; use this for scaling/tuning experiments.")
    p.add_argument("--qfs", type=int, nargs="*", default=[95, 75, 50, 30])
    args = p.parse_args()
    if args.image_size <= 0 or args.image_size % 8:
        p.error("--image-size must be a positive multiple of eight")
    if min(args.n_train, args.n_validation, args.n_test) <= 0:
        p.error("All per-class sample sizes must be positive")
    if any(q < 1 or q > 100 for q in args.qfs):
        p.error("JPEG quality factor must be in [1, 100]")
    shards = {
        "train": args.data_dir / "train-00000-of-00007.parquet",
        "validation": args.data_dir / "validation-00000-of-00002.parquet",
        "test": args.data_dir / "test-00000-of-00008.parquet",
    }
    for path in shards.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing shard: {path.resolve()}")

    source_rows = {split: read_metadata(path) for split, path in shards.items()}
    # Cross-split exact-caption duplicates: retain train first, then validation,
    # then test. This does not detect visually similar or differently worded images.
    prior_captions = set()
    filtered = {}
    excluded = {}
    for split in ("train", "validation", "test"):
        original = source_rows[split]
        kept = [
            row for row in original
            if row["caption"] and row["caption"] not in prior_captions
        ]
        excluded[split] = len(original) - len(kept)
        prior_captions.update(row["caption"] for row in kept)
        filtered[split] = kept

    counts = {
        "train": args.n_train,
        "validation": args.n_validation,
        "test": args.n_test,
    }
    selected = {
        split: balanced_sample(filtered[split], count, args.seed + 19 * i)
        for i, (split, count) in enumerate(counts.items())
    }
    active_splits = ("train", "validation") if args.validation_only else ("train", "validation", "test")
    images = {}
    for split in active_splits:
        print(f"Reading {split}: {len(selected[split])} selected images...", flush=True)
        images[split] = load_images(shards[split], selected[split], args.image_size)

    manifest = []
    pixel_hash_split = {}
    for split in active_splits:
        for row in selected[split]:
            image_hash = hashlib.sha256(images[split][row["row"]].tobytes()).hexdigest()
            if image_hash in pixel_hash_split and pixel_hash_split[image_hash] != split:
                raise RuntimeError(f"Identical image pixels found across splits: {split}")
            pixel_hash_split[image_hash] = split
            manifest.append({
                "split": split,
                "parquet_file": shards[split].name,
                "parquet_row_0based": row["row"],
                "label_a": row["label"],
                "label_b": row["generator"],
                "caption_sha256": hashlib.sha256(row["caption"].encode()).hexdigest(),
                "normalized_pixel_sha256": image_hash,
            })

    def make_features(split, quality):
        x = np.stack([
            dct_features(jpeg_recompress(images[split][row["row"]], quality))
            for row in selected[split]
        ])
        y = np.asarray([row["label"] for row in selected[split]], dtype=int)
        return x, y

    print("Training classical DCT/logistic regression detector...", flush=True)
    x_train, y_train = make_features("train", None)
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed),
    )
    classifier.fit(x_train, y_train)

    # Persist the complete StandardScaler + LogisticRegression pipeline.
    # A joblib checkpoint is executable Python deserialization: load only
    # checkpoints produced locally by this trusted project.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "dct_logreg.joblib"
    dump(classifier, model_path)
    model_metadata = {
        "model_path": model_path.name,
        "model_type": "StandardScaler + LogisticRegression",
        "train_split": "train",
        "train_image_count": len(y_train),
        "n_features": int(x_train.shape[1]),
        "preprocessing": {
            "resize": [args.image_size, args.image_size],
            "resize_method": "PIL BICUBIC",
            "color_channel": "Pillow YCbCr / Y",
            "block_size": 8,
            "transform": "orthonormal DCT-II",
            "features": "mean and std of log1p(abs(DCT)) at 64 frequencies plus 5 Y statistics",
            "jpeg_test_subsampling": "4:4:4",
        },
        "seed": args.seed,
        "dataset": "Defactify, first training Parquet shard",
        "note": "Trained on clean images only; original test images are not used for fitting.",
    }
    (args.out_dir / "model_metadata.json").write_text(
        json.dumps(model_metadata, indent=2) + "\n", encoding="utf-8"
    )
    print("Saved trained classical model:", model_path.resolve(), flush=True)

    evaluations = []
    for split in (("validation",) if args.validation_only else ("validation", "test")):
        for quality in [None] + args.qfs:
            x, y = make_features(split, quality)
            probabilities = classifier.predict_proba(x)[:, 1]
            record = {
                "split": split, "qf": "clean" if quality is None else quality,
                **metrics(y, probabilities),
            }
            evaluations.append(record)
            print(
                f"{split:10} | {str(record['qf']):5} | "
                f"accuracy={record['accuracy']:.3f} | "
                f"balanced={record['balanced_accuracy']:.3f} | "
                f"AUC={record['roc_auc']:.3f}",
                flush=True,
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.out_dir / "metrics.csv", evaluations)
    save_csv(args.out_dir / "selected_manifest.csv", manifest)
    config = {
        "dataset": "Rajarshi-Roy-research/Defactify_Image_Dataset",
        "shards": {k: str(v) for k, v in shards.items()},
        "seed": args.seed,
        "validation_only": args.validation_only,
        "image_size": args.image_size,
        "per_class_counts": counts,
        "jpeg_quality_factors": args.qfs,
        "jpeg_chroma_subsampling": "4:4:4",
        "cross_split_caption_excluded_rows": excluded,
        "features": "8x8 luminance DCT-II, 64 means + 64 stds of log(1+|coeff|), 5 intensity statistics",
        "classifier": "StandardScaler + LogisticRegression, threshold=0.5",
        "limitations": [
            "Single Parquet shard from each official split; not full dataset.",
            "Exact caption cross-split matches removed; near-duplicate scan not exhaustive.",
            "DCT computed on decoded/resized pixels, not quantized JPEG bitstream coefficients.",
            "Possible generator or source-domain biases must be investigated.",
        ],
    }
    (args.out_dir / "experiment.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7.5, 4.5))
    for split in (("validation",) if args.validation_only else ("validation", "test")):
        records = sorted(
            (x for x in evaluations if x["split"] == split and x["qf"] != "clean"),
            key=lambda x: int(x["qf"]),
        )
        plt.plot(
            [int(x["qf"]) for x in records],
            [100 * x["balanced_accuracy"] for x in records],
            marker="o",
            label=split,
        )
    plt.xlabel("JPEG quality factor (higher means less compression)")
    plt.ylabel("Balanced accuracy (%)")
    plt.title("DCT baseline under JPEG recompression")
    plt.ylim(0, 100)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out_dir / "accuracy_vs_qf.png", dpi=160)
    plt.close()
    print("Saved results:", args.out_dir.resolve())


if __name__ == "__main__":
    main()
