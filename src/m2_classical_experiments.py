#!/usr/bin/env python3
"""E29 M2 classical experiments on B-Free ZIPs (NO TEST EVALUATION).

Usage from repo root:
  python src/m2_classical_experiments.py e0 --data-dir DataSet
  python src/m2_classical_experiments.py e1 --data-dir DataSet
  python src/m2_classical_experiments.py e2 --data-dir DataSet --family logistic --c 0.1
  python src/m2_classical_experiments.py e3 --data-dir DataSet --features f1 --c 0.1

E0 diagnostics use the historical 5k model and its manifest.
E1 grouped-CV Logistic Regression vs Linear SVM vs RBF SVM.
E2 fixed-classifier F0/F1/F2 feature ablation.
E3 equal-source-volume clean-only vs balanced mixed-QF training.

Results are locally saved and git-ignored. Does not access sealed test images.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from m2_features import FEATURE_DIMS, FEATURE_SCHEMA, extended_dct_features, select_features
from run_bfree_dct_zip import index_images, read_ids, choose_splits, jpeg_recompress

QFS = [None, 95, 75, 50, 30]
QUALITIES = ["clean", "95", "75", "50", "30"]


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def new_estimator(family, c=1.0, gamma="scale"):
    if family == "logistic":
        base = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
    elif family == "linear":
        base = LinearSVC(C=c, class_weight="balanced", max_iter=10000)
    elif family == "rbf":
        base = SVC(C=c, gamma=gamma, kernel="rbf", class_weight="balanced")
    else:
        raise ValueError(f"Unsupported classifier {family}")
    return make_pipeline(StandardScaler(), base)


def eval_scores(model, x, y):
    scores = np.asarray(model.decision_function(x), dtype=float)
    pred = (scores >= 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return scores, pred, {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "f1_generated": float(f1_score(y, pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predicted_generated_fraction": float(pred.mean()),
        "real_score_median": float(np.median(scores[y == 0])),
        "fake_score_median": float(np.median(scores[y == 1])),
    }


def zip_signature(path):
    stat = path.stat()
    return {"name": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def read_manifest(path, official_test):
    ids = {"train": set(), "validation": set()}
    labels = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split = row["split"]
            if split == "test":
                continue
            if split not in ids:
                raise ValueError(f"Unrecognized manifest split: {split}")
            image_id = row["source_id"]
            if image_id in official_test:
                raise ValueError("A reserved B-Free test ID appears in historical development manifest")
            ids[split].add(image_id)
            labels.setdefault((split, image_id), set()).add(int(row["label"]))
    for key, values in labels.items():
        if values != {0, 1}:
            raise ValueError(f"Manifest source pair incomplete: {key}")
    if ids["train"] & ids["validation"]:
        raise ValueError("Source-ID leakage in manifest")
    if not ids["train"] or not ids["validation"]:
        raise ValueError("Manifest lacks train or validation")
    return {key: sorted(values) for key, values in ids.items()}


class PairedZipCache:
    def __init__(self, args):
        self.args = args
        data = args.data_dir
        real_path = data / "COCO_real_512.zip"
        fake_path = data / "SD2.1_selfconditioned.zip"
        train_path = data / "train_list.csv"
        valid_path = data / "valid_list.csv"
        for path in (real_path, fake_path, train_path, valid_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing local data: {path.resolve()}")
        train_ids, valid_ids = read_ids(train_path), read_ids(valid_path)
        if not valid_ids.issubset(train_ids):
            raise ValueError("Unexpected B-Free official manifest overlap")
        self.archives = {
            "real": zipfile.ZipFile(real_path),
            "fake": zipfile.ZipFile(fake_path),
        }
        self.paths = {
            "real": index_images(self.archives["real"], train_ids, "COCO real"),
            "fake": index_images(self.archives["fake"], train_ids, "SD2.1 fake"),
        }
        available = set(self.paths["real"]) & set(self.paths["fake"])
        selected = choose_splits(
            available, train_ids, valid_ids,
            args.seed, args.n_train, args.n_val, args.n_test,
        )
        if args.experiment == "e0":
            selected.update(read_manifest(args.manifest, valid_ids))
        self.splits = selected
        self.cache_dir = args.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        fingerprint = {
            "schema": FEATURE_SCHEMA,
            "size": args.image_size, "seed": args.seed,
            "real_zip": zip_signature(real_path), "fake_zip": zip_signature(fake_path),
            "source_id_hashes": {
                split: hashlib.sha256(",".join(ids).encode()).hexdigest()
                for split, ids in selected.items()
                if split in ("train", "validation")
            },
        }
        self.cache_key = hashlib.sha256(
            json.dumps(fingerprint, sort_keys=True).encode()
        ).hexdigest()[:16]
        self.folder = self.cache_dir / self.cache_key
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "cache_config.json").write_text(
            json.dumps(fingerprint, indent=2), encoding="utf-8"
        )
        # Save source identifiers, but NO compressed images, model scores, or test labels.
        (args.out_dir / "split_registry.json").write_text(
            json.dumps({
                "training_ids": selected["train"], "validation_ids": selected["validation"],
                "sealed_test_pool_size": len(valid_ids),
                "reserved_test_ids_used": False,
                "seed": args.seed,
                "cache_key": self.cache_key,
                "manifest_source": str(args.manifest) if args.experiment == "e0" else "source-ID grouped split",
            }, indent=2) + "\n", encoding="utf-8"
        )

    def close(self):
        for archive in self.archives.values():
            archive.close()

    def _rgb(self, kind, source_id):
        from io import BytesIO
        zipfile_obj = self.archives[kind]
        with zipfile_obj.open(self.paths[kind][source_id]) as source:
            blob = source.read()
        with Image.open(BytesIO(blob)) as raw:
            return ImageOps.exif_transpose(raw).convert("RGB").resize(
                (self.args.image_size, self.args.image_size),
                Image.Resampling.BICUBIC,
            )

    def matrix(self, split, quality=None, mixed=False):
        if split == "test":
            raise ValueError("Sealed test cannot be accessed in M2 classical experiments")
        name = f"{split}_{'mixed' if mixed else str(quality)}.npz"
        path = self.folder / name
        if path.is_file():
            with np.load(path, allow_pickle=False) as raw:
                return raw["x"], raw["y"], raw["ids"].astype(str)
        ids = self.splits[split]
        if mixed:
            if split != "train":
                raise ValueError("Mixed-QF augmentation applies to training only")
            # Each paired content ID gets one quality. Exactly the same quality
            # is applied to real and fake, and each ID receives equal weight.
            order = np.random.default_rng(self.args.seed).permutation(len(ids))
            assignments = {ids[int(ix)]: QFS[k % len(QFS)]
                           for k, ix in enumerate(order)}
        x, y, source_ids = [], [], []
        for i, image_id in enumerate(ids):
            qf = assignments[image_id] if mixed else quality
            for kind, label in (("real", 0), ("fake", 1)):
                rgb = self._rgb(kind, image_id)
                rgb = jpeg_recompress(rgb, qf)
                x.append(extended_dct_features(rgb))
                y.append(label)
                source_ids.append(image_id)
            if (i + 1) % 1000 == 0:
                print(f"{split} {name}: {i + 1:,}/{len(ids):,} source pairs", flush=True)
        matrix = np.stack(x).astype(np.float32)
        labels = np.asarray(y, dtype=np.int8)
        groups = np.asarray(source_ids, dtype="<U12")
        np.savez_compressed(path, x=matrix, y=labels, ids=groups)
        return matrix, labels, groups


def evaluation(cache, model, experiment, name, features):
    rows, predictions = [], []
    for qf, label in zip(QFS, QUALITIES):
        full, y, ids = cache.matrix("validation", quality=qf)
        x = select_features(full, features)
        scores, pred, info = eval_scores(model, x, y)
        row = {"experiment": experiment, "model": name, "features": features,
               "split": "validation", "qf": label, **info}
        rows.append(row)
        print(f"{name} {features} qf={label:5} AUC={info['roc_auc']:.3f} "
              f"balanced={info['balanced_accuracy']:.3f}", flush=True)
        for source_id, truth, score, decision in zip(ids, y, scores, pred):
            predictions.append({
                "experiment": experiment, "model": name, "features": features,
                "source_id": str(source_id), "split": "validation",
                "qf": label, "label": int(truth),
                "score": float(score), "prediction": int(decision),
                "score_kind": "decision_margin",
            })
    return rows, predictions


def plot_curves(rows, destination):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    keys = sorted(set((row["model"], row["features"]) for row in rows))
    for name, level in keys:
        subset = [r for r in rows if (r["model"], r["features"]) == (name, level)]
        order = {q: i for i, q in enumerate(QUALITIES)}
        subset.sort(key=lambda r: order[r["qf"]])
        ax.plot(range(len(subset)), [r["roc_auc"] for r in subset],
                marker="o", label=f"{name} {level}")
    ax.axhline(0.5, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(QUALITIES)), QUALITIES)
    ax.set(xlabel="JPEG quality factor", ylabel="Validation ROC-AUC")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def run_e0(cache, args):
    if not args.model_path.is_file():
        raise FileNotFoundError(f"Historical model not found: {args.model_path}")
    # joblib deserialization can execute arbitrary code. Only load locally
    # generated, user-trusted checkpoint files.
    model = joblib.load(args.model_path)
    train_x, train_y, _ = cache.matrix("train")
    _, _, train_info = eval_scores(model, select_features(train_x, "f0"), train_y)
    rows, predictions = evaluation(cache, model, "e0", "historical_logistic", "f0")
    rows.insert(0, {"experiment": "e0", "model": "historical_logistic", "features": "f0",
                    "split": "train", "qf": "clean", **train_info})
    print("Historical model clean training AUC:", round(train_info["roc_auc"], 4))
    save_csv(args.out_dir / "metrics.csv", rows)
    save_csv(args.out_dir / "predictions.csv", predictions)
    plot_curves(rows, args.out_dir / "auc_by_qf.png")
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.3), sharey=True)
    for ax, label in zip(axes, QUALITIES):
        samples = [row for row in predictions if row["qf"] == label]
        for cls, name in [(0, "real"), (1, "generated")]:
            z = [row["score"] for row in samples if row["label"] == cls]
            ax.hist(z, bins=22, density=True, alpha=0.45, label=name)
        ax.set_title(f"QF {label}")
        ax.set_xlabel("Decision margin")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out_dir / "score_distributions.png", dpi=150)
    plt.close(fig)


def run_e1(cache, args):
    full, y, ids = cache.matrix("train")
    x = select_features(full, "f0")
    # Same predeclared source subset for all CV candidates.
    cv_ids = set(np.random.default_rng(args.seed + 101).choice(cache.splits["train"], size=args.cv_pairs, replace=False).tolist())
    chosen = np.array([source in cv_ids for source in ids])
    cv_x, cv_y, cv_groups = x[chosen], y[chosen], ids[chosen]
    if len(set(cv_groups)) < 3:
        raise ValueError("At least three source IDs required for grouped CV")
    folds = GroupKFold(n_splits=3)
    configs = {
        "logistic": [(c, "scale") for c in ([0.1, 1] if args.quick else [.001, .01, .1, 1, 10, 100])],
        "linear": [(c, "scale") for c in ([.1, 1] if args.quick else [.1, 1, 10, 100])],
        "rbf": [(c, gamma) for c in ([.1, 1] if args.quick else [.1, 1, 10, 100])
                for gamma in (["scale", .01] if args.quick else ["scale", .001, .01, .1])],
    }
    search = []
    winners = {}
    for family, options in configs.items():
        for c, gamma in options:
            t0 = time.perf_counter()
            model = new_estimator(family, c, gamma)
            scores = cross_val_score(
                model, cv_x, cv_y, groups=cv_groups, cv=folds, scoring="roc_auc", n_jobs=1,
            )
            record = {
                "family": family, "c": c, "gamma": gamma,
                "cv_auc_mean": float(scores.mean()),
                "cv_auc_std": float(scores.std()),
                "cv_auc_fold1": float(scores[0]), "cv_auc_fold2": float(scores[1]),
                "cv_auc_fold3": float(scores[2]),
                "seconds": round(time.perf_counter() - t0, 3),
            }
            search.append(record)
            print(f"CV {family:8} C={c:<7} gamma={str(gamma):6} AUC={scores.mean():.3f}", flush=True)
            if family not in winners or record["cv_auc_mean"] > winners[family]["cv_auc_mean"]:
                winners[family] = record
    save_csv(args.out_dir / "cv_search.csv", search)
    combined, predictions = [], []
    for family, best in winners.items():
        model = new_estimator(family, best["c"], best["gamma"])
        model.fit(x, y)
        joblib.dump(model, args.out_dir / f"{family}_selected.joblib")
        rows, preds = evaluation(cache, model, "e1", family, "f0")
        combined.extend(rows)
        predictions.extend(preds)
    save_csv(args.out_dir / "metrics.csv", combined)
    save_csv(args.out_dir / "predictions.csv", predictions)
    (args.out_dir / "selected_hyperparameters.json").write_text(
        json.dumps(winners, indent=2) + "\n", encoding="utf-8"
    )
    plot_curves(combined, args.out_dir / "auc_by_qf.png")


def run_e2(cache, args):
    x_full, y, _ = cache.matrix("train")
    all_rows, all_predictions = [], []
    for level in FEATURE_DIMS:
        x = select_features(x_full, level)
        model = new_estimator(args.family, args.c, args.gamma)
        model.fit(x, y)
        joblib.dump(model, args.out_dir / f"{args.family}_{level}.joblib")
        rows, predictions = evaluation(cache, model, "e2", args.family, level)
        all_rows.extend(rows)
        all_predictions.extend(predictions)
    save_csv(args.out_dir / "metrics.csv", all_rows)
    save_csv(args.out_dir / "predictions.csv", all_predictions)
    plot_curves(all_rows, args.out_dir / "auc_by_qf.png")


def run_e3(cache, args):
    all_rows, all_predictions = [], []
    for mode in ("clean", "mixed"):
        full, y, _ = cache.matrix("train", mixed=(mode == "mixed"))
        model = new_estimator(args.family, args.c, args.gamma)
        model.fit(select_features(full, args.features), y)
        joblib.dump(model, args.out_dir / f"{args.family}_{args.features}_{mode}.joblib")
        rows, predictions = evaluation(cache, model, "e3", mode, args.features)
        all_rows.extend(rows)
        all_predictions.extend(predictions)
    save_csv(args.out_dir / "metrics.csv", all_rows)
    save_csv(args.out_dir / "predictions.csv", all_predictions)
    plot_curves(all_rows, args.out_dir / "auc_by_qf.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=["e0", "e1", "e2", "e3"])
    p.add_argument("--data-dir", type=Path, default=Path("DataSet"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--cache-dir", type=Path, default=Path("results/m2_feature_cache"))
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--n-val", type=int, default=400)
    p.add_argument("--n-test", type=int, default=400)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=681)
    p.add_argument("--cv-pairs", type=int, default=1000)
    p.add_argument("--model-path", type=Path,
                   default=Path("results/bfree_dct_5k/bfree_dct_logreg.joblib"))
    p.add_argument("--manifest", type=Path,
                   default=Path("results/bfree_dct_5k/manifest.csv"))
    p.add_argument("--family", choices=["logistic", "linear", "rbf"], default="logistic")
    p.add_argument("--features", choices=list(FEATURE_DIMS), default="f1")
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--gamma", default="scale")
    p.add_argument("--quick", action="store_true",
                   help="CI smoke-test grid ONLY; do not present as full research search")
    args = p.parse_args()
    if args.out_dir is None:
        args.out_dir = Path(f"results/m2_{args.experiment}")
    if min(args.n_train, args.n_val, args.n_test, args.cv_pairs) < 1:
        p.error("Sample counts must be positive")
    if args.cv_pairs > args.n_train:
        p.error("--cv-pairs cannot exceed --n-train")
    if args.image_size % 8 != 0 or args.image_size < 8:
        p.error("--image-size must be positive and divisible by 8")
    if args.c <= 0:
        p.error("--c must be strictly positive")
    if args.gamma != "scale":
        try:
            args.gamma = float(args.gamma)
            if args.gamma <= 0:
                raise ValueError()
        except ValueError:
            p.error("--gamma must be 'scale' or a positive float")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    cache = PairedZipCache(args)
    try:
        if args.experiment == "e0":
            run_e0(cache, args)
        elif args.experiment == "e1":
            run_e1(cache, args)
        elif args.experiment == "e2":
            run_e2(cache, args)
        else:
            run_e3(cache, args)
    finally:
        cache.close()
    config = {
        "experiment": args.experiment,
        "dataset": "B-Free COCO real/SD2.1 self-conditioned",
        "seed": args.seed, "training_pairs": len(cache.splits["train"]),
        "validation_pairs": len(cache.splits["validation"]),
        "test_evaluated": False,
        "image_size": args.image_size,
        "jpeg_subsampling": "4:4:4",
        "jpeg_quality_factors": QUALITIES,
        "feature_schema": FEATURE_SCHEMA,
        "family": args.family, "c": args.c, "gamma": args.gamma,
        "features": args.features, "cv_pairs": args.cv_pairs,
        "smoke_only": args.quick,
        "elapsed_seconds": round(time.perf_counter() - start, 2),
    }
    (args.out_dir / "experiment.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Completed {args.experiment}: {args.out_dir.resolve()} "
          "(sealed test untouched)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)
