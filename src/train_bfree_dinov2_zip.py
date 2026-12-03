#!/usr/bin/env python3
"""Fine-tune a DINOv2-Small binary detector on paired B-Free ZIP images.

Uses the existing B-Free split, indexing and JPEG utilities. Published B-Free
valid_list IDs are SEALED TEST; by default only internal validation is read.

From the repository root:
  python src/train_bfree_dinov2_zip.py --data-dir DataSet --n-train 100 --selection-pairs 20 --n-val 50 --n-test 50 --epochs 2 --batch-size 4 --out-dir results/dinov2_smoke

The first run downloads the official Meta DINOv2-Small backbone through PyTorch
Hub. Training is supervised: a new two-class linear head is learned, and
optionally the last N ViT transformer blocks plus final layer norm are tuned.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from run_bfree_dct_zip import choose_splits, index_images, jpeg_recompress, read_ids


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("DataSet"))
    parser.add_argument("--real-zip", type=Path)
    parser.add_argument("--generated-zip", type=Path)
    parser.add_argument("--train-list", type=Path)
    parser.add_argument("--valid-list", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("results/bfree_dinov2"))
    parser.add_argument("--n-train", type=int, default=2000, help="Training-pool source pairs")
    parser.add_argument("--n-val", type=int, default=400)
    parser.add_argument("--n-test", type=int, default=400)
    parser.add_argument("--selection-pairs", type=int, default=200)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--unfreeze-last", type=int, default=0,
                        help="Number of last transformer blocks to train (0=head only)")
    parser.add_argument("--lr", type=float, default=0.00002,
                        help="Learning rate for unfrozen backbone blocks")
    parser.add_argument("--head-lr", type=float, default=0.0002,
                        help="Learning rate for new two-class head")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=681)
    parser.add_argument("--jpeg-augmentation", action="store_true")
    parser.add_argument("--qfs", type=int, nargs="*", default=[95, 75, 50, 30])
    parser.add_argument("--hub-repo", default="facebookresearch/dinov2",
                        help="Trusted official PyTorch Hub repo, optionally with :ref")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Only use after development is finished: accesses sealed test")
    args = parser.parse_args(argv)

    if min(args.n_train, args.n_val, args.n_test, args.batch_size, args.epochs) < 1:
        parser.error("Sample counts, batch size and epochs must be positive")
    if not 1 <= args.selection_pairs < args.n_train:
        parser.error("--selection-pairs must be >=1 and smaller than --n-train")
    if args.image_size < 14 or args.image_size > 518 or args.image_size % 14:
        parser.error("--image-size must be between 14 and 518, divisible by 14 (DINOv2 patch size)")
    if args.unfreeze_last < 0 or args.unfreeze_last > 12:
        parser.error("--unfreeze-last must be between 0 and 12 for DINOv2-Small")
    if args.lr <= 0 or args.head_lr <= 0 or args.weight_decay < 0:
        parser.error("Learning rates must be positive, weight decay nonnegative")
    if any(q < 1 or q > 100 for q in args.qfs):
        parser.error("JPEG quality factors must be between 1 and 100")
    if len(set(args.qfs)) != len(args.qfs):
        parser.error("JPEG quality factors must not repeat")
    return args


def create_model(backbone, unfreeze_last):
    """Wrap the official DINOv2 backbone with a supervised binary linear head.

    The backbone's `forward_features` supplies `x_norm_clstoken`. Only the last
    N transformer blocks and final norm are fine-tuned when N > 0.
    """
    import torch
    from torch import nn

    if not hasattr(backbone, "blocks") or not hasattr(backbone, "forward_features"):
        raise ValueError("Expected a DINOv2 backbone with blocks and forward_features")
    blocks = list(backbone.blocks)
    if unfreeze_last > len(blocks):
        raise ValueError(f"Requested {unfreeze_last} blocks; backbone has {len(blocks)}")
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    if unfreeze_last:
        for block in blocks[-unfreeze_last:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        # The final LayerNorm converts transformer tokens to features.
        for parameter in backbone.norm.parameters():
            parameter.requires_grad = True
    embedding_dim = getattr(backbone, "embed_dim", None) or getattr(backbone, "num_features", None)
    if embedding_dim is None:
        raise ValueError("DINOv2 backbone has no embed_dim/num_features")

    class DinoBinary(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.classifier = nn.Linear(int(embedding_dim), 2)

        def forward(self, images):
            features = self.backbone.forward_features(images)["x_norm_clstoken"]
            return self.classifier(features)

    return DinoBinary()


def set_train_modes(model, unfreeze_last):
    """Keep frozen ViT layers deterministic, train only the chosen last blocks."""
    model.train()
    model.backbone.eval()
    if unfreeze_last:
        for block in list(model.backbone.blocks)[-unfreeze_last:]:
            block.train()
        model.backbone.norm.train()


class PairedZipImages:
    """Lightweight dataset: keep archive members in the ZIP, never unpack all."""

    def __init__(self, ids, paths, real_path, generated_path, image_size,
                 seed, augment=False, qf=None, jpeg_augmentation=False):
        self.samples = []
        for image_id in ids:
            self.samples.extend([
                (image_id, 0, "real", paths["real"][image_id]),
                (image_id, 1, "generated", paths["generated"][image_id]),
            ])
        self.real = zipfile.ZipFile(real_path)
        self.generated = zipfile.ZipFile(generated_path)
        self.image_size = image_size
        self.augment = augment
        self.qf = qf
        self.jpeg_augmentation = jpeg_augmentation
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        import torch
        from torchvision.transforms import functional as TF

        _, label, kind, member = self.samples[index]
        archive = self.real if kind == "real" else self.generated
        with archive.open(member) as handle:
            encoded = handle.read()
        with Image.open(io.BytesIO(encoded)) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            rgb = rgb.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        if self.augment:
            if self.rng.random() < 0.5:
                rgb = ImageOps.mirror(rgb)
            if self.jpeg_augmentation:
                rgb = jpeg_recompress(rgb, self.rng.choice([None, 95, 75, 50, 30]))
        else:
            rgb = jpeg_recompress(rgb, self.qf)
        tensor = TF.normalize(TF.to_tensor(rgb),
                              mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        return tensor, label

    def close(self):
        self.real.close()
        self.generated.close()


def evaluate(model, loader, device):
    import torch
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

    model.eval()
    targets, scores = [], []
    with torch.inference_mode():
        for images, actual in loader:
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images.to(device, non_blocking=True))
            probs = torch.softmax(logits.float(), dim=1)[:, 1]
            targets.extend(actual.numpy().tolist())
            scores.extend(probs.cpu().numpy().tolist())
    y = np.asarray(targets, dtype=np.int32)
    p = np.asarray(scores, dtype=float)
    pred = (p >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, p)),
    }, y, p


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise SystemExit(f"PyTorch unavailable: {exc}") from exc

    real_path = args.real_zip or args.data_dir / "COCO_real_512.zip"
    generated_path = args.generated_zip or args.data_dir / "SD2.1_selfconditioned.zip"
    train_path = args.train_list or args.data_dir / "train_list.csv"
    valid_path = args.valid_list or args.data_dir / "valid_list.csv"
    for path in (real_path, generated_path, train_path, valid_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required B-Free file: {path.resolve()}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, PyTorch={torch.__version__}", flush=True)
    print("Loading official pretrained DINOv2-Small (first run may download weights)...", flush=True)
    # Official code is remote Python executed by torch.hub; use a trusted repo.
    backbone = torch.hub.load(args.hub_repo, "dinov2_vits14", trust_repo=True)
    model = create_model(backbone, args.unfreeze_last).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"DINOv2-Small: {len(backbone.blocks)} blocks; "
          f"trainable parameters={n_trainable:,}", flush=True)

    train_ids = read_ids(train_path)
    valid_ids = read_ids(valid_path)
    with zipfile.ZipFile(real_path) as real_zip, zipfile.ZipFile(generated_path) as generated_zip:
        paths = {
            "real": index_images(real_zip, train_ids, "COCO real"),
            "generated": index_images(generated_zip, train_ids, "SD2.1 fake"),
        }
    available = set(paths["real"]) & set(paths["generated"])
    splits = choose_splits(available, train_ids, valid_ids, args.seed,
                           args.n_train, args.n_val, args.n_test)
    training_ids = list(splits["train"])
    random.Random(args.seed + 202).shuffle(training_ids)
    selection_ids = training_ids[:args.selection_pairs]
    fitting_ids = training_ids[args.selection_pairs:]

    train_data = PairedZipImages(fitting_ids, paths, real_path, generated_path,
                                 args.image_size, args.seed, augment=True,
                                 jpeg_augmentation=args.jpeg_augmentation)
    selection_data = PairedZipImages(selection_ids, paths, real_path, generated_path,
                                     args.image_size, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Preserve exact source IDs and fitting/selection roles for reproducibility.
    fitting_set = set(fitting_ids)
    manifest = []
    for split in ("train", "validation", "test"):
        for image_id in splits[split]:
            role = ("fitting" if image_id in fitting_set else "selection") if split == "train" else (
                "comparison_validation" if split == "validation" else "sealed_test"
            )
            for kind, label in (("real", 0), ("generated", 1)):
                manifest.append({
                    "split": split, "role": role, "source_id": image_id,
                    "label": label, "zip_member": paths[kind][image_id],
                })
    save_csv(args.out_dir / "manifest.csv", manifest)
    start = time.perf_counter()
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=(device.type == "cuda"))
    select_loader = DataLoader(selection_data, batch_size=args.batch_size,
                               shuffle=False, num_workers=0,
                               pin_memory=(device.type == "cuda"))
    try:
        groups = [{"params": model.classifier.parameters(), "lr": args.head_lr}]
        if args.unfreeze_last:
            groups.append({
                "params": (p for p in model.backbone.parameters() if p.requires_grad),
                "lr": args.lr,
            })
        optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
        loss_fn = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        checkpoint = args.out_dir / "dinov2_small_best.pt"
        best_auc = -1.0
        history = []
        for epoch in range(1, args.epochs + 1):
            set_train_modes(model, args.unfreeze_last)
            total_loss, count = 0.0, 0
            for images, actual in train_loader:
                images = images.to(device, non_blocking=True)
                actual = actual.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = model(images)
                    loss = loss_fn(logits.float(), actual)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.item()) * len(actual)
                count += len(actual)
            selected, _, _ = evaluate(model, select_loader, device)
            record = {
                "epoch": epoch,
                "train_loss": total_loss / max(1, count),
                **{f"selection_{key}": val for key, val in selected.items()},
            }
            history.append(record)
            print(f"Epoch {epoch:02d}/{args.epochs}: "
                  f"train_loss={record['train_loss']:.4f}, "
                  f"selection_balanced={selected['balanced_accuracy']:.3f}, "
                  f"selection_auc={selected['roc_auc']:.3f}", flush=True)
            if selected["roc_auc"] > best_auc:
                best_auc = selected["roc_auc"]
                torch.save(model.state_dict(), checkpoint)

        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        save_csv(args.out_dir / "training_history.csv", history)
        rows, predictions = [], []
        for split in ("validation", "test") if args.evaluate_test else ("validation",):
            for qf in [None] + args.qfs:
                data = PairedZipImages(splits[split], paths, real_path, generated_path,
                                        args.image_size, args.seed, augment=False, qf=qf)
                try:
                    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False,
                                        num_workers=0, pin_memory=(device.type == "cuda"))
                    result, targets, probs = evaluate(model, loader, device)
                    for (image_id, label, _, _), truth, probability in zip(data.samples, targets, probs):
                        if label != int(truth):
                            raise RuntimeError("Prediction order does not match dataset labels")
                        predictions.append({
                            "source_id": image_id,
                            "label": int(truth),
                            "split": split,
                            "qf": "clean" if qf is None else qf,
                            "model_id": "dinov2_vits14",
                            "seed": args.seed,
                            "score": float(probability),
                            "prediction": int(probability >= 0.5),
                        })
                finally:
                    data.close()
                row = {"split": split, "qf": "clean" if qf is None else qf, **result}
                rows.append(row)
                print(f"{split} QF={str(row['qf']):5} "
                      f"balanced={row['balanced_accuracy']:.3f} "
                      f"AUC={row['roc_auc']:.3f}", flush=True)
        save_csv(args.out_dir / "metrics.csv", rows)
        save_csv(args.out_dir / "predictions.csv", predictions)
        metadata = {
            "dataset": "B-Free COCO real / SD2.1 selfconditioned",
            "architecture": "Meta DINOv2-Small ViT-S/14, CLS linear binary head",
            "hub_repository": args.hub_repo,
            "hub_model": "dinov2_vits14",
            "backbone_pretraining": "self-supervised DINOv2; binary fine-tuning supervised",
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "backbone_learning_rate": args.lr,
            "head_learning_rate": args.head_lr,
            "weight_decay": args.weight_decay,
            "unfreeze_last": args.unfreeze_last,
            "jpeg_augmentation": args.jpeg_augmentation,
            "jpeg_quality_factors": args.qfs,
            "seed": args.seed,
            "paired_source_ids": {key: len(ids) for key, ids in splits.items()},
            "fitting_source_pairs": len(fitting_ids),
            "epoch_selection_source_pairs": len(selection_ids),
            "epoch_selection_method": "training-derived held-out pairs, clean ROC-AUC",
            "evaluation_prediction_file": "predictions.csv",
            "test_evaluated": args.evaluate_test,
            "device": str(device),
            "pytorch_version": torch.__version__,
            "trainable_parameters": n_trainable,
            "best_selection_auc": best_auc,
            "checkpoint": checkpoint.name,
            "elapsed_seconds": round(time.perf_counter() - start, 2),
            "limitations": "DINOv2 is not an AI-forensics-specific backbone; no guaranteed accuracy advantage.",
        }
        (args.out_dir / "experiment.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Saved best DINOv2 checkpoint: {checkpoint.resolve()}", flush=True)
    finally:
        train_data.close()
        selection_data.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
