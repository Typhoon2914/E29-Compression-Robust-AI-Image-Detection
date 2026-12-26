#!/usr/bin/env python3
"""MobileNetV3-Small transfer learning directly on B-Free's paired ZIP files.

Requires CUDA-enabled PyTorch and torchvision for practical training speed.
Raw images stay inside the local ZIPs. The original B-Free validation IDs are
reserved for test and NEVER used for training, early stopping or model choice.

Example:
  python src/train_bfree_cnn_zip.py --data-dir DataSet --n-train 2000 --n-val 400 --epochs 4

Never treat this as an exact implementation of the B-Free paper's ViT architecture.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from run_bfree_dct_zip import index_images, read_ids, choose_splits, jpeg_recompress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("DataSet"))
    parser.add_argument("--real-zip", type=Path)
    parser.add_argument("--generated-zip", type=Path)
    parser.add_argument("--train-list", type=Path)
    parser.add_argument("--valid-list", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("results/bfree_cnn"))
    parser.add_argument("--n-train", type=int, default=2000, help="Number of source image pairs")
    parser.add_argument("--n-val", type=int, default=400)
    parser.add_argument("--n-test", type=int, default=400)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--selection-pairs", type=int, default=200,
                        help="Reserve source pairs from training pool for epoch selection; external validation remains untouched")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=681)
    parser.add_argument("--unfreeze-last", type=int, default=0, help="Unfreeze last N feature blocks (0=head only)")
    parser.add_argument("--jpeg-augmentation", action="store_true")
    parser.add_argument("--qfs", type=int, nargs="*", default=[95, 75, 50, 30])
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate held-out test only after selecting method")
    args = parser.parse_args()

    if min(args.n_train, args.n_val, args.n_test, args.batch_size, args.epochs) < 1:
        parser.error("Pair counts, batch size and epochs must be positive")
    if args.selection_pairs < 1 or args.selection_pairs >= args.n_train:
        parser.error("--selection-pairs must be >=1 and smaller than --n-train")
    if args.unfreeze_last < 0:
        parser.error("--unfreeze-last cannot be negative")
    if not 8 <= args.image_size <= 512:
        parser.error("Image size must be between 8 and 512 pixels")
    if any(not 1 <= q <= 100 for q in args.qfs):
        parser.error("JPEG QF must be 1..100")

    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
        from torchvision import models
        from torchvision.transforms import functional as TF
    except ImportError as exc:
        parser.error(
            f"PyTorch/torchvision unavailable: {exc}. Install a matching CUDA-enabled "
            "PyTorch and torchvision build from https://pytorch.org/get-started/locally/"
        )

    real_path = args.real_zip or args.data_dir / "COCO_real_512.zip"
    generated_path = args.generated_zip or args.data_dir / "SD2.1_selfconditioned.zip"
    train_path = args.train_list or args.data_dir / "train_list.csv"
    valid_path = args.valid_list or args.data_dir / "valid_list.csv"
    for p in (real_path, generated_path, train_path, valid_path):
        if not p.is_file():
            parser.error(f"Missing file: {p}")

    rng = random.Random(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, PyTorch={torch.__version__}, torchvision={models.__package__}", flush=True)

    # Index only the ZIP central directories; no full image extraction.
    train_ids = read_ids(train_path)
    valid_ids = read_ids(valid_path)
    with zipfile.ZipFile(real_path) as z_real, zipfile.ZipFile(generated_path) as z_generated:
        pairs = {
            "real": index_images(z_real, train_ids, "COCO real"),
            "generated": index_images(z_generated, train_ids, "SD2.1 fake"),
        }
    matched = set(pairs["real"]) & set(pairs["generated"])
    splits = choose_splits(
        matched, train_ids, valid_ids, args.seed,
        args.n_train, args.n_val, args.n_test,
    )

    class ZipImages(Dataset):
        """Open ZIPs lazily within the main process; keep num_workers=0 on Windows."""

        def __init__(self, ids, augment=False, qf=None):
            self.samples = []
            for image_id in ids:
                self.samples.extend([
                    (image_id, 0, "real", pairs["real"][image_id]),
                    (image_id, 1, "generated", pairs["generated"][image_id]),
                ])
            self.augment = augment
            self.qf = qf
            self.real = zipfile.ZipFile(real_path)
            self.generated = zipfile.ZipFile(generated_path)
            self.mean = [0.485, 0.456, 0.406]
            self.std = [0.229, 0.224, 0.225]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            _image_id, label, source, member = self.samples[index]
            archive = self.real if source == "real" else self.generated
            with archive.open(member) as handle:
                data = handle.read()
            with Image.open(io.BytesIO(data)) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                rgb = rgb.resize((args.image_size, args.image_size), Image.Resampling.BICUBIC)
            if self.augment:
                if rng.random() < 0.5:
                    rgb = ImageOps.mirror(rgb)
                if args.jpeg_augmentation:
                    qf = rng.choice([None, 95, 75, 50, 30])
                    rgb = jpeg_recompress(rgb, qf)
            else:
                rgb = jpeg_recompress(rgb, self.qf)
            tensor = TF.normalize(TF.to_tensor(rgb), self.mean, self.std)
            return tensor, label

        def close(self):
            self.real.close()
            self.generated.close()

    begin = time.perf_counter()
    # A separate selection partition prevents reusing the 400-pair comparison
    # validation partition for per-epoch checkpoint choice.
    training_ids = list(splits["train"])
    shuffle_rng = random.Random(args.seed + 202)
    shuffle_rng.shuffle(training_ids)
    selection_ids = training_ids[:args.selection_pairs]
    fitting_ids = training_ids[args.selection_pairs:]
    train_data = ZipImages(fitting_ids, augment=True)
    selection_data = ZipImages(selection_ids)
    # 0 workers avoids Windows spawn/pickling ZIP handle problems.
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    select_loader = DataLoader(selection_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    try:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
        for param in model.features.parameters():
            param.requires_grad = False
        if args.unfreeze_last:
            for block in list(model.features.children())[-args.unfreeze_last:]:
                for param in block.parameters():
                    param.requires_grad = True
        last_in = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(last_in, 2)
        model = model.to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=args.lr
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        def evaluate(loader):
            model.eval()
            labels, scores = [], []
            with torch.inference_mode():
                for images, actual in loader:
                    logits = model(images.to(device)).float()
                    probs = torch.softmax(logits, dim=1)[:, 1]
                    labels.extend(actual.numpy().tolist())
                    scores.extend(probs.cpu().numpy().tolist())
            yy = np.asarray(labels, dtype=np.int32)
            pp = np.asarray(scores, dtype=float)
            pred = (pp >= 0.5).astype(int)
            from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
            return {
                "accuracy": float(accuracy_score(yy, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(yy, pred)),
                "roc_auc": float(roc_auc_score(yy, pp)),
            }, yy, pp

        args.out_dir.mkdir(parents=True, exist_ok=True)
        best_score = -1.0
        history = []
        checkpoint = args.out_dir / "mobilenetv3_small_best.pt"
        for epoch in range(1, args.epochs + 1):
            model.train()
            # Frozen blocks, including their BatchNorm running statistics,
            # remain in eval. Only explicitly unfrozen final blocks train.
            model.features.eval()
            if args.unfreeze_last:
                for block in list(model.features.children())[-args.unfreeze_last:]:
                    block.train()
            total_loss = 0.0
            examples = 0
            for images, actual in train_loader:
                images = images.to(device)
                actual = actual.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    enabled=(device.type == "cuda"),
                ):
                    logits = model(images)
                    loss = loss_fn(logits, actual)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item() * len(actual)
                examples += len(actual)
            selection, _, _ = evaluate(select_loader)
            record = {
                "epoch": epoch,
                "train_loss": total_loss / max(examples, 1),
                **{f"selection_{k}": v for k, v in selection.items()},
            }
            history.append(record)
            print(
                f"Epoch {epoch:02d}/{args.epochs}: "
                f"train_loss={record['train_loss']:.4f}, "
                f"selection_balanced={selection['balanced_accuracy']:.3f}, "
                f"selection_auc={selection['roc_auc']:.3f}",
                flush=True,
            )
            if selection["roc_auc"] > best_score:
                best_score = selection["roc_auc"]
                torch.save(model.state_dict(), checkpoint)
        # weights_only avoids unpickling arbitrary Python objects from external sources.
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        with (args.out_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)

        results, predictions = [], []
        for split in ("validation", "test") if args.evaluate_test else ("validation",):
            for qf in [None] + args.qfs:
                data = ZipImages(splits[split], augment=False, qf=qf)
                try:
                    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0)
                    scored, truth, scores = evaluate(loader)
                    for (image_id, label, _, _), actual, probability in zip(data.samples, truth, scores):
                        if label != int(actual):
                            raise RuntimeError("Dataset sample order and evaluation labels differ")
                        predictions.append({
                            "source_id": image_id,
                            "label": int(actual),
                            "split": split,
                            "qf": "clean" if qf is None else qf,
                            "model_id": "mobilenetv3_small",
                            "seed": args.seed,
                            "score": float(probability),
                            "prediction": int(probability >= 0.5),
                        })
                finally:
                    data.close()
                results.append({
                    "split": split, "qf": "clean" if qf is None else qf, **scored,
                })
                print(
                    f"{split} QF={str(results[-1]['qf']):5} "
                    f"balanced={scored['balanced_accuracy']:.3f} "
                    f"AUC={scored['roc_auc']:.3f}",
                    flush=True,
                )
        with (args.out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        with (args.out_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=predictions[0].keys())
            writer.writeheader()
            writer.writerows(predictions)

        config = {
            "dataset": "B-Free COCO real / SD2.1 selfconditioned",
            "architecture": "torchvision MobileNetV3-Small ImageNet pretrained",
            "weights": "MobileNet_V3_Small_Weights.DEFAULT",
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "unfreeze_last": args.unfreeze_last,
            "jpeg_augmentation": args.jpeg_augmentation,
            "seed": args.seed,
            "paired_source_ids": {key: len(value) for key, value in splits.items()},
            "fitting_source_pairs": len(fitting_ids),
            "epoch_selection_source_pairs": len(selection_ids),
            "epoch_selection_method": "training-derived held-out pairs, not fixed external validation",
            "evaluation_prediction_file": "predictions.csv",
            "test_evaluated": args.evaluate_test,
            "device": str(device),
            "pytorch_version": torch.__version__,
            "best_selection_auc": best_score,
            "checkpoint": checkpoint.name,
            "elapsed_seconds": round(time.perf_counter() - begin, 2),
            "limitations": "Pretrained CNN transfer learning, not reproduction of B-Free ViT. Test must remain sealed during model selection.",
        }
        (args.out_dir / "experiment.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Saved best CNN checkpoint: {checkpoint.resolve()}", flush=True)
    finally:
        train_data.close()
        selection_data.close()


if __name__ == "__main__":
    main()
