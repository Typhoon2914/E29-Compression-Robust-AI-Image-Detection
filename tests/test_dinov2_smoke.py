"""Offline synthetic tests for the DINOv2 B-Free runner.

Uses a tiny fake DINOv2-shaped backbone: no pretrained weights, internet,
GPU or real B-Free dataset required. Output accuracy is NOT a research result.
Run from repository root: python -m unittest discover -s tests -p test_dinov2_smoke.py -v
"""
from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train_bfree_dinov2_zip import create_model, main, parse_args, set_train_modes

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


if nn is not None:
    class TinyDino(nn.Module):
        """Exercise the same interface, not the real DINOv2 architecture."""

        def __init__(self):
            super().__init__()
            self.embed_dim = 384
            self.project = nn.Linear(3, 384)
            self.blocks = nn.ModuleList([
                nn.Sequential(nn.Linear(384, 384), nn.GELU())
                for _ in range(3)
            ])
            self.norm = nn.LayerNorm(384)

        def forward_features(self, images):
            pixels = images.mean(dim=(2, 3))
            tokens = self.project(pixels)
            for block in self.blocks:
                tokens = block(tokens)
            return {"x_norm_clstoken": self.norm(tokens)}


def write_ids(path, numbers):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "same_category", "diff_category"])
        for image_id in numbers:
            writer.writerow([f"{image_id:012d}", "object", "object"])


def make_png(image_id, generated):
    rng = np.random.default_rng(100 + image_id)
    pixels = rng.integers(40, 175, (28, 28, 3), dtype=np.uint8)
    if generated:
        pixels[::2, :, 0] = 240
    else:
        pixels[:, ::3, 1] = 10
    with io.BytesIO() as out:
        Image.fromarray(pixels, "RGB").save(out, format="PNG")
        return out.getvalue()


@unittest.skipUnless(torch is not None, "PyTorch required")
class TestDinoV2Smoke(unittest.TestCase):
    def test_frozen_head_and_last_block_training(self):
        frozen = create_model(TinyDino(), 0)
        self.assertTrue(all(not p.requires_grad for p in frozen.backbone.parameters()))
        self.assertTrue(all(p.requires_grad for p in frozen.classifier.parameters()))
        self.assertEqual(tuple(frozen(torch.randn(2, 3, 28, 28)).shape), (2, 2))

        tuned = create_model(TinyDino(), 2)
        self.assertTrue(all(not p.requires_grad for p in tuned.backbone.blocks[0].parameters()))
        self.assertTrue(all(p.requires_grad for p in tuned.backbone.blocks[1].parameters()))
        self.assertTrue(all(p.requires_grad for p in tuned.backbone.blocks[2].parameters()))
        self.assertTrue(all(p.requires_grad for p in tuned.backbone.norm.parameters()))
        set_train_modes(tuned, 2)
        self.assertFalse(tuned.backbone.blocks[0].training)
        self.assertTrue(tuned.backbone.blocks[2].training)

    def test_mlp_head_architecture_and_gradients(self):
        self.assertEqual(parse_args([]).head, "linear")
        self.assertEqual(parse_args(["--head", "mlp"]).head, "mlp")
        linear = create_model(TinyDino(), 0)
        mlp = create_model(TinyDino(), 0, head="mlp")
        self.assertEqual(sum(p.numel() for p in linear.classifier.parameters()), 770)
        self.assertEqual(sum(p.numel() for p in mlp.classifier.parameters()), 396290)
        self.assertIsInstance(mlp.classifier[0], nn.Linear)
        self.assertEqual(mlp.classifier[0].in_features, 384)
        self.assertEqual(mlp.classifier[0].out_features, 1024)
        self.assertIsInstance(mlp.classifier[1], nn.Hardswish)
        self.assertIsInstance(mlp.classifier[2], nn.Dropout)
        self.assertAlmostEqual(mlp.classifier[2].p, 0.2)
        self.assertEqual(mlp.classifier[3].out_features, 2)
        self.assertTrue(all(not p.requires_grad for p in mlp.backbone.parameters()))
        logits = mlp(torch.randn(2, 3, 28, 28))
        self.assertEqual(tuple(logits.shape), (2, 2))
        nn.CrossEntropyLoss()(logits, torch.tensor([0, 1])).backward()
        self.assertTrue(all(p.grad is not None for p in mlp.classifier.parameters()))
        self.assertTrue(all(p.grad is None for p in mlp.backbone.parameters()))
        # The default head preserves old state_dict keys for existing checkpoints.
        self.assertIn("classifier.weight", linear.state_dict())
        self.assertIn("classifier.bias", linear.state_dict())

    def test_native_pixel_crop_without_resize(self):
        from train_bfree_dinov2_zip import PairedZipImages
        from torchvision.transforms import functional as TF

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "000000000001"
            # Synthetic 42x42 image with distinct pixels to detect interpolation.
            pixels = np.random.default_rng(681).integers(0, 256, (42, 42, 3), dtype=np.uint8)
            png = io.BytesIO()
            Image.fromarray(pixels, "RGB").save(png, format="PNG")
            paths = {"real": {name: "real.png"}, "generated": {name: "fake.png"}}
            real = root / "real.zip"
            fake = root / "fake.zip"
            with zipfile.ZipFile(real, "w") as z:
                z.writestr("real.png", png.getvalue())
            with zipfile.ZipFile(fake, "w") as z:
                z.writestr("fake.png", png.getvalue())
            data = PairedZipImages([name], paths, real, fake, 28, 681,
                                   preprocess="crop")
            try:
                tensor, _ = data[0]
                original = TF.to_tensor(Image.fromarray(pixels[7:35, 7:35], "RGB"))
                expected = TF.normalize(original, mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225])
                torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
                self.assertEqual(tuple(tensor.shape), (3, 28, 28))
            finally:
                data.close()

    def test_crop_rejects_smaller_images(self):
        from train_bfree_dinov2_zip import PairedZipImages
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "000000000001"
            blob = io.BytesIO()
            Image.new("RGB", (21, 28)).save(blob, format="PNG")
            paths = {"real": {name: "real.png"}, "generated": {name: "fake.png"}}
            real, fake = root / "real.zip", root / "fake.zip"
            with zipfile.ZipFile(real, "w") as z:
                z.writestr("real.png", blob.getvalue())
            with zipfile.ZipFile(fake, "w") as z:
                z.writestr("fake.png", blob.getvalue())
            data = PairedZipImages([name], paths, real, fake, 28, 681, preprocess="crop")
            try:
                with self.assertRaisesRegex(ValueError, "smaller than"):
                    data[0]
            finally:
                data.close()

    def test_synthetic_zip_pipeline_preserves_sealed_test(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ids = list(range(1, 27))
            with zipfile.ZipFile(root / "COCO_real_512.zip", "w") as real_zip, \
                 zipfile.ZipFile(root / "SD2.1_selfconditioned.zip", "w") as fake_zip:
                for image_id in ids:
                    key = f"{image_id:012d}"
                    real_zip.writestr(f"COCO_real_512/{key}.png", make_png(image_id, False))
                    fake_zip.writestr(f"SD2.1_selfconditioned/{key}.png", make_png(image_id, True))
            write_ids(root / "train_list.csv", ids)
            write_ids(root / "valid_list.csv", ids[-6:])
            # Run both head variants on the same synthetic split. The test
            # model comes from a mock, so neither run downloads weights.
            for head in ("linear", "mlp"):
                with self.subTest(head=head):
                    result = root / f"results_{head}"
                    params = [
                        "--data-dir", str(root), "--out-dir", str(result),
                        "--n-train", "10", "--selection-pairs", "3",
                        "--n-val", "5", "--n-test", "3", "--epochs", "2",
                        "--batch-size", "4", "--image-size", "28",
                        "--unfreeze-last", "2", "--qfs", "95", "30",
                        "--head", head,
                        "--preprocess", "crop", "--grad-accum-steps", "3",
                    ]
                    with mock.patch("torch.hub.load", return_value=TinyDino()), \
                         mock.patch("torch.cuda.is_available", return_value=False):
                        main(params)
                    for filename in ("dinov2_small_best.pt", "experiment.json", "metrics.csv",
                                     "predictions.csv", "training_history.csv", "manifest.csv"):
                        self.assertTrue((result / filename).exists(), filename)
                    metadata = json.loads((result / "experiment.json").read_text(encoding="utf-8"))
                    self.assertEqual(metadata["head_type"], head)
                    self.assertEqual(metadata["preprocess"], "crop")
                    self.assertEqual(metadata["grad_accum_steps"], 3)
                    self.assertEqual(metadata["effective_batch_size"], 12)
                    self.assertEqual(metadata["head_trainable_parameters"],
                                     770 if head == "linear" else 396290)
                    self.assertFalse(metadata["test_evaluated"])
                    self.assertEqual(metadata["fitting_source_pairs"], 7)
                    self.assertEqual(metadata["epoch_selection_source_pairs"], 3)
                    with (result / "metrics.csv").open(newline="", encoding="utf-8") as handle:
                        metrics = list(csv.DictReader(handle))
                    self.assertEqual(len(metrics), 3)
                    self.assertEqual({row["split"] for row in metrics}, {"validation"})
                    with (result / "predictions.csv").open(newline="", encoding="utf-8") as handle:
                        predictions = list(csv.DictReader(handle))
                    self.assertEqual(len(predictions), 5 * 2 * 3)
                    expected_id = ("dinov2_vits14" if head == "linear"
                                   else "dinov2_vits14_mlp") + "_crop28"
                    self.assertEqual({r["model_id"] for r in predictions}, {expected_id})
                    reserved_ids = {f"{x:012d}" for x in ids[-6:]}
                    self.assertFalse({r["source_id"] for r in predictions} & reserved_ids)
                    with (result / "manifest.csv").open(newline="", encoding="utf-8") as handle:
                        manifest = list(csv.DictReader(handle))
                    train_roles = {r["role"] for r in manifest if r["split"] == "train"}
                    self.assertEqual(train_roles, {"fitting", "selection"})
                    self.assertEqual(len({r["source_id"] for r in manifest if r["split"] == "validation"}), 5)


if __name__ == "__main__":
    unittest.main()
