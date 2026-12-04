"""Small synthetic checks for run_bfree_dct_jpeg_aug_zip.py.

Run from the project root with:
    python -m unittest discover -s tests -p test_bfree_dct_jpeg_aug_smoke.py -v

These use the project's *real* run_bfree_dct_zip utilities when available.
No B-Free ZIPs, GPU, or network access is required.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
import zipfile
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "run_bfree_dct_jpeg_aug_zip.py"
sys.path.insert(0, str(SCRIPT.parent))
import run_bfree_dct_zip as baseline  # noqa: E402
import run_bfree_dct_jpeg_aug_zip as augmented  # noqa: E402


class TestDCTJPEGAugmentation(unittest.TestCase):
    def test_augmentation_repeats_all_conditions_and_labels(self):
        ids = ["000000000001", "000000000002", "000000000003"]
        image = Image.new("RGB", (32, 32), (127, 127, 127))
        samples = [(image_id, label, image) for image_id in ids for label in (0, 1)]
        seen = []

        def fake_recompress(img, qf):
            seen.append(qf)
            return img

        with patch.object(augmented, "samples_for", return_value=iter(samples)), \
             patch.object(augmented, "jpeg_recompress", side_effect=fake_recompress), \
             patch.object(augmented, "dct_features", return_value=np.zeros(133, dtype=np.float32)):
            x, y, counts = augmented.train_features(ids, {}, {}, 32, [95, 75, 50, 30], 681, "all")
        self.assertEqual(x.shape, (30, 133))
        self.assertEqual(y.tolist(), ([0] * 5 + [1] * 5) * 3)
        self.assertEqual(counts, {"clean": 6, "95": 6, "75": 6, "50": 6, "30": 6})
        self.assertEqual(seen[:5], [None, 95, 75, 50, 30])

    def test_single_mode_is_deterministic_and_quality_matches_within_pair(self):
        ids = [f"{i:012d}" for i in range(30)]
        samples = [(image_id, label, (image_id, label)) for image_id in ids for label in (0, 1)]

        def run_once():
            seen = []
            def fake_jpeg(img, qf):
                seen.append((img[0], img[1], qf))
                return img
            with patch.object(augmented, "samples_for", return_value=iter(samples)), \
                 patch.object(augmented, "jpeg_recompress", side_effect=fake_jpeg), \
                 patch.object(augmented, "dct_features", return_value=np.ones(133, dtype=np.float32)):
                x, y, counts = augmented.train_features(ids, {}, {}, 32, [95, 75, 50, 30], 681, "single")
            return x, y, counts, seen

        x, y, counts, seen = run_once()
        self.assertEqual(x.shape, (60, 133))
        self.assertEqual(int(sum(counts.values())), 60)
        assignments = defaultdict(list)
        for source_id, label, qf in seen:
            assignments[source_id].append((label, qf))
        self.assertTrue(all(len(v) == 2 and v[0][1] == v[1][1] for v in assignments.values()))
        self.assertEqual(seen, run_once()[3])

    def test_synthetic_end_to_end_keeps_test_sealed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data = root / "DataSet"
            data.mkdir()
            ids = [f"{i:012d}" for i in range(15)]
            for name, offset in (("COCO_real_512.zip", 0), ("SD2.1_selfconditioned.zip", 1)):
                with zipfile.ZipFile(data / name, "w") as zf:
                    for n, image_id in enumerate(ids):
                        rng = np.random.default_rng(100 + n * 10 + offset)
                        pixels = rng.integers(0, 90, (32, 32, 3), dtype=np.uint8)
                        if offset:
                            pixels = np.clip(pixels.astype(np.int16) + 130, 0, 255).astype(np.uint8)
                        image = Image.fromarray(pixels)
                        import io
                        buffer = io.BytesIO()
                        image.save(buffer, format="PNG")
                        zf.writestr(f"synthetic_{image_id}.png", buffer.getvalue())
            for name, current in (("train_list.csv", ids), ("valid_list.csv", ids[-3:])):
                with (data / name).open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["id"])
                    writer.writeheader()
                    writer.writerows([{"id": int(x)} for x in current])
            results = root / "results"
            augmented.main([
                "--data-dir", str(data), "--out-dir", str(results),
                "--n-train", "8", "--n-val", "3", "--n-test", "2",
                "--image-size", "32", "--qfs", "95", "30",
                "--jpeg-aug-mode", "all",
            ])
            with (results / "metrics.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual({r["qf"] for r in rows}, {"clean", "95", "30"})
            self.assertEqual({r["split"] for r in rows}, {"validation"})
            exp = json.loads((results / "experiment.json").read_text())
            self.assertFalse(exp["test_evaluated"])
            self.assertEqual(exp["training_feature_vectors"], 8 * 2 * 3)
            self.assertEqual(exp["training_conditions_counts"], {"clean": 16, "95": 16, "30": 16})
            self.assertEqual(exp["n_features"], 133)
            self.assertTrue((results / "bfree_dct_logreg.joblib").exists())
            self.assertTrue((results / "accuracy_by_condition.png").exists())
            with (results / "manifest.csv").open(newline="") as handle:
                manifest = list(csv.DictReader(handle))
            groups = {group: {r["source_id"] for r in manifest if r["split"] == group}
                      for group in ("train", "validation", "test")}
            self.assertTrue(groups["train"].isdisjoint(groups["validation"]))
            self.assertTrue(groups["train"].isdisjoint(groups["test"]))
            self.assertTrue(groups["validation"].isdisjoint(groups["test"]))
            self.assertEqual({k: len(v) for k, v in groups.items()},
                             {"train": 8, "validation": 3, "test": 2})


if __name__ == "__main__":
    unittest.main()
