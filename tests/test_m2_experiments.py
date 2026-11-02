"""Synthetic E0-E3 end-to-end tests; DO NOT interpret outputs as scientific metrics."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from m2_features import extended_dct_features, select_features, FEATURE_DIMS
from run_defactify_dct_pilot import dct_features
from test_bfree_zip_smoke import image_bytes, csv_ids

M2_SCRIPT = ROOT / "src" / "m2_classical_experiments.py"
BASELINE = ROOT / "src" / "run_bfree_dct_zip.py"


class TestM2Classical(unittest.TestCase):

    def test_feature_levels_preserve_original_133(self):
        image = Image.fromarray(
            np.random.default_rng(681).integers(0, 256, (32, 32, 3), dtype=np.uint8),
            "RGB",
        )
        full = extended_dct_features(image)
        self.assertEqual(full.shape, (184,))
        np.testing.assert_allclose(full[:133], dct_features(image), rtol=0, atol=0)
        for name, dim in FEATURE_DIMS.items():
            self.assertEqual(select_features(full, name).shape, (dim,))
        self.assertTrue(np.isfinite(full).all())

    def test_e0_e1_e2_e3_use_grouped_splits_and_never_test(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ids = list(range(1, 32))
            with zipfile.ZipFile(root / "COCO_real_512.zip", "w") as real_zip:
                with zipfile.ZipFile(root / "SD2.1_selfconditioned.zip", "w") as fake_zip:
                    for image_id in ids:
                        key = f"{image_id:012d}"
                        real_zip.writestr(f"COCO_real_512/{key}.png",
                                          image_bytes(image_id, False))
                        fake_zip.writestr(f"SD2.1_selfconditioned/{key}.png",
                                          image_bytes(image_id, True))
            csv_ids(root / "train_list.csv", ids)
            csv_ids(root / "valid_list.csv", ids[-8:])
            baseline = root / "original"
            base_cmd = [
                sys.executable, str(BASELINE),
                "--data-dir", str(root), "--out-dir", str(baseline),
                "--n-train", "10", "--n-val", "5", "--n-test", "4",
                "--image-size", "32", "--qfs", "95", "75", "50", "30",
            ]
            proc = subprocess.run(base_cmd, cwd=ROOT, capture_output=True,
                                  text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

            for experiment, expected_metric_rows in [
                ("e0", 6), ("e1", 15), ("e2", 15), ("e3", 10)
            ]:
                output = root / f"m2_{experiment}"
                cmd = [
                    sys.executable, str(M2_SCRIPT), experiment,
                    "--data-dir", str(root),
                    "--out-dir", str(output),
                    "--cache-dir", str(root / "feature_cache"),
                    "--n-train", "10", "--n-val", "5", "--n-test", "4",
                    "--cv-pairs", "6", "--image-size", "32",
                    "--model-path", str(baseline / "bfree_dct_logreg.joblib"),
                    "--manifest", str(baseline / "manifest.csv"),
                    "--quick",
                ]
                proc = subprocess.run(cmd, cwd=ROOT, capture_output=True,
                                      text=True, timeout=180)
                self.assertEqual(proc.returncode, 0,
                                 f"{experiment} failed:\n{proc.stdout}\n{proc.stderr}")
                for name in ("experiment.json", "split_registry.json",
                             "metrics.csv", "predictions.csv", "auc_by_qf.png"):
                    self.assertTrue((output / name).is_file(), (experiment, name))
                meta = json.loads((output / "experiment.json").read_text(encoding="utf-8"))
                registry = json.loads((output / "split_registry.json").read_text(encoding="utf-8"))
                self.assertFalse(meta["test_evaluated"])
                self.assertEqual(registry["sealed_test_pool_size"], 8)
                self.assertFalse(set(registry["training_ids"]) & set(registry["validation_ids"]))
                self.assertFalse(set(registry["training_ids"]) & {f"{n:012d}" for n in ids[-8:]})
                with (output / "metrics.csv").open(newline="", encoding="utf-8") as file:
                    metrics = list(csv.DictReader(file))
                self.assertEqual(len(metrics), expected_metric_rows)
                self.assertNotIn("test", {m["split"] for m in metrics})
                with (output / "predictions.csv").open(newline="", encoding="utf-8") as file:
                    predictions = list(csv.DictReader(file))
                self.assertEqual({r["split"] for r in predictions}, {"validation"})
                if experiment == "e1":
                    self.assertTrue((output / "cv_search.csv").exists())
                    self.assertTrue((output / "selected_hyperparameters.json").exists())


if __name__ == "__main__":
    unittest.main()
