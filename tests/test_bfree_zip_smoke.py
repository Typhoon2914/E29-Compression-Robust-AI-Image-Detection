"""Synthetic end-to-end test for the B-Free ZIP pipeline.

This test uses small GENERATED diagnostic images; it is not a scientific result
and must never be described as real dataset accuracy.
"""
from __future__ import annotations

import csv
import io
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
SCRIPT = ROOT / "src" / "run_bfree_dct_zip.py"


def image_bytes(image_id: int, generated: bool):
    rng = np.random.default_rng(2026 + image_id)
    pixels = rng.integers(30, 180, (32, 32, 3), dtype=np.uint8)
    if generated:
        pixels[::2, :, :] = 240
    else:
        pixels[:, ::3, :] = 12
    with io.BytesIO() as memory:
        Image.fromarray(pixels, "RGB").save(
            memory, format="PNG" if generated else "JPEG"
        )
        return memory.getvalue()


def csv_ids(path, numbers):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "same_category", "diff_category"])
        for number in numbers:
            writer.writerow([f"{number:012d}", "cat", "dog"])


class TestBFreeZipSmoke(unittest.TestCase):
    def test_train_and_evaluate_without_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            ids = list(range(1, 31))
            with zipfile.ZipFile(data / "COCO_real_512.zip", "w") as rz:
                with zipfile.ZipFile(data / "SD2.1_selfconditioned.zip", "w") as gz:
                    for image_id in ids:
                        label = f"{image_id:012d}"
                        rz.writestr(
                            f"COCO_real_512/COCO_train2017_{label}.jpg",
                            image_bytes(image_id, False),
                        )
                        gz.writestr(
                            f"SD2.1_selfconditioned/{label}.png",
                            image_bytes(image_id, True),
                        )
            csv_ids(data / "train_list.csv", ids)
            csv_ids(data / "valid_list.csv", ids[-8:])
            for test_enabled in (False, True):
                output = data / ("with_test" if test_enabled else "validation_only")
                command = [
                    sys.executable, str(SCRIPT),
                    "--data-dir", str(data),
                    "--out-dir", str(output),
                    "--n-train", "10",
                    "--n-val", "5",
                    "--n-test", "4",
                    "--image-size", "32",
                    "--qfs", "90", "30",
                ]
                if test_enabled:
                    command += ["--evaluate-test"]
                proc = subprocess.run(
                    command, cwd=ROOT, capture_output=True, text=True,
                    timeout=150,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                for name in ("bfree_dct_logreg.joblib", "manifest.csv",
                             "metrics.csv", "experiment.json", "accuracy_vs_qf.png"):
                    self.assertTrue((output / name).is_file(), f"Missing {name}")
                meta = json.loads((output / "experiment.json").read_text())
                self.assertEqual(meta["sample_pairs"], {
                    "train": 10, "validation": 5, "test": 4,
                })
                self.assertEqual(meta["test_evaluated"], test_enabled)
                with (output / "manifest.csv").open(newline="", encoding="utf-8") as handle:
                    manifest = list(csv.DictReader(handle))
                by_split = {}
                for row in manifest:
                    by_split.setdefault(row["split"], set()).add(row["source_id"])
                self.assertFalse(by_split["train"] & by_split["validation"])
                self.assertFalse(by_split["train"] & by_split["test"])
                self.assertFalse(by_split["validation"] & by_split["test"])
                self.assertEqual(len(manifest), 2 * (10 + 5 + 4))
                with (output / "metrics.csv").open(newline="", encoding="utf-8") as handle:
                    metrics = list(csv.DictReader(handle))
                self.assertEqual(len(metrics), (6 if test_enabled else 3))
                self.assertEqual(
                    {x["split"] for x in metrics},
                    {"validation", "test"} if test_enabled else {"validation"},
                )


if __name__ == "__main__":
    unittest.main()

# CI verification branch: validates synthetic ZIP handling with disjoint source IDs.
