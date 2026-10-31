#!/usr/bin/env python3
"""Use a locally saved, trusted DCT/logistic-regression model for one image.

Example:
    python src/predict_saved_dct.py --image "path/to/image.jpg"

The output is a preliminary forensic classification score, NOT proof of origin.
Never unpickle/unjoblib an untrusted checkpoint.
"""
import argparse
import json
from pathlib import Path

import joblib
from PIL import Image, ImageOps
import numpy as np

from run_defactify_dct_pilot import dct_features, jpeg_recompress


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--model", type=Path,
                    default=Path("results/defactify_pilot/dct_logreg.joblib"))
    ap.add_argument("--qf", type=int, default=None,
                    help="Optional JPEG quality factor [1,100] before inference")
    args = ap.parse_args()

    if args.qf is not None and not 1 <= args.qf <= 100:
        ap.error("--qf must be between 1 and 100")
    meta_path = args.model.parent / "model_metadata.json"
    if not args.model.is_file() or not meta_path.is_file():
        ap.error("Model or metadata missing; rerun run_defactify_dct_pilot.py after pulling updates.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    size = metadata["preprocessing"]["resize"]
    with Image.open(args.image) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        image = image.resize(tuple(size), Image.Resampling.BICUBIC)
    image = jpeg_recompress(image, args.qf)
    x = dct_features(image).reshape(1, -1)
    if x.shape[1] != metadata["n_features"]:
        raise RuntimeError("Feature count mismatch with trained model")

    # Only load a trusted local joblib file (deserialization can execute code).
    model = joblib.load(args.model)
    probability = float(model.predict_proba(x)[0, 1])
    print(f"Image: {args.image}")
    print(f"JPEG QF: {'clean' if args.qf is None else args.qf}")
    print(f"P(AI-generated): {probability:.4f}")
    print("Prediction:", "AI-generated" if probability >= 0.5 else "Real")
    print("Warning: A statistical score is not independent proof of image authenticity.")


if __name__ == "__main__":
    main()
