"""E29 frequency feature levels. F0 is byte-for-byte protocol-compatible with M1.

F0: original 133D Y-channel DCT means/stds + intensity summaries.
F1: F0 + 11 deterministic AC frequency-band descriptors.
F2: F1 + 40 selected AC distribution descriptors.

Do not learn histogram cutpoints from validation or test images.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dctn

from run_defactify_dct_pilot import dct_features

FEATURE_DIMS = {"f0": 133, "f1": 144, "f2": 184}
FEATURE_SCHEMA = "e29_m2_dct_2026_11_v1"
AC_POSITIONS = [(0, 1), (1, 0), (1, 1), (1, 2),
                (2, 1), (3, 3), (5, 1), (6, 6)]


def extended_dct_features(rgb):
    """Return F2 vector; F0 and F1 are its first 133 and 144 values."""
    base = dct_features(rgb)
    if base.shape != (133,):
        raise ValueError(f"Unexpected original feature dimension: {base.shape}")
    pixels = np.asarray(rgb.convert("YCbCr"), dtype=np.float32)[:, :, 0] / 255.0
    h, w = pixels.shape
    if h % 8 or w % 8:
        raise ValueError("Image dimensions must be divisible by eight.")
    blocks = pixels.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    coeff = dctn(blocks, axes=(-2, -1), type=2, norm="ortho")
    magnitude = np.abs(coeff).reshape(-1, 8, 8)
    u, v = np.indices((8, 8))
    radial = u + v
    low = (radial > 0) & (radial <= 3)
    middle = (radial >= 4) & (radial <= 7)
    high = radial >= 8
    masks = (low, middle, high)
    energies = [np.mean(np.square(magnitude[:, mask]).sum(axis=1)) for mask in masks]
    total = float(sum(energies)) + 1e-12
    band_features = []
    for mask, energy in zip(masks, energies):
        vals = magnitude[:, mask]
        band_features.extend([np.log1p(energy), np.log1p(vals.mean()), vals.std()])
    band_features.extend([
        energies[2] / total,
        energies[1] / total,
    ])
    # 3 bands x 3 summaries + two energy ratios = 11 new descriptors.
    distributions = []
    for x, y in AC_POSITIONS:
        v = np.log1p(magnitude[:, x, y])
        distributions.extend([
            np.percentile(v, 25),
            np.percentile(v, 50),
            np.percentile(v, 75),
            np.percentile(v, 90),
            np.mean(v < 0.005),
        ])
    output = np.concatenate([
        base, np.asarray(band_features, np.float32),
        np.asarray(distributions, np.float32),
    ]).astype(np.float32)
    if output.shape != (184,) or not np.all(np.isfinite(output)):
        raise ValueError(f"Invalid feature output: {output.shape}")
    return output


def select_features(full, level):
    if level not in FEATURE_DIMS:
        raise ValueError(f"Unknown feature level {level}; choose f0, f1, f2")
    return full[..., :FEATURE_DIMS[level]]
