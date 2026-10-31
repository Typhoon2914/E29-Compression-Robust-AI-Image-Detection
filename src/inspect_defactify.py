#!/usr/bin/env python3
"""Inspect local Defactify Parquet shards without loading image bytes into RAM.

Usage (from the repository root):
  python src/inspect_defactify.py --root DataSet/Defactify
  python src/inspect_defactify.py --root "F:/path/to/parquet/folder"

The script only reads Caption, Label_A, and Label_B.
It DOES NOT train a model, extract images, or change any dataset files.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

LABELS_A = {0: "Real", 1: "AI-generated"}
LABELS_B = {0: "Real", 1: "SD2.1", 2: "SDXL", 3: "SD3", 4: "DALL-E 3", 5: "Midjourney v6"}


def name_for(code, mapping):
    return f"{code} ({mapping.get(code, 'other/unknown')})"


def split_for(path: Path) -> str | None:
    name = path.name.lower()
    for split in ("train", "validation", "test"):
        if name.startswith(split + "-"):
            return split
    return None


def inspect(path: Path):
    pf = pq.ParquetFile(path)
    cols = set(pf.schema_arrow.names)
    required = {"Caption", "Label_A", "Label_B"}
    if not required.issubset(cols):
        raise ValueError(f"{path}: missing columns {sorted(required - cols)}")

    by_a = Counter()
    by_b = Counter()
    pairs = Counter()
    captions = set()
    empty_captions = 0
    sample = []
    n = 0
    for batch in pf.iter_batches(batch_size=1024, columns=["Caption", "Label_A", "Label_B"]):
        data = batch.to_pydict()
        for caption, a, b in zip(data["Caption"], data["Label_A"], data["Label_B"]):
            n += 1
            by_a[a] += 1
            by_b[b] += 1
            pairs[(a, b)] += 1
            normalized = " ".join((caption or "").casefold().split())
            if normalized:
                captions.add(normalized)
            else:
                empty_captions += 1
            if len(sample) < 3:
                sample.append({"caption": (caption or "")[:90], "Label_A": a, "Label_B": b})

    if n != pf.metadata.num_rows:
        raise RuntimeError(f"Row count mismatch in {path}")
    return {
        "file": str(path),
        "rows": n,
        "row_groups": pf.metadata.num_row_groups,
        "by_a": by_a,
        "by_b": by_b,
        "pairs": pairs,
        "captions": captions,
        "empty_captions": empty_captions,
        "sample": sample,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("DataSet/Defactify"))
    args = ap.parse_args()
    if not args.root.exists():
        ap.error(f"No such folder: {args.root.resolve()}")
    files = sorted(args.root.rglob("*.parquet"))
    if not files:
        ap.error(f"No .parquet files found beneath {args.root.resolve()}")

    totals = defaultdict(Counter)
    captions_by_split = defaultdict(set)
    for file in files:
        split = split_for(file)
        if not split:
            print(f"Skipping unrecognized filename: {file.name}")
            continue
        result = inspect(file)
        totals[split].update(result["by_a"])
        captions_by_split[split].update(result["captions"])

        print(f"\n[{split}] {file.name}: {result['rows']:,} images, {result['row_groups']} row groups")
        print("  Label_A:", ", ".join(
            f"{name_for(k, LABELS_A)}: {v:,}" for k, v in sorted(result["by_a"].items(), key=lambda x: str(x[0]))
        ))
        print("  Label_B:", ", ".join(
            f"{name_for(k, LABELS_B)}: {v:,}" for k, v in sorted(result["by_b"].items(), key=lambda x: str(x[0]))
        ))
        print("  Joint labels:", ", ".join(
            f"({a},{b})={count:,}" for (a,b),count in sorted(result["pairs"].items(), key=lambda x: str(x[0]))
        ))
        print(f"  Unique captions: {len(result['captions']):,}; empty captions: {result['empty_captions']:,}")
        for item in result["sample"]:
            print(f"  Example: A={item['Label_A']}, B={item['Label_B']}, caption={item['caption']!r}")

    print("\nTOTAL COUNTS BY AVAILABLE SHARDS")
    for split in ("train", "validation", "test"):
        counts = totals[split]
        if counts:
            print(f"  {split}: {sum(counts.values()):,} images; " +
                  ", ".join(f"A={k}: {v:,}" for k,v in sorted(counts.items(), key=lambda x: str(x[0]))))

    print("\nCROSS-SPLIT EXACT CAPTION OVERLAPS (not proof of image leakage)")
    for a,b in (("train","validation"),("train","test"),("validation","test")):
        print(f"  {a} vs {b}: {len(captions_by_split[a] & captions_by_split[b]):,} shared normalized captions")
    print("\nSource Parquet files were not modified.")


if __name__ == "__main__":
    main()
