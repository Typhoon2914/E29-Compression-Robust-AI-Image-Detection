#!/usr/bin/env python3
"""Check B-Free train/valid CSV integrity before building project splits.

Run from repository root:
    python src/check_bfree_splits.py

This utility reports overlap and duplicate IDs. It does NOT modify source
CSV files or claim that the official dataset already has valid ML splits.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def load_ids(path: Path) -> tuple[list[str], set[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing CSV: {path}")
    ids: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "id" not in reader.fieldnames:
            raise ValueError(f"{path} must contain an 'id' column")
        for row_number, row in enumerate(reader, start=2):
            raw = (row.get("id") or "").strip()
            if not raw.isdigit():
                raise ValueError(
                    f"{path}, row {row_number}: invalid image id {raw!r}"
                )
            ids.append(raw.zfill(12))
    return ids, set(ids)


def describe(label: str, values: list[str], unique: set[str]) -> None:
    counts = Counter(values)
    repeats = [image_id for image_id, count in counts.items() if count > 1]
    print(f"{label}: {len(values):,} rows, {len(unique):,} unique IDs")
    print(f"  Duplicate IDs within this file: {len(repeats):,}")
    if repeats:
        print(f"  First duplicate IDs: {', '.join(sorted(repeats)[:10])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("DataSet/train_list.csv"),
        help="B-Free training CSV",
    )
    parser.add_argument(
        "--valid",
        type=Path,
        default=Path("DataSet/valid_list.csv"),
        help="B-Free validation CSV",
    )
    args = parser.parse_args()

    training, train_ids = load_ids(args.train)
    validation, valid_ids = load_ids(args.valid)
    describe("Training", training, train_ids)
    describe("Validation", validation, valid_ids)

    overlap = train_ids & valid_ids
    print(f"Overlapping source image IDs: {len(overlap):,}")
    if overlap:
        print(f"First overlapping IDs: {', '.join(sorted(overlap)[:20])}")
        print(
            "WARNING: Do not use these CSVs unmodified as disjoint splits. "
            "For independent evaluation, ensure each COCO source ID and "
            "all generated/edited variations appear in only ONE partition."
        )
    else:
        print("No source-ID overlap found between the two CSV lists.")
    print("Source CSV files were not changed.")


if __name__ == "__main__":
    main()
