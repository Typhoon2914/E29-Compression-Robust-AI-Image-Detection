#!/usr/bin/env python3
"""Create disjoint B-Free source-ID splits without modifying input CSVs."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

FIELDS = ["id", "same_category", "diff_category"]

def read_csv(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "id" not in reader.fieldnames:
            raise ValueError(f"Missing id column: {path}")
        for line, row in enumerate(reader, 2):
            image_id = (row.get("id") or "").strip()
            if not image_id.isdigit():
                raise ValueError(f"Invalid id at {path}:{line}")
            image_id = image_id.zfill(12)
            if image_id in rows:
                raise ValueError(f"Duplicate id {image_id} at {path}:{line}")
            rows[image_id] = {k: (row.get(k) or "").strip() for k in FIELDS}
            rows[image_id]["id"] = image_id
    return rows

def choose(ids, count, seed):
    ids = sorted(ids)
    if count is None:
        return ids
    if not 0 < count <= len(ids):
        raise ValueError(f"Cannot choose {count} IDs from {len(ids)}")
    return sorted(random.Random(seed).sample(ids, count))

def write_csv(path, ids, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records[i] for i in ids)

def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=Path("DataSet/train_list.csv"))
    p.add_argument("--valid", type=Path, default=Path("DataSet/valid_list.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/splits"))
    p.add_argument("--seed", type=int, default=681)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--pilot-train", type=int)
    p.add_argument("--pilot-val", type=int)
    p.add_argument("--pilot-test", type=int)
    args = p.parse_args()

    if not 0 < args.val_fraction < 1:
        p.error("--val-fraction must be between 0 and 1")
    train = read_csv(args.train)
    valid = read_csv(args.valid)
    train_ids, test_pool = set(train), set(valid)
    if not test_pool.issubset(train_ids):
        raise ValueError("Unexpected IDs in valid_list.csv that are absent from train_list.csv")

    # Official valid IDs are a subset of official train IDs.
    # Reserve all valid IDs for testing; never train on these source IDs.
    remaining = sorted(train_ids - test_pool)
    if len(remaining) < 2:
        raise ValueError("Too few training IDs")
    random.Random(args.seed).shuffle(remaining)
    n_val = max(1, min(len(remaining)-1, round(len(remaining)*args.val_fraction)))
    val_pool, fit_pool = set(remaining[:n_val]), set(remaining[n_val:])

    selections = {
        "train": choose(fit_pool, args.pilot_train, args.seed + 1),
        "val": choose(val_pool, args.pilot_val, args.seed + 2),
        "test": choose(test_pool, args.pilot_test, args.seed + 3),
    }
    assert not (set(selections["train"]) & set(selections["val"])
                or set(selections["train"]) & set(selections["test"])
                or set(selections["val"]) & set(selections["test"]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for label, ids in selections.items():
        write_csv(args.out_dir / f"{label}.csv", ids, valid if label == "test" else train)
    metadata = {
        "seed": args.seed,
        "validation_fraction": args.val_fraction,
        "original_train_ids": len(train_ids),
        "original_valid_ids": len(test_pool),
        "full_partition_sizes": {"train": len(fit_pool), "val": len(val_pool), "test": len(test_pool)},
        "written_partition_sizes": {k: len(v) for k, v in selections.items()},
        "source_train_sha256": checksum(args.train),
        "source_valid_sha256": checksum(args.valid),
        "split_rule": "reserve all published validation IDs as held-out test; remove from training; split remaining training IDs into train and internal validation",
        "unit": "COCO source image ID (not number of real/generated examples)",
    }
    (args.out_dir / "split_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Original: train={len(train_ids):,}, valid={len(test_pool):,}")
    print("Disjoint full pools:", metadata["full_partition_sizes"])
    print("Written splits:", metadata["written_partition_sizes"])
    print("Output:", args.out_dir.resolve())
    print("Original CSV files unchanged.")

if __name__ == "__main__":
    main()
