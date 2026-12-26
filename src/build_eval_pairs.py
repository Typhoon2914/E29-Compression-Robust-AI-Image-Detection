#!/usr/bin/env python3
"""Package the 400 test pairs and the 400 validation pairs as two small ZIPs.

The pairs are NOT re-sampled. They are read from the manifest.csv written when
the model was trained, where 400 test pairs were already reserved (role
"sealed_test", seed 681) and never evaluated. Each output ZIP holds the original
image bytes plus a pairs.csv index, so evaluation does not need the 44 GB archives.

Before writing anything, the script checks that the splits share no COCO source
ID and no byte-identical image, and that every pair has one real and one
generated image.

  python src/build_eval_pairs.py
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

DEFAULT_RUN = Path("results/bfree_dinov2_504_ft8_jpeg")
OUTPUTS = {"test": "test_400_pairs.zip", "validation": "validation_400_pairs.zip"}


def read_manifest(path):
    """Return {split: {source_id: {label: zip_member}}}."""
    splits = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            pair = splits.setdefault(row["split"], {}).setdefault(row["source_id"], {})
            label = int(row["label"])
            if label in pair:
                raise ValueError(f"Duplicate label {label} for source {row['source_id']}")
            pair[label] = row["zip_member"]
    for split, pairs in splits.items():
        broken = [key for key, pair in pairs.items() if set(pair) != {0, 1}]
        if broken:
            raise ValueError(f"{split}: {len(broken)} incomplete pairs, e.g. {broken[:3]}")
    return splits


def check_disjoint(name, groups):
    """Raise if any two splits in {split: set} share an element."""
    names = sorted(groups)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            shared = groups[first] & groups[second]
            if shared:
                raise ValueError(f"{name}: {len(shared)} shared by {first} and {second}")
            print(f"  {name}: {first} / {second} overlap = 0")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_RUN / "manifest.csv")
    parser.add_argument("--data-dir", type=Path, default=Path("DataSet"))
    parser.add_argument("--out-dir", type=Path, default=Path("DataSet"))
    args = parser.parse_args(argv)

    splits = read_manifest(args.manifest)
    print("Pairs:", {split: len(pairs) for split, pairs in splits.items()})
    check_disjoint("source IDs", {split: set(pairs) for split, pairs in splits.items()})

    with zipfile.ZipFile(args.data_dir / "COCO_real_512.zip") as real, \
            zipfile.ZipFile(args.data_dir / "SD2.1_selfconditioned.zip") as generated:
        archives = {0: real, 1: generated}
        # CRC32 + size of the uncompressed file, taken from the ZIP index.
        contents = {
            split: {(archives[label].getinfo(member).CRC, archives[label].getinfo(member).file_size)
                    for pair in pairs.values() for label, member in pair.items()}
            for split, pairs in splits.items()
        }
        check_disjoint("identical images", contents)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        for split, filename in OUTPUTS.items():
            index = io.StringIO()
            writer = csv.writer(index, lineterminator="\n")
            writer.writerow(["split", "source_id", "label", "zip_member"])
            target = args.out_dir / filename
            # PNGs are already compressed, so store them as they are.
            with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as output:
                for source_id, pair in sorted(splits[split].items()):
                    for label in (0, 1):
                        output.writestr(pair[label], archives[label].read(pair[label]))
                        writer.writerow([split, source_id, label, pair[label]])
                output.writestr("pairs.csv", index.getvalue())
            print(f"Wrote {target} ({len(splits[split])} pairs, "
                  f"{target.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
