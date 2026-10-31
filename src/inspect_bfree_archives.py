#!/usr/bin/env python3
"""Inspect huge B-Free ZIP files WITHOUT extracting 40+ GB.

From the repository root:
  python src/inspect_bfree_archives.py --data-dir DataSet

Prints folder layout, image counts, sample member names, and whether the
archive filename conventions seem to include 12-digit COCO source IDs.
"""
import argparse
from collections import Counter
from pathlib import Path
import re
import zipfile

ID_RE = re.compile(r"(?<!\d)(\d{12})(?!\d)")
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def scan_archive(path):
    if not path.exists():
        print(f"MISSING: {path}")
        return
    print(f"\nARCHIVE: {path} ({path.stat().st_size / (1024**3):.2f} GiB on disk)")
    if not zipfile.is_zipfile(path):
        print("ERROR: file is not a recognized ZIP; check download completeness.")
        return
    with zipfile.ZipFile(path, "r") as archive:
        files = [z for z in archive.infolist() if not z.is_dir()]
        images = [z for z in files if Path(z.filename).suffix.lower() in IMAGE_EXT]
        top = Counter(z.filename.split("/")[0] for z in images)
        types = Counter(Path(z.filename).suffix.lower() for z in images)
        ids = {}
        for z in images:
            match = ID_RE.search(z.filename)
            if match:
                ids.setdefault(match.group(1), 0)
                ids[match.group(1)] += 1
        print(f"Files: {len(files):,}; images: {len(images):,}")
        print(f"Uncompressed image bytes: {sum(z.file_size for z in images)/1024**3:.2f} GiB")
        print("Image types:", dict(types))
        print("Top folders:", top.most_common(8))
        print(f"Distinct 12-digit IDs visible in filenames: {len(ids):,}")
        print(f"Images with sample ID duplicates: {sum(v>1 for v in ids.values()):,} source IDs")
        print("First image member names:")
        for z in images[:12]:
            print(" ", z.filename)
        print("Note: this checks archive directory metadata, not full CRC integrity.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("DataSet"))
    args = p.parse_args()
    for name in ("COCO_real_512.zip", "SD2.1_selfconditioned.zip"):
        scan_archive(args.data_dir / name)


if __name__ == "__main__":
    main()
