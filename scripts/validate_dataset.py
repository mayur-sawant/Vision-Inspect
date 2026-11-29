"""Validate a prepared VisA category (files, masks, split hygiene).

    python scripts/validate_dataset.py --category capsules
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.training.visa import PROCESSED_ROOT, RAW_ROOT, VISA_CATEGORIES, manifest_path, validate_manifest  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--category", default="capsules", choices=VISA_CATEGORIES)
    p.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    p.add_argument("--processed-root", type=Path, default=PROCESSED_ROOT)
    p.add_argument("--no-decode", action="store_true", help="Skip decoding every image (faster)")
    args = p.parse_args()

    path = manifest_path(args.category, args.processed_root)
    if not path.is_file():
        print(f"Manifest not found: {path}. Run scripts/prepare_dataset.py first.")
        return 2
    manifest = json.loads(path.read_text(encoding="utf-8"))
    problems = validate_manifest(manifest, args.raw_root, check_decode=not args.no_decode)
    print(f"Category: {args.category}  records: {len(manifest['records'])}")
    for split, labels in manifest["counts"].items():
        print(f"  {split:5s}: " + ", ".join(f"{k}={v}" for k, v in sorted(labels.items())))
    if problems:
        print(f"FAILED with {len(problems)} problem(s):")
        for msg in problems[:50]:
            print("  -", msg)
        return 1
    print("OK: dataset is valid (no anomalies in train/val, all masks present, no split overlap).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
