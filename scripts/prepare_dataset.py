"""Build the train/val/test manifest for a VisA category.

    python scripts/prepare_dataset.py --category capsules

No images are copied or modified; the manifest references files under
datasets/raw/visa. See backend/training/visa.py::build_manifest for the
split definition (official 1cls test split + documented validation holdout).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.training.visa import PROCESSED_ROOT, RAW_ROOT, VISA_CATEGORIES, build_manifest, manifest_path  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--category", default="capsules", choices=VISA_CATEGORIES)
    p.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    p.add_argument("--processed-root", type=Path, default=PROCESSED_ROOT)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    manifest = build_manifest(args.category, args.raw_root, args.val_fraction, args.seed)
    out = manifest_path(args.category, args.processed_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    for split, labels in manifest["counts"].items():
        print(f"  {split:5s}: " + ", ".join(f"{k}={v}" for k, v in sorted(labels.items())))
    print("Next: python scripts/validate_dataset.py --category", args.category)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
