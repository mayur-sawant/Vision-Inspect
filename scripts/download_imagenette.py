"""Download Imagenette (320px variant) for the EfficientAD penalty loss.

EfficientAD regularises the student with ImageNet-like images during
training. Anomalib would otherwise download full-resolution Imagenette
(~1.5 GB). Images are resized to 2x the model size and centre-cropped to the
model size anyway, so the 320px variant (~340 MB, same images) is sufficient
for 256x256 training.

Imagenette is released by fast.ai under the Apache 2.0 license.

    python scripts/download_imagenette.py
"""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
DEFAULT_DEST = Path(__file__).resolve().parents[1] / "datasets" / "imagenette"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = p.parse_args()
    if args.dest.is_dir() and any(args.dest.rglob("*.JPEG")):
        print(f"Imagenette already present at {args.dest}")
        return 0
    args.dest.mkdir(parents=True, exist_ok=True)
    print(f"Streaming {URL} -> {args.dest} (~340 MB)")
    req = urllib.request.Request(URL, headers={"User-Agent": "visioninspect-downloader"})
    n = 0
    with urllib.request.urlopen(req, timeout=60) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tf:
        for member in tf:
            tf.extract(member, args.dest, filter="data")
            n += 1
            if n % 2000 == 0:
                print(f"  {n} entries", flush=True)
    print(f"Extracted {n} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
