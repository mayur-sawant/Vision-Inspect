"""Download the VisA dataset (or a subset of its categories).

VisA is published by Amazon as a single uncompressed tar archive
(~1.8 GB, all 12 categories). No per-category archive exists, so this
script downloads the full archive but, by default, *stream-extracts* only
the requested categories: the archive itself is never written to disk.

Storage requirements
--------------------
* Network transfer: ~1.8 GB (always, regardless of category).
* Disk, streaming mode (default): only the extracted categories
  (capsules ~= 0.15-0.3 GB).
* Disk, --keep-archive: additionally ~1.8 GB for the tar file, which allows
  re-extraction of other categories without downloading again.

License: VisA is released under CC BY 4.0 by Amazon. See README.md for
attribution. Do not redistribute the images without respecting the license.

Usage
-----
    python scripts/download_dataset.py --category capsules
    python scripts/download_dataset.py --category capsules --yes
    python scripts/download_dataset.py --category capsules --keep-archive
    python scripts/download_dataset.py --category capsules --from-archive path/to/VisA_20220922.tar
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.visa import (  # noqa: E402
    VISA_ARCHIVE_URL,
    VISA_CATEGORIES,
    VISA_SPLIT_CSV_URL,
)

DEFAULT_DEST = PROJECT_ROOT / "datasets" / "raw" / "visa"
ARCHIVE_SIZE_HINT_GB = 1.8


class _ProgressReader:
    """File-like wrapper that prints download progress."""

    def __init__(self, raw, total: int | None) -> None:
        self._raw = raw
        self._total = total
        self._read = 0
        self._last_print = 0.0
        self._start = time.time()

    def read(self, size: int = -1) -> bytes:
        chunk = self._raw.read(size)
        self._read += len(chunk)
        now = time.time()
        if now - self._last_print > 2 or not chunk:
            self._last_print = now
            mb = self._read / 1e6
            rate = mb / max(now - self._start, 1e-6)
            if self._total:
                pct = 100 * self._read / self._total
                print(f"\r  {mb:8.1f} MB / {self._total / 1e6:.1f} MB ({pct:5.1f}%) {rate:5.1f} MB/s",
                      end="", flush=True)
            else:
                print(f"\r  {mb:8.1f} MB {rate:5.1f} MB/s", end="", flush=True)
        return chunk


def _wanted(member_name: str, categories: set[str]) -> bool:
    parts = Path(member_name).parts
    # Archive layout: <category>/... (optionally under a top-level folder).
    return any(p in categories for p in parts[:2]) or "split_csv" in parts[:2]


def _extract(tf: tarfile.TarFile, dest: Path, categories: set[str]) -> int:
    count = 0
    for member in tf:
        if not _wanted(member.name, categories):
            continue
        # filter="data" blocks absolute paths, links outside dest, device files.
        tf.extract(member, dest, filter="data")
        count += 1
    return count


def download_split_csv(dest: Path) -> Path:
    target = dest / "split_csv" / "1cls.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        print(f"Downloading official split file: {VISA_SPLIT_CSV_URL}")
        urllib.request.urlretrieve(VISA_SPLIT_CSV_URL, target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--category", action="append", default=None,
                        help="VisA category to extract (repeatable). Default: capsules")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--yes", action="store_true", help="Skip the confirmation prompt")
    parser.add_argument("--keep-archive", action="store_true",
                        help="Save the full tar archive (~1.8 GB) next to the extracted data")
    parser.add_argument("--from-archive", type=Path, default=None,
                        help="Extract from an already-downloaded VisA tar instead of downloading")
    args = parser.parse_args()

    categories = set(args.category or ["capsules"])
    unknown = categories - set(VISA_CATEGORIES)
    if unknown:
        parser.error(f"Unknown categories {sorted(unknown)}. Valid: {', '.join(VISA_CATEGORIES)}")

    dest: Path = args.dest
    dest.mkdir(parents=True, exist_ok=True)

    if args.from_archive:
        print(f"Extracting {sorted(categories)} from {args.from_archive} ...")
        with tarfile.open(args.from_archive, mode="r:*") as tf:
            n = _extract(tf, dest, categories)
        download_split_csv(dest)
        print(f"Extracted {n} entries into {dest}")
        return 0

    print("VisA dataset download")
    print(f"  Source:      {VISA_ARCHIVE_URL}")
    print(f"  Categories:  {', '.join(sorted(categories))}")
    print(f"  Destination: {dest}")
    print(f"  Network transfer: ~{ARCHIVE_SIZE_HINT_GB} GB (single archive with all categories)")
    if args.keep_archive:
        print(f"  Disk: ~{ARCHIVE_SIZE_HINT_GB} GB archive + extracted categories")
    else:
        print("  Disk: extracted categories only (archive is streamed, not stored)")
    print("  License: CC BY 4.0 (Amazon). See README.md for attribution.")
    if not args.yes:
        answer = input("Proceed? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Aborted.")
            return 1

    download_split_csv(dest)

    request = urllib.request.Request(VISA_ARCHIVE_URL, headers={"User-Agent": "visioninspect-downloader"})
    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers.get("Content-Length") or 0) or None
        if args.keep_archive:
            archive_path = dest.parent / "VisA_20220922.tar"
            print(f"Saving archive to {archive_path}")
            reader = _ProgressReader(response, total)
            with open(archive_path, "wb") as fh:
                while chunk := reader.read(1 << 20):
                    fh.write(chunk)
            print()
            with tarfile.open(archive_path, mode="r:*") as tf:
                n = _extract(tf, dest, categories)
        else:
            reader = _ProgressReader(response, total)
            # "r|" = sequential stream mode; no seeking, no temporary archive.
            with tarfile.open(fileobj=reader, mode="r|") as tf:
                n = _extract(tf, dest, categories)
            print()

    print(f"Extracted {n} entries into {dest}")
    print("Next: python scripts/prepare_dataset.py --category capsules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
