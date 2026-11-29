"""VisA dataset metadata and official split parsing (standard library only).

Official dataset:  https://registry.opendata.aws/visa/
Official repo:     https://github.com/amazon-research/spot-diff
License:           CC BY 4.0

The official ``split_csv/1cls.csv`` file (one-class setting) lists every image
with columns ``object, split, label, image, mask``:

* ``split``  is ``train`` or ``test``
* ``label``  is ``normal`` or ``anomaly``
* ``mask``   is a relative path to the pixel mask (anomalies only)

In the one-class protocol the training split contains *only* normal images.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

VISA_ARCHIVE_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
VISA_SPLIT_CSV_URL = "https://raw.githubusercontent.com/amazon-research/spot-diff/main/split_csv/1cls.csv"

VISA_CATEGORIES: tuple[str, ...] = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)


@dataclass(frozen=True)
class SplitRecord:
    category: str
    split: str  # "train" | "test"
    label: str  # "normal" | "anomaly"
    image: str  # path relative to the VisA root
    mask: str | None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "datasets" / "raw" / "visa"
PROCESSED_ROOT = PROJECT_ROOT / "datasets" / "processed" / "visa"


def manifest_path(category: str, processed_root: Path = PROCESSED_ROOT) -> Path:
    return processed_root / category / "manifest.json"


def read_official_split(csv_path: Path, category: str) -> list[SplitRecord]:
    """Parse the official 1cls split file for a single category."""
    records: list[SplitRecord] = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row["object"].strip() != category:
                continue
            mask = (row.get("mask") or "").strip() or None
            records.append(
                SplitRecord(
                    category=category,
                    split=row["split"].strip(),
                    label=row["label"].strip(),
                    image=row["image"].strip(),
                    mask=mask,
                )
            )
    return records


# --------------------------------------------------------------------------
# Preparation: official split + an additional, documented validation split
# --------------------------------------------------------------------------

def build_manifest(category: str, raw_root: Path = RAW_ROOT, val_fraction: float = 0.15,
                   seed: int = 42) -> dict:
    """Create the train/val/test manifest for one category.

    * ``test``  = the official 1cls test split (normal + anomaly), untouched,
      held out for final evaluation only.
    * ``val``   = a seeded random ``val_fraction`` of the official *train*
      split (normal images only). Used for EfficientAD map normalisation
      checks and threshold calibration. This split is our addition and is
      documented in README.md.
    * ``train`` = the remaining official train images (normal only).
    """
    import random

    split_csv = raw_root / "split_csv" / "1cls.csv"
    if not split_csv.is_file():
        raise FileNotFoundError(f"Official split file not found: {split_csv}. Run scripts/download_dataset.py")
    records = read_official_split(split_csv, category)
    if not records:
        raise ValueError(f"No records for category '{category}' in {split_csv}")

    official_train = sorted((r for r in records if r.split == "train"), key=lambda r: r.image)
    test = sorted((r for r in records if r.split == "test"), key=lambda r: r.image)
    anomalous_train = [r for r in official_train if r.label != "normal"]
    if anomalous_train:
        raise ValueError(f"{len(anomalous_train)} anomalous images found in official train split")

    rng = random.Random(seed)
    shuffled = official_train[:]
    rng.shuffle(shuffled)
    n_val = max(5, round(len(shuffled) * val_fraction))
    val_set = {r.image for r in shuffled[:n_val]}

    out = []
    for r in official_train:
        out.append({"split": "val" if r.image in val_set else "train", "label": r.label,
                    "image": r.image, "mask": None})
    for r in test:
        out.append({"split": "test", "label": r.label, "image": r.image, "mask": r.mask})

    counts: dict[str, dict[str, int]] = {}
    for rec in out:
        counts.setdefault(rec["split"], {}).setdefault(rec["label"], 0)
        counts[rec["split"]][rec["label"]] += 1

    return {
        "dataset": "VisA",
        "category": category,
        "license": "CC BY 4.0",
        "source": {"archive": VISA_ARCHIVE_URL, "split_csv": VISA_SPLIT_CSV_URL, "protocol": "1cls"},
        "raw_root": "datasets/raw/visa",
        "validation_split": {
            "method": "seeded random holdout of official train (normal) images",
            "fraction": val_fraction,
            "seed": seed,
        },
        "counts": counts,
        "records": out,
    }


def validate_manifest(manifest: dict, raw_root: Path = RAW_ROOT, check_decode: bool = True) -> list[str]:
    """Return a list of problems (empty list = valid)."""
    from PIL import Image

    problems: list[str] = []
    records = manifest["records"]
    seen: dict[str, str] = {}
    for rec in records:
        if rec["image"] in seen:
            problems.append(f"Image in multiple splits: {rec['image']} ({seen[rec['image']]}, {rec['split']})")
        seen[rec["image"]] = rec["split"]
        if rec["split"] in ("train", "val") and rec["label"] != "normal":
            problems.append(f"Non-normal image in {rec['split']}: {rec['image']}")
        img_path = raw_root / rec["image"]
        if not img_path.is_file():
            problems.append(f"Missing image: {rec['image']}")
            continue
        if rec["label"] == "anomaly":
            if not rec["mask"]:
                problems.append(f"Anomaly without mask: {rec['image']}")
                continue
            mask_path = raw_root / rec["mask"]
            if not mask_path.is_file():
                problems.append(f"Missing mask: {rec['mask']}")
                continue
        if check_decode:
            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    size = im.size
                if rec["label"] == "anomaly":
                    with Image.open(raw_root / rec["mask"]) as m:
                        if m.size != size:
                            problems.append(f"Mask size {m.size} != image size {size}: {rec['mask']}")
                        elif m.convert("L").getextrema()[1] == 0:
                            problems.append(f"Empty mask for anomaly: {rec['mask']}")
            except Exception as exc:  # noqa: BLE001
                problems.append(f"Unreadable file {rec['image']}: {exc}")
    for split in ("train", "val", "test"):
        if not any(r["split"] == split for r in records):
            problems.append(f"Split '{split}' is empty")
    if not any(r["split"] == "test" and r["label"] == "anomaly" for r in records):
        problems.append("Test split has no anomalous images")
    return problems
