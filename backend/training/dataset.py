"""Reusable dataset adapter for prepared VisA categories (PyTorch / Lightning).

Images go through ``backend.app.services.preprocessing`` - exactly the code
the production API uses - so training and serving preprocessing are identical.

Splits come from the manifest written by ``scripts/prepare_dataset.py``:

* ``train`` - normal images only (official train minus validation holdout)
* ``val``   - normal images only (documented holdout; calibration + EfficientAD
              map-normalisation quantiles)
* ``test``  - official held-out test split (normal + anomalous, with masks)

Adding a category = run download/prepare for it; nothing here is category specific.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import lightning.pytorch as pl
import numpy as np
import torch
from anomalib.data import ImageBatch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from backend.app.services.preprocessing import PreprocessConfig, load_image_file, resize_rgb
from backend.training.visa import RAW_ROOT, manifest_path


def load_manifest(category: str) -> dict:
    path = manifest_path(category)
    if not path.is_file():
        raise FileNotFoundError(
            f"No manifest for '{category}' at {path}. Run: python scripts/prepare_dataset.py --category {category}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_mask(path: Path, size_hw: tuple[int, int]) -> np.ndarray:
    """Ground-truth defect mask -> bool HxW at model resolution.

    VisA masks store defect instance ids (>0) on a 0 background. Nearest
    neighbour resizing keeps the mask binary.
    """
    with Image.open(path) as m:
        arr = np.asarray(m.convert("L"))
    h, w = size_hw
    return cv2.resize((arr > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


class VisaCategoryDataset(Dataset):
    """One split of one VisA category. Caches resized uint8 images in memory."""

    def __init__(self, records: list[dict], preprocess_config: PreprocessConfig, raw_root: Path = RAW_ROOT,
                 with_masks: bool = False, cache: bool = True) -> None:
        self.records = records
        self.config = preprocess_config
        self.raw_root = raw_root
        self.with_masks = with_masks
        self.cache = cache
        self._images: dict[int, np.ndarray] = {}
        self._masks: dict[int, np.ndarray] = {}

    @classmethod
    def from_manifest(cls, manifest: dict, split: str, preprocess_config: PreprocessConfig, **kwargs):
        records = [r for r in manifest["records"] if r["split"] == split]
        if not records:
            raise ValueError(f"Split '{split}' is empty")
        return cls(records, preprocess_config, with_masks=(split == "test"), **kwargs)

    def __len__(self) -> int:
        return len(self.records)

    def image_uint8(self, idx: int) -> np.ndarray:
        if idx in self._images:
            return self._images[idx]
        resized = resize_rgb(load_image_file(self.raw_root / self.records[idx]["image"]), self.config)
        if self.cache:
            self._images[idx] = resized
        return resized

    def mask(self, idx: int) -> np.ndarray:
        if idx in self._masks:
            return self._masks[idx]
        rec = self.records[idx]
        if rec["label"] == "anomaly" and rec.get("mask"):
            m = load_mask(self.raw_root / rec["mask"], self.config.image_size)
        else:
            m = np.zeros(self.config.image_size, dtype=bool)
        if self.cache:
            self._masks[idx] = m
        return m

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        # Same scaling as preprocessing.to_model_input (x / 255, CHW); batch dim added by collate.
        image = torch.from_numpy(self.image_uint8(idx)).permute(2, 0, 1).float().mul_(self.config.scale)
        item = {"image": image, "gt_label": int(rec["label"] == "anomaly"), "image_path": rec["image"]}
        if self.with_masks:
            item["gt_mask"] = torch.from_numpy(self.mask(idx))
        return item


def collate(items: list[dict]) -> ImageBatch:
    kwargs = {
        "image": torch.stack([i["image"] for i in items]),
        "gt_label": torch.tensor([i["gt_label"] for i in items]),
        "image_path": [i["image_path"] for i in items],
    }
    if "gt_mask" in items[0]:
        kwargs["gt_mask"] = torch.stack([i["gt_mask"] for i in items])
    return ImageBatch(**kwargs)


class VisaDataModule(pl.LightningDataModule):
    """Lightning DataModule exposing the attributes anomalib's EfficientAd expects."""

    def __init__(self, manifest: dict, preprocess_config: PreprocessConfig, train_batch_size: int = 1,
                 eval_batch_size: int = 8, num_workers: int = 0, raw_root: Path = RAW_ROOT,
                 limit_train: int | None = None) -> None:
        super().__init__()
        self.train_batch_size = train_batch_size  # EfficientAd requires 1
        self.eval_batch_size = eval_batch_size
        self.num_workers = num_workers
        kw = {"raw_root": raw_root}
        self.train_data = VisaCategoryDataset.from_manifest(manifest, "train", preprocess_config, **kw)
        if limit_train:  # pipeline smoke tests only - never for a real model
            self.train_data.records = self.train_data.records[:limit_train]
        self.val_data = VisaCategoryDataset.from_manifest(manifest, "val", preprocess_config, **kw)
        self.test_data = VisaCategoryDataset.from_manifest(manifest, "test", preprocess_config, **kw)

    def _loader(self, ds: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=self.num_workers,
                          collate_fn=collate, persistent_workers=self.num_workers > 0)

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_data, self.train_batch_size, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_data, self.eval_batch_size, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_data, self.eval_batch_size, shuffle=False)
