"""Shared helpers for train / calibrate / evaluate / export."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.app.services.preprocessing import PreprocessConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = PROJECT_ROOT / "artifacts"


def model_dir(category: str) -> Path:
    return ARTIFACTS / "model" / category


def calibration_dir(category: str) -> Path:
    return ARTIFACTS / "calibration" / category


def evaluation_dir(category: str) -> Path:
    return ARTIFACTS / "evaluation" / category


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def resolve_device(preference: str = "auto") -> str:
    """'auto' -> cuda if a usable GPU exists, else cpu."""
    import torch

    if preference == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")  # fails on GPUs the wheel was not built for
            return "cuda"
        except Exception:  # noqa: BLE001
            pass
    if preference == "cuda":
        raise RuntimeError("CUDA requested but no usable CUDA device is available")
    return "cpu"


def environment_info() -> dict:
    import anomalib
    import torch

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "anomalib": anomalib.__version__,
        "cuda_available": torch.cuda.is_available(),
    }


def load_model_config(category: str) -> dict:
    path = model_dir(category) / "model_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Train first: python -m backend.training.train --category {category}")
    return read_json(path)


def build_torch_model(model_config: dict):
    from anomalib.models.image.efficient_ad.torch_model import EfficientAdModel

    arch = model_config["architecture"]
    return EfficientAdModel(
        teacher_out_channels=arch["teacher_out_channels"],
        model_size=arch["model_size"],
        padding=arch["padding"],
        pad_maps=arch["pad_maps"],
    )


def load_torch_model(category: str, device: str = "cpu"):
    """Rebuild EfficientAD and load the trained weights + normalisation buffers."""
    import torch

    cfg = load_model_config(category)
    model = build_torch_model(cfg)
    state = torch.load(model_dir(category) / cfg["weights_file"], map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval().to(device)
    return model, cfg


class TorchScorer:
    def __init__(self, category: str, device: str = "cpu") -> None:
        self.model, self.config = load_torch_model(category, device)
        self.device = device
        self.runtime = "torch"

    def predict_batch(self, images) -> tuple[np.ndarray, np.ndarray]:
        import torch

        with torch.no_grad():
            out = self.model(images.to(self.device))
        maps = out.anomaly_map.detach().cpu().numpy().reshape(images.shape[0], *images.shape[-2:])
        scores = out.pred_score.detach().cpu().numpy().reshape(-1)
        return maps.astype(np.float32), scores.astype(np.float64)


class OnnxScorer:
    def __init__(self, category: str) -> None:
        from backend.app.services.inference import OnnxAnomalyModel

        self.config = load_model_config(category)
        self.model = OnnxAnomalyModel(model_dir(category) / "model.onnx")
        self.runtime = "onnxruntime"

    def predict_batch(self, images) -> tuple[np.ndarray, np.ndarray]:
        arr = images.numpy() if hasattr(images, "numpy") else np.asarray(images)
        maps, scores = [], []
        for i in range(arr.shape[0]):  # exported graph has a fixed batch size of 1
            m, s = self.model.predict(np.ascontiguousarray(arr[i: i + 1], dtype=np.float32))
            maps.append(m)
            scores.append(s)
        return np.stack(maps).astype(np.float32), np.asarray(scores, dtype=np.float64)


def get_scorer(category: str, backend: str = "auto", device: str = "cpu"):
    if backend == "onnx" or (backend == "auto" and (model_dir(category) / "model.onnx").is_file()):
        return OnnxScorer(category)
    return TorchScorer(category, device)


@dataclass
class ScoredSplit:
    scores: np.ndarray  # (N,)
    maps: np.ndarray  # (N, H, W)
    labels: np.ndarray  # (N,) 1 = anomaly
    masks: np.ndarray | None  # (N, H, W) bool, test split only
    paths: list[str]


def score_split(scorer, category: str, split: str, batch_size: int = 8) -> ScoredSplit:
    from backend.training.dataset import VisaDataModule, load_manifest

    cfg = PreprocessConfig.from_dict(scorer.config["preprocessing"])
    dm = VisaDataModule(load_manifest(category), cfg, eval_batch_size=batch_size)
    loader = {"val": dm.val_dataloader, "test": dm.test_dataloader, "train": dm.train_dataloader}[split]()
    scores, maps, labels, masks, paths = [], [], [], [], []
    for batch in loader:
        m, s = scorer.predict_batch(batch.image)
        maps.append(m)
        scores.append(s)
        labels.append(batch.gt_label.numpy().astype(int))
        if batch.gt_mask is not None:
            masks.append(batch.gt_mask.numpy().astype(bool))
        paths.extend(batch.image_path)
    return ScoredSplit(
        scores=np.concatenate(scores),
        maps=np.concatenate(maps),
        labels=np.concatenate(labels),
        masks=np.concatenate(masks) if masks else None,
        paths=paths,
    )
