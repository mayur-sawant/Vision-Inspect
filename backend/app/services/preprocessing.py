"""Image validation and preprocessing.

This module is the single source of truth for how pixels become model input.
It is imported by BOTH the training pipeline (``backend/training``) and the
production API, so training and inference preprocessing are identical by
construction:

    bytes/path -> decode (Pillow) -> EXIF orientation -> RGB
               -> cv2.resize(INTER_AREA) to model size (uint8 HWC)
               -> float32 [0, 1], CHW, batch dim  (NCHW)

ImageNet mean/std normalisation is applied *inside* the EfficientAD network
(anomalib's PDN applies it in ``forward``), so it is not applied here. The
``PreprocessConfig`` still carries optional mean/std fields so other models
can declare external normalisation in their ``model_config.json``.

The module deliberately has no torch dependency so the API container can
stay small.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.app.core.exceptions import (
    ImageValidationError,
    PayloadTooLargeError,
    UnsupportedMediaError,
)

SUPPORTED_FORMATS: dict[str, str] = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


@dataclass(frozen=True)
class PreprocessConfig:
    """Preprocessing contract stored with every trained model."""

    image_size: tuple[int, int] = (256, 256)  # (height, width)
    interpolation: str = "area"  # cv2.INTER_AREA: anti-aliased downscaling
    scale: float = 1.0 / 255.0
    mean: tuple[float, float, float] | None = None  # None -> applied inside model
    std: tuple[float, float, float] | None = None
    color_space: str = "RGB"
    layout: str = "NCHW"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["image_size"] = list(self.image_size)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> PreprocessConfig:
        size = data.get("image_size", (256, 256))
        if not (isinstance(size, (list, tuple)) and len(size) == 2 and all(int(s) > 0 for s in size)):
            raise ValueError(f"Invalid image_size in preprocessing config: {size!r}")
        mean = data.get("mean")
        std = data.get("std")
        return cls(
            image_size=(int(size[0]), int(size[1])),
            interpolation=str(data.get("interpolation", "area")),
            scale=float(data.get("scale", 1.0 / 255.0)),
            mean=tuple(mean) if mean else None,
            std=tuple(std) if std else None,
            color_space=str(data.get("color_space", "RGB")),
            layout=str(data.get("layout", "NCHW")),
        )


_INTERPOLATIONS = {
    "area": cv2.INTER_AREA,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "nearest": cv2.INTER_NEAREST,
}


@dataclass(frozen=True)
class ImageLimits:
    max_bytes: int = 10 * 1024 * 1024
    max_pixels: int = 40_000_000
    min_side: int = 32
    max_side: int = 10_000


@dataclass
class DecodedImage:
    image: Image.Image  # RGB, orientation-corrected
    format: str
    original_size: tuple[int, int]  # (width, height) after EXIF orientation
    exif_transposed: bool = False
    warnings: list[str] = field(default_factory=list)


def sniff_format(data: bytes) -> str | None:
    """Identify the format from magic bytes (never trust filename/content-type)."""
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (0, 0, 0))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return img.convert("RGB")


def decode_image_bytes(data: bytes, limits: ImageLimits | None = None) -> DecodedImage:
    """Validate and decode untrusted image bytes into an RGB Pillow image.

    Raises ImageValidationError subclasses for every rejection reason.
    """
    limits = limits or ImageLimits()
    if not data:
        raise ImageValidationError("The uploaded file is empty.")
    if len(data) > limits.max_bytes:
        raise PayloadTooLargeError(
            f"File is {len(data) / 1e6:.1f} MB; the limit is {limits.max_bytes / 1e6:.1f} MB.",
        )

    sniffed = sniff_format(data)
    if sniffed is None:
        raise UnsupportedMediaError("Unsupported or unrecognised file type. Upload a JPEG, PNG or WebP image.")

    with warnings.catch_warnings():
        # Turn Pillow's decompression-bomb *warning* into an error as well.
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            # Pass 1: header-only checks before any pixel data is decoded.
            with Image.open(io.BytesIO(data)) as probe:
                if probe.format not in SUPPORTED_FORMATS or probe.format != sniffed:
                    raise UnsupportedMediaError(f"Unsupported image format: {probe.format}.")
                width, height = probe.size
                _check_dimensions(width, height, limits)
                probe.verify()  # structural integrity check

            # Pass 2: full decode (verify() invalidates the image object).
            img = Image.open(io.BytesIO(data))
            img.load()
        except ImageValidationError:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise PayloadTooLargeError("Image dimensions exceed the decompression safety limit.") from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
            raise ImageValidationError("The file is corrupt or could not be decoded as an image.") from exc

    fmt = img.format or sniffed
    exif_orientation = img.getexif().get(0x0112, 1) if hasattr(img, "getexif") else 1
    transposed = ImageOps.exif_transpose(img)
    rgb = _to_rgb(transposed)
    return DecodedImage(
        image=rgb,
        format=fmt,
        original_size=rgb.size,
        exif_transposed=exif_orientation not in (None, 1),
    )


def _check_dimensions(width: int, height: int, limits: ImageLimits) -> None:
    if width < limits.min_side or height < limits.min_side:
        raise ImageValidationError(
            f"Image is too small ({width}x{height}); minimum side is {limits.min_side}px.",
        )
    if width > limits.max_side or height > limits.max_side:
        raise PayloadTooLargeError(
            f"Image is too large ({width}x{height}); maximum side is {limits.max_side}px.",
        )
    if width * height > limits.max_pixels:
        raise PayloadTooLargeError(
            f"Image has {width * height:,} pixels; the limit is {limits.max_pixels:,}.",
        )


def load_image_file(path: str | Path) -> Image.Image:
    """Load a trusted dataset image with the same orientation/RGB handling as the API."""
    with Image.open(path) as img:
        img.load()
        return _to_rgb(ImageOps.exif_transpose(img))


def resize_rgb(image: Image.Image | np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """RGB image -> uint8 HxWx3 array at the model resolution."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ImageValidationError(f"Expected an RGB image, got array of shape {arr.shape}.")
    height, width = config.image_size
    interp = _INTERPOLATIONS.get(config.interpolation)
    if interp is None:
        raise ValueError(f"Unknown interpolation '{config.interpolation}'")
    return cv2.resize(arr, (width, height), interpolation=interp)


def to_model_input(resized: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """uint8 HxWx3 -> float32 1x3xHxW with the configured scaling/normalisation."""
    x = resized.astype(np.float32) * np.float32(config.scale)
    if config.mean is not None and config.std is not None:
        x = (x - np.asarray(config.mean, dtype=np.float32)) / np.asarray(config.std, dtype=np.float32)
    x = np.transpose(x, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(x, dtype=np.float32)


def preprocess(image: Image.Image | np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Full preprocessing: RGB image -> model-ready NCHW float32 tensor."""
    return to_model_input(resize_rgb(image, config), config)
