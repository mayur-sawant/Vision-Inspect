from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from backend.app.core.exceptions import ImageValidationError, PayloadTooLargeError, UnsupportedMediaError
from backend.app.services.preprocessing import (
    ImageLimits,
    PreprocessConfig,
    decode_image_bytes,
    load_image_file,
    preprocess,
    sniff_format,
)
from backend.tests.fixtures import encode, synthetic_capsule

CFG = PreprocessConfig(image_size=(256, 256))


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_valid_formats_decode_to_rgb(fmt):
    decoded = decode_image_bytes(encode(synthetic_capsule(), fmt))
    assert decoded.format == fmt
    assert decoded.image.mode == "RGB"
    assert decoded.original_size == (320, 200)


def test_magic_bytes_detection_ignores_names():
    assert sniff_format(encode(synthetic_capsule(), "PNG")) == "PNG"
    assert sniff_format(encode(synthetic_capsule(), "JPEG")) == "JPEG"
    assert sniff_format(b"GIF89a....") is None


def test_rejects_non_image_bytes():
    with pytest.raises(UnsupportedMediaError):
        decode_image_bytes(b"this is not an image at all")


def test_rejects_unsupported_format_gif():
    with pytest.raises(UnsupportedMediaError):
        decode_image_bytes(encode(synthetic_capsule(), "GIF"))


def test_rejects_corrupt_image():
    data = bytearray(encode(synthetic_capsule(), "PNG"))
    data[60:400] = b"\x00" * 340  # destroy image data but keep the signature
    with pytest.raises(ImageValidationError):
        decode_image_bytes(bytes(data))


def test_rejects_truncated_jpeg():
    data = encode(synthetic_capsule(), "JPEG")
    with pytest.raises(ImageValidationError):
        decode_image_bytes(data[: len(data) // 3])


def test_rejects_empty():
    with pytest.raises(ImageValidationError):
        decode_image_bytes(b"")


def test_rejects_oversized_file():
    data = encode(synthetic_capsule(), "PNG")
    with pytest.raises(PayloadTooLargeError):
        decode_image_bytes(data, ImageLimits(max_bytes=len(data) - 1))


def test_rejects_too_many_pixels_before_decoding():
    big = Image.new("RGB", (2000, 2000))
    with pytest.raises(PayloadTooLargeError):
        decode_image_bytes(encode(big, "PNG"), ImageLimits(max_pixels=1_000_000))


def test_rejects_too_small():
    with pytest.raises(ImageValidationError):
        decode_image_bytes(encode(Image.new("RGB", (10, 10)), "PNG"))


def test_exif_orientation_is_applied():
    img = synthetic_capsule(width=120, height=60)
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW on display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    decoded = decode_image_bytes(buf.getvalue())
    assert decoded.original_size == (60, 120)
    assert decoded.exif_transposed is True


def test_rgba_is_converted_to_rgb():
    rgba = Image.new("RGBA", (64, 64), (255, 0, 0, 128))
    assert decode_image_bytes(encode(rgba, "PNG")).image.mode == "RGB"


def test_preprocess_shape_dtype_range():
    x = preprocess(synthetic_capsule(), CFG)
    assert x.shape == (1, 3, 256, 256)
    assert x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_preprocess_optional_normalisation():
    cfg = PreprocessConfig(image_size=(32, 32), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    x = preprocess(Image.new("RGB", (64, 64), (255, 255, 255)), cfg)
    assert np.allclose(x, 1.0)


def test_training_and_api_paths_are_identical(tmp_path):
    """The dataset loader and the upload path must produce the same tensor."""
    img = synthetic_capsule(seed=3)
    path = tmp_path / "x.png"
    img.save(path)
    from_file = preprocess(load_image_file(path), CFG)
    from_upload = preprocess(decode_image_bytes(path.read_bytes()).image, CFG)
    assert np.array_equal(from_file, from_upload)


def test_config_roundtrip():
    assert PreprocessConfig.from_dict(CFG.to_dict()) == CFG
    with pytest.raises(ValueError):
        PreprocessConfig.from_dict({"image_size": [0, 256]})
