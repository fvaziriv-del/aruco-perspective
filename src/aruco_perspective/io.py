from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np


__all__ = ["read_image", "write_image"]


ImageFormat = Literal["auto", "jpg", "jpeg", "png", "bmp", "tiff", "webp"]


def read_image(path: str | Path) -> np.ndarray:
    p = Path(path)
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {p}")
    return img


def write_image(
    path: str | Path,
    image: np.ndarray,
    *,
    format: ImageFormat = "auto",
    jpeg_quality: int = 100,
    png_compression: int = 3,
    webp_quality: int = 95,
) -> None:
    """
    Save image with configurable format & encoding parameters.

    format:
      - "auto": inferred from path suffix
      - otherwise: forced format (and suffix will be adjusted if needed)

    jpeg_quality: 0..100
    png_compression: 0..9 (lossless)
    webp_quality: 1..100 (lossy; OpenCV also supports lossless WEBP in some builds, not assumed here)
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape (H, W, 3). Got {image.shape}.")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    fmt = format.lower()
    ext = p.suffix.lower().lstrip(".")

    # 1) Determine format
    if fmt == "auto":
        if ext:
            fmt = ext
        else:
            fmt = "png"  # default when no suffix is provided

    if fmt == "jpeg":
        fmt = "jpg"

    # 2) Ensure suffix matches chosen format (IMPORTANT for OpenCV imwrite)
    if not p.suffix:
        p = p.with_suffix(f".{fmt}")
    elif format != "auto":
        # forced format overrides given suffix
        p = p.with_suffix(f".{fmt}")

    params: list[int] = []

    if fmt == "jpg":
        q = int(np.clip(int(jpeg_quality), 0, 100))
        params = [int(cv2.IMWRITE_JPEG_QUALITY), q]

    elif fmt == "png":
        c = int(np.clip(int(png_compression), 0, 9))
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), c]

    elif fmt == "webp":
        q = int(np.clip(int(webp_quality), 1, 100))
        params = [int(cv2.IMWRITE_WEBP_QUALITY), q]

    ok = cv2.imwrite(str(p), image, params) if params else cv2.imwrite(str(p), image)
    if not ok:
        raise IOError(f"Could not write image: {p}")
