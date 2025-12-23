from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


__all__ = [
    "WarpAutoCanvasResult",
    "compute_homography_4pt",
    "transform_points",
    "warp_perspective_fixed",
    "warp_perspective_auto_canvas",
]


@dataclass(frozen=True, slots=True)
class WarpAutoCanvasResult:
    warped: np.ndarray
    H_final: np.ndarray
    offset_xy: tuple[float, float]
    size_wh: tuple[int, int]


def compute_homography_4pt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """
    Compute homography mapping 4 source points -> 4 destination points.
    Returns a (3,3) float64 matrix.
    """
    src = np.asarray(src_pts, dtype=np.float32).reshape(4, 2)
    dst = np.asarray(dst_pts, dtype=np.float32).reshape(4, 2)
    H = cv2.getPerspectiveTransform(src, dst)  # float64
    if H.shape != (3, 3):
        raise RuntimeError(f"Unexpected homography shape: {H.shape}")
    return H


def transform_points(pts_xy: np.ndarray, H: np.ndarray) -> np.ndarray:
    """
    Apply homography to points.

    pts_xy: (N,2)
    H: (3,3)
    returns: (N,2) float32
    """
    pts = np.asarray(pts_xy, dtype=np.float32).reshape(-1, 1, 2)
    H64 = np.asarray(H, dtype=np.float64)

    out = cv2.perspectiveTransform(pts, H64).reshape(-1, 2)

    # Defensive: if H is degenerate, perspectiveTransform may yield inf/nan
    if not np.isfinite(out).all():
        raise ValueError("Non-finite values produced by perspectiveTransform (degenerate H?).")

    return out.astype(np.float32, copy=False)


def warp_perspective_fixed(
    image_bgr: np.ndarray,
    H: np.ndarray,
    dst_size_wh: tuple[int, int],
    *,
    interpolation: Literal["nearest", "linear", "cubic"] = "cubic",
) -> np.ndarray:
    """
    Warp into a fixed destination canvas (width, height).
    """
    if image_bgr is None or not isinstance(image_bgr, np.ndarray):
        raise TypeError("image_bgr must be a numpy array.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"image_bgr must have shape (H, W, 3). Got {image_bgr.shape}.")

    w, h = int(dst_size_wh[0]), int(dst_size_wh[1])
    if w <= 0 or h <= 0:
        raise ValueError("dst_size_wh must be positive.")

    interp_flag = {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
    }[interpolation]

    H64 = np.asarray(H, dtype=np.float64)
    if H64.shape != (3, 3):
        raise ValueError(f"H must have shape (3,3). Got {H64.shape}.")

    return cv2.warpPerspective(image_bgr, H64, (w, h), flags=interp_flag)


def warp_perspective_auto_canvas(
    image_bgr: np.ndarray,
    H: np.ndarray,
    *,
    interpolation: Literal["nearest", "linear", "cubic"] = "cubic",
    pad_px: int = 0,
) -> WarpAutoCanvasResult:
    """
    Warp the entire image into an automatically sized canvas so that all warped image corners fit.

    Algorithm:
      1) Warp original image corners using H
      2) Compute min/max (floored/ceiled)
      3) Translate by -min to move into positive canvas coords
      4) H_final = T @ H
      5) Warp with H_final into computed canvas size
    """
    if image_bgr is None or not isinstance(image_bgr, np.ndarray):
        raise TypeError("image_bgr must be a numpy array.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"image_bgr must have shape (H, W, 3). Got {image_bgr.shape}.")

    H64 = np.asarray(H, dtype=np.float64)
    if H64.shape != (3, 3):
        raise ValueError(f"H must have shape (3,3). Got {H64.shape}.")

    h0, w0 = image_bgr.shape[:2]
    img_corners = np.array(
        [[0, 0], [w0 - 1, 0], [w0 - 1, h0 - 1], [0, h0 - 1]],
        dtype=np.float32,
    )

    warped_corners = transform_points(img_corners, H64).astype(np.float64)

    min_xy = np.floor(warped_corners.min(axis=0))
    max_xy = np.ceil(warped_corners.max(axis=0))

    pad = float(int(pad_px))
    min_xy -= pad
    max_xy += pad

    out_wh = (max_xy - min_xy + 1.0).astype(np.int64)
    out_w = int(max(1, out_wh[0]))
    out_h = int(max(1, out_wh[1]))

    T = np.array(
        [[1.0, 0.0, -float(min_xy[0])],
         [0.0, 1.0, -float(min_xy[1])],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    H_final = T @ H64

    warped = warp_perspective_fixed(
        image_bgr,
        H_final,
        (out_w, out_h),
        interpolation=interpolation,
    )

    return WarpAutoCanvasResult(
        warped=warped,
        H_final=H_final,
        offset_xy=(float(min_xy[0]), float(min_xy[1])),
        size_wh=(out_w, out_h),
    )
