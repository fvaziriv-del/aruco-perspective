from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from .detector import (
    detect_aruco,
    select_largest_perimeter_index,
    select_marker_index,
)
from .geometry import (
    RectXYXY,
    largest_centered_axis_aligned_rect,
    order_points_tl_tr_br_bl,
    quad_center,
    quad_edge_lengths,
)
from .perspective import (
    compute_homography_4pt,
    transform_points,
    warp_perspective_auto_canvas,
)


__all__ = [
    "MarkerSideMode",
    "MarkerSelectMode",
    "OutputMode",
    "PipelineResult",
    "process_image",
]


MarkerSideMode = Literal["fixed", "min_edge", "mean_edge"]
MarkerSelectMode = Literal["largest_perimeter", "first", "by_id"]
OutputMode = Literal["warped_full", "crop_centered_marker"]


@dataclass(frozen=True, slots=True)
class PipelineResult:
    output: np.ndarray
    warped_full: np.ndarray
    H_final: np.ndarray

    marker_index: int
    marker_id: int | None
    marker_side_px: int

    marker_corners_src: np.ndarray          # (4,2) ordered TL,TR,BR,BL in input image
    marker_corners_warped: np.ndarray       # (4,2) in warped canvas coords
    marker_center_warped: tuple[int, int]

    valid_mask: np.ndarray                  # (H,W) uint8 0/1
    crop_rect: RectXYXY | None              # only for crop_centered_marker


def _choose_marker_index(
    corners: list[np.ndarray],
    ids: np.ndarray | None,
    *,
    select_mode: MarkerSelectMode,
    marker_id: int | None,
) -> int:
    if not corners:
        raise ValueError("No ArUco markers detected.")

    if select_mode == "largest_perimeter":
        return select_largest_perimeter_index(corners)
    if select_mode == "first":
        return select_marker_index(ids, None)
    if select_mode == "by_id":
        return select_marker_index(ids, marker_id)

    raise ValueError(f"Unknown select_mode={select_mode!r}")


def _compute_marker_side_px(src_ordered: np.ndarray, *, mode: MarkerSideMode, fixed_px: int) -> int:
    if mode == "fixed":
        s = int(fixed_px)
        if s <= 1:
            raise ValueError("marker_side_px must be > 1 when marker_side_mode='fixed'.")
        return s

    lengths = quad_edge_lengths(src_ordered)  # (4,)
    if not np.isfinite(lengths).all():
        raise ValueError("Non-finite marker edge lengths encountered (invalid corners).")

    if mode == "min_edge":
        s = int(np.floor(float(np.min(lengths))))
    elif mode == "mean_edge":
        s = int(np.round(float(np.mean(lengths))))
    else:
        raise ValueError(f"Unknown marker_side_mode={mode!r}")

    if s <= 1:
        raise ValueError(
            f"Computed marker_side_px={s} from mode={mode!r}. "
            "Marker corners may be invalid or extremely small."
        )

    return max(2, s)


def _dst_square(side_px: int) -> np.ndarray:
    s = int(side_px)
    if s <= 1:
        raise ValueError("side_px must be > 1.")
    return np.array([[0, 0], [s - 1, 0], [s - 1, s - 1], [0, s - 1]], dtype=np.float32)


def _fill_convex_poly_mask(mask: np.ndarray, poly_xy: np.ndarray) -> None:
    """
    Fill convex polygon into a uint8 mask with value 1.
    Clips coordinates defensively to avoid extreme out-of-range casts.
    """
    h, w = mask.shape[:2]
    p = np.asarray(poly_xy, dtype=np.float32).reshape(-1, 2)

    # clip to a slightly expanded range then cast
    p[:, 0] = np.clip(p[:, 0], -1e6, 1e6)
    p[:, 1] = np.clip(p[:, 1], -1e6, 1e6)

    pi = p.astype(np.int32)
    # Optional: clamp to bounds to avoid OpenCV edge weirdness
    pi[:, 0] = np.clip(pi[:, 0], 0, w - 1)
    pi[:, 1] = np.clip(pi[:, 1], 0, h - 1)

    cv2.fillConvexPoly(mask, pi, 1)


def process_image(
    image_bgr: np.ndarray,
    *,
    dict_name: str = "DICT_6X6_250",
    marker_select_mode: MarkerSelectMode = "largest_perimeter",
    marker_id: int | None = None,
    marker_side_mode: MarkerSideMode = "fixed",
    marker_side_px: int = 1000,
    output_mode: OutputMode = "crop_centered_marker",
    interpolation: Literal["nearest", "linear", "cubic"] = "cubic",
    pad_px: int = 0,
) -> PipelineResult:
    det = detect_aruco(image_bgr, dict_name=dict_name)

    if det.ids is None or len(det.corners) == 0:
        raise ValueError("No ArUco markers detected.")

    k = _choose_marker_index(
        det.corners,
        det.ids,
        select_mode=marker_select_mode,
        marker_id=marker_id,
    )

    if k < 0 or k >= len(det.corners):
        raise IndexError(f"Selected marker index out of range: k={k}, corners={len(det.corners)}")

    src_raw = np.asarray(det.corners[k], dtype=np.float32).reshape(4, 2)
    src = order_points_tl_tr_br_bl(src_raw)

    side_px = _compute_marker_side_px(src, mode=marker_side_mode, fixed_px=marker_side_px)
    dst = _dst_square(side_px)

    H = compute_homography_4pt(src, dst)

    warp_res = warp_perspective_auto_canvas(
        image_bgr,
        H,
        interpolation=interpolation,
        pad_px=pad_px,
    )
    warped_full = warp_res.warped
    H_final = warp_res.H_final

    # Build valid mask: warp original image corners -> fill poly
    h0, w0 = image_bgr.shape[:2]
    img_corners = np.array([[0, 0], [w0 - 1, 0], [w0 - 1, h0 - 1], [0, h0 - 1]], dtype=np.float32)
    warped_quad = transform_points(img_corners, H_final)

    out_h, out_w = warped_full.shape[:2]
    valid_mask = np.zeros((out_h, out_w), dtype=np.uint8)
    _fill_convex_poly_mask(valid_mask, warped_quad)

    # Marker corners & center in warped canvas
    marker_corners_warped = transform_points(src, H_final)
    cxy = quad_center(marker_corners_warped)
    cx, cy = int(np.round(float(cxy[0]))), int(np.round(float(cxy[1])))

    crop_rect: RectXYXY | None = None
    if output_mode == "warped_full":
        output = warped_full
    elif output_mode == "crop_centered_marker":
        crop_rect = largest_centered_axis_aligned_rect(valid_mask, cx, cy)
        if crop_rect is None or crop_rect.area <= 0:
            raise ValueError("Centered crop failed: marker center is not inside valid region.")
        output = warped_full[crop_rect.top:crop_rect.bottom, crop_rect.left:crop_rect.right].copy()
    else:
        raise ValueError(f"Unknown output_mode={output_mode!r}")

    mid = int(det.ids.reshape(-1)[k]) if det.ids is not None else None

    return PipelineResult(
        output=output,
        warped_full=warped_full,
        H_final=H_final,
        marker_index=int(k),
        marker_id=mid,
        marker_side_px=int(side_px),
        marker_corners_src=src,
        marker_corners_warped=marker_corners_warped,
        marker_center_warped=(cx, cy),
        valid_mask=valid_mask,
        crop_rect=crop_rect,
    )
