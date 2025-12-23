from __future__ import annotations

from dataclasses import dataclass
import numpy as np


__all__ = [
    "RectXYXY",
    "order_points_tl_tr_br_bl",
    "quad_center",
    "quad_edge_lengths",
    "largest_centered_axis_aligned_rect",
]


@dataclass(frozen=True, slots=True)
class RectXYXY:
    """
    Axis-aligned rectangle using inclusive-exclusive bounds:
      left <= x < right
      top  <= y < bottom

    Compatible with numpy slicing:
      img[top:bottom, left:right]
    """
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def area(self) -> int:
        return self.width * self.height


def order_points_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    """
    Order 4 points as: Top-Left, Top-Right, Bottom-Right, Bottom-Left.

    pts: array-like (4,2)
    returns: np.ndarray (4,2) float32
    """
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = p.sum(axis=1)
    d = np.diff(p, axis=1).reshape(-1)

    tl = p[np.argmin(s)]
    br = p[np.argmax(s)]
    tr = p[np.argmin(d)]
    bl = p[np.argmax(d)]
    return np.stack([tl, tr, br, bl], axis=0)


def quad_center(quad_pts: np.ndarray) -> np.ndarray:
    """
    quad_pts: array-like (4,2)
    returns: (2,) float32, arithmetic mean of the 4 corners
    """
    q = np.asarray(quad_pts, dtype=np.float32).reshape(4, 2)
    return q.mean(axis=0)


def quad_edge_lengths(quad_pts: np.ndarray) -> np.ndarray:
    """
    Compute edge lengths for a quadrilateral in the given point order.

    quad_pts: array-like (4,2)
    returns: (4,) float32 lengths of edges:
      e0: p0->p1
      e1: p1->p2
      e2: p2->p3
      e3: p3->p0

    Note:
      If you need consistent semantic edges (top/right/bottom/left),
      call order_points_tl_tr_br_bl() first.
    """
    p = np.asarray(quad_pts, dtype=np.float32).reshape(4, 2)
    p_next = np.roll(p, shift=-1, axis=0)
    d = p_next - p
    return np.sqrt((d * d).sum(axis=1))


def _row_segment_containing_x(mask01: np.ndarray, y: int, x: int) -> tuple[int, int] | None:
    h, w = mask01.shape
    if y < 0 or y >= h or x < 0 or x >= w:
        return None
    if mask01[y, x] == 0:
        return None

    L = x
    while L - 1 >= 0 and mask01[y, L - 1] == 1:
        L -= 1

    R = x
    while R + 1 < w and mask01[y, R + 1] == 1:
        R += 1

    return L, R


def largest_centered_axis_aligned_rect(mask01: np.ndarray, cx: int, cy: int) -> RectXYXY | None:
    """
    Find the largest axis-aligned rectangle fully contained in mask01 (binary 0/1),
    with the constraint that the rectangle is centered at (cx, cy) (symmetric in x and y).

    Returns:
      RectXYXY (left, top, right, bottom) using inclusive-exclusive bounds,
      or None if center is not inside the valid region.
    """
    if mask01.ndim != 2:
        raise ValueError(f"mask01 must be 2D (H,W). Got shape={mask01.shape}")

    m = (mask01 != 0).astype(np.uint8, copy=False)
    H, W = m.shape

    cx = int(np.clip(int(cx), 0, W - 1))
    cy = int(np.clip(int(cy), 0, H - 1))

    if m[cy, cx] == 0:
        return None

    seg0 = _row_segment_containing_x(m, cy, cx)
    if seg0 is None:
        return None

    maxL, minR = seg0

    best = RectXYXY(cx, cy, cx + 1, cy + 1)
    best_area = 1

    max_h2 = min(cy, H - 1 - cy)

    for h2 in range(0, max_h2 + 1):
        if h2 > 0:
            seg_top = _row_segment_containing_x(m, cy - h2, cx)
            seg_bot = _row_segment_containing_x(m, cy + h2, cx)
            if seg_top is None or seg_bot is None:
                break

            maxL = max(maxL, seg_top[0], seg_bot[0])
            minR = min(minR, seg_top[1], seg_bot[1])
            if minR < maxL:
                break

        t = min(cx - maxL, minR - cx)
        if t < 0:
            break

        left = cx - t
        right = cx + t + 1
        top = cy - h2
        bottom = cy + h2 + 1

        area = (right - left) * (bottom - top)
        if area > best_area:
            best = RectXYXY(int(left), int(top), int(right), int(bottom))
            best_area = int(area)

    # Defensive clamp (should already be inside bounds)
    left = max(0, min(best.left, W))
    right = max(0, min(best.right, W))
    top = max(0, min(best.top, H))
    bottom = max(0, min(best.bottom, H))
    if right < left:
        right = left
    if bottom < top:
        bottom = top

    return RectXYXY(left, top, right, bottom)
