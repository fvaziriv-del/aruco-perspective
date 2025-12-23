from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np


__all__ = [
    "ARUCO_DICTS",
    "DetectionResult",
    "detect_aruco",
    "select_marker_index",
    "select_largest_perimeter_index",
]


ARUCO_DICTS: Final[dict[str, int]] = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
    "DICT_4X4_1000": cv2.aruco.DICT_4X4_1000,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
    "DICT_5X5_1000": cv2.aruco.DICT_5X5_1000,
    "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
    "DICT_6X6_100": cv2.aruco.DICT_6X6_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    "DICT_6X6_1000": cv2.aruco.DICT_6X6_1000,
    "DICT_7X7_50": cv2.aruco.DICT_7X7_50,
    "DICT_7X7_100": cv2.aruco.DICT_7X7_100,
    "DICT_7X7_250": cv2.aruco.DICT_7X7_250,
    "DICT_7X7_1000": cv2.aruco.DICT_7X7_1000,
}


@dataclass(frozen=True, slots=True)
class DetectionResult:
    corners: list[np.ndarray]
    ids: np.ndarray | None
    rejected: list[np.ndarray]


def _create_detector_parameters():
    """
    OpenCV ArUco API differs across versions/builds:
      - Some have cv2.aruco.DetectorParameters()
      - Others have cv2.aruco.DetectorParameters_create()
    """
    if hasattr(cv2.aruco, "DetectorParameters"):
        return cv2.aruco.DetectorParameters()
    if hasattr(cv2.aruco, "DetectorParameters_create"):
        return cv2.aruco.DetectorParameters_create()
    raise RuntimeError("OpenCV aruco DetectorParameters API not found.")


def detect_aruco(image_bgr: np.ndarray, *, dict_name: str = "DICT_6X6_250") -> DetectionResult:
    if dict_name not in ARUCO_DICTS:
        raise ValueError(f"Unknown dict_name={dict_name}. Options: {sorted(ARUCO_DICTS.keys())}")

    if image_bgr is None or not isinstance(image_bgr, np.ndarray):
        raise TypeError("image_bgr must be a numpy array (BGR image).")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"image_bgr must have shape (H, W, 3). Got {image_bgr.shape}.")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTS[dict_name])
    parameters = _create_detector_parameters()

    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        corners, ids, rejected = detector.detectMarkers(gray)
    else:
        corners, ids, rejected = cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)

    if ids is not None:
        ids = np.asarray(ids).reshape(-1, 1).astype(np.int32, copy=False)

    return DetectionResult(corners=corners, ids=ids, rejected=rejected)


def select_marker_index(ids: np.ndarray | None, marker_id: int | None) -> int:
    if ids is None or len(ids) == 0:
        raise ValueError("No ArUco markers detected.")

    if marker_id is None:
        return 0

    target = int(marker_id)
    flat = ids.reshape(-1)
    matches = np.where(flat == target)[0]
    if matches.size == 0:
        raise ValueError(f"Marker id={target} not found. Detected ids={flat.tolist()}")

    return int(matches[0])


def select_largest_perimeter_index(corners: list[np.ndarray]) -> int:
    if not corners:
        raise ValueError("No ArUco corners provided.")

    perims = []
    for c in corners:
        pts = np.asarray(c, dtype=np.float32).reshape(-1, 2)
        perims.append(cv2.arcLength(pts, True))

    return int(np.argmax(perims))
