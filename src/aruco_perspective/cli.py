from __future__ import annotations

import argparse
from typing import Literal

from .detector import ARUCO_DICTS
from .io import read_image, write_image
from .pipeline import MarkerSelectMode, MarkerSideMode, OutputMode, process_image


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aruco-perspective",
        description="ArUco-based perspective rectification with selectable output modes.",
    )

    p.add_argument("image", type=str, help="Input image path")
    p.add_argument("--out", type=str, required=True, help="Output image path")

    p.add_argument(
        "--dict",
        type=str,
        default="DICT_6X6_250",
        choices=sorted(ARUCO_DICTS.keys()),
        help="ArUco dictionary name",
    )

    p.add_argument(
        "--marker-select",
        type=str,
        default="largest_perimeter",
        choices=["largest_perimeter", "first", "by_id"],
        help="How to choose marker when multiple are detected",
    )

    p.add_argument(
        "--marker-id",
        type=int,
        default=None,
        help="Marker id to use (only when --marker-select by_id)",
    )

    p.add_argument(
        "--marker-side-mode",
        type=str,
        default="fixed",
        choices=["fixed", "min_edge", "mean_edge"],
        help="How to determine marker side length (pixels) in rectified space",
    )

    p.add_argument(
        "--marker-side-px",
        type=int,
        default=1000,
        help="Target marker side length in pixels (used when --marker-side-mode fixed)",
    )

    p.add_argument(
        "--output-mode",
        type=str,
        default="crop_centered_marker",
        choices=["warped_full", "crop_centered_marker"],
        help="Output mode",
    )

    p.add_argument(
        "--interpolation",
        type=str,
        default="cubic",
        choices=["nearest", "linear", "cubic"],
        help="Warp interpolation method",
    )

    p.add_argument(
        "--pad-px",
        type=int,
        default=0,
        help="Padding added around auto-canvas bounds (pixels)",
    )

    # --- output encoding controls ---
    p.add_argument(
        "--format",
        type=str,
        default="auto",
        choices=["auto", "jpg", "png", "bmp", "tiff", "webp"],
        help="Output format. 'auto' infers from --out suffix; otherwise forces format and adjusts suffix.",
    )

    p.add_argument(
        "--jpeg-quality",
        type=int,
        default=100,
        help="JPEG quality (0–100) when output format is JPG/JPEG.",
    )

    p.add_argument(
        "--png-compression",
        type=int,
        default=3,
        help="PNG compression level 0..9 (lossless). 0=faster/bigger, 9=smaller/slower.",
    )

    p.add_argument(
        "--webp-quality",
        type=int,
        default=95,
        help="WEBP quality 1..100 (lossy).",
    )

    return p


def main() -> int:
    args = _build_parser().parse_args()

    if args.marker_select == "by_id" and args.marker_id is None:
        raise SystemExit("--marker-id is required when --marker-select by_id")

    image = read_image(args.image)

    marker_select: MarkerSelectMode = args.marker_select  # type: ignore
    marker_side_mode: MarkerSideMode = args.marker_side_mode  # type: ignore
    output_mode: OutputMode = args.output_mode  # type: ignore
    interpolation: Literal["nearest", "linear", "cubic"] = args.interpolation

    res = process_image(
        image,
        dict_name=args.dict,
        marker_select_mode=marker_select,
        marker_id=args.marker_id,
        marker_side_mode=marker_side_mode,
        marker_side_px=args.marker_side_px,
        output_mode=output_mode,
        interpolation=interpolation,
        pad_px=args.pad_px,
    )

    write_image(
        args.out,
        res.output,
        format=args.format,
        jpeg_quality=args.jpeg_quality,
        png_compression=args.png_compression,
        webp_quality=args.webp_quality,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
