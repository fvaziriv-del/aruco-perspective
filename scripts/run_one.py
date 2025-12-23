from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

from aruco_perspective.io import read_image, write_image
from aruco_perspective.pipeline import process_image, MarkerSelectMode, MarkerSideMode, OutputMode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run aruco_perspective on a single image (script helper).")
    p.add_argument("image", type=str, help="Input image path")
    p.add_argument("--out", type=str, required=True, help="Output image path or basename")

    p.add_argument("--dict", type=str, default="DICT_6X6_250", help="ArUco dictionary name")
    p.add_argument(
        "--marker-select",
        type=str,
        default="largest_perimeter",
        choices=["largest_perimeter", "first", "by_id"],
    )
    p.add_argument("--marker-id", type=int, default=None)

    p.add_argument(
        "--marker-side-mode",
        type=str,
        default="fixed",
        choices=["fixed", "min_edge", "mean_edge"],
    )
    p.add_argument("--marker-side-px", type=int, default=1000)

    p.add_argument(
        "--output-mode",
        type=str,
        default="crop_centered_marker",
        choices=["warped_full", "crop_centered_marker"],
    )
    p.add_argument("--interpolation", type=str, default="cubic", choices=["nearest", "linear", "cubic"])
    p.add_argument("--pad-px", type=int, default=0)

    # encoding controls (mirror CLI)
    p.add_argument("--format", type=str, default="auto", choices=["auto", "jpg", "png", "bmp", "tiff", "webp"])
    p.add_argument("--jpeg-quality", type=int, default=100)
    p.add_argument("--png-compression", type=int, default=3)
    p.add_argument("--webp-quality", type=int, default=95)

    return p


def main() -> int:
    args = build_parser().parse_args()

    if args.marker_select == "by_id" and args.marker_id is None:
        raise SystemExit("--marker-id is required when --marker-select by_id")

    img = read_image(args.image)

    marker_select: MarkerSelectMode = args.marker_select  # type: ignore
    marker_side_mode: MarkerSideMode = args.marker_side_mode  # type: ignore
    output_mode: OutputMode = args.output_mode  # type: ignore
    interpolation: Literal["nearest", "linear", "cubic"] = args.interpolation

    res = process_image(
        img,
        dict_name=args.dict,
        marker_select_mode=marker_select,
        marker_id=args.marker_id,
        marker_side_mode=marker_side_mode,
        marker_side_px=args.marker_side_px,
        output_mode=output_mode,
        interpolation=interpolation,
        pad_px=args.pad_px,
    )

    out_path = Path(args.out)
    write_image(
        out_path,
        res.output,
        format=args.format,
        jpeg_quality=args.jpeg_quality,
        png_compression=args.png_compression,
        webp_quality=args.webp_quality,
    )

    print("Saved:", out_path)
    print("marker_id:", res.marker_id)
    print("marker_side_px:", res.marker_side_px)
    print("output_shape:", tuple(res.output.shape))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
