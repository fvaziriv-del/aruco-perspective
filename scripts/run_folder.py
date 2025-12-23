from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from aruco_perspective.io import read_image, write_image
from aruco_perspective.pipeline import process_image, MarkerSelectMode, MarkerSideMode, OutputMode


@dataclass(frozen=True, slots=True)
class RunStats:
    total: int
    ok: int
    failed: int


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Batch run aruco_perspective on a folder of images (script helper)."
    )

    p.add_argument("input_dir", type=str, help="Input directory containing images")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory")
    p.add_argument("--glob", type=str, default="*.jpg", help="Glob pattern (e.g. *.jpg, *.png, *.*)")
    p.add_argument("--recursive", action="store_true", help="Recursively search input_dir")
    p.add_argument("--suffix", type=str, default="", help="Suffix added before extension (e.g. _crop)")

    p.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on first error (default: continue and report).",
    )

    # pipeline params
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

    # output encoding controls
    p.add_argument("--format", type=str, default="auto", choices=["auto", "jpg", "png", "bmp", "tiff", "webp"])
    p.add_argument("--jpeg-quality", type=int, default=100)
    p.add_argument("--png-compression", type=int, default=3)
    p.add_argument("--webp-quality", type=int, default=95)

    return p


def iter_images(input_dir: Path, pattern: str, recursive: bool) -> list[Path]:
    if recursive:
        return sorted(input_dir.rglob(pattern))
    return sorted(input_dir.glob(pattern))


def make_out_path(
    in_path: Path,
    input_dir: Path,
    out_dir: Path,
    *,
    suffix: str,
    forced_format: str,
) -> Path:
    """
    Preserve relative paths if recursive:
      out_dir / relative_path_with_suffix_and_new_ext
    """
    rel = in_path.relative_to(input_dir)
    base = rel.with_suffix("")  # remove original ext
    out_rel = Path(str(base) + suffix)

    fmt = forced_format.lower()
    if fmt == "auto":
        # keep original extension
        ext = in_path.suffix.lower()
        return (out_dir / out_rel).with_suffix(ext if ext else ".png")

    if fmt == "jpeg":
        fmt = "jpg"
    return (out_dir / out_rel).with_suffix(f".{fmt}")


def main() -> int:
    args = build_parser().parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists() or not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist or is not a directory: {input_dir}")

    if args.marker_select == "by_id" and args.marker_id is None:
        raise SystemExit("--marker-id is required when --marker-select by_id")

    files = iter_images(input_dir, args.glob, args.recursive)
    if not files:
        raise SystemExit(f"No files matched: dir={input_dir}, glob={args.glob}, recursive={args.recursive}")

    marker_select: MarkerSelectMode = args.marker_select  # type: ignore
    marker_side_mode: MarkerSideMode = args.marker_side_mode  # type: ignore
    output_mode: OutputMode = args.output_mode  # type: ignore
    interpolation: Literal["nearest", "linear", "cubic"] = args.interpolation

    ok = 0
    failed = 0

    # write an error log for review
    error_log = out_dir / "errors.txt"
    if error_log.exists():
        error_log.unlink()

    for i, in_path in enumerate(files, start=1):
        out_path = make_out_path(
            in_path,
            input_dir,
            out_dir,
            suffix=args.suffix,
            forced_format=args.format,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            img = read_image(in_path)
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

            write_image(
                out_path,
                res.output,
                format=args.format,
                jpeg_quality=args.jpeg_quality,
                png_compression=args.png_compression,
                webp_quality=args.webp_quality,
            )

            ok += 1
            print(f"[{i}/{len(files)}] OK   {in_path} -> {out_path}")

        except Exception as e:
            failed += 1
            msg = f"[{i}/{len(files)}] FAIL {in_path} :: {type(e).__name__}: {e}"
            print(msg)

            with error_log.open("a", encoding="utf-8") as f:
                f.write(msg + "\n")

            if args.fail_fast:
                raise SystemExit(msg)

    stats = RunStats(total=len(files), ok=ok, failed=failed)
    print(f"\nDone. total={stats.total} ok={stats.ok} failed={stats.failed}")
    if failed > 0:
        print(f"See error log: {error_log}")

    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
