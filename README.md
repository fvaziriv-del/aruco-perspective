# aruco-perspective

Robust ArUco-based perspective rectification with flexible output modes, batch processing, and reproducible configuration.

---

## Overview

`aruco-perspective` is a Python tool and library for **perspective rectification of images using ArUco markers**.  
It is designed for computer vision preprocessing pipelines, dataset normalization, and ML-ready image preparation.

The project supports:
- Single-image processing (CLI & Python API)
- Batch processing over folders
- Multiple output modes
- Configurable marker scaling strategies
- Configurable output format and quality

---

## Key Features

- Robust ArUco marker detection (multiple dictionaries)
- Perspective rectification based on detected marker
- Automatic canvas sizing (no unintended clipping)
- Multiple output modes:
  - `warped_full`
  - `crop_centered_marker`
- Marker scaling strategies:
  - `fixed`
  - `min_edge`
  - `mean_edge`
- Batch processing for large datasets
- Configurable output format and quality (JPG / PNG / WEBP)
- Clean Python API for integration into pipelines
- Example notebook for step-by-step demonstration

---

## When Should I Use This?

This project is useful if you:

- Capture images containing a visible ArUco marker
- Need consistent perspective normalization across images
- Prepare datasets for ML / CV pipelines
- Require reproducible, configurable preprocessing
- Want both CLI and Python API access

---

## Installation

Clone the repository and install in editable mode:

```bash
git clone https://github.com/fvaziriv-del/aruco-perspective.git
cd aruco-perspective
pip install -e .

```
---

## Quick Start

Process a single image with default settings:

```bash
python -m aruco_perspective.cli input.jpg --out out.jpg

```
This will:

- Detect the largest ArUco marker

- Rectify perspective

- Output a centered crop around the marker
---

## CLI Usage

**Basic**
```bash
python -m aruco_perspective.cli input.jpg --out out.jpg
```
**Advanced Example**
```bash
python -m aruco_perspective.cli input.jpg \
  --marker-side-mode mean_edge \
  --output-mode crop_centered_marker \
  --format jpg \
  --jpeg-quality 95
```
---
## Important CLI Options
```bash
--marker-select: largest_perimeter, first, by_id

--marker-side-mode: fixed, min_edge, mean_edge

--output-mode: warped_full, crop_centered_marker

--format: auto, jpg, png, webp, bmp, tiff

--jpeg-quality: JPEG quality (0–100)

--png-compression: PNG compression (0–9)
```
---
## Batch Processing (Folder Mode)

Process all images in a folder recursively:
```bash
python scripts/run_folder.py data/sample_images \
  --out-dir data/expected_outputs \
  --glob "*.*" \
  --recursive \
  --format jpg \
  --jpeg-quality 95

```
## Example with Explicit Processing Mode
```bash
python scripts/run_folder.py data/sample_images \
  --out-dir data/expected_outputs \
  --glob "*.*" \
  --recursive \
  --marker-side-mode mean_edge \
  --output-mode crop_centered_marker \
  --format jpg \
  --jpeg-quality 95
```
- Non-image or failed files are logged in errors.txt

- Processing continues unless --fail-fast is used
---
## Python API Usage

The core functionality is available as a clean Python API:
```
from aruco_perspective.io import read_image
from aruco_perspective.pipeline import process_image

img = read_image("input.jpg")

res = process_image(
    img,
    marker_side_mode="fixed",
    marker_side_px=1000,
    output_mode="crop_centered_marker",
)

output = res.output
```
Returned object includes:
- output
- warped_full
- marker_id
- marker_side_px
- crop_rect
- transformation matrices and masks
---
## Project Structure
```
src/aruco_perspective/   # core library
scripts/                 # batch & helper scripts
data/                    # sample inputs (optional)
```
---
## License

This project is licensed under the MIT License.




