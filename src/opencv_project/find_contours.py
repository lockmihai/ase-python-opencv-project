"""Find contours for every image in a folder and save annotated outputs.

Usage:
    python -m opencv_project.find_contours --input img --output out/contours

Behavior:
- Walks the input directory (non-recursive by default), finds common image files
  (png/jpg/jpeg/tiff/bmp), reads them with OpenCV.
- Converts to grayscale, applies a simple blur + Canny, finds contours.
- Draws contours on a color copy and saves annotated images to output directory.
- Writes a small JSON summary with counts per image.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

try:
    import cv2  # type: ignore
except Exception as e:
    raise RuntimeError("OpenCV (cv2) is required but could not be imported. Install it with: pip install opencv-python") from e

import numpy as np


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def find_contours_in_image(img: np.ndarray, blur_ksize: int = 5, canny_low: int = 50, canny_high: int = 150) -> List[np.ndarray]:
    """Return list of contours found in the image.

    The pipeline: grayscale -> GaussianBlur -> Canny -> findContours
    """
    if img is None:
        raise ValueError("image is None")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)

    contours, hierarchy = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def annotate_contours(img: np.ndarray, contours: List[np.ndarray], color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> np.ndarray:
    """Return a copy of img with contours drawn on it."""
    out = img.copy()
    cv2.drawContours(out, contours, -1, color, thickness)
    return out


def process_folder(input_dir: str | Path, output_dir: str | Path, recursive: bool = False) -> dict:
    """Process all images in input_dir, save annotated outputs to output_dir.

    Returns a summary dict mapping filename -> contour count and output path.
    """
    inp = Path(input_dir)
    if not inp.exists() or not inp.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    outd = Path(output_dir)
    outd.mkdir(parents=True, exist_ok=True)

    results = {}
    files = list(inp.rglob("*")) if recursive else list(inp.iterdir())

    for p in files:
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue

        img = cv2.imread(str(p))
        if img is None:
            print(f"Warning: failed to read {p}, skipping.")
            continue

        contours = find_contours_in_image(img)
        annotated = annotate_contours(img, contours)

        out_path = outd / f"{p.stem}_contours{p.suffix}"
        cv2.imwrite(str(out_path), annotated)

        results[str(p.relative_to(inp))] = {
            "num_contours": len(contours),
            "output": str(out_path)
        }
        print(f"Processed {p.name}: found {len(contours)} contours -> saved {out_path.name}")

    # write summary JSON
    summary_path = outd / "contours_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Summary saved to: {summary_path}")
    return {"summary": results, "summary_path": str(summary_path)}


def _cli():
    p = argparse.ArgumentParser(description="Find and save contours for images in a folder")
    p.add_argument("--input", "-i", default="img", help="Input folder containing images (default: img)")
    p.add_argument("--output", "-o", default="out/contours", help="Output folder to save annotated images and summary")
    p.add_argument("--recursive", "-r", action="store_true", help="Recursively scan subfolders")
    args = p.parse_args()

    process_folder(args.input, args.output, recursive=args.recursive)


if __name__ == "__main__":
    _cli()
