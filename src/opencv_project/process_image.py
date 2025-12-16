"""Image processing helpers using OpenCV.

Provides a process_image function that reads an image, converts to grayscale,
applies Gaussian blur and Canny edge detection, and writes output images.

Usage:
    python -m opencv_project.process_image --input path/to/image.jpg --output out_dir
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


try:
    import cv2  # type: ignore
except Exception as e:  # ImportError or binary import failure
    raise RuntimeError(
        "OpenCV (cv2) is required but could not be imported. "
        "Install it with: pip install opencv-python"
    ) from e


def process_image(input_path: str, output_dir: str, blur_ksize: int = 5, low_thresh: int = 50, high_thresh: int = 150) -> dict:
    """Process an image and save derived outputs.

    Returns a dict with paths for 'grayscale', 'blurred', and 'edges'.
    Raises FileNotFoundError if input does not exist.
    """
    inp = Path(input_path)
    if not inp.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(inp))
    if img is None:
        raise ValueError(f"Failed to read image or unsupported format: {input_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    edges = cv2.Canny(blurred, low_thresh, high_thresh)

    base = inp.stem
    gray_path = outdir / f"{base}_gray.png"
    blurred_path = outdir / f"{base}_blurred.png"
    edges_path = outdir / f"{base}_edges.png"

    cv2.imwrite(str(gray_path), gray)
    cv2.imwrite(str(blurred_path), blurred)
    cv2.imwrite(str(edges_path), edges)

    return {
        "grayscale": str(gray_path),
        "blurred": str(blurred_path),
        "edges": str(edges_path),
    }


def _cli():
    p = argparse.ArgumentParser(description="Process an image with OpenCV and save outputs.")
    p.add_argument("--input", "-i", required=True, help="Path to input image")
    p.add_argument("--output", "-o", required=True, help="Directory to save outputs")
    p.add_argument("--blur", type=int, default=5, help="Gaussian blur kernel size (odd int)")
    p.add_argument("--low", type=int, default=50, help="Canny low threshold")
    p.add_argument("--high", type=int, default=150, help="Canny high threshold")
    args = p.parse_args()

    results = process_image(args.input, args.output, blur_ksize=args.blur, low_thresh=args.low, high_thresh=args.high)
    for k, v in results.items():
        print(f"Saved {k}: {v}")


if __name__ == "__main__":
    _cli()
