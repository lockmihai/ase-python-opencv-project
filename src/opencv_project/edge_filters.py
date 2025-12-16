"""Edge filter utilities: vertical and horizontal edge detection using Sobel.

Provides:
- detect_vertical_edges(image, ksize=3)
- detect_horizontal_edges(image, ksize=3)
- process_and_save(input_path, output_dir, ksize=3)

CLI usage:
    python -m opencv_project.edge_filters --input img.jpg --output out_dir
"""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np


def detect_vertical_edges(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Return vertical edge image using the Sobel operator (absolute and scaled to 0-255)."""
    if image is None:
        raise ValueError("image is None")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    abs_sobelx = np.absolute(sobelx)
    scaled = np.uint8(255 * abs_sobelx / np.max(abs_sobelx)) if np.max(abs_sobelx) != 0 else np.zeros_like(abs_sobelx, dtype=np.uint8)
    return scaled


def detect_horizontal_edges(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Return horizontal edge image using the Sobel operator (absolute and scaled to 0-255)."""
    if image is None:
        raise ValueError("image is None")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    abs_sobely = np.absolute(sobely)
    scaled = np.uint8(255 * abs_sobely / np.max(abs_sobely)) if np.max(abs_sobely) != 0 else np.zeros_like(abs_sobely, dtype=np.uint8)
    return scaled


def process_and_save(input_path: str, output_dir: str, ksize: int = 3) -> dict:
    inp = Path(input_path)
    if not inp.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(inp))
    if img is None:
        raise ValueError(f"Failed to read image or unsupported format: {input_path}")

    vert = detect_vertical_edges(img, ksize=ksize)
    horiz = detect_horizontal_edges(img, ksize=ksize)

    base = inp.stem
    vert_path = outdir / f"{base}_vertical.png"
    horiz_path = outdir / f"{base}_horizontal.png"

    cv2.imwrite(str(vert_path), vert)
    cv2.imwrite(str(horiz_path), horiz)

    return {"vertical": str(vert_path), "horizontal": str(horiz_path)}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Detect vertical and horizontal edges with Sobel filters")
    p.add_argument("--input", "-i", required=True)
    p.add_argument("--output", "-o", required=True)
    p.add_argument("--ksize", type=int, default=3, help="Sobel kernel size (must be 1,3,5,7)")
    args = p.parse_args()
    res = process_and_save(args.input, args.output, ksize=args.ksize)
    for k, v in res.items():
        print(f"Saved {k}: {v}")
