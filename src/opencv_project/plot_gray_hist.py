"""Plot grayscale image and its histogram side-by-side.

Usage:
    python -m opencv_project.plot_gray_hist --input img2/beach.png

This will open an interactive matplotlib window showing the grayscale image and
its pixel-value histogram (256 bins).
"""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    import cv2  # type: ignore
except Exception as e:
    raise RuntimeError("OpenCV (cv2) is required but could not be imported. Install it with: pip install opencv-python") from e

try:
    import matplotlib.pyplot as plt  # type: ignore
except Exception as e:
    raise RuntimeError("matplotlib is required but could not be imported. Install it with: pip install matplotlib") from e

import numpy as np


def plot_gray_image_and_hist(image: np.ndarray, title: str | None = None, output: str | None = None, show: bool = False) -> str:
    """Create a figure with grayscale image and histogram and save it to disk.

    Returns the path to the saved file.
    If `output` is a directory it will save with a generated filename inside that directory.
    If `show` is True the figure will also be displayed interactively.
    """
    # Convert to grayscale if needed
    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    fig, (ax_img, ax_hist) = plt.subplots(ncols=2, figsize=(10, 5))

    ax_img.imshow(gray, cmap="gray", vmin=0, vmax=255)
    ax_img.axis("off")
    ax_img.set_title("Grayscale Image" if title is None else f"{title} — Grayscale")

    ax_hist.hist(gray.ravel(), bins=256, range=(0, 256), color="black")
    ax_hist.set_xlabel("Pixel value")
    ax_hist.set_ylabel("Frequency")
    ax_hist.set_title("Grayscale Histogram")

    plt.tight_layout()

    # determine output path
    if output is None:
        # default filename
        out_path = Path.cwd() / "grayscale_hist.png"
    else:
        outp = Path(output)
        if outp.is_dir() or output.endswith('/'):
            stem = title if title else "image"
            safe = stem.replace(' ', '_')
            out_path = outp / f"{safe}_gray_hist.png"
        else:
            out_path = outp

    fig.savefig(str(out_path))
    if show:
        plt.show()
    plt.close(fig)
    return str(out_path)


def main(input_path: str):
    inp = Path(input_path)
    if not inp.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")
    img = cv2.imread(str(inp))
    if img is None:
        raise ValueError(f"Failed to read image: {input_path}")

    plot_gray_image_and_hist(img, title=inp.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", default="img2/beach.png", help="Path to input image")
    args = p.parse_args()
    main(args.input)
