"""Plot per-channel color histograms for an image using OpenCV + matplotlib.

Usage:
    python -m opencv_project.plot_color_hist --input img2/beach.png

This script shows three histograms (B, G, R) and a combined plot.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np


def plot_color_histogram(image: np.ndarray, title: str = "Color Histogram") -> None:
    # image is assumed to be BGR (OpenCV default)
    chans = cv2.split(image)
    colors = ("b", "g", "r")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_title(title)
    ax.set_xlabel("Bin")
    ax.set_ylabel("Frequency")

    for (chan, color) in zip(chans, colors):
        hist = cv2.calcHist([chan], [0], None, [256], [0, 256])
        ax.plot(hist, color=color)
        ax.set_xlim([0, 256])
    ax.legend(["Blue", "Green", "Red"])
    plt.tight_layout()

    # return the figure object for callers; callers should save or show
    return fig


def main(input_path: str):
    inp = Path(input_path)
    if not inp.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")
    img = cv2.imread(str(inp))
    if img is None:
        raise ValueError(f"Failed to read image: {input_path}")

    fig = plot_color_histogram(img, title=f"Histogram for {inp.name}")
    # default output path: same directory as input
    out_dir = inp.parent
    out_file = out_dir / f"{inp.stem}_color_hist.png"
    fig.savefig(str(out_file))
    plt.close(fig)
    print(f"Saved color histogram to: {out_file}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", default="img2/beach.png", help="Path to input image")
    args = p.parse_args()
    main(args.input)
