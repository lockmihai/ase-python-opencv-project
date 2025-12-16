from pathlib import Path
import tempfile
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'src'
sys.path.insert(0, str(SRC))

import numpy as np
import cv2
import pytest
from opencv_project.edge_filters import detect_vertical_edges, detect_horizontal_edges, process_and_save


def test_detect_vertical_edges_on_vertical_line():
    # create image with a vertical white line in the middle
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    img[:, 25:27] = 255
    vert = detect_vertical_edges(img, ksize=3)
    # Expect strong response along the vertical line: max should be > 0
    assert vert.max() > 0
    # horizontal edges should be near zero
    horiz = detect_horizontal_edges(img, ksize=3)
    assert horiz.max() == 0


def test_detect_horizontal_edges_on_horizontal_line():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    img[25:27, :] = 255
    horiz = detect_horizontal_edges(img, ksize=3)
    assert horiz.max() > 0
    vert = detect_vertical_edges(img, ksize=3)
    assert vert.max() == 0


def test_process_and_save_creates_files():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        img = np.zeros((30, 30, 3), dtype=np.uint8)
        img[:, 15:16] = 255
        inp = td / 'in.png'
        cv2.imwrite(str(inp), img)
        out = td / 'out'
        res = process_and_save(str(inp), str(out))
        assert (Path(res['vertical']).exists())
        assert (Path(res['horizontal']).exists())
