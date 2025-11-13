import os
import sys
import tempfile
from pathlib import Path

# Make the package importable by adding src/ to sys.path
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'src'
sys.path.insert(0, str(SRC))

import numpy as np
import cv2
import pytest
from opencv_project.process_image import process_image


def test_process_image_happy_path():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # create a synthetic image (white square on black)
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(img, (25, 25), (75, 75), (255, 255, 255), -1)
        inp = td / 'input.png'
        cv2.imwrite(str(inp), img)

        outdir = td / 'out'
        results = process_image(str(inp), str(outdir))

        assert Path(results['grayscale']).exists()
        assert Path(results['blurred']).exists()
        assert Path(results['edges']).exists()


def test_process_image_missing_file():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        missing = td / 'nope.png'
        with pytest.raises(FileNotFoundError):
            process_image(str(missing), str(td / 'out'))
