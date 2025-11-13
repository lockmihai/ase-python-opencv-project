# OpenCV Image Processing Project

This small scaffold contains a tiny Python package that demonstrates basic OpenCV image processing.

Quick start (macOS):

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the sample CLI with your image:

```bash
python -m opencv_project.process_image --input path/to/image.jpg --output out/
```

4. Run tests:

```bash
pytest
```

Notes:
- The package sources live under `src/opencv_project` so tests add `src/` to `sys.path` to import the package directly.
- If you prefer installing the package in editable mode:

```bash
pip install -e .
```

