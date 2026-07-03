"""Reference-only access to the x2000 split. test/ is never loaded.

The materialized split folders are git-ignored but present on disk; the assignment
of record is dataset/splits/x2000/split.csv.
"""
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]          # software/particle/ -> repo root
SPLIT_ROOT = REPO / "dataset" / "splits" / "x2000"
REFERENCE_DIR = SPLIT_ROOT / "reference"


def reference_images():
    """Sorted list of reference PNG paths. Never includes test/."""
    return sorted(REFERENCE_DIR.glob("*.png"))


def load_rgb(path):
    """Load an image as RGB uint8. Refuses any path under test/."""
    path = Path(path)
    parts = {p.lower() for p in path.parts}
    if "test" in parts:
        raise ValueError(f"refusing to load a test-split image: {path}")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
