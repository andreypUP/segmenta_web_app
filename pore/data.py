"""Reference-only image access — the single place that decides which images
exist. There is NO code path here that can reach the held-out test/ split."""
from pathlib import Path

import cv2
import numpy as np

_REL = Path("dataset") / "splits" / "x50" / "reference"
_IMG_EXT = {".png"}


def _repo_root() -> Path:
    """Walk up from this file until the reference dir is found."""
    for parent in Path(__file__).resolve().parents:
        if (parent / _REL).is_dir():
            return parent
    raise FileNotFoundError(f"could not locate {_REL} above {__file__}")


def reference_dir() -> Path:
    return _repo_root() / _REL


def list_reference() -> list[str]:
    """Sorted PNG filenames in the reference split."""
    return sorted(path.name for path in reference_dir().iterdir()
                  if path.suffix.lower() in _IMG_EXT)


def resolve(name: str) -> Path:
    """Resolve a bare filename to its path INSIDE reference_dir, or raise.

    Rejects anything with path separators or that escapes the reference dir —
    so test/ (or any other location) is unreachable.
    """
    if name != Path(name).name:            # no slashes / parent refs allowed
        raise ValueError(f"not a bare reference filename: {name!r}")
    path = (reference_dir() / name).resolve()
    if path.parent != reference_dir().resolve():
        raise ValueError(f"path escapes reference dir: {name!r}")
    if not path.is_file():
        raise FileNotFoundError(f"no such reference image: {name!r}")
    return path


def load(name: str) -> np.ndarray:
    """Load a reference image as-is (RGBA/BGR/gray). Raises if not in reference."""
    path = resolve(name)
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cv2 could not read {path}")
    return img
