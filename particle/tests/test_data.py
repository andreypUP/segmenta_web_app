import numpy as np
import pytest
from software.particle import data


def test_reference_images_returns_only_reference():
    imgs = data.reference_images()
    assert len(imgs) == 14
    assert all("reference" in str(p) for p in imgs)
    assert all("test" not in str(p) for p in imgs)
    assert all(p.suffix.lower() == ".png" for p in imgs)


def test_load_rgb_shape():
    arr = data.load_rgb(data.reference_images()[0])
    assert arr.ndim == 3 and arr.shape[2] == 3
    assert arr.dtype == np.uint8


def test_refuses_test_paths():
    with pytest.raises(ValueError):
        data.load_rgb(data.SPLIT_ROOT / "test" / "anything.png")
