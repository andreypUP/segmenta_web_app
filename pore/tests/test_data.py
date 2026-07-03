from pathlib import Path

import numpy as np
import pytest

import data


def test_reference_dir_basename_is_reference():
    assert data.reference_dir().name == "reference"
    assert data.reference_dir().is_dir()


def test_lists_exactly_the_reference_pngs():
    names = data.list_reference()
    assert len(names) == 11
    assert all(n.lower().endswith(".png") for n in names)
    assert names == sorted(names)


def test_no_path_ever_points_at_test_split():
    # The loader must never expose anything under the held-out test/ split.
    for n in data.list_reference():
        p = data.resolve(n)
        assert "reference" in p.parts
        assert "test" not in p.parts


def test_load_returns_an_image_array():
    img = data.load(data.list_reference()[0])
    assert isinstance(img, np.ndarray)
    assert img.ndim in (2, 3)


def test_load_rejects_paths_outside_reference():
    for bad in ["../test/anything.png", "../../dataset/splits/x50/test/x.png",
                "/etc/passwd", "sub/dir.png"]:
        with pytest.raises((ValueError, FileNotFoundError)):
            data.load(bad)
