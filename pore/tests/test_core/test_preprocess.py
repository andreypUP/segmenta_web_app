import numpy as np
from core import preprocess


def test_to_gray_passes_through_2d():
    img = np.full((4, 4), 7, dtype=np.uint8)
    out = preprocess.to_gray(img)
    assert out.shape == (4, 4)


def test_to_gray_reduces_bgra():
    img = np.zeros((4, 4, 4), dtype=np.uint8)
    out = preprocess.to_gray(img)
    assert out.ndim == 2


def test_crop_banner_removes_bottom_rows():
    img = np.arange(100 * 5, dtype=np.uint8).reshape(100, 5)
    out = preprocess.crop_banner(img, banner_top=90)
    assert out.shape == (90, 5)


def test_crop_banner_noop_when_top_out_of_range():
    img = np.zeros((10, 5), dtype=np.uint8)
    out = preprocess.crop_banner(img, banner_top=999)
    assert out.shape == (10, 5)
