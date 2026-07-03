import numpy as np
import pytest


def test_point_predict_importable():
    import software.particle.point_predict as pp
    assert hasattr(pp, "get_predictor") and hasattr(pp, "point_predict")


def test_point_predict_returns_bbox_or_none():
    pp = pytest.importorskip("software.particle.point_predict")
    torch = pytest.importorskip("torch")
    img = np.zeros((128, 128, 3), np.uint8)
    img[40:80, 40:80] = 255
    out = pp.point_predict(img, 60, 60)
    if out is not None:
        y0, x0, sub = out
        assert isinstance(sub, np.ndarray) and sub.dtype == bool and sub.ndim == 2
