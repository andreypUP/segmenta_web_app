import math

import numpy as np
from core import metrics


def test_porosity_quarter():
    mask = np.zeros((10, 10), dtype=bool)
    mask[:5, :5] = True  # 25 of 100 pixels
    assert metrics.porosity(mask, analyzed_px=100) == 25.0


def test_porosity_defaults_to_mask_size():
    mask = np.zeros((10, 10), dtype=bool)
    mask[:5, :5] = True
    assert metrics.porosity(mask) == 25.0


def test_porosity_zero_area_is_zero():
    mask = np.ones((3, 3), dtype=bool)
    assert metrics.porosity(mask, analyzed_px=0) == 0.0


def test_area_um2_scales_by_pixel_size_squared():
    assert metrics.area_um2(100, um_per_px=2.0) == 400.0


def test_d_eq_of_known_circle():
    # area of r=5 circle = pi*25 ; d_eq = 2*sqrt(area/pi) = 10
    area = math.pi * 25
    assert abs(metrics.d_eq_um(area) - 10.0) < 1e-9


def test_psd_bins_counts():
    d_eqs = [0.5, 1.5, 1.5, 2.5]
    edges = [0, 1, 2, 3]
    counts, returned_edges = metrics.psd_bins(d_eqs, edges)
    assert list(counts) == [1, 2, 1]
    assert list(returned_edges) == [0, 1, 2, 3]
