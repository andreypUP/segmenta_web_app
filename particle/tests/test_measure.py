import math
import numpy as np
import cv2
import core.metrics as cmetrics
import core.feret as cferet
from software.particle.measure import measure


def _blank(h=600, w=600):
    return np.zeros((h, w), np.uint8)


def _disk(r=40, h=200, w=200, cx=100, cy=100):
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (cx, cy), r, 1, -1)
    return m


def test_circle_area_feret_ecd():
    m = _blank()
    r = 100
    cv2.circle(m, (300, 300), r, 1, -1)
    res = measure(m, um_per_px=1.0)
    assert math.isclose(res["Area"], math.pi * r * r, rel_tol=0.03)
    assert math.isclose(res["Feret"], 2 * r, rel_tol=0.03)
    assert math.isclose(res["MinFeret"], 2 * r, rel_tol=0.05)
    assert math.isclose(res["ECD"], 2 * r, rel_tol=0.03)


def test_rectangle_feret_is_diagonal_minferet_is_short_side():
    m = _blank()
    cv2.rectangle(m, (100, 100), (100 + 200 - 1, 100 + 80 - 1), 1, -1)
    res = measure(m, um_per_px=1.0)
    assert math.isclose(res["Feret"], math.hypot(200, 80), rel_tol=0.02)
    assert math.isclose(res["MinFeret"], 80, rel_tol=0.04)
    assert math.isclose(res["Area"], 200 * 80, rel_tol=0.01)


def test_calibration_scales_lengths_and_area():
    m = _blank()
    cv2.circle(m, (300, 300), 100, 1, -1)
    res = measure(m, um_per_px=0.5)
    assert math.isclose(res["Area"], math.pi * 100 * 100 * 0.25, rel_tol=0.03)
    assert math.isclose(res["Feret"], 2 * 100 * 0.5, rel_tol=0.03)


def test_empty_mask_returns_none():
    assert measure(_blank(), um_per_px=1.0) is None


def test_feret_angle_in_range():
    m = _blank()
    cv2.rectangle(m, (100, 100), (399, 179), 1, -1)
    res = measure(m, um_per_px=1.0)
    assert 0.0 <= res["FeretAngle"] < 180.0


def test_measure_matches_core_metrics():
    m = _disk()
    upp = 0.25
    out = measure(m, upp)
    n_px = int((m > 0).sum())
    expect_area = cmetrics.area_um2(n_px, upp)
    assert math.isclose(out["Area"], expect_area, rel_tol=1e-9)
    assert math.isclose(out["ECD"], cmetrics.d_eq_um(expect_area), rel_tol=1e-9)
    # Literal-formula assertions: catch a regression even if core.* itself changed.
    assert math.isclose(out["Area"], n_px * upp**2, rel_tol=1e-9)
    assert math.isclose(out["ECD"], 2.0 * math.sqrt((n_px * upp**2) / math.pi), rel_tol=1e-9)


def test_measure_feret_matches_core_feret():
    m = _disk()
    upp = 0.25
    out = measure(m, upp)
    ys, xs = np.nonzero(m > 0)
    pts = np.stack([xs, ys], axis=1)
    f = cferet.measures(pts)
    assert math.isclose(out["Feret"], f["feret_px"] * upp, rel_tol=1e-9)
    assert math.isclose(out["MinFeret"], f["minferet_px"] * upp, rel_tol=1e-9)
