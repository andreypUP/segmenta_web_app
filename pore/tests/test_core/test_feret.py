import numpy as np
from core import feret


def _filled(coords_shape):
    h, w = coords_shape
    return np.array([[x, y] for x in range(w) for y in range(h)])   # (x, y) points


def test_square_feret_is_diagonal_minferet_is_side():
    pts = _filled((11, 11))                     # 11x11 filled square (0..10)
    m = feret.measures(pts)
    assert abs(m["feret_px"] - np.hypot(10, 10)) < 0.01     # diagonal
    assert abs(m["minferet_px"] - 10) < 0.01               # side width


def test_rectangle_minferet_is_short_side():
    pts = _filled((6, 21))                       # 21 wide (x), 6 tall (y)
    m = feret.measures(pts)
    assert abs(m["feret_px"] - np.hypot(20, 5)) < 0.01     # diagonal length
    assert abs(m["minferet_px"] - 5) < 0.01               # the short side


def test_horizontal_bar_angle_is_zero():
    pts = np.array([[x, 0] for x in range(11)])  # a flat horizontal line
    m = feret.measures(pts)
    assert m["feret_px"] == 10.0
    assert 0.0 <= m["angle"] < 1.0 or 179.0 < m["angle"] <= 180.0


def test_angle_in_zero_to_180():
    rng = np.random.RandomState(0)
    pts = rng.randint(0, 50, size=(30, 2))
    a = feret.measures(pts)["angle"]
    assert 0.0 <= a < 180.0


def test_single_pixel_is_degenerate():
    m = feret.measures(np.array([[7, 9]]))
    assert m["feret_px"] == 0.0 and m["minferet_px"] == 0.0
    assert m["x"] == 7 and m["y"] == 9


def test_measures_for_labels_matches_per_label():
    # Batch helper must give the same Feret as measuring each label on its own,
    # and only return the requested ids.
    labels = np.zeros((40, 60), dtype=int)
    labels[5:16, 5:16] = 1          # 11x11 square
    labels[5:11, 30:51] = 2         # 21x6 rectangle
    labels[30:34, 30:34] = 3        # small square (not requested)
    out = feret.measures_for_labels(labels, [1, 2])
    assert set(out) == {1, 2}
    sq = feret.measures(np.argwhere(labels == 1)[:, ::-1])
    assert abs(out[1]["feret_px"] - sq["feret_px"]) < 1e-6
    assert abs(out[1]["minferet_px"] - sq["minferet_px"]) < 1e-6


def test_measures_for_labels_empty():
    assert feret.measures_for_labels(np.zeros((10, 10), int), []) == {}
