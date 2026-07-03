import numpy as np
import pytest
from core import histogram


def test_nice_step_snaps_to_1_2_2p5_5_decade():
    assert histogram._nice_step(0.004) == pytest.approx(0.005)   # → 5e-3
    assert histogram._nice_step(0.006) == pytest.approx(0.01)    # → 1e-2
    assert histogram._nice_step(3.0) == pytest.approx(5.0)       # → 5
    assert histogram._nice_step(1.0) == pytest.approx(1.0)


def test_nice_step_guards_bad_input():
    assert histogram._nice_step(0) == 1.0
    assert histogram._nice_step(-5) == 1.0
    assert histogram._nice_step(float("nan")) == 1.0


def test_auto_axis_zero_floor_and_nice_numbers():
    # diameters up to ~0.094 µm
    data = [0.01, 0.03, 0.05, 0.07, 0.094, 0.05, 0.05, 0.05]
    x_min, x_max, x_int, y_min, y_max, y_int = histogram.auto_axis(data)
    assert x_min == 0.0
    assert y_min == 0.0
    assert x_max == pytest.approx(0.1)          # 0.094 rounded up to a nice 0.1
    assert x_int > 0 and x_max % x_int == pytest.approx(0.0, abs=1e-9)
    assert y_max >= 3 and y_int > 0             # peak bar (the four 0.05s) fits under y_max


def test_auto_axis_empty_returns_none():
    assert histogram.auto_axis([]) == (None, None, None, None, None, None)
    assert histogram.auto_axis([0, -1, -2]) == (None, None, None, None, None, None)


def test_render_returns_rgb_uint8_image():
    img = histogram.render([1.0, 2.0, 3.0, 4.0, 5.0], "µm",
                           xlabel="x", ylabel="y", title="t (n={n})", empty_msg="none")
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8


def test_render_all_modes_do_not_crash():
    data = [1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
    for mode in histogram.HIST_MODES:
        img = histogram.render(data, "µm", mode=mode,
                               xlabel="x", ylabel="y", title="t (n={n})", empty_msg="none")
        assert img.shape[2] == 3


def test_render_empty_data_is_handled():
    img = histogram.render([], "µm", xlabel="x", ylabel="y", title="t (n={n})", empty_msg="none")
    assert img.ndim == 3 and img.shape[2] == 3


def test_render_with_axis_params_does_not_crash():
    data = [0.01, 0.02, 0.03, 0.05, 0.05, 0.07, 0.09]
    img = histogram.render(data, "µm", xlabel="x", ylabel="y", title="t (n={n})",
                           empty_msg="none",
                           x_min=0.0, x_max=0.1, x_interval=0.02,
                           y_min=0.0, y_max=5.0, y_interval=1.0)
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8


def test_render_x_range_excluding_all_data():
    # X window below every value → nothing shown, must not crash (n=0)
    img = histogram.render([5.0, 6.0, 7.0], "µm", xlabel="x", ylabel="y",
                           title="t (n={n})", empty_msg="none",
                           x_min=0.0, x_max=1.0, x_interval=0.5)
    assert img.ndim == 3 and img.shape[2] == 3


def test_render_degenerate_axis_params_fall_back():
    data = [0.01, 0.02, 0.03]
    # x_interval <= 0 and y_min >= y_max must NOT raise — fall back to auto for that axis
    img = histogram.render(data, "µm", xlabel="x", ylabel="y", title="t (n={n})",
                           empty_msg="none",
                           x_min=0.0, x_max=0.1, x_interval=0.0,
                           y_min=10.0, y_max=5.0, y_interval=1.0)
    assert img.shape[2] == 3
