import numpy as np
from core import calibration


def _synthetic_with_banner():
    # 100x200 gray field (value 128); bottom 12 rows are the dark banner (value 5)
    img = np.full((100, 200), 128, dtype=np.uint8)
    img[88:, :] = 5
    # a bright scale bar of length 50 px inside the banner
    img[94, 20:70] = 255
    return img


def test_find_banner_top():
    img = _synthetic_with_banner()
    top = calibration.find_banner_top(img)
    assert 86 <= top <= 89  # banner starts at row 88


def test_find_banner_top_fallback_when_no_banner():
    img = np.full((100, 200), 128, dtype=np.uint8)
    top = calibration.find_banner_top(img)
    assert top == int(100 * 0.92)


def test_measure_scale_bar_length():
    img = _synthetic_with_banner()
    top = calibration.find_banner_top(img)
    assert calibration.measure_scale_bar(img, top) == 50


def test_um_per_px():
    assert calibration.um_per_px(250, bar_um=500.0) == 2.0


def test_um_per_px_rejects_nonpositive():
    import pytest
    with pytest.raises(ValueError):
        calibration.um_per_px(0)


def test_um_per_px_from_value_converts_units():
    from core import calibration as cal
    # 10 µm over a 400 px bar → 0.025 µm/px
    assert abs(cal.um_per_px_from_value(400, 10, "µm") - 0.025) < 1e-9
    # unit aliases + scaling: 'um' == µm; nm = ×0.001; mm = ×1000
    assert abs(cal.um_per_px_from_value(400, 10, "um") - 0.025) < 1e-9
    assert abs(cal.um_per_px_from_value(400, 10, "nm") - 0.025e-3) < 1e-12
    assert abs(cal.um_per_px_from_value(400, 10, "mm") - 25.0) < 1e-9


def test_um_per_px_from_value_rejects_bad_bar():
    from core import calibration as cal
    assert cal.um_per_px_from_value(0, 10, "µm") is None
    assert cal.um_per_px_from_value(400, 0, "µm") is None
