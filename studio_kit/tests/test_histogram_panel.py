from studio_kit.histogram_panel import build_axis_dict


def test_auto_y_clears_y_boxes():
    assert build_axis_dict(0, 10, 2, 5, 50, 5, auto_y=True) == {
        "x_min": 0, "x_max": 10, "x_interval": 2,
        "y_min": None, "y_max": None, "y_interval": None}


def test_manual_y_kept():
    d = build_axis_dict(0, 10, 2, 5, 50, 5, auto_y=False)
    assert d["y_min"] == 5 and d["y_max"] == 50 and d["y_interval"] == 5
