"""Shared histogram-control helpers for the pore + particle tabs. The data source
differs (pore re-segments, particle reads cached ECDs), so only the axis-box
assembly is shared here."""


def build_axis_dict(x_min, x_max, x_interval, y_min, y_max, y_interval, auto_y):
    """Pack the six axis boxes into the dict the histogram renderer expects.
    auto_y=True ignores the Y boxes (fit Y to the bars within the chosen X range)."""
    if auto_y:
        y_min = y_max = y_interval = None
    return {"x_min": x_min, "x_max": x_max, "x_interval": x_interval,
            "y_min": y_min, "y_max": y_max, "y_interval": y_interval}
