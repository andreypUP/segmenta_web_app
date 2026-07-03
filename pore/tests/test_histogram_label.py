import matplotlib.axes

from core import histogram


def _captured_xlabel(unit, xlabel):
    """Render once and capture the string passed to Axes.set_xlabel."""
    captured = {}
    orig = matplotlib.axes.Axes.set_xlabel

    def spy(self, s, *a, **k):
        captured["x"] = s
        return orig(self, s, *a, **k)

    matplotlib.axes.Axes.set_xlabel = spy
    try:
        histogram.render([1.0, 2.0, 3.0], unit, xlabel=xlabel, ylabel="count",
                         title="t (n={n})", empty_msg="none")
    finally:
        matplotlib.axes.Axes.set_xlabel = orig
    return captured.get("x")


def test_render_appends_unit_when_present():
    assert _captured_xlabel("µm", "pore size") == "pore size (µm)"


def test_render_uses_xlabel_verbatim_when_unit_blank():
    assert _captured_xlabel("", "pore size — equivalent diameter (nm)") \
        == "pore size — equivalent diameter (nm)"
