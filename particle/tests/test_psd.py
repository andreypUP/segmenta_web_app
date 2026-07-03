import math
from software.particle.psd import stats


def test_stats_percentiles():
    s = stats([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert s["n"] == 10
    assert math.isclose(s["D50"], 5.5)
    assert s["min"] == 1 and s["max"] == 10
