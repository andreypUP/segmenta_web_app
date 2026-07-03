import math
import numpy as np
from software.particle.measure import parse_size_range, measure_labels

COLUMNS = ["particle", "Area", "Feret", "FeretX", "FeretY", "FeretAngle", "MinFeret", "ECD"]


def test_parse_size_range_default_keeps_everything():
    lo, hi = parse_size_range("0.10-Infinity")
    assert lo == 0.10 and hi == math.inf


def test_parse_size_range_blank_is_open():
    assert parse_size_range("") == (0.0, math.inf)


def test_parse_size_range_bounded():
    assert parse_size_range("50-200") == (50.0, 200.0)


def _two_particles():
    # 5x5 interior blob (25 px) at center; 3x3 blob (9 px) also interior
    lab = np.zeros((40, 40), np.int32)
    lab[10:15, 10:15] = 1            # 25 px interior
    lab[30:33, 30:33] = 2            # 9 px interior
    return lab


def test_size_floor_drops_small():
    lab = _two_particles()
    out_label, centroids, rows = measure_labels(lab, 1.0, 10.0, math.inf, COLUMNS)
    ids = {r["particle"] for r in rows}
    assert ids == {1}                # only the 25-px particle kept; renumbered to 1
    assert out_label.max() == 1
    assert len(centroids) == 1


def test_edge_particle_excluded():
    lab = np.zeros((40, 40), np.int32)
    lab[0:5, 0:5] = 1                # touches row 0 and col 0 → edge → dropped
    lab[20:25, 20:25] = 2            # interior → kept
    out_label, centroids, rows = measure_labels(lab, 1.0, 0.10, math.inf, COLUMNS)
    assert len(rows) == 1
    assert out_label.max() == 1      # the kept particle renumbered to 1


def test_renumber_after_dropping_first_label():
    lab = np.zeros((40, 40), np.int32)
    lab[5:8, 5:8] = 1     # 9 px  -> below a size_lo of 10 -> dropped
    lab[20:26, 20:26] = 2 # 36 px -> kept
    out_label, centroids, rows = measure_labels(lab, 1.0, 10.0, math.inf, COLUMNS)
    assert len(rows) == 1
    assert rows[0]["particle"] == 1            # renumbered from 2 -> 1
    assert out_label.max() == 1
    assert (out_label[20:26, 20:26] == 1).all()  # kept blob is label 2's footprint
    assert not (out_label[5:8, 5:8] != 0).any()  # dropped blob absent


def test_keep_ids_exempts_small_particle():
    lab = _two_particles()                       # id1=25px interior, id2=9px interior
    out_label, centroids, rows = measure_labels(lab, 1.0, 10.0, math.inf, COLUMNS, keep_ids={2})
    ids = {r["particle"] for r in rows}
    assert len(rows) == 2                         # id2 kept despite being below size_lo=10
    assert len(ids) == 2


def test_keep_ids_exempts_edge_particle():
    lab = np.zeros((40, 40), np.int32)
    lab[0:5, 0:5] = 1                             # touches row 0 + col 0 -> normally dropped
    lab[20:25, 20:25] = 2                         # interior
    out_label, centroids, rows = measure_labels(lab, 1.0, 0.10, math.inf, COLUMNS, keep_ids={1})
    assert len(rows) == 2                         # border particle kept because protected


def test_keep_ids_does_not_protect_others():
    lab = _two_particles()
    out_label, centroids, rows = measure_labels(lab, 1.0, 10.0, math.inf, COLUMNS, keep_ids={99})
    assert {r["particle"] for r in rows} == {1}   # id2 still dropped; id99 doesn't exist


def test_table_sorted_largest_area_first():
    """measure_labels renumbers largest-area-first (particle 1 = biggest), so the table is
    area-sorted and a newly-added large particle lands at the top — matching the pore track."""
    lab = np.zeros((60, 60), np.int32)
    lab[5:9, 5:9] = 1        # 16 px (smaller), spatially first
    lab[20:30, 20:30] = 2    # 100 px (larger), spatially second
    out_label, centroids, rows = measure_labels(lab, 1.0, 0.10, math.inf, COLUMNS)
    assert len(rows) == 2
    assert rows[0]["particle"] == 1 and rows[1]["particle"] == 2
    assert rows[0]["Area"] >= rows[1]["Area"]          # sorted descending by area
    assert (out_label[20:30, 20:30] == 1).all()        # the 100-px blob is now id 1
    assert (out_label[5:9, 5:9] == 2).all()            # the 16-px blob is id 2
