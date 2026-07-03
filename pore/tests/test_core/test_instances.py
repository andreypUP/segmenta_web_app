import numpy as np
from scipy import ndimage as ndi
from core import instances


def test_pore_table_flags_edge_region():
    m = np.zeros((40, 40), dtype=bool)
    m[0:8, 0:8] = True        # touches top-left edge
    m[20:28, 20:28] = True    # interior
    labels, _ = ndi.label(m)
    table = instances.pore_table(labels)
    edge_flags = sorted(p["edge"] for p in table)
    assert edge_flags == [False, True]
    assert all("area_px" in p for p in table)


def test_pore_table_flags_roi_boundary_with_exterior():
    # Enhanced mode: pore A is interior; pore B sits next to an excluded (exterior /
    # outside-ROI) strip and must be flagged edge so it is dropped from the PSD.
    labels = np.zeros((40, 40), dtype=int)
    labels[10:14, 10:14] = 1     # interior, away from exterior
    labels[10:14, 26:30] = 2     # adjacent to the exterior region
    exterior = np.zeros((40, 40), dtype=bool)
    exterior[:, 30:] = True
    table = instances.pore_table(labels, exterior=exterior)
    flags = {p["id"]: p["edge"] for p in table}
    assert flags[1] is False
    assert flags[2] is True
