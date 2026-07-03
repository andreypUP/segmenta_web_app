import numpy as np
import cv2
from software.particle.compare import measure_masks


def _circle(cx, r=80, h=400, w=400):
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (cx, 200), r, 1, -1)
    return m


def test_measure_masks_builds_rows_and_stats():
    masks = [_circle(120), _circle(280)]
    rows, st = measure_masks("img.png", masks, um_per_px=0.5)
    assert len(rows) == 2
    assert set(rows[0]).issuperset(
        {"image", "particle", "Area", "Feret", "FeretX", "FeretY", "FeretAngle", "MinFeret", "ECD"})
    assert rows[0]["image"] == "img.png" and rows[0]["particle"] == 1
    assert st["n"] == 2 and st["D50"] > 0
