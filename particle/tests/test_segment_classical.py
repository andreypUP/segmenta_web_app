import numpy as np
import cv2
from software.particle.segment_classical import segment


def _two_touching_disks():
    img = np.zeros((400, 600, 3), np.uint8)
    cv2.circle(img, (250, 200), 90, (220, 220, 220), -1)
    cv2.circle(img, (380, 200), 90, (220, 220, 220), -1)
    return img


def test_returns_masks_and_splits_touching():
    masks = segment(_two_touching_disks())
    assert len(masks) >= 2
    for m in masks:
        assert m.shape == (400, 600)
        assert m.dtype == np.uint8 or m.dtype == bool
        assert int(np.asarray(m).sum()) > 0


def test_blank_image_returns_no_masks():
    assert segment(np.zeros((300, 300, 3), np.uint8)) == []


def test_min_area_param_drops_small_masks():
    img = _two_touching_disks()
    # a huge min-area threshold drops every particle; default keeps them
    assert len(segment(img, min_area_px=10_000_000)) == 0
    assert len(segment(img)) >= 2
