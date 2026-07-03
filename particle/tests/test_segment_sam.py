import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import numpy as np
from software.particle import data
from software.particle import segment_sam
from software.particle.segment_sam import segment


def test_per_tile_amg_never_uses_native_crop_layering():
    """The per-tile AMG call must keep crops_n_layers=0 — the only path that runs on
    transformers 5.11.0. We do the tiling ourselves (see _tile_boxes/tiled_masks); passing
    crops_n_layers>0 to the pipeline is the bug that crashed fresh uploads."""
    assert segment_sam.AMG_KW.get("crops_n_layers", 0) == 0


def test_tile_boxes_geometry():
    """_tile_boxes returns the NX x NY grid of overlapping tiles — no full-frame crop."""
    h, w = 2048, 2560
    boxes = segment_sam._tile_boxes(h, w)
    assert len(boxes) == segment_sam.NX * segment_sam.NY      # 3x3 -> 9 tiles, no full frame
    for (x0, y0, x1, y1) in boxes:                            # tiles lie inside the frame...
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
        assert (x1 - x0) < w and (y1 - y0) < h                # ...and are strictly smaller
    # adjacent tiles overlap (so seam grains are captured whole in a neighbour)
    assert boxes[0][2] > boxes[1][0]                          # tile 0 right edge past tile 1 left


def test_occupancy_dedup_drops_covered_mask():
    """A mask whose pixels are mostly already claimed by a larger kept mask is dropped; a
    spatially separate mask is kept."""
    big = (0, 0, np.ones((100, 100), bool))                  # largest -> kept first
    inside = (10, 10, np.ones((50, 50), bool))               # fully inside big -> >50% covered -> dropped
    far = (900, 900, np.ones((40, 40), bool))                # separate -> kept
    kept = segment_sam.dedup([inside, big, far], 2048, 2560)
    assert len(kept) == 2


def test_sam_returns_full_size_masks():
    img = data.load_rgb(data.reference_images()[0])
    masks = segment(img)
    assert isinstance(masks, list) and len(masks) > 0
    assert masks[0].shape == img.shape[:2]
