import numpy as np
from core import roi


def test_particle_roi_excludes_smooth_region():
    # textured noise on the left 2/3, smooth constant on the right 1/3
    rng = np.random.default_rng(0)
    img = np.full((200, 300), 128, dtype=np.uint8)
    img[:, :200] = rng.integers(0, 256, size=(200, 200), dtype=np.uint8)
    mask = roi.particle_roi(img)
    assert mask[100, 100]        # textured side kept
    assert not mask[100, 280]    # smooth side excluded


def test_particle_roi_keeps_fully_textured_frame():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(150, 150), dtype=np.uint8)
    mask = roi.particle_roi(img)
    assert mask.mean() > 0.5      # a fully-textured frame is not mostly removed


def test_particle_roi_full_frame_fallback_on_smooth():
    img = np.full((100, 100), 100, dtype=np.uint8)   # constant -> no texture
    mask = roi.particle_roi(img)
    assert mask.all()            # falls back to the full frame
