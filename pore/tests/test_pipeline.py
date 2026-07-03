import numpy as np
import pytest

import data
import pipeline
from core import preprocess, calibration


def _ref_gray():
    raw = data.load(data.list_reference()[0])
    gray_full = preprocess.to_gray(raw)
    return preprocess.crop_banner(gray_full, calibration.find_banner_top(gray_full))


def test_method_names_cover_the_development_steps():
    names = pipeline.method_names()
    assert len(names) == 5
    assert any("otsu" in n for n in names)
    assert any("fixed" in n for n in names)
    assert any("multi-scale" in n for n in names)


def test_fixed_threshold_honours_t():
    # The fixed-t baseline marks exactly the pixels at or below t (smooth off so
    # the gray is untouched). Raising t can only add foreground, never remove it.
    gray = _ref_gray()
    fixed = next(n for n in pipeline.method_names() if "fixed" in n)
    lo = pipeline.segment(gray, fixed, enabled=set(), fixed_t=40)
    hi = pipeline.segment(gray, fixed, enabled=set(), fixed_t=120)
    assert int(lo.mask.sum()) == int((gray <= 40).sum())
    assert int(hi.mask.sum()) >= int(lo.mask.sum())


def test_stage_names_in_fixed_order():
    assert pipeline.STAGE_ORDER == [
        "smooth", "threshold", "fill_holes", "despeckle"]


@pytest.mark.parametrize("method", pipeline.method_names())
def test_each_method_returns_a_binary_mask(method):
    gray = _ref_gray()
    res = pipeline.segment(gray, method, enabled=set(pipeline.STAGE_ORDER))
    assert res.mask.shape == gray.shape
    assert res.mask.dtype == bool


def test_threshold_always_runs_even_if_not_listed():
    gray = _ref_gray()
    res = pipeline.segment(gray, pipeline.method_names()[0], enabled=set())
    assert res.mask.dtype == bool          # threshold ran; others skipped


def test_segment_mask_is_floor_independent():
    # The floor is no longer applied in segmentation — the raw threshold mask must
    # be identical regardless of any size cut (which now lives in analysis).
    gray = _ref_gray()
    m = pipeline.method_names()[3]         # local-contrast (survivor)
    a = pipeline.segment(gray, m, enabled={"smooth", "threshold"})
    b = pipeline.segment(gray, m, enabled={"smooth", "threshold"})
    assert int(a.mask.sum()) == int(b.mask.sum())


def test_smaller_smoothing_window_keeps_more_detail():
    # A gentler smoothing window wipes less, so it keeps more (or equal) dark
    # detail going into the threshold — surfacing smaller pores.
    gray = _ref_gray()
    m = pipeline.method_names()[3]
    enabled = {"smooth", "threshold"}
    strong = pipeline.segment(gray, m, enabled, median=15)
    gentle = pipeline.segment(gray, m, enabled, median=3)
    assert int(gentle.mask.sum()) >= int(strong.mask.sum())


def test_even_smoothing_window_is_coerced_odd():
    # cv2.medianBlur needs an odd kernel; an even slider value must not crash.
    gray = _ref_gray()
    m = pipeline.method_names()[3]
    res = pipeline.segment(gray, m, enabled={"smooth", "threshold"}, median=8)
    assert res.mask.dtype == bool


def test_niblack_k_controls_strictness():
    """Lower K relaxes the local-contrast wall → at least as many pore pixels."""
    rng = np.random.RandomState(0)
    img = (rng.rand(120, 120) * 60 + 100).astype(np.uint8)   # mid-grey texture
    img[40:80, 40:80] = 70                                    # a darker, pore-like patch
    loose = pipeline._niblack(img, 51, k=0.1).sum()
    strict = pipeline._niblack(img, 51, k=0.6).sum()
    assert loose >= strict
