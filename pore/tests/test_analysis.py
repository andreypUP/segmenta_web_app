import data
import pipeline
import analysis


def test_labelling_uses_8_connectivity_like_imagej():
    # Two blobs that touch only at a single diagonal corner are ONE pore under
    # 8-connectivity (ImageJ's Analyze Particles), not two. Pins the connectivity
    # contract: 4-conn would report 2 pores here, 8-conn reports 1.
    import numpy as np
    H = W = 60
    add = np.zeros((H, W), bool)
    add[10:15, 10:15] = True          # blob A (25 px)
    add[15:20, 15:20] = True          # blob B (25 px) — touches A only at the (14,14)/(15,15) corner
    res = analysis.analyze_brushed(
        np.full((H, W), 200, np.uint8), np.zeros((H, W), bool), add,
        np.zeros((H, W), bool), um_per_px=1.0, min_area=0.0, max_area=float("inf"))
    assert len(res.pore_rows) == 1                # corner-touch merged → one pore
    assert res.pore_rows[0]["area_px"] == 50      # 25 + 25


def test_manual_mode_empty_segmentation_keeps_scale():
    # Manual mode ("manual" stage): zero auto-detected pores, but the scale is still calibrated
    # so pores the user brushes in are measured in µm.
    import numpy as np
    name = data.list_reference()[0]
    m = pipeline.method_names()[3]
    res = analysis.analyze(name, m, {"manual"}, known_distance=500.0)
    assert len(res.pore_rows) == 0 and res.porosity_full == 0.0
    assert int(res.labels_kept.max()) == 0          # no auto pores at all
    assert res.um_per_px and res.um_per_px > 0       # scale still measured
    # a brushed pore on the empty base becomes the only pore, measured via the same path
    H, W = res.gray.shape
    add = np.zeros((H, W), bool); add[H // 2 - 10:H // 2 + 10, W // 2 - 10:W // 2 + 10] = True
    out = analysis.analyze_brushed_incremental(res, add, np.zeros_like(add),
              min_area=0.0, max_area=float("inf"), feret_top_n=None)
    assert len(out.pore_rows) == 1
    assert abs(out.pore_rows[0]["area_um2"] - 400 * res.um_per_px ** 2) < 1e-6


def test_analyze_reference_image_is_wellformed():
    name = data.list_reference()[0]
    res = analysis.analyze(name, pipeline.method_names()[2],   # local-contrast
                           enabled=set(pipeline.STAGE_ORDER))
    assert res.gray.ndim == 2
    assert res.overlay.shape == res.original.shape  # both RGB, same size
    assert 0.0 <= res.porosity_full <= 100.0
    assert isinstance(res.pore_rows, list)
    # exclude-on-edges is OFF by default, so every reported pore (edge-touching included)
    # contributes exactly one d_eq
    assert len(res.d_eqs) == len(res.pore_rows)
    if res.um_per_px is None:
        assert "scale bar" in " ".join(res.warnings).lower()


def test_enhanced_confines_to_roi_and_flags_boundary():
    import numpy as np
    # high-variance textured block (≥50% of the frame) on a smooth background → the ROI
    # is the block; the smooth border is exterior.
    rng = np.random.default_rng(0)
    gray = np.full((100, 100), 128, np.uint8)
    gray[10:90, 10:90] = rng.integers(0, 256, size=(80, 80), dtype=np.uint8)
    roi = analysis.roi_mod.particle_roi(gray)
    assert not roi.all() and roi.sum() < gray.size        # a real sub-region was detected
    # two pores: one interior to the ROI, one straddling the ROI boundary
    mask = np.zeros((100, 100), bool)
    mask[40:55, 40:55] = True                             # interior
    mask[12:22, 5:18] = True                              # crosses the smooth/exterior boundary
    rows = analysis._resolve(gray, analysis._BrushSeg(mask), {"exclude_edges_enhanced"})[2]
    flags = sorted(r["edge"] for r in rows)
    assert flags == [False, True]                         # boundary pore flagged, interior not


def test_exclude_edges_toggle_drops_frame_pores_keeps_porosity():
    import numpy as np
    gray = np.full((100, 100), 200, np.uint8)
    keep = np.zeros((100, 100), bool)
    keep[40:60, 40:60] = True          # interior pore
    keep[0:10, 70:90] = True           # pore touching the top frame edge
    empty = np.zeros_like(keep)
    incl = analysis.analyze_brushed(gray, keep, empty, empty, 1.0)
    excl = analysis.analyze_brushed(gray, keep, empty, empty, 1.0, exclude_edges=True)
    # default OFF: both pores reported, one flagged as edge-touching
    assert len(incl.pore_rows) == 2
    assert sorted(r["edge"] for r in incl.pore_rows) == [False, True]
    # toggle ON: the frame-touching pore is dropped from the table/PSD
    assert len(excl.pore_rows) == 1
    assert all(not r["edge"] for r in excl.pore_rows)
    assert len(excl.d_eqs) == 1
    # porosity (%Area of the pore mask) counts both pores either way
    assert excl.porosity_full == incl.porosity_full


def test_zero_pore_image_does_not_crash():
    import numpy as np
    res = analysis.analyze_gray(np.full((200, 200), 200, np.uint8),
                                pipeline.method_names()[2],
                                enabled=set(pipeline.STAGE_ORDER), um_per_px=1.0)
    assert res.porosity_full == 0.0
    assert res.pore_rows == []
    assert res.d_eqs == []


def test_lower_floor_keeps_more_pores():
    # The minimum-pore-size floor is a post-segmentation size cut: a smaller floor
    # keeps more (or equal) pores and never fewer.
    name = data.list_reference()[0]
    m = pipeline.method_names()[3]             # local-contrast (survivor)
    enabled = set(pipeline.STAGE_ORDER)
    big = analysis.analyze(name, m, enabled, min_area=400)
    small = analysis.analyze(name, m, enabled, min_area=20)
    assert len(small.pore_rows) >= len(big.pore_rows)
    # porosity is now floor-independent ImageJ %Area, so the two are equal (>= holds)
    assert small.porosity_full >= big.porosity_full


def test_size_filter_always_applies():
    # The Size (pixel²) filter is always applied from min_area (no despeckle gate): a larger
    # floor drops more pores, regardless of which stages are enabled.
    name = data.list_reference()[0]
    m = pipeline.method_names()[3]
    enabled = set(pipeline.STAGE_ORDER) - {"despeckle"}   # despeckle no longer matters
    a = analysis.analyze(name, m, enabled, min_area=20)
    b = analysis.analyze(name, m, enabled, min_area=400)
    assert len(b.pore_rows) < len(a.pore_rows)            # bigger floor → fewer pores


def test_floor_change_reuses_cached_segmentation():
    # Changing only the floor must not re-segment: the cache should serve the
    # heavy work, so two floor values share one segmentation entry.
    name = data.list_reference()[0]
    m = pipeline.method_names()[3]
    enabled = set(pipeline.STAGE_ORDER)
    analysis._SEG_CACHE.clear()
    analysis.analyze(name, m, enabled, min_area=40)
    assert len(analysis._SEG_CACHE) == 1
    analysis.analyze(name, m, enabled, min_area=200)
    assert len(analysis._SEG_CACHE) == 1   # floor tweak hit the cache, no new entry


def _brush_data_url(mask_bool):
    """Encode a boolean mask as the white-on-transparent PNG data-URL the brush
    canvas emits (alpha = painted)."""
    import base64
    import cv2
    import numpy as np
    h, w = mask_bool.shape
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[mask_bool] = (255, 255, 255, 255)
    ok, buf = cv2.imencode(".png", rgba)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def test_decode_brush_mask_roundtrip_and_resize():
    import numpy as np
    src = np.zeros((40, 60), bool)
    src[5:15, 8:20] = True
    url = _brush_data_url(src)
    # same-shape decode is exact
    assert np.array_equal(analysis.decode_brush_mask(url, (40, 60)), src)
    # different-shape decode resizes (nearest) and still marks the painted block
    smaller = analysis.decode_brush_mask(url, (20, 30))
    assert smaller.shape == (20, 30)
    assert smaller.any()
    # empty / malformed inputs are a clean all-False mask
    assert not analysis.decode_brush_mask("", (10, 10)).any()
    assert not analysis.decode_brush_mask("not-a-data-url", (10, 10)).any()


def test_analyze_brushed_erase_removes_and_add_keeps_pores():
    import numpy as np
    name = data.list_reference()[0]
    base = analysis.analyze(name, pipeline.method_names()[3],
                            enabled=set(pipeline.STAGE_ORDER))
    keep = base.mask_img == 0                      # auto-detected pore mask
    h, w = base.gray.shape
    empty = np.zeros((h, w), bool)

    # Erasing the top-left quadrant removes the pores there → fewer reported pores.
    erase = np.zeros((h, w), bool)
    erase[: h // 2, : w // 2] = True
    erased = analysis.analyze_brushed(base.gray, keep, empty, erase, base.um_per_px,
                                      bar_px=base.bar_px)
    assert len(erased.pore_rows) < len(base.pore_rows)
    assert erased.porosity_full < base.porosity_full

    # Painting an isolated square onto blank background adds exactly one pore.
    blank = np.zeros((h, w), bool)
    add = np.zeros((h, w), bool)
    add[20:60, 20:60] = True                       # 40x40 = 1600 px² > floor
    added = analysis.analyze_brushed(base.gray, blank, add, empty, base.um_per_px,
                                     bar_px=base.bar_px)
    assert len(added.pore_rows) == 1


def test_pore_no_is_permanent_through_incremental_erase():
    # Every reported pore carries a permanent detection-order number (1..N). Shaving a
    # bite out of a pore (incremental erase) must NOT change that pore's number, even
    # though its area shrinks and its area-rank may move.
    import numpy as np
    name = data.list_reference()[0]
    base = analysis.analyze(name, pipeline.method_names()[3],
                            enabled=set(pipeline.STAGE_ORDER))
    rows = base.pore_rows
    assert rows, "reference base must have reported pores"
    assert sorted(r["pore_no"] for r in rows) == list(range(1, len(rows) + 1))

    target = max(rows, key=lambda r: r["area_px"])      # largest pore (area-rank 1)
    tid, tno = target["id"], target["pore_no"]
    interior = base.labels_kept == tid
    ys, xs = np.nonzero(interior)
    cy, cx = int(ys.mean()), int(xs.mean())
    erase = np.zeros(base.gray.shape, bool)
    erase[cy - 3:cy + 3, cx - 3:cx + 3] = True
    erase &= interior                                   # touch only this pore (stays connected)

    out = analysis.analyze_brushed_incremental(
        base, np.zeros_like(erase), erase, min_area=0.0,
        max_area=float("inf"), feret_top_n=None)
    # the erase genuinely removed pixels (assert on the pixel basis, not the
    # 3-decimal-rounded porosity: a few-px bite on a multi-megapixel frame is
    # real but below display precision)
    assert int((out.labels_kept > 0).sum()) < int((base.labels_kept > 0).sum())
    moved = next(r for r in out.pore_rows if r["id"] == tid)
    assert moved["pore_no"] == tno                      # yet the pore keeps its permanent number


def test_psd_median_diameter_is_stable():
    # The ImageJ-parity pipeline must keep the headline PSD statistic ~13 µm on a
    # representative reference image (experiment baseline: 12.99 -> 13.02 µm when the
    # ROI was removed). Guards against silent drift in the size distribution.
    import numpy as np
    name = data.list_reference()[0]
    method = pipeline.method_names()[-1]           # current multi-scale local-contrast
    res = analysis.analyze(name, method, {"smooth", "threshold", "fill_holes"}, min_area=40.0)
    d = np.array(res.d_eqs)
    assert d.size > 100
    assert 11.0 <= float(np.median(d)) <= 15.0


def test_porosity_is_area_fraction_independent_of_size_floor():
    # ImageJ %Area: porosity = thresholded-mask pixels / full-frame pixels, with no
    # connected-component or size-floor logic. So applying a size floor (which drops
    # sub-floor specks from the reported pores) must NOT change porosity.
    name = data.list_reference()[0]
    gray = analysis.work_gray(name)                # banner-cropped gray the pipeline segments
    method = pipeline.method_names()[-1]           # current multi-scale local-contrast
    enabled = {"smooth", "threshold", "fill_holes"}
    seg = pipeline.segment(gray, method, enabled)
    expected = 100.0 * int(seg.mask.sum()) / seg.mask.size
    no_floor = analysis.analyze_gray(gray, method, enabled, um_per_px=1.0, min_area=0.0)
    with_floor = analysis.analyze_gray(gray, method, enabled, um_per_px=1.0, min_area=500.0)
    assert abs(no_floor.porosity_full - expected) < 0.05
    assert abs(with_floor.porosity_full - expected) < 0.05   # %Area ignores the floor


def test_brushed_pores_number_sequentially_from_empty_base():
    # On a manual (empty) base, two painted pores get the first two permanent numbers.
    import numpy as np
    name = data.list_reference()[0]
    base = analysis.analyze(name, pipeline.method_names()[3], {"manual"},
                            known_distance=500.0)
    h, w = base.gray.shape
    add = np.zeros((h, w), bool)
    add[20:60, 20:60] = True            # pore A
    add[20:60, 120:160] = True          # pore B (separated by a gap)
    out = analysis.analyze_brushed_incremental(
        base, add, np.zeros_like(add), min_area=0.0,
        max_area=float("inf"), feret_top_n=None)
    assert sorted(r["pore_no"] for r in out.pore_rows) == [1, 2]


def test_analyze_brushed_assigns_pore_no():
    # The non-incremental sibling producer also numbers pores 1..N (detection order).
    import numpy as np
    name = data.list_reference()[0]
    base = analysis.analyze(name, pipeline.method_names()[3],
                            enabled=set(pipeline.STAGE_ORDER))
    keep = base.mask_img == 0
    empty = np.zeros(base.gray.shape, bool)
    out = analysis.analyze_brushed(base.gray, keep, empty, empty, base.um_per_px,
                                   bar_px=base.bar_px)
    assert sorted(r["pore_no"] for r in out.pore_rows) == list(range(1, len(out.pore_rows) + 1))


def test_analyze_uses_injected_detector():
    import calibrate_onimage
    import calibrate_classical
    import pipeline as _pl
    name = data.list_reference()[0]
    m = _pl.method_names()[3]
    # The two detectors measure different bar lengths on the same (banner) image, so the
    # injected detector must change the resulting scale (um_per_px), proving it is used.
    banner = analysis.analyze(name, m, {"manual"}, known_distance=500.0,
                              detector=calibrate_classical.detect_bar_px)
    onimg = analysis.analyze(name, m, {"manual"}, known_distance=500.0,
                             detector=calibrate_onimage.detect_bar_px)
    assert banner.um_per_px is not None
    # onimg may be None (no on-image bar on a banner image) or a different value — either way
    # it must NOT silently equal the banner result, which would mean the arg was ignored.
    assert onimg.um_per_px != banner.um_per_px or onimg.bar_px != banner.bar_px


def test_image_resolution_reads_full_dimensions():
    import os
    name = os.path.join(os.path.dirname(__file__), "fixtures", "onimage_scalebar.jpg")
    assert analysis.image_resolution(name) == (590, 448)   # the on-image fixture is 590x448


import math
from analysis import _size_bounds_px


def test_size_bounds_px_pixel_units_passthrough():
    # checked = pixel units: bounds unchanged regardless of scale
    assert _size_bounds_px(40.0, math.inf, 0.25, True) == (40.0, math.inf)


def test_size_bounds_px_uncalibrated_passthrough():
    # no scale -> can't convert, treat as px2 even when flag says unit2
    assert _size_bounds_px(40.0, math.inf, None, False) == (40.0, math.inf)


def test_size_bounds_px_converts_unit_squared_to_px():
    # um_per_px = 0.25 (i.e. 4 px/um) -> 40 um2 = 40 / 0.25^2 = 640 px2
    lo, hi = _size_bounds_px(40.0, math.inf, 0.25, False)
    assert lo == 640.0
    assert hi == math.inf


def _two_pore_gray():
    import numpy as np
    # 200x200 white field with two black square pores: 10x10 (100 px2) and 30x30 (900 px2).
    g = np.full((200, 200), 255, np.uint8)
    g[20:30, 20:30] = 0      # 100 px2
    g[100:130, 100:130] = 0  # 900 px2
    return g


def test_unit_filter_matches_pixel_filter_when_calibrated():
    g = _two_pore_gray()
    method = pipeline.method_names()[-1]
    enabled = {"threshold", "fill_holes"}
    um_per_px = 0.5  # 1 px2 = 0.25 unit2; 500 px2 cutoff == 125 unit2

    px = analysis.analyze_gray(g, method, enabled, um_per_px, min_area=500.0,
                               size_pixel_units=True)      # px2: keeps the 900-px2 pore only
    um = analysis.analyze_gray(g, method, enabled, um_per_px, min_area=125.0,
                               size_pixel_units=False)     # 125 unit2 == 500 px2: same result

    px_areas = sorted(r["area_px"] for r in px.pore_rows)
    um_areas = sorted(r["area_px"] for r in um.pore_rows)
    assert px_areas == um_areas
    assert um_areas and all(a >= 500 for a in um_areas)


def test_unit_flag_ignored_when_uncalibrated():
    g = _two_pore_gray()
    method = pipeline.method_names()[-1]
    enabled = {"threshold", "fill_holes"}
    a = analysis.analyze_gray(g, method, enabled, None, min_area=500.0, size_pixel_units=False)
    b = analysis.analyze_gray(g, method, enabled, None, min_area=500.0, size_pixel_units=True)
    assert sorted(r["area_px"] for r in a.pore_rows) == sorted(r["area_px"] for r in b.pore_rows)


def test_preview_overlay_matches_measured_overlay():
    # The fast preview must show the SAME pixels as the measured result: same kept pores,
    # same deterministic colors. If this drifts, the overlay would flicker when the
    # measured stage swaps in.
    import numpy as np
    name = data.list_reference()[0]
    method = pipeline.method_names()[4]                 # multi-scale local-contrast (current)
    enabled = [s for s in pipeline.STAGE_ORDER if s != "despeckle"]
    for k in (0.30, 0.45):                              # two detection levels
        prev_orig, prev_ov, prev_mask = analysis.preview_overlay(
            name, None, method, enabled, pipeline.FIXED_T_DEFAULT, pipeline.MEDIAN,
            0.10, float("inf"), True, "random", 500.0, k)
        res = analysis.analyze(name, method, set(enabled),
                               min_area=0.10, max_area=float("inf"),
                               color_mode="random", known_distance=500.0, k=k)
        assert np.array_equal(prev_ov, res.overlay), f"overlay differs at k={k}"
        assert np.array_equal(prev_orig, res.original)


def test_preview_overlay_never_calls_regionprops(monkeypatch):
    # Proves the preview takes the cheap path: it must produce an overlay even if the
    # expensive per-pore measurement (regionprops, via instances.pore_table) is poisoned.
    import numpy as np
    import core.instances as instances
    def _boom(*a, **k):
        raise AssertionError("preview must not call pore_table/regionprops")
    monkeypatch.setattr(instances, "pore_table", _boom)
    name = data.list_reference()[0]
    method = pipeline.method_names()[4]
    enabled = [s for s in pipeline.STAGE_ORDER if s != "despeckle"]
    _, ov, mask = analysis.preview_overlay(
        name, None, method, enabled, pipeline.FIXED_T_DEFAULT, pipeline.MEDIAN,
        0.10, float("inf"), True, "random", 500.0, 0.30)
    assert ov.ndim == 3 and ov.shape[2] == 3           # an RGB overlay was produced
    assert mask.dtype == np.uint8
