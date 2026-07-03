import math

import app
import view
import handlers


def test_default_stages_have_no_roi():
    # Edge exclusion is opt-in: the plain "exclude_edges" stage and the ROI-aware
    # "exclude_edges_enhanced" stage both default OFF, so the default set has neither
    # (nor the old auto-"roi" stage name).
    assert "roi" not in app.DEFAULT_STAGES
    assert "roi" not in app.PROD_STAGES
    assert "exclude_edges" not in app.DEFAULT_STAGES
    assert "exclude_edges" not in app.PROD_STAGES
    assert "exclude_edges_enhanced" not in app.DEFAULT_STAGES
    assert "exclude_edges_enhanced" not in app.PROD_STAGES


def test_axis_values_scales_then_auto():
    # mult=2 doubles every diameter, so the x range must scale up vs mult=1
    d = [0.01, 0.03, 0.05, 0.05, 0.05, 0.09]
    x1 = view._axis_values(d, 1.0)
    x2 = view._axis_values(d, 2.0)
    assert x1[0] == 0.0 and x2[0] == 0.0            # x_min stays 0
    assert x2[1] > x1[1]                            # x_max larger when scaled ×2
    assert all(v is not None for v in x1)


def test_axis_values_empty_returns_none_tuple():
    assert view._axis_values([], 1.0) == (None, None, None, None, None, None)


def test_update_hist_no_image_is_noop():
    # name="" → nothing uploaded → returns a gr.update() no-op, never raises
    out = app.update_hist(app.HIST_PLAIN, app.manager.new_state(), "", None, "Otsu",
                          [], 0, 0, 0, "", False, "Random", 0.0, "µm", "Zeolite", 1.0,
                          0.0, 0.1, 0.02, 0.0, 5.0, 1.0, True)
    assert out is not None


def test_update_hist_accepts_auto_y_flag():
    # auto_y=True must be accepted (Y boxes ignored, axis fits data); no image → no-op
    out = app.update_hist(app.HIST_PLAIN, app.manager.new_state(), "", None, "Otsu",
                          [], 0, 0, 0, "", False, "Random", 0.0, "µm", "Zeolite", 1.0,
                          0.0, 0.1, 0.02, 0.0, 5.0, 1.0, False)
    assert out is not None


def test_build_into_constructs_with_axis_controls():
    import gradio as gr
    with gr.Blocks() as demo:
        app.build_into(demo)        # must not raise — all axis components wire up
    assert demo is not None


def test_axis_box_updates_put_unit_in_x_labels():
    vals = (0.0, 0.1, 0.02, 0.0, 5.0, 1.0)
    ups = view._axis_box_updates(vals, "µm")
    # X labels (first three) carry the unit; values are passed through
    assert "µm" in ups[0]["label"] and "µm" in ups[1]["label"] and "µm" in ups[2]["label"]
    assert ups[0]["value"] == 0.0 and ups[2]["value"] == 0.02


def test_axis_box_updates_px_when_uncalibrated():
    ups = view._axis_box_updates((None, None, None, None, None, None), "px")
    assert "px" in ups[0]["label"]   # label still set even when value is blank


def test_parse_size_range_imagej_formats():
    assert view.parse_size_range("0-Infinity") == (0.0, math.inf)
    assert view.parse_size_range("15.68-Infinity") == (15.68, math.inf)
    assert view.parse_size_range("300-99999") == (300.0, 99999.0)
    assert view.parse_size_range("0.000-Infinity") == (0.0, math.inf)


def test_parse_size_range_lenient():
    assert view.parse_size_range("300") == (300.0, math.inf)   # lone min → open top
    assert view.parse_size_range("") == (0.0, math.inf)        # empty → include all
    assert view.parse_size_range("garbage") == (0.0, math.inf) # malformed → include all
    assert view.parse_size_range("100-50") == (50.0, 100.0)    # reversed → ordered


def test_normalize_unit_folds_micro_spellings():
    for typed in ("um", "u", "Micron", "MICRONS", "micrometer", "µ", "μm", "mu"):
        assert view._normalize_unit(typed) == "µm"
    assert view._normalize_unit("nm") == "nm"
    assert view._normalize_unit("millimeters") == "mm"
    assert view._normalize_unit("µm") == "µm"     # already canonical
    assert view._normalize_unit("") == "µm"       # blank → default
    assert view._normalize_unit("counts") == "counts"   # unknown unit passes through


def test_known_distance_parsing():
    # the user enters only the bar's printed value; pixels are auto-measured in analysis
    assert view._known_distance("500") == 500.0
    assert view._known_distance(10) == 10.0
    assert view._known_distance("0") is None      # non-positive → uncalibrated
    assert view._known_distance("bad") is None    # non-numeric → uncalibrated
    assert view._known_distance("") is None


def _common_args(name):
    """The 12 run() / do_add() trailing args, mirroring the wired inputs (pixel_units
    sits right after size_text; True = px², the pre-toggle default)."""
    import pipeline
    return (name, None, pipeline.method_names()[3], app.DEFAULT_STAGES,
            pipeline.FIXED_T_DEFAULT, pipeline.MEDIAN, pipeline.K, app.SIZE_DEFAULT,
            True, "random", 500.0, "um")


def test_begin_segment_keeps_crop_when_resegmenting_same_image():
    # Pressing "Segment & Measure" again on the SAME image must preserve the active crop
    # (only "Full frame" or a new image clears it). Reloads the full-frame crop image too.
    import data
    import numpy as np
    name = data.list_reference()[0]
    crop = np.zeros((4, 4), dtype=np.uint8)
    src, kept, crop_src = app._begin_segment(name, name, crop)
    assert src == name
    assert kept is crop                                  # crop survives the re-segment
    assert crop_src is not None                          # full-frame crop image (re)loaded


def test_begin_segment_drops_crop_for_new_image():
    # A DIFFERENT upload invalidates the old crop (its pixels belong to the old frame).
    import data
    import numpy as np
    names = data.list_reference()
    a, b = names[0], names[1]
    crop = np.zeros((4, 4), dtype=np.uint8)
    src, kept, crop_src = app._begin_segment(b, a, crop)
    assert src == b
    assert kept is None                                  # stale crop cleared
    assert crop_src is not None


def test_do_add_no_paint_matches_run():
    # An empty ✓ Add (no strokes) must leave the table identical to a plain run, and
    # return the run-style 7 outputs plus the (unchanged) state.
    import data, manager
    name = data.list_reference()[0]
    out = handlers.do_add("", manager.new_state(), *_common_args(name))
    base = app.run(*_common_args(name))
    assert len(out) == 10 and len(base) == 9         # outputs now 9 (scale readout + colour twin); +state
    assert len(out[3]) == len(base[3])               # same table row count
    assert out[9] == manager.new_state()             # state untouched by an empty add


# ---- incremental brush: same numbers as the full recompute, but stable ids ----
def _base_result(name):
    import analysis
    import pipeline
    return analysis.analyze(name, pipeline.method_names()[3], app.PROD_STAGES,
                            pipeline.FIXED_T_DEFAULT, pipeline.MEDIAN, color_mode="random",
                            known_distance=500.0, k=pipeline.K)


def _disk(shape, cy, cx, r):
    import numpy as np
    ys, xs = np.ogrid[: shape[0], : shape[1]]
    return (ys - cy) ** 2 + (xs - cx) ** 2 <= r * r


def test_export_csv_filename_is_url_safe_and_nonempty():
    # Reference names contain spaces; the exported temp filename must be URL-safe or
    # Gradio's download URL 404s. Also assert the CSV has a header + at least one row.
    import os
    import re as _re
    import data
    name = data.list_reference()[0]
    assert " " in name                                   # the source name really has spaces
    path = app.export_csv(*_common_args(name))
    base = os.path.basename(path)
    assert _re.fullmatch(r"[A-Za-z0-9._-]+", base)       # no spaces / unsafe chars in the served name
    lines = open(path).read().splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.startswith(","))   # ImageJ header (after the
    assert lines[hdr].startswith(",")                                 # resolution metadata block)
    assert len(lines) > hdr + 1                                       # at least one data row


def _bg_disk(base):
    """A disk deep in the background (max distance from any pore) → a genuinely new,
    isolated pore that can't accidentally merge with an existing one."""
    import numpy as np
    from scipy import ndimage as ndi
    keep = base.labels_kept > 0
    dist = ndi.distance_transform_edt(~keep)
    cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return _disk(base.gray.shape, int(cy), int(cx), min(10, int(dist.max()) - 1))


def test_brushed_incremental_matches_full_recompute_for_add_and_erase():
    # The optimized incremental brush keeps the SAME kept-pore pixels (hence porosity)
    # as the original full recompute — for add, erase, and both — under a real floor.
    import numpy as np
    import data
    import analysis
    import pipeline
    name = data.list_reference()[0]
    base = _base_result(name)
    keep = base.labels_kept > 0
    add = _bg_disk(base)
    erase = base.labels_kept == base.pore_rows[len(base.pore_rows) // 2]["id"]   # a reported pore
    lo = float(pipeline.MIN_AREA_PX)

    for am, em in ((add, np.zeros_like(add)), (np.zeros_like(erase), erase), (add, erase)):
        full = analysis.analyze_brushed(base.gray, keep, am, em, base.um_per_px,
                                        min_area=lo, max_area=float("inf"),
                                        feret_top_n=None, bar_px=base.bar_px)
        inc = analysis.analyze_brushed_incremental(base, am, em, min_area=lo,
                                                   max_area=float("inf"), feret_top_n=None)
        assert np.array_equal(full.mask_img, inc.mask_img)             # identical kept-pore pixels
        assert round(full.porosity_full, 3) == round(inc.porosity_full, 3)


def test_brushed_incremental_keeps_untouched_pore_ids():
    # Adding a pore must NOT renumber/recolour the others: an untouched pore keeps
    # its exact label id and pixel count, and the new pore gets a fresh id beyond the
    # base max (nothing is renumbered). This is the determinism fix.
    import numpy as np
    import data
    import analysis
    name = data.list_reference()[0]
    base = _base_result(name)
    add = _bg_disk(base)
    assert (add & ~(base.labels_kept > 0)).any()      # the add really is new background
    ys, xs = np.nonzero(base.labels_kept)
    py, px = int(ys[0]), int(xs[0])                   # a pixel of an existing pore
    old_id = int(base.labels_kept[py, px])
    old_area = int((base.labels_kept == old_id).sum())
    inc = analysis.analyze_brushed_incremental(base, add, np.zeros_like(add),
                                               min_area=0.0, max_area=float("inf"), feret_top_n=None)
    assert int(inc.labels_kept[py, px]) == old_id     # same id → same colour
    assert int((inc.labels_kept == old_id).sum()) == old_area
    assert int(inc.labels_kept.max()) > int(base.labels_kept.max())   # new pore = fresh id, no renumber


def test_do_delete_sel_removes_pore_immediately():
    # Clicking a pore sets selected_id; 🗑 Delete carves it (a kill) and rebuilds the table at
    # once. The id is read off the DISPLAYED (compose) result — what a real click selects.
    import data, manager
    name = data.list_reference()[0]
    args = _common_args(name)
    state = manager.new_state()
    res, _, _ = handlers._manager_recompute(state, *args, feret_top_n=0)
    pid = res.pore_rows[0]["id"]
    before = len(res.pore_rows)
    out = app.do_delete_sel(pid, state, *args)
    table, new_st = out[3], out[9]
    assert manager.has_curation(new_st)               # a kill was recorded
    assert len(table) == before - 1                   # exactly one fewer reported pore


def test_color_switch_reuses_cached_segmentation():
    # Switching pore colour (red ↔ random) must only recolour the overlay — NOT re-segment.
    # It must reuse the cached segmentation (no second cache entry) and recolour the overlay.
    import data, analysis, pipeline
    import numpy as np
    name = data.list_reference()[0]
    a = (pipeline.method_names()[3], app.PROD_STAGES, pipeline.FIXED_T_DEFAULT, pipeline.MEDIAN)
    handlers._BASE_CACHE.clear()
    red = handlers._analyze(name, None, *a, 0.1, float("inf"), True, analysis.FERET_TOP_N, "red", 500.0, pipeline.K)
    red_overlay = red.overlay.copy()
    n_pores, poro = len(red.pore_rows), red.porosity_full
    rnd = handlers._analyze(name, None, *a, 0.1, float("inf"), True, analysis.FERET_TOP_N, "random", 500.0, pipeline.K)
    assert len(handlers._BASE_CACHE) == 1                       # colour did NOT fork the cache (no re-segment)
    assert len(rnd.pore_rows) == n_pores and rnd.porosity_full == poro   # measurements untouched
    assert not np.array_equal(red_overlay, rnd.overlay)    # overlay actually recoloured


def test_twin_overlay_is_the_plain_opposite_colour_when_nothing_selected():
    # The seamless swap is client-side: every view handler renders the hidden twin via
    # _twin_overlay in the OTHER colour. With no pore selected it's the plain opposite overlay.
    import data, manager
    import numpy as np
    name = data.list_reference()[0]
    handlers._BASE_CACHE.clear()
    st = manager.new_state()
    red_args = _common_args(name)[:9] + ("red",) + _common_args(name)[10:]
    rnd_args = _common_args(name)[:9] + ("random",) + _common_args(name)[10:]
    # _recolor mutates the shared cached overlay in place, so copy each render before the next.
    rnd_ov = np.asarray(handlers._manager_recompute(st, *rnd_args, feret_top_n=0)[0].overlay).copy()
    res_red, _, _ = handlers._manager_recompute(st, *red_args, feret_top_n=0)
    red_ov = np.asarray(res_red.overlay).copy()
    twin = np.asarray(view._twin_overlay(res_red, "red")).copy()   # current=red → plain RANDOM twin
    assert np.array_equal(twin, rnd_ov)           # twin == the opposite colour (what a toggle shows)
    assert not np.array_equal(twin, red_ov)       # and not the current colour
    assert len(handlers._BASE_CACHE) == 1              # all colours share one cached segmentation


def test_twin_overlay_preserves_highlight_in_opposite_colour():
    # When a pore is selected, the twin must be the SAME pore highlighted in the OTHER colour —
    # so toggling colour keeps the selection, only the palette changes. This is rendered in the
    # SAME handler that sets selected_id, so it can never be "one selection behind".
    import data, manager, overlay
    import numpy as np
    name = data.list_reference()[0]
    handlers._BASE_CACHE.clear()
    st = manager.new_state()
    red_args = _common_args(name)[:9] + ("red",) + _common_args(name)[10:]
    rnd_args = _common_args(name)[:9] + ("random",) + _common_args(name)[10:]
    res, _, _ = handlers._manager_recompute(st, *red_args, feret_top_n=0)
    pid = int(res.pore_rows[0]["id"])
    rnd_plain = np.asarray(handlers._manager_recompute(st, *rnd_args, feret_top_n=0)[0].overlay).copy()
    _, expect = overlay.render_highlight(res.gray, res.labels_kept, pid, "random")
    twin = np.asarray(view._twin_overlay(res, "red", pid)).copy()   # current=red, pore selected
    assert np.array_equal(twin, np.asarray(expect))   # twin == that pore highlighted in RANDOM
    assert not np.array_equal(twin, rnd_plain)        # NOT the plain random overlay — highlight kept


def test_twin_overlay_falls_back_to_plain_for_a_deleted_pore():
    # If the selected pore is gone (deleted), the twin must fall back to the plain opposite
    # overlay — not a ghostly highlight of a missing id. Guards the delete→toggle case.
    import data, manager
    import numpy as np
    name = data.list_reference()[0]
    handlers._BASE_CACHE.clear()
    st = manager.new_state()
    red_args = _common_args(name)[:9] + ("red",) + _common_args(name)[10:]
    res, _, _ = handlers._manager_recompute(st, *red_args, feret_top_n=0)
    missing = max(int(r["id"]) for r in res.pore_rows) + 1000   # an id not present in the result
    twin = np.asarray(view._twin_overlay(res, "red", missing)).copy()
    plain = np.asarray(view._twin_overlay(res, "red", None)).copy()
    assert np.array_equal(twin, plain)                # absent selection → plain opposite, no highlight


def test_render_highlight_red_mode_keeps_other_pores_red():
    # Clicking a pore in RED mode must keep the OTHER pores red (not switch them to the random
    # instance colours). The selected pore is the bright-yellow highlight in both modes; only the
    # non-selected "ghost" tint follows the colour mode.
    import numpy as np
    import overlay
    gray = np.full((24, 48), 100, np.uint8)
    labels = np.zeros((24, 48), np.int32)
    labels[4:12, 4:12] = 1      # an OTHER (non-selected) pore
    labels[4:12, 30:38] = 2     # the selected pore (large enough that its interior survives the outline)
    _, hov = overlay.render_highlight(gray, labels, sel_id=2, color_mode="red")
    other = hov[4:12, 4:12]
    assert (other[..., 0] > other[..., 1]).all()   # red channel dominant over green
    assert (other[..., 0] > other[..., 2]).all()   # red channel dominant over blue
    # the selected pore's interior stays the bright-yellow highlight (R and G high, B low)
    centre = hov[7, 33]
    assert centre[0] > 150 and centre[1] > 150 and centre[2] < 100


def test_brushed_edge_pore_overrides_edge_exclusion():
    # With Exclude-on-edges ON, a pore brushed against the image FRAME must STILL appear in
    # the table (and so be selectable) — a manual brush is a user assertion that overrides the
    # edge cull. Regression for "brushed pore not counted / unselectable".
    import data, analysis, pipeline
    import numpy as np
    from scipy import ndimage as ndi
    name = data.list_reference()[0]
    # base detected WITH edge exclusion, so its frame-touching pores are dropped from the table.
    stages = app.PROD_STAGES | {"exclude_edges"}
    base = analysis.analyze(name, pipeline.method_names()[3], stages, pipeline.FIXED_T_DEFAULT,
                            pipeline.MEDIAN, color_mode="random", known_distance=500.0, k=pipeline.K)
    # brush a disk straddling row 0 at the emptiest top-edge column (so it can't merge
    # with an existing pore) → it touches the frame and would be auto-excluded as edge.
    dist = ndi.distance_transform_edt(~(base.labels_kept > 0))
    cx = int(np.argmax(dist[:15, :].min(axis=0)))      # column with the most top-edge clearance
    add = _disk(base.gray.shape, 0, cx, 10)            # centred on the top row → touches the frame
    assert add[0, :].any()                             # genuinely touches the frame edge
    res = analysis.analyze_brushed_incremental(base, add, np.zeros_like(add),
              min_area=0.0, max_area=float("inf"), feret_top_n=None, exclude_edges=True)
    brushed_id = int(res.labels_kept[0, cx])           # the pore now sitting on the frame edge
    assert brushed_id != 0                             # it survived the auto edge cull
    assert any(r["id"] == brushed_id for r in res.pore_rows)   # in the table → selectable
    assert len(res.pore_rows) == len(base.pore_rows) + 1


def _mask_to_dataurl(mask):
    """Encode a boolean mask as the white-on-transparent PNG data-URL the canvas emits
    (alpha = painted), so do_erase/do_add exercise the real decode path."""
    import base64
    import numpy as np
    import cv2
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask] = (255, 255, 255, 255)
    ok, buf = cv2.imencode(".png", rgba)
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def test_do_erase_no_paint_matches_run():
    # An empty ✓ Apply with no erase strokes must leave the table identical to a plain run,
    # and return the run-style 7 outputs plus the (unchanged) state — mirror of do_add.
    import data, manager
    name = data.list_reference()[0]
    out = handlers.do_erase("", manager.new_state(), *_common_args(name))
    base = app.run(*_common_args(name))
    assert len(out) == 10 and len(base) == 9         # outputs now 9 (scale readout + colour twin); +state
    assert len(out[3]) == len(base[3])               # same table row count
    assert out[9] == manager.new_state()             # state untouched by an empty erase


def test_do_erase_carves_a_pore_via_the_decode_path():
    # Painting an erase over a reported pore's footprint must remove that pore from the table
    # (one row shorter) and record a kill — proving the JS→bridge→decode→snapshot→recompute
    # path carves committed pores.
    import data, manager
    name = data.list_reference()[0]
    args = _common_args(name)
    state = manager.new_state()
    res, _, _ = handlers._manager_recompute(state, *args, feret_top_n=0)
    pid = res.pore_rows[0]["id"]                      # the largest reported pore
    before = len(res.pore_rows)
    erase = res.labels_kept == pid
    out = handlers.do_erase(_mask_to_dataurl(erase), state, *args)
    new_st = out[9]
    assert len(new_st["kills"]) >= 1                  # the carve was stored
    assert len(out[3]) == before - 1                 # the carved pore is gone


def test_do_delete_sel_removes_a_committed_brushed_pore():
    # Brush a new pore in matrix, then click+Delete it: the addition is dropped and the
    # table returns to the un-edited count (the brushed pore is gone), proving committed
    # brushed pores are click-deletable, not only Undo-able.
    import data, manager, analysis, pipeline
    import numpy as np
    from scipy import ndimage as ndi
    name = data.list_reference()[0]
    args = _common_args(name)
    base = _base_result(name)
    # a disk on matrix away from any pore and the frame edge → a clean new pore
    inside = np.zeros(base.gray.shape, bool); inside[30:-30, 30:-30] = True
    dist = ndi.distance_transform_edt(~(base.labels_kept > 0)); dist[~inside] = 0
    cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
    add = _disk(base.gray.shape, int(cy), int(cx), min(12, int(dist.max()) - 1))

    out_add = handlers.do_add(_mask_to_dataurl(add), manager.new_state(), *args)
    st = out_add[9]
    assert len(st["pinned"]) == 1                     # the brushed pore is now a pin
    base_table = app.run(*args)[3]
    # recompute to find the brushed pore's combined id, then delete it by that id
    res, _, _ = handlers._manager_recompute(st, *args, feret_top_n=0)
    new_id = max(r["id"] for r in res.pore_rows)
    out = app.do_delete_sel(new_id, st, *args)
    new_st = out[9]
    assert new_st["pinned"] == []                     # the pin was dropped
    assert len(out[3]) == len(base_table)             # back to the un-edited table


def test_table_default_order_is_permanent_number():
    # Default view is in permanent-number (detection) order; the "#" column ascends 1..N.
    import data
    name = data.list_reference()[0]
    res = _base_result(name)
    nums = [r[0] for r in view._table(res, "µm")]             # no sort_by → the default
    assert nums == sorted(p["pore_no"] for p in res.pore_rows)


def test_table_sort_by_area_smallest_first():
    import data
    name = data.list_reference()[0]
    res = _base_result(name)
    areas = [r[1] for r in view._table(res, "µm", view.SORT_BY_AREA_ASC)]
    assert areas == sorted(areas)                            # smallest area first


def test_table_first_column_is_permanent_number_not_rank():
    # The leading "#" column shows each pore's permanent detection number (pore_no),
    # NOT the area-rank — so it never changes when the table is re-sorted.
    import data
    name = data.list_reference()[0]
    res = _base_result(name)
    rows = view._table(res, "µm", view.SORT_BY_NUMBER)
    nums = [r[0] for r in rows]
    assert nums == sorted(p["pore_no"] for p in res.pore_rows)        # full permanent set, ascending


def test_table_sort_by_area_orders_largest_first_keeping_numbers():
    import data
    name = data.list_reference()[0]
    res = _base_result(name)
    rows = view._table(res, "µm", view.SORT_BY_AREA)
    areas = [r[1] for r in rows]
    assert areas == sorted(areas, reverse=True)                       # largest area first
    # the permanent numbers are all still present, just not in order under an area sort
    assert sorted(r[0] for r in rows) == sorted(p["pore_no"] for p in res.pore_rows)


def test_table_multiplier_scales_every_measurement_uniformly():
    # The display multiplier is a plain factor: every measurement (Area included) is ×m.
    # The permanent number and row order are untouched; the angle is not a measurement.
    import data
    name = data.list_reference()[0]
    res = _base_result(name)
    base = view._table(res, "µm", view.SORT_BY_AREA, 1.0)
    x10 = view._table(res, "µm", view.SORT_BY_AREA, 10.0)
    assert len(base) == len(x10)
    for b, s in zip(base, x10):
        assert s[0] == b[0]                              # # (permanent number) unchanged
        assert abs(s[1] - b[1] * 10) < 0.02            # Area ×m (plain factor, NOT squared)
        assert abs(s[2] - b[2] * 10) < 0.02            # Diameter ×m
        if b[3] is not None:                             # a row that has Feret measured
            assert abs(s[3] - b[3] * 10) < 0.02        # Feret ×m
            assert s[6] == b[6]                          # FeretAngle is an angle → unchanged


def test_pore_line_uses_multiplier():
    import re, data
    name = data.list_reference()[0]
    res = _base_result(name)
    row = max(res.pore_rows, key=lambda r: r["area_um2"])
    a1 = float(re.search(r"Area ([\d.]+)", view._pore_line(res, row, row["id"], "P", "µm", 1.0)).group(1))
    a10 = float(re.search(r"Area ([\d.]+)", view._pore_line(res, row, row["id"], "P", "µm", 10.0)).group(1))
    assert abs(a10 - a1 * 10) < 0.1                      # Area scales ×m in the status line too


def test_export_csv_respects_sort_order_and_multiplier():
    # The CSV mirrors the table: same active sort order AND same multiplier applied.
    import csv as _csv, data
    name = data.list_reference()[0]
    args = _common_args(name)

    def read(path):
        with open(path) as fh:
            rows = list(_csv.reader(fh))
        h = rows.index([""] + view.TABLE_HEADERS)
        return [r for r in rows[h + 1:] if r]

    by_area = read(app.export_csv(*args, "Zeolite", None, None, view.SORT_BY_AREA, 1.0))
    areas = [float(r[1]) for r in by_area]
    assert areas == sorted(areas, reverse=True)          # CSV honours the active sort
    x10 = read(app.export_csv(*args, "Zeolite", None, None, view.SORT_BY_AREA, 10.0))
    assert abs(float(x10[0][1]) - float(by_area[0][1]) * 10) < 0.02    # Area ×m (plain factor)
    assert abs(float(x10[0][2]) - float(by_area[0][2]) * 10) < 0.02    # Diameter ×m


def test_highlight_jump_targets_pore_by_permanent_number():
    # The table-scroll signal must identify the row by the pore's PERMANENT number, not by its
    # position — otherwise re-sorting tints the wrong row. jump = "pos|total|pore_no".
    import data, manager
    name = data.list_reference()[0]
    res = _base_result(name)
    expected_no = view._ordered_rows(res.pore_rows, view.SORT_BY_AREA)[0]["pore_no"]

    class Evt:
        index = 0                                    # click the first (largest) row

    out = app.highlight(manager.new_state(), *_common_args(name), "Zeolite",
                        view.SORT_BY_AREA, 1.0, evt=Evt())
    parts = out[2].split("|")                        # the jump string
    assert len(parts) == 3
    assert int(parts[0]) == 0                         # display row position
    assert int(parts[2]) == expected_no              # tint target = that pore's permanent #


def test_pore_line_uses_permanent_number():
    import data
    name = data.list_reference()[0]
    res = _base_result(name)
    row = res.pore_rows[0]
    line = view._pore_line(res, row, row["id"], "Selected pore →", "µm")
    assert f"# {row['pore_no']}" in line


def test_do_sort_reorders_table_without_resegmenting():
    import data, manager
    name = data.list_reference()[0]
    by_num = app.do_sort(view.SORT_BY_NUMBER, None, manager.new_state(), *_common_args(name))[0]
    by_area = app.do_sort(view.SORT_BY_AREA, None, manager.new_state(), *_common_args(name))[0]
    assert [r[0] for r in by_num] == sorted(r[0] for r in by_num)     # by-number ascends
    assert [r[1] for r in by_area] == sorted((r[1] for r in by_area), reverse=True)


def test_export_csv_first_column_is_permanent_number():
    import csv as _csv, data
    name = data.list_reference()[0]
    path = app.export_csv(*_common_args(name))
    with open(path) as fh:
        rows = list(_csv.reader(fh))
    hdr = rows.index([""] + view.TABLE_HEADERS)                        # the ImageJ header row
    nums = [int(r[0]) for r in rows[hdr + 1:] if r]
    assert nums == list(range(1, len(nums) + 1))                      # ordered by permanent number


def test_analyze_scalebar_mode_selects_detector():
    import data
    import analysis
    import pipeline
    name = data.list_reference()[0]
    a = (name, None, pipeline.method_names()[3], app.PROD_STAGES,
         pipeline.FIXED_T_DEFAULT, pipeline.MEDIAN, 0.1, float("inf"),
         True, analysis.FERET_TOP_N, "red", 500.0, pipeline.K)
    zeo = handlers._analyze(*a, "Zeolite")
    oth = handlers._analyze(*a, "Other material")
    # Different detector => different (or absent) bar measurement; must not be silently identical.
    assert zeo.bar_px != oth.bar_px or zeo.um_per_px != oth.um_per_px


def test_export_csv_includes_resolution_metadata():
    import csv as _csv, data
    name = data.list_reference()[0]
    args = _common_args(name)                       # 11 trailing args
    path = app.export_csv(*args, "Zeolite", 2560, 2048)
    with open(path) as fh:
        rows = list(_csv.reader(fh))
    assert rows[0] == ["Image width (px)", "Image height (px)"]
    assert rows[1] == ["2560", "2048"]
    assert rows[2] == []                            # blank separator line
    assert rows[3] == [""] + view.TABLE_HEADERS      # existing ImageJ header follows


def test_export_csv_blank_resolution_does_not_crash():
    import csv as _csv, data
    name = data.list_reference()[0]
    args = _common_args(name)
    path = app.export_csv(*args, "Zeolite", None, None)
    with open(path) as fh:
        rows = list(_csv.reader(fh))
    assert rows[0] == ["Image width (px)", "Image height (px)"]
    assert rows[1] == ["", ""]                      # blank cells, no crash


def test_build_has_resolution_fields():
    demo = app.build()
    labels = {str(getattr(b, "label", "")) for b in demo.blocks.values()}
    assert "Image width (px)" in labels
    assert "Image height (px)" in labels


from app import _size_filter_label


def test_size_filter_label_pixel_units():
    assert _size_filter_label(True, "µm") == "Pore size filter (px²)"


def test_size_filter_label_calibrated_unit():
    assert _size_filter_label(False, "µm") == "Pore size filter (µm²)"
    assert _size_filter_label(False, "nm") == "Pore size filter (nm²)"


from view import _scale_readout


class _FakeRes:
    def __init__(self, um_per_px, bar_px):
        self.um_per_px = um_per_px
        self.bar_px = bar_px


def test_scale_readout_calibrated():
    s = _scale_readout(_FakeRes(0.25, 400), "µm")
    assert s == "**Scale:** 4.00 pixels/µm  (0.25 µm/px) · bar 400 px"


def test_scale_readout_uncalibrated():
    s = _scale_readout(_FakeRes(None, None), "µm")
    assert s == "**Scale:** uncalibrated — set Known Distance + Unit, then Update"


def test_apply_scale_sets_fields_and_hides_card():
    # Apply writes the entered Known Distance raw, normalises the unit ('um' -> 'µm'),
    # and hides the scale card.
    known_u, unit_u, card_u = app._apply_scale(250, "um")
    assert known_u["value"] == 250
    assert unit_u["value"] == "µm"
    assert card_u["visible"] is False


def test_show_and_hide_scale_dialog_toggle_visibility():
    assert app._show_scale_dialog()["visible"] is True
    assert app._hide_scale_dialog()["visible"] is False


def test_histogram_accepts_custom_labels():
    img = view._histogram([0.01, 0.03, 0.05], "", xlabel="X custom", ylabel="Y custom")
    assert img is not None and img.ndim == 3        # renders without error using custom labels


def test_update_hist_returns_hist_and_cleared_note():
    out = app.update_hist(app.HIST_PLAIN, app.manager.new_state(), "", None, "Otsu",
                          [], 0, 0, 0, "", False, "Random", 0.0, "µm", "Zeolite", 1.0,
                          0.0, 0.1, 0.02, 0.0, 5.0, 1.0, True,
                          "X custom", "Y custom")
    assert isinstance(out, tuple) and len(out) == 2 and out[1] == ""


def test_mult_note_only_for_nondefault_multiplier():
    assert view._mult_note(1.0) == ""
    note = view._mult_note(1000.0)
    assert note and "multiplier" in note.lower() and "1000" in note


def test_autofill_axes_includes_x_label_default():
    import data
    import pipeline
    name = data.list_reference()[0]
    method = pipeline.method_names()[4]                   # the CURRENT pore method
    out = app.autofill_axes(app.manager.new_state(), name, None, method,
                            list(app.PROD_STAGES), 0, 0, 0.3, "0.10-Infinity", False,
                            "Random", 500.0, "µm", "Zeolite", 1.0)
    assert len(out) == 7
    assert "equivalent diameter (" in out[6]["value"]    # X-label default carries a unit


# ---- no detection control locks; a re-tune preserves curation, reset clears it ----
def test_retune_preserves_curation():
    # Changing a detection control rebuilds the view but keeps the pinned/killed working set.
    import data, manager, analysis, numpy as np
    from scipy import ndimage as ndi
    name = data.list_reference()[0]
    args = _common_args(name)
    base = handlers._analyze(name, None, args[2], app.PROD_STAGES, args[4], args[5],
                        0.10, math.inf, True, analysis.FERET_TOP_N, "random",
                        view._known_distance(args[10]), args[6])
    keep = base.labels_kept > 0
    dist = ndi.distance_transform_edt(~keep)
    cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
    add = (np.add.outer((np.arange(base.gray.shape[0]) - cy) ** 2,
                        (np.arange(base.gray.shape[1]) - cx) ** 2) <= 25)
    pins, _, _ = analysis.snapshot_touched(base, [], [], add, np.zeros_like(add))
    state = manager.add_pins(manager.new_state(), pins)
    out = app.do_retune(state, *_common_args(name))   # a detection-control rebuild
    assert manager.has_curation(state)                # curation NOT wiped
    assert len(out) == 9                              # run-style outputs, no state output


def test_reset_edits_clears_curation():
    import manager
    import numpy as np
    s = manager.add_kill(manager.new_state(), np.ones((5, 5), bool))
    cleared, sel = app._reset_edits_state(s)
    assert not manager.has_curation(cleared) and sel is None


# ---- undo / delete buttons are gated: live only when there's something to act on ----
# ↩ Undo last edit must be dead until the working set holds an edit; 🗑 Delete selected
# pore must be dead until a pore is actually selected (both start disabled).
def test_undo_button_dead_with_no_edits():
    import manager
    assert app._edit_enabled(manager.new_state())["interactive"] is False


def test_undo_button_live_once_an_edit_exists():
    import manager
    import numpy as np
    st_pin = manager.new_state()
    manager.add_pins(st_pin, [{"crop": np.ones((2, 2), bool), "y0": 0, "x0": 0, "area_px": 4,
                               "feret_px": None, "minferet_px": None, "feret_angle": None,
                               "feret_x": None, "feret_y": None, "pore_no": 1}])
    st_kill = manager.add_kill(manager.new_state(), np.ones((3, 3), bool))
    assert app._edit_enabled(st_pin)["interactive"] is True
    assert app._edit_enabled(st_kill)["interactive"] is True


def test_delete_button_dead_with_no_selection():
    assert app._selection_enabled(None)["interactive"] is False


def test_delete_button_live_when_a_pore_is_selected():
    assert app._selection_enabled(5)["interactive"] is True


# ---- pore-colour toggle keeps the slider in sync (the result_view swap is client-side) ----
def test_recolor_slider_recolours_the_pores_overlay():
    import data, manager
    import numpy as np
    name = data.list_reference()[0]
    args = _common_args(name)                     # 12 trailing args; colour at index 9
    red = app.recolor_slider(manager.new_state(), *(args[:9] + ("red",) + args[10:]))
    red_ov = np.asarray(red[1]).copy()            # _recolor mutates in place → copy before next call
    rnd = app.recolor_slider(manager.new_state(), *(args[:9] + ("random",) + args[10:]))
    rnd_ov = np.asarray(rnd[1]).copy()
    assert red_ov.shape == rnd_ov.shape
    assert not np.array_equal(red_ov, rnd_ov)     # the slider's pores overlay follows the colour choice


def test_recolor_slider_no_image_is_noop():
    import manager
    out = app.recolor_slider(manager.new_state(), "", None, "Otsu", [], 0, 0, 0, "", False,
                             "red", 0.0, "µm")
    assert out is not None                         # gr.update() no-op, never raises


# ---- per-image toolbar buttons: fullscreen / download where the user expects them ----
def _blocks_by_label_prefix(demo, prefix):
    return [b for b in demo.blocks.values()
            if isinstance(getattr(b, "label", None), str) and b.label.startswith(prefix)
            and hasattr(b, "buttons")]


def test_slider_uses_a_custom_fullscreen_button():
    # Gradio's native ImageSlider "fullscreen" button is broken in this build
    # (TypeError: e.onclick is not a function), so it's replaced by a custom gr.Button wired
    # to the browser Fullscreen API.
    import gradio as gr
    with gr.Blocks() as demo:
        app.build_into(demo)
    sliders = _blocks_by_label_prefix(demo, "original ↔ pores")
    assert sliders
    btns = sliders[0].buttons
    assert "fullscreen" not in btns                      # not the broken native button
    assert any(isinstance(b, gr.Button) for b in btns)   # a working custom one instead


def test_mask_view_has_a_download_button():
    import gradio as gr
    with gr.Blocks() as demo:
        app.build_into(demo)
    masks = _blocks_by_label_prefix(demo, "pore mask")
    assert masks and "download" in masks[0].buttons


def test_upload_image_drops_the_broken_fullscreen_button():
    # Gradio's FullscreenButton throws on the editable upload Image
    # ("e.onclick is not a function"), and a custom toolbar Button doesn't render for an
    # editable Image, so the dead button is simply removed (buttons=[]).
    import gradio as gr
    with gr.Blocks() as demo:
        app.build_into(demo)
    uploads = _blocks_by_label_prefix(demo, "Upload an SEM")
    assert uploads and uploads[0].buttons == []


def test_status_shows_pinned_count():
    import analysis, data, pipeline
    name = data.list_reference()[0]
    res = analysis.analyze(name, pipeline.method_names()[3], app.PROD_STAGES,
                           pipeline.FIXED_T_DEFAULT, pipeline.MEDIAN, color_mode="random",
                           known_distance=500.0, k=pipeline.K)
    assert "(4 pinned)" in view._status(res, "um", n_pinned=4)
    assert "pinned" not in view._status(res, "um", n_pinned=0)


def test_preview_run_sets_images_and_leaves_table_unchanged():
    import numpy as np
    import gradio as gr
    import app, data, pipeline
    name = data.list_reference()[0]
    method = pipeline.method_names()[4]
    enabled = [s for s in pipeline.STAGE_ORDER if s != "despeckle"]
    out = app.preview_run(name, None, method, enabled, pipeline.FIXED_T_DEFAULT,
                          pipeline.MEDIAN, 0.30, "0.10-Infinity", True, "random", 500.0, "µm")
    assert len(out) == 9
    result_view, slider, status, table, hist, mask_view, jump, scale_readout, result_alt = out
    # image outputs are real arrays
    assert isinstance(result_view, np.ndarray) and result_view.ndim == 3
    assert isinstance(mask_view, np.ndarray)
    assert isinstance(slider, tuple) and len(slider) == 2     # (original, overlay) wipe pair
    # the expensive outputs are left untouched (gr.update() with no change)
    for unchanged in (status, table, hist, jump, scale_readout, result_alt):
        assert unchanged == gr.update()


def test_preview_run_no_image_is_safe():
    import gradio as gr
    import app, pipeline
    out = app.preview_run("", None, pipeline.method_names()[4], [], pipeline.FIXED_T_DEFAULT,
                          pipeline.MEDIAN, 0.30, "0.10-Infinity", True, "random", 500.0, "µm")
    assert len(out) == 9
    assert all(o == gr.update() for o in out)                 # nothing to preview


def test_build_succeeds_with_preview_bindings():
    # The Blocks graph must build without error after rewiring the slider events
    # (catches a bad outputs/inputs arity or a missing handler reference).
    import app
    demo = app.build()
    assert demo is not None


def test_pore_selection_handlers_have_no_spinner():
    # Selecting/inspecting a pore (click the overlay, the mask, or a table row) must not
    # flash a full-screen loading spinner — it should feel as smooth as the slider preview.
    # Regression guard for the "it loads when I select a pore" report.
    import app
    demo = app.build()
    def fname(f):
        return getattr(f, "name", None) or getattr(getattr(f, "fn", None), "__name__", "")
    sel = [f for f in demo.fns.values() if fname(f) in ("pick", "highlight")]
    assert sel, "expected pick/highlight selection handlers to exist"
    offenders = [(fname(f), f.show_progress) for f in sel if f.show_progress != "hidden"]
    assert not offenders, f"selection handlers still flash a spinner: {offenders}"


def test_enter_commits_slider_number_box():
    # Pressing Enter in the K/Median number box must apply the value. Gradio's Slider only
    # commits its number box on blur, not Enter, so we inject JS that blurs on Enter (which
    # triggers the existing release -> preview_run/run chain). Guards that wiring exists.
    import app
    js = app.ENTER_COMMIT_JS
    assert "Enter" in js, "must handle the Enter key"
    assert "blur" in js, "Enter must blur the field to trigger Gradio's commit"
    assert "number input for" in js, "must target the slider number boxes (K / Median)"


def test_pan_key_state_recovers_on_focus_loss():
    # Space-hold arms panning; the keyup that disarms it is delivered to `window`. If the window
    # loses focus mid-pan (alt-tab, a native drag, devtools, dragging the cursor out of the
    # window) that keyup is lost and pan mode sticks "on" forever. Guard that the tools JS
    # also clears the pan/key state on focus loss so a stuck Space self-heals.
    import app
    js = app.TOOLS_JS
    assert "blur" in js, "must reset pan state when the window loses focus"
    assert "visibilitychange" in js, "must reset pan state when the tab is hidden"


def test_pan_release_survives_canvas_stopprop():
    # In Brush/Erase/Crop the canvas stops mouseup from bubbling (so a stroke doesn't also pick
    # a pore). Pan state (ed.panning) is cleared by the window mouseup handler — which therefore
    # MUST run in the capture phase, or a Space-drag pan with the brush tool strands
    # ed.panning=true and the view stays stuck panning after Space is released.
    import re
    import app
    m = re.search(r"addEventListener\(\s*'mouseup'.*?ed\.panning = false.*?,\s*true\s*\)",
                  app.TOOLS_JS, re.S)
    assert m, "window 'mouseup' that clears pan state must be capture-phase (canvas stops bubbling)"


def test_median_slider_steps_by_one():
    # The Smoothing (median) slider should move by 1, not 2. (medianBlur still needs an odd
    # kernel — pipeline.segment rounds an even value up to the next odd — but the control
    # itself increments by one.)
    import app
    demo = app.build()
    sliders = [b for b in demo.blocks.values()
               if getattr(b, "label", None) == "Smoothing window (px)"]
    assert sliders, "expected the Smoothing window slider"
    assert sliders[0].step == 1, f"median slider step is {sliders[0].step}, want 1"
