import base64
import io

import numpy as np
from PIL import Image

from software.particle import app
from software.particle import view, handlers


def _data_url_left_half_painted(w, h):
    """A w×h RGBA canvas: left half fully painted (alpha=255), right half transparent."""
    arr = np.zeros((h, w, 4), np.uint8)
    arr[:, : w // 2, 3] = 255
    buf = io.BytesIO()
    Image.fromarray(arr, "RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_decode_brush_mask_keeps_sharp_boundary_on_downscale():
    # Canvas 100 wide, decode to 20 wide (5x downscale). Nearest keeps a crisp 10/10 split;
    # interpolation would bleed alpha past the midpoint.
    url = _data_url_left_half_painted(100, 40)
    mask = view._decode_brush_mask(url, (8, 20))      # shape is (H, W)
    assert mask[:, :10].all()                         # left half painted
    assert not mask[:, 10:].any()                     # right half clean — no bleed


def test_parse_crop_box_ok():
    # "x0,y0,x1,y1" on a 100x200 (H,W) image -> (y0,y1,x0,x1)
    assert view._parse_crop_box("10,20,60,80", (100, 200)) == (20, 80, 10, 60)


def test_parse_crop_box_clamps_and_orders():
    assert view._parse_crop_box("-5,5,9999,40", (100, 200)) == (5, 40, 0, 200)


def test_parse_crop_box_rejects_tiny():
    assert view._parse_crop_box("10,10,15,15", (100, 200)) is None     # <8px side
    assert view._parse_crop_box("garbage", (100, 200)) is None


def _png_data_url(arr_bool):
    rgba = np.zeros((*arr_bool.shape, 4), np.uint8)
    rgba[arr_bool] = (0, 255, 0, 255)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_decode_brush_mask_roundtrip():
    m = np.zeros((40, 50), bool)
    m[10:20, 15:30] = True
    out = view._decode_brush_mask(_png_data_url(m), (40, 50))
    assert out.dtype == bool and out.shape == (40, 50)
    assert out[12, 20] and not out[0, 0]


def test_decode_brush_mask_blank():
    assert not view._decode_brush_mask("", (40, 50)).any()


def test_initial_labels_manual_is_empty():
    rgb = np.zeros((30, 40, 3), np.uint8)
    lab = handlers._initial_labels(rgb, "x.png", manual=True)
    assert lab.shape == (30, 40) and lab.dtype == np.int32 and lab.max() == 0


def _state_with_one_particle():
    rgb = np.zeros((100, 100, 3), np.uint8)
    labels = np.zeros((100, 100), np.int32)
    labels[10:20, 10:20] = 1                          # one existing particle, away from edges
    out = handlers._measure_and_render(rgb, labels, 1.0, False, "img.png", "", app.histogram.HIST_PLAIN)
    return out[7], out[2]                              # state dict, table


def test_brush_add_updates_table_and_highlights_new_particle():
    # Adding a particle must (1) update the results table and (2) highlight + scroll to the new
    # particle. The table is area-sorted over ~N rows, so without the highlight the user can't
    # see that anything changed — which reads as "add doesn't update the table". Regression for
    # the Add/brush paths returning selected_id=None and no jump.
    state, table0 = _state_with_one_particle()
    assert len(table0) == 1
    m = np.zeros((100, 100), bool)
    m[40:70, 40:70] = True                            # a larger second particle, away from edges
    out = app._apply_edits(_png_data_url(m), "", state, "", app.histogram.HIST_PLAIN)
    table, jump, selected_id = out[2], out[8], out[9]
    assert len(table) == 2                            # table updated: now two particles
    assert selected_id is not None                   # the new particle is selected/highlighted
    assert isinstance(jump, str) and "|" in jump      # and its row is scrolled into view


def test_brush_extend_overlapping_is_accepted_not_reverted():
    state, _ = _state_with_one_particle()             # particle at labels[10:20,10:20] = 100 px
    m = np.zeros((100, 100), bool); m[10:20, 10:40] = True   # overlaps it AND extends into open
    out = app._apply_edits(_png_data_url(m), "", state, "", app.histogram.HIST_PLAIN)
    new_state = out[7]
    area = int((np.asarray(new_state["out_label"]) > 0).sum())
    assert area == 300                                # extended 100 -> 300, NOT reverted to 100
    assert int(np.asarray(new_state["out_label"]).max()) == 1   # still a single particle


def test_erase_commit_splits_a_particle():
    rgb = np.zeros((100, 100, 3), np.uint8)
    labels = np.zeros((100, 100), np.int32); labels[40:60, 20:80] = 1
    state = handlers._measure_and_render(rgb, labels, 1.0, False, "img.png", "", app.histogram.HIST_PLAIN)[7]
    m = np.zeros((100, 100), bool); m[40:60, 49:51] = True
    out = app._apply_edits("", _png_data_url(m), state, "", app.histogram.HIST_PLAIN)
    assert len(out[2]) == 2
