import numpy as np
import software.particle.measure          # noqa: F401 — its import shim puts pore's `core` on sys.path
from software.particle import handlers
from core import histogram


def test_updated_manual_ids_protects_new_and_prunes_dead():
    old = np.zeros((10, 10), np.int32); old[1:3, 1:3] = 1
    new = old.copy(); new[5:7, 5:7] = 2                       # added grain id2
    keep = handlers._updated_manual_ids(old, new, prev_manual={1})
    assert keep == {1, 2}                                     # prev (alive) + newly touched
    new2 = new.copy(); new2[new2 == 1] = 0                    # delete id1
    keep2 = handlers._updated_manual_ids(new, new2, prev_manual=keep)
    assert keep2 == {2}                                       # dead id1 pruned


def test_measure_and_render_keeps_protected_small_grain(tmp_path):
    rgb = np.zeros((40, 40, 3), np.uint8)
    labels = np.zeros((40, 40), np.int32)
    labels[10:15, 10:15] = 1                                  # 25 px (above floor)
    labels[30:33, 30:33] = 2                                  # 9 px (below floor)
    out = handlers._measure_and_render(rgb, labels, 1.0, False, str(tmp_path / "x.png"),
                                       "10-Infinity", histogram.HIST_PLAIN, keep_ids={2})
    state = out[7]
    assert len(state["rows"]) == 2                            # id2 survived because protected
    assert set(state["manual_ids"]) == {2}


def test_measure_and_render_without_keep_ids_drops_small(tmp_path):
    rgb = np.zeros((40, 40, 3), np.uint8)
    labels = np.zeros((40, 40), np.int32)
    labels[10:15, 10:15] = 1
    labels[30:33, 30:33] = 2
    out = handlers._measure_and_render(rgb, labels, 1.0, False, str(tmp_path / "x.png"),
                                       "10-Infinity", histogram.HIST_PLAIN)
    assert len(out[7]["rows"]) == 1                           # id2 dropped (no protection)
    assert out[7]["manual_ids"] == []


import base64, io
from PIL import Image


def _layer_url(shape, ys, xs):
    h, w = shape
    arr = np.zeros((h, w, 4), np.uint8)
    arr[ys, xs, 3] = 255
    buf = io.BytesIO(); Image.fromarray(arr, "RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_apply_edits_handler_adds_small_grain_protected(tmp_path):
    rgb = np.zeros((40, 40, 3), np.uint8)
    labels = np.zeros((40, 40), np.int32)
    labels[5:20, 5:20] = 1                                   # one existing grain
    state = {"labels": labels, "out_label": labels.copy(), "rgb": rgb, "upp": 1.0,
             "calibrated": False, "img_path": str(tmp_path / "x.png"), "manual_ids": [],
             "undo": []}
    add_url = _layer_url((40, 40), slice(30, 33), slice(30, 33))   # 9 px brushed grain (< floor)
    out = handlers._apply_edits(add_url, "", state, "10-Infinity", histogram.HIST_PLAIN)
    new_state = out[7]
    # the tiny brushed grain is present despite size_lo=10, because it's protected
    assert len(new_state["rows"]) == 2
    assert len(new_state["manual_ids"]) >= 1


def test_full_frame_preserves_full_frame_edit(tmp_path):
    rgb = np.zeros((40, 40, 3), np.uint8)
    labels = np.zeros((40, 40), np.int32); labels[5:20, 5:20] = 1
    state = {"labels": labels, "out_label": labels.copy(), "rgb": rgb, "upp": 1.0,
             "calibrated": False, "img_path": str(tmp_path / "x.png"), "manual_ids": [],
             "undo": [], "cropped": False, "orig_rgb": rgb, "orig_labels": labels,
             "orig_manual_ids": []}
    add_url = _layer_url((40, 40), slice(28, 36), slice(28, 36))   # new grain on the full frame
    edited = handlers._apply_edits(add_url, "", state, "10-Infinity", histogram.HIST_PLAIN)
    edited_state = edited[7]
    grains_after_edit = len(edited_state["rows"])
    # Now hit "Full frame" — the added grain must still be there
    reset = handlers._on_crop_reset(edited_state, "10-Infinity", histogram.HIST_PLAIN)
    assert len(reset[7]["rows"]) == grains_after_edit             # edit survived Full frame
