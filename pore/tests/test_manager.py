import numpy as np
import manager


def _disk(shape, cy, cx, r):
    ys, xs = np.ogrid[: shape[0], : shape[1]]
    return (ys - cy) ** 2 + (xs - cx) ** 2 <= r * r


def _pin(shape, cy, cx, r, no):
    crop_full = _disk(shape, cy, cx, r)
    ys, xs = np.where(crop_full)
    y0, x0, y1, x1 = ys.min(), xs.min(), ys.max() + 1, xs.max() + 1
    return {"crop": crop_full[y0:y1, x0:x1].copy(), "y0": int(y0), "x0": int(x0),
            "area_px": int(crop_full.sum()), "feret_px": None, "minferet_px": None,
            "feret_angle": None, "feret_x": None, "feret_y": None, "pore_no": no}


def test_new_state_is_empty():
    s = manager.new_state()
    assert s == {"pinned": [], "kills": [], "_seq": 0}
    assert not manager.has_curation(s)


def test_add_pins_reconstructs_full_mask():
    shape = (40, 40)
    s = manager.new_state()
    manager.add_pins(s, [_pin(shape, 10, 10, 4, 1)])
    m = manager.pinned_mask(s, shape)
    assert m[10, 10] and m.sum() == s["pinned"][0]["area_px"]
    assert manager.has_curation(s)


def test_add_kill_unions_components():
    shape = (40, 40)
    s = manager.new_state()
    mask = _disk(shape, 5, 5, 3) | _disk(shape, 30, 30, 3)
    manager.add_kill(s, mask)
    assert len(s["kills"]) == 2                      # two disjoint components
    assert (manager.kill_mask(s, shape) == mask).all()


def test_remove_pins_overlapping_drops_only_intersecting():
    shape = (60, 60)
    s = manager.new_state()
    manager.add_pins(s, [_pin(shape, 10, 10, 4, 1), _pin(shape, 50, 50, 4, 2)])
    manager.remove_pins_overlapping(s, _disk(shape, 10, 10, 6))
    assert [p["pore_no"] for p in s["pinned"]] == [2]


def test_undo_last_pops_newest_across_pins_and_kills():
    shape = (40, 40)
    s = manager.new_state()
    manager.add_pins(s, [_pin(shape, 10, 10, 4, 1)])   # seq 0
    manager.add_kill(s, _disk(shape, 30, 30, 3))        # seq 1 (newest)
    manager.undo_last(s)
    assert s["kills"] == [] and len(s["pinned"]) == 1   # kill removed
    manager.undo_last(s)
    assert s["pinned"] == []                             # pin removed
