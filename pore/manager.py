"""Manual-edit working set: resolved snapshots, Gradio-free.

Curation is stored as two lists of pixel footprints over the segmentation frame:
    - pinned: pixels asserted to BE a pore, frozen with their pixel-measures + permanent
      number. analysis.compose lays these back verbatim on every re-detect (carved out of
      the fresh base), so a curated pore never moves when a slider changes.
    - kills:  pixels asserted to be NOT a pore (a deleted pore, or the carved-away part of
      an erase). compose subtracts these from the base before re-labeling, so a re-detect
      can't resurrect them.

State shape:
    {"pinned": [ {"crop": bool ndarray, "y0": int, "x0": int, "area_px": int,
                  "feret_px": float|None, "minferet_px": float|None, "feret_angle": float|None,
                  "feret_x": int|None, "feret_y": int|None, "pore_no": int, "seq": int} ],
     "kills":  [ {"crop": bool ndarray, "y0": int, "x0": int, "seq": int} ],
     "_seq":   int}      # monotonic stamp giving pins/kills a single undo order
"""
import numpy as np


def new_state():
    return {"pinned": [], "kills": [], "_seq": 0}


def _union(entries, shape):
    mask = np.zeros(shape, bool)
    for entry in entries:
        crop = entry["crop"]
        mask[entry["y0"]:entry["y0"] + crop.shape[0], entry["x0"]:entry["x0"] + crop.shape[1]] |= crop
    return mask


def pinned_mask(state, shape):
    return _union(state["pinned"], shape)


def kill_mask(state, shape):
    return _union(state["kills"], shape)


def has_curation(state):
    return bool(state["pinned"] or state["kills"])


def add_pins(state, pins):
    """Append resolved pin entries (each missing only `seq`), stamping a monotonic seq."""
    for pin in pins:
        pin = dict(pin)
        pin["seq"] = state["_seq"]
        state["_seq"] += 1
        state["pinned"].append(pin)
    return state


def add_kill(state, mask):
    """Store one kill entry per connected component of `mask`, seq-stamped."""
    if not mask.any():
        return state
    from scipy import ndimage as ndi
    labels, count = ndi.label(mask)
    for i in range(1, count + 1):
        comp = labels == i
        ys, xs = np.where(comp)
        if ys.size == 0:
            continue
        y0, x0, y1, x1 = int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1
        state["kills"].append({"crop": comp[y0:y1, x0:x1].copy(), "y0": y0, "x0": x0,
                               "seq": state["_seq"]})
        state["_seq"] += 1
    return state


def remove_pins_overlapping(state, mask):
    """Drop pins whose footprint intersects `mask` (e.g. a region being re-snapshotted)."""
    kept = []
    for entry in state["pinned"]:
        crop = entry["crop"]
        sub = mask[entry["y0"]:entry["y0"] + crop.shape[0], entry["x0"]:entry["x0"] + crop.shape[1]]
        if (sub & crop).any():
            continue
        kept.append(entry)
    state["pinned"] = kept
    return state


def undo_last(state):
    """Pop the single most-recent pin or kill (whichever was stamped last)."""
    candidates = [(entries[-1]["seq"], entries)
                  for entries in (state["pinned"], state["kills"]) if entries]
    if candidates:
        _, newest = max(candidates, key=lambda candidate: candidate[0])
        newest.pop()
    return state
