"""Pure label-array edits for manual correction.

Every function returns a NEW int32 label array plus (ok, message); none mutate
their input. The app wires these to the tool toggle and re-runs measure_labels()
after each edit, so the table / histogram / overlay stay in sync with the masks.

`labels` is the RAW segmentation (int32, 0=background, 1..N per particle).
`out_label` is the RENUMBERED reported set (what measure_labels emitted); removals
map a clicked/selected reported id back to its pixels and clear them in `labels`.
"""
import numpy as np
from scipy import ndimage as ndi

def add_mask(labels, sub_bbox):
    """Commit a compact (y0, x0, sub-bool) mask. Union into the grains it touches:
    none -> a new particle; one -> extend it; several -> merge them into one
    (the lowest id). Fully inside a grain is a silent no-op (labels unchanged)."""
    labels = np.asarray(labels)
    y0, x0, sub = sub_bbox
    sub = np.asarray(sub, bool)
    if sub.sum() == 0:
        return labels.copy(), False, "Add: nothing to add."
    h, w = sub.shape
    out = labels.copy()
    ids = sorted(int(v) for v in np.unique(out[y0:y0 + h, x0:x0 + w][sub]) if v > 0)
    if not ids:
        target = int(out.max()) + 1
        msg = f"Added particle {target}."
    else:
        target = ids[0]
        for other in ids[1:]:
            out[out == other] = target                 # merge whole grains into target
        msg = (f"Extended particle {target}." if len(ids) == 1
               else f"Merged {len(ids)} particles into {target}.")
    out[y0:y0 + h, x0:x0 + w][sub] = target
    return out, True, msg


def remove_at(labels, out_label, x, y):
    """Delete the reported particle under (x, y). Background click → no-op."""
    labels, out_label = np.asarray(labels), np.asarray(out_label)
    h, w = out_label.shape
    xi = min(max(int(x), 0), w - 1)
    yi = min(max(int(y), 0), h - 1)
    pid = int(out_label[yi, xi])
    if pid <= 0:
        return labels.copy(), False, "Remove: click on a particle."
    return delete_id(labels, out_label, pid)


def delete_id(labels, out_label, pid):
    """Zero the source pixels of reported id `pid` (mapped via out_label location)."""
    labels, out_label = np.asarray(labels), np.asarray(out_label)
    mask = out_label == int(pid)
    if not mask.any():
        return labels.copy(), False, "Delete: no such particle."
    out = labels.copy()
    out[mask] = 0
    return out, True, f"Deleted particle {pid}."


def commit_brush(labels, brush_bool):
    """Add the painted region as one new particle (largest connected component)."""
    labels = np.asarray(labels)
    brush = np.asarray(brush_bool, bool)
    if not brush.any():
        return labels.copy(), False, "Brush: nothing painted."
    cc, n = ndi.label(brush)
    if n > 1:                                   # keep the largest blob → one particle
        sizes = ndi.sum(np.ones_like(cc), cc, index=range(1, n + 1))
        brush = cc == (int(np.argmax(sizes)) + 1)
    ys, xs = np.where(brush)
    y0, x0 = int(ys.min()), int(xs.min())
    sub = brush[y0:ys.max() + 1, x0:xs.max() + 1]
    return add_mask(labels, (y0, x0, sub))


def erase_carve(labels, erase_mask):
    """Subtract painted pixels from committed grains. A grain that becomes disconnected
    is split: its first connected component keeps the id, each other gets a fresh id.
    A fully-erased grain disappears. ok=False only when nothing was removed."""
    labels = np.asarray(labels)
    erase = np.asarray(erase_mask, bool)
    touched = [int(v) for v in np.unique(labels[erase]) if v > 0]
    if not touched:
        return labels.copy(), False, "Erase: nothing to remove."
    out = labels.copy()
    out[erase] = 0
    next_id = int(out.max()) + 1
    for pid in touched:
        region = out == pid
        if not region.any():
            continue                                   # grain fully erased
        comp, n = ndi.label(region)
        for c in range(2, n + 1):                      # component 1 keeps pid; split the rest
            out[comp == c] = next_id
            next_id += 1
    return out, True, "Erased."


def apply_edits(labels, add_bool, erase_bool):
    """Pore-style ✓ Apply edits: carve the erase layer out of committed grains, then union
    the add layer in — both in one call. Erase runs first so an add can refill a just-carved
    gap. ok=True iff either layer changed something; a no-op returns a copy with ok=False."""
    labels = np.asarray(labels)
    add_bool = np.asarray(add_bool, bool)
    erase_bool = np.asarray(erase_bool, bool)
    out = labels
    msgs, changed = [], False
    if erase_bool.any():
        out2, ok, msg = erase_carve(out, erase_bool)
        if ok:
            out, changed = out2, True
            msgs.append(msg)
    if add_bool.any():
        out2, ok, msg = commit_brush(out, add_bool)
        if ok:
            out, changed = out2, True
            msgs.append(msg)
    if not changed:
        return labels.copy(), False, "Apply: nothing painted."
    return out, True, " ".join(msgs)
