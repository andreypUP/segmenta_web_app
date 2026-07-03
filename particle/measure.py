"""Per-particle measurement matching ImageJ's "Area + Feret's Diameter" columns.

A "mask" is a 2D array (bool/uint8), nonzero inside one particle. Measurement is
delegated to the shared pore code (core.metrics, core.feret) so the particle and
pore tracks run literally the same area/diameter/Feret computation; only the
segmentation differs. Lengths returned in microns via um_per_px; FeretX/FeretY in
pixels; FeretAngle in degrees [0, 180).
"""
import os, sys

# `core` lives in software/pore/, not in the top-level package tree.  Add it to
# sys.path so this module is importable standalone (i.e. without app.py or a test
# conftest having done it first).  Mirrors the shim in software/particle/app.py.
_PORE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pore")
if _PORE not in sys.path:
    sys.path.insert(0, _PORE)

import math

import numpy as np
from scipy import ndimage as ndi

import core.metrics as metrics
import core.feret as feret


def measure(mask, um_per_px):
    """ImageJ-style measurements for one mask, or None if the mask is empty.

    Area/ECD use all nonzero pixels; Feret uses the convex hull of those pixels —
    the same construction core.feret uses for pores.
    """
    m = (np.asarray(mask) > 0)
    pixel_count = int(m.sum())
    if pixel_count == 0:
        return None
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], axis=1)            # (x, y) pixel coords
    f = feret.measures(pts)
    area = metrics.area_um2(pixel_count, um_per_px)
    return {
        "Area": area,
        "Feret": f["feret_px"] * um_per_px,
        "FeretX": f["x"],
        "FeretY": f["y"],
        "FeretAngle": f["angle"],
        "MinFeret": f["minferet_px"] * um_per_px,
        "ECD": metrics.d_eq_um(area),
    }


def parse_size_range(text):
    """ImageJ 'Size (pixel²)' field: 'min-max', max may be 'Infinity'. Lenient —
    a malformed entry falls back to 0–Infinity (include everything)."""
    s = (text or "").strip()
    if not s:
        return 0.0, math.inf

    def val(tok, default):
        t = tok.strip().lower()
        if t in ("infinity", "inf", "∞", ""):
            return math.inf
        try:
            return float(tok)
        except ValueError:
            return default

    nums = [p for p in s.split("-") if p.strip() != ""]
    lo = val(nums[0], 0.0) if nums else 0.0
    hi = val(nums[1], math.inf) if len(nums) > 1 else math.inf
    if lo == math.inf:               # a lone 'Infinity' is nonsensical as a min
        lo = 0.0
    return lo, hi


def measure_labels(labels, um_per_px, size_lo, size_hi, columns, keep_ids=None):
    """Gate, measure, and renumber a raw label image into the reported particle set.

    Keeps a particle iff size_lo <= area_px <= size_hi (px²) AND it does not touch
    the image border (rows 0/H-1, cols 0/W-1) — the same rule the pore track uses.
    Ids in `keep_ids` (deliberate manual edits) bypass BOTH gates so a hand-added
    grain is never silently dropped. Returns (out_label int32 1..M of kept particles,
    centroids [(id,cy,cx)], rows).
    """
    labels = np.asarray(labels)
    H, W = labels.shape
    keep = set() if keep_ids is None else {int(v) for v in keep_ids}
    kept = []                                            # (area_px, slc, sub, measure_dict)
    for lab, slc in enumerate(ndi.find_objects(labels), start=1):
        if slc is None:
            continue
        protected = lab in keep
        sub = labels[slc] == lab
        area_px = int(sub.sum())
        if not protected and not (size_lo <= area_px <= size_hi):   # size filter (px²)
            continue
        y0, y1 = slc[0].start, slc[0].stop
        x0, x1 = slc[1].start, slc[1].stop
        # ndi.find_objects returns a tight bbox, so y0==0 ⟺ a pixel in row 0, y1==H
        # ⟺ a pixel in row H-1, etc. — identical to the pore pixel-touch border test.
        if not protected and (y0 == 0 or y1 == H or x0 == 0 or x1 == W):   # edge-touching → drop
            continue
        full = np.zeros(labels.shape, np.uint8)
        full[slc] = sub.astype(np.uint8)
        r = measure(full, um_per_px)
        if r is None:
            continue
        kept.append((area_px, slc, sub, r))

    # Largest area first, then renumber 1..M in that order — same as the pore track, so the
    # table is area-sorted and a newly-added large particle jumps to the top. Particle id ==
    # area rank, which keeps row-index ↔ id in step for the click/scroll highlight logic.
    kept.sort(key=lambda t: t[0], reverse=True)
    out_label = np.zeros(labels.shape, np.int32)
    centroids, rows = [], []
    for newid, (area_px, slc, sub, r) in enumerate(kept, start=1):
        out_label[slc][sub] = newid
        ys, xs = np.where(sub)
        centroids.append((newid, int(ys.mean()) + slc[0].start, int(xs.mean()) + slc[1].start))
        rows.append({"particle": newid, **{c: r[c] for c in columns[1:]}})
    return out_label, centroids, rows
