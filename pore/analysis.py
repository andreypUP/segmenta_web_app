"""Orchestration: a reference image name + chosen method/stages → all the numbers
and the two images the UI needs. Knows nothing about Gradio.

The heavy segmentation (smooth → threshold → fill) is cached per
(image, method, smoothing, stages); the minimum-pore-size floor is a cheap
post-filter on the final pore labels, so dragging that slider re-measures in
milliseconds instead of re-segmenting."""
import math
import os
from collections import OrderedDict
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi

import data
import pipeline
import overlay as overlay_mod
import calibrate_classical
import calibrate_onimage
from core import preprocess, calibration, metrics, instances, feret
from core import roi as roi_mod

BAR_UM = 500.0   # ×50 SEM scale bar


def _edge_drop(enabled):
    """Whether frame-touching (and, in the enhanced ROI mode, ROI-boundary) pores are
    removed from the table/PSD. Either exclude-edges stage turns the cull on."""
    return ("exclude_edges" in enabled) or ("exclude_edges_enhanced" in enabled)

# Pore labeling uses 8-connectivity (the full 3×3 neighbourhood), matching ImageJ's
# Analyze Particles (which is fixed at 8-conn): pore pixels touching at a diagonal corner
# belong to the SAME pore. We adopt ImageJ's rule rather than ndi.label's 4-connected
# default so the labelling step introduces no divergence from the manual baseline the
# analysis is compared against. CONN8 is passed to every ndi.label call that resolves pore
# identity, so the auto, preview, brush and curation paths all agree.
CONN8 = np.ones((3, 3), dtype=int)

# Cache of heavy, floor-independent segmentations. Keyed by everything that
# changes the segmentation EXCEPT the despeckle floor, so floor tweaks reuse it.
_SEG_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_CACHE_MAX = 16


@dataclass
class AnalysisResult:
    gray: np.ndarray
    original: np.ndarray            # RGB
    overlay: np.ndarray            # RGB (each pore its own colour)
    mask_img: np.ndarray           # binary: black (0) = pore, white (255) = bg
    labels_kept: np.ndarray        # int labels of the reported pores (for click-highlight)
    porosity_full: float           # ImageJ %Area: threshold-mask pixels / full-frame pixels
    pore_rows: list                # dicts: pore_no (permanent), rank (by area), area_px, area_um2, d_eq
    d_eqs: list
    um_per_px: float | None
    bar_px: float | None = None    # measured scale-bar length (px), for the status line
    warnings: list = field(default_factory=list)
    roi: np.ndarray | None = None  # specimen region when enhanced exclusion is on, else None (full frame)


def _resolve(gray, seg, enabled=frozenset()):
    """The floor-independent per-pore data: resolved labels + their area/edge
    records. Computed once per segmentation (regionprops is the expensive part)
    and cached, so the floor filter only has to iterate the rows.

    Default: the full frame, matching ImageJ. With the enhanced exclusion stage
    (``exclude_edges_enhanced``), a texture-based region of interest is detected, the
    analysis is confined to it, and pores adjacent to its boundary are flagged as edge."""
    if "exclude_edges_enhanced" in enabled:
        roi = roi_mod.particle_roi(gray)     # textured specimen region (falls back to full frame)
        exterior = ~roi
    else:
        roi = np.ones(gray.shape, bool)      # ImageJ parity: analyze the full frame
        exterior = None
    labels, _ = ndi.label(seg.mask & roi, CONN8)   # 8-connectivity (ImageJ Analyze Particles)
    rows = instances.pore_table(labels, exterior=exterior)
    return roi, labels, rows


def _measure(gray, seg, labels, rows, um_per_px, size_lo, size_hi, warnings,
             feret_top_n, color_mode="random", bar_px=None, size_pixel_units=True,
             exclude_edges=False, roi=None):
    """Turn a (cached) segmentation into all the reported numbers, keeping only
    pores whose area (px²) is within [size_lo, size_hi] — ImageJ's Analyze
    Particles 'Size' filter. (0, inf) keeps every pore. Porosity, table, histogram
    and overlay are all derived from the SAME filtered set, so they always agree.

    Feret (the costly per-pore caliper) is measured only for the `feret_top_n`
    largest reported pores — that is all the on-screen table shows. Pass None to
    measure every pore (used by CSV export)."""
    size_lo, size_hi = _size_bounds_px(size_lo, size_hi, um_per_px, size_pixel_units)

    scale = um_per_px if um_per_px else 1.0   # px → µm (or stay px when uncalibrated)
    out_rows, d_eqs, kept_ids = [], [], []
    for row in rows:
        if not (size_lo <= row["area_px"] <= size_hi):   # size filter (ImageJ 'Size')
            continue
        kept_ids.append(row["id"])
        if exclude_edges and row["edge"]:      # ImageJ Exclude-on-edges (optional): drop
            continue                           # frame-touching pores from table/PSD, keep in porosity
        area_um2 = metrics.area_um2(row["area_px"], um_per_px) if um_per_px else float(row["area_px"])
        d_eq = metrics.d_eq_um(area_um2)
        d_eqs.append(d_eq)
        out_rows.append({"id": row["id"], "area_px": row["area_px"], "area_um2": area_um2,
                         "d_eq": d_eq, "edge": row["edge"]})
    out_rows.sort(key=lambda x: x["area_px"], reverse=True)
    for rank, row in enumerate(out_rows, 1):
        row["rank"] = rank
    # Permanent per-pore number, assigned in detection order (ImageJ labels particles in
    # raster-scan order, i.e. ascending label id). Unlike `rank`, it never changes when the
    # table is re-sorted, so a pore keeps the same number for the life of the analysis.
    for no, row in enumerate(sorted(out_rows, key=lambda x: x["id"]), 1):
        row["pore_no"] = no

    # Measure Feret only for the pores we actually report (largest N, or all on
    # export). One pass over the label image; far cheaper than every fragment.
    feret_rows = out_rows if feret_top_n is None else out_rows[:feret_top_n]
    feret_map = feret.measures_for_labels(labels, [row["id"] for row in feret_rows])
    for row in out_rows:
        feret_data = feret_map.get(row["id"])
        if feret_data is None:
            row.update(feret=None, minferet=None, feret_angle=None,
                       feret_x=None, feret_y=None)
        else:
            row.update(feret=feret_data["feret_px"] * scale, minferet=feret_data["minferet_px"] * scale,
                       feret_angle=feret_data["angle"], feret_x=feret_data["x"], feret_y=feret_data["y"])

    # Floor-filtered pore mask (within ROI) — drives porosity AND the overlay, so
    # what you see red is exactly what is counted. Built with a label→bool LUT
    # (fast on the full-frame label image; this runs on every floor drag).
    if kept_ids:
        lut = np.zeros(int(labels.max()) + 1, bool)
        lut[np.asarray(kept_ids, dtype=int)] = True
        keep = lut[labels]
    else:
        keep = np.zeros(gray.shape, bool)
    labels_kept = np.where(keep, labels, 0)              # only the reported pores
    roi = roi if (roi is not None and not roi.all()) else None   # None ⇒ full frame (don't store all-True)
    if roi is not None:                                  # enhanced ROI mode: %Area over the
        porosity_pct = metrics.porosity(seg.mask & roi,  # detected specimen region, not the frame
                                        analyzed_px=int(roi.sum()))
    else:
        porosity_pct = metrics.porosity(seg.mask)        # ImageJ %Area: threshold mask / frame

    if color_mode == "red":
        original, overlay = overlay_mod.render(gray, keep)
    else:
        original, overlay = overlay_mod.render_instances(gray, labels_kept)
    mask_img = np.where(keep, 0, 255).astype(np.uint8)   # black pore, white bg
    return AnalysisResult(
        gray=gray, original=original, overlay=overlay, mask_img=mask_img,
        labels_kept=labels_kept,
        porosity_full=round(porosity_pct, 3), pore_rows=out_rows, d_eqs=d_eqs,
        um_per_px=um_per_px, bar_px=bar_px, warnings=warnings, roi=roi)


def _size_range(enabled, min_area, max_area):
    """The ImageJ Size (pixel²) filter is ALWAYS applied straight from the field's min-max
    range (default 0.10–Infinity keeps everything; raise the min to drop specks). There is no
    separate despeckle toggle — it WAS just an on/off switch for this same filter. `enabled` is
    kept for call-site compatibility but no longer gates anything."""
    return float(min_area), float(max_area)


def _size_bounds_px(lo, hi, um_per_px, size_pixel_units):
    """Size-filter bounds expressed in px², the unit `_measure` compares against.
    When the field is in calibrated <unit>² (size_pixel_units False) and a scale
    exists, convert: px² = unit² / um_per_px². When the field is already px²
    (checkbox ticked) OR the image is uncalibrated (no scale to convert with),
    the bounds pass through unchanged. 0 and Infinity are fixed points of the
    division, so they survive automatically."""
    if size_pixel_units or not um_per_px:
        return lo, hi
    scale_sq = float(um_per_px) * float(um_per_px)
    return lo / scale_sq, hi / scale_sq


FERET_TOP_N = None   # None = measure Feret for EVERY pore in the table, exactly like
                     # ImageJ's Analyze Particles (no rows left blank). Responsiveness is
                     # preserved elsewhere: the live slider preview uses feret_top_n=0 (no
                     # Feret at all), so dragging stays fast; the full table is only rebuilt
                     # on load / upload / Update, where measuring all pores is acceptable.


def analyze_gray(gray, method, enabled, um_per_px, fixed_t=pipeline.FIXED_T_DEFAULT,
                 median=pipeline.MEDIAN, min_area=0.0, max_area=math.inf,
                 feret_top_n=FERET_TOP_N, color_mode="random", k=pipeline.K,
                 size_pixel_units=True):
    seg = pipeline.segment(gray, method, enabled, fixed_t, median, k)
    roi, labels, rows = _resolve(gray, seg, enabled)
    lo, hi = _size_range(enabled, min_area, max_area)
    return _measure(gray, seg, labels, rows, um_per_px, lo, hi, warnings=[],
                    feret_top_n=feret_top_n, color_mode=color_mode,
                    size_pixel_units=size_pixel_units,
                    exclude_edges=_edge_drop(enabled), roi=roi)


def work_gray(name):
    """The banner-cropped 8-bit grayscale the pipeline segments — i.e. the SEM image
    area with the info/scale-bar strip removed. This is what the crop editor shows, so
    the user crops the actual sample region (never the banner) in segmentation
    coordinates."""
    gray_full = preprocess.to_gray(_load_raw(name))
    return preprocess.crop_banner(gray_full, calibration.find_banner_top(gray_full))


def analyze_crop(name, crop_gray, method, enabled, fixed_t=pipeline.FIXED_T_DEFAULT,
                 median=pipeline.MEDIAN, min_area=0.0, max_area=math.inf,
                 feret_top_n=FERET_TOP_N, color_mode="random", um_per_px=None,
                 known_distance=None, k=pipeline.K,
                 detector=calibrate_classical.detect_bar_px, size_pixel_units=True):
    """Segment ONLY a user-cropped sub-region. `crop_gray` is a banner-cropped 8-bit
    grayscale crop (a sub-rectangle of work_gray, straight from the crop editor). The
    scale (µm/px) is still measured from the FULL original frame's scale bar, so
    cropping never decalibrates the result — cropping changes which pixels we count,
    not how big a pixel is. Table, histogram, porosity and the fit all reflect only
    the crop, because they all derive from this one segmentation."""
    crop_gray = np.ascontiguousarray(crop_gray, dtype=np.uint8)
    bar_px = detect_scale_bar_px(name, detector)  # measured on the full original frame
    if um_per_px and um_per_px > 0:
        effective_um_per_px = um_per_px
    elif bar_px:
        bar_um = known_distance if (known_distance and known_distance > 0) else BAR_UM
        effective_um_per_px = bar_um / bar_px
    else:
        effective_um_per_px = None
    seg = pipeline.segment(crop_gray, method, enabled, fixed_t, median, k)
    roi, labels, rows = _resolve(crop_gray, seg, enabled)
    lo, hi = _size_range(enabled, min_area, max_area)
    warnings = [] if effective_um_per_px else ["scale bar not found — uncalibrated (pixels)"]
    return _measure(crop_gray, seg, labels, rows, effective_um_per_px, lo, hi, warnings,
                    feret_top_n=feret_top_n, color_mode=color_mode, bar_px=bar_px,
                    size_pixel_units=size_pixel_units,
                    exclude_edges=_edge_drop(enabled), roi=roi)


def decode_brush_mask(data_url, shape):
    """Decode a brush layer (PNG data-URL from the canvas, white-on-transparent) into a
    boolean mask of `shape`. Painted pixels are where alpha (or any colour) is set."""
    if not data_url or "," not in data_url:
        return np.zeros(shape, bool)
    import base64
    raw = base64.b64decode(data_url.split(",", 1)[1])
    decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None:
        return np.zeros(shape, bool)
    if decoded.ndim == 3 and decoded.shape[2] == 4:
        mask = decoded[..., 3] > 10                         # alpha channel = painted
    elif decoded.ndim == 3:
        mask = decoded[..., :3].max(axis=2) > 10
    else:
        mask = decoded > 10
    if mask.shape != tuple(shape):
        mask = cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]),
                          interpolation=cv2.INTER_NEAREST) > 0
    return mask


class _BrushSeg:
    """Minimal stand-in for a pipeline Seg when measuring a hand-edited mask: _measure
    only reads `.mask`, so brushed pores anywhere on the frame are measured."""

    def __init__(self, mask):
        self.mask = mask


def analyze_brushed(gray, base_keep, add_mask, erase_mask, um_per_px, min_area=0.0,
                    max_area=math.inf, feret_top_n=FERET_TOP_N, color_mode="random",
                    bar_px=None, size_pixel_units=True, exclude_edges=False):
    """Composite manual brush edits onto the auto-detected pore mask and re-measure:
    combined = (auto-pores OR painted-add) AND NOT painted-erase. Re-labels the result
    (8-connectivity, like the pipeline) and produces the same AnalysisResult, so the
    table, histogram and porosity reflect the edits. Edge pores are kept (a brushed
    correction at the frame border is intentional, not a partial auto-detection)."""
    combined = (base_keep | add_mask) & ~erase_mask
    labels, _ = ndi.label(combined, CONN8)
    rows = instances.pore_table(labels)
    return _measure(gray, _BrushSeg(combined), labels, rows, um_per_px,
                    float(min_area), float(max_area), [], feret_top_n=feret_top_n,
                    color_mode=color_mode, bar_px=bar_px,
                    size_pixel_units=size_pixel_units, exclude_edges=exclude_edges)


def analyze_brushed_incremental(base, add_mask, erase_mask, min_area=0.0,
                                max_area=math.inf, feret_top_n=FERET_TOP_N,
                                color_mode="random", size_pixel_units=True,
                                exclude_edges=False):
    """Apply ONLY the brushed delta to a cached base result, keeping every untouched
    pore's label id (hence its colour) and its already-measured row. Re-labels and
    re-measures just the pores a stroke touched, so adding one pore costs O(brushed
    area) instead of a full re-segmentation + full re-measure.

    Numerically equivalent to analyze_brushed (same porosity + same multiset of pore
    sizes — both measure the connected components of (base ∪ add) \\ erase); the only
    intended difference is that existing ids/colours stay stable, which is what makes
    a single brush edit deterministic instead of recolouring the whole frame."""
    gray = base.gray
    um_per_px, bar_px = base.um_per_px, base.bar_px
    min_area, max_area = _size_bounds_px(min_area, max_area, um_per_px, size_pixel_units)
    old = base.labels_kept
    base_keep = old > 0
    add_mask = add_mask & ~erase_mask
    if not (add_mask & ~base_keep).any() and not (erase_mask & base_keep).any():
        return base                                   # nothing actually changed → reuse base

    height, width = gray.shape
    old_max_id = int(old.max())
    combined = (base_keep | add_mask) & ~erase_mask
    fresh, count = ndi.label(combined, CONN8)   # same labelling as analyze_brushed…

    # …but remap fresh ids → the old id each component most overlaps, so an untouched
    # pore inherits its previous id (and colour). New components / merges get fresh ids.
    remap = np.zeros(count + 1, dtype=np.int64)
    both = combined & base_keep
    if count and both.any():
        fresh_ids, old_ids = fresh[both].astype(np.int64), old[both].astype(np.int64)
        pair_keys, pair_counts = np.unique(fresh_ids * (old_max_id + 1) + old_ids, return_counts=True)
        fresh_list, old_list = pair_keys // (old_max_id + 1), pair_keys % (old_max_id + 1)
        best = {}                                     # fresh id → (overlap, old id)
        for fresh_id, old_id, overlap in zip(fresh_list.tolist(), old_list.tolist(), pair_counts.tolist()):
            if fresh_id not in best or overlap > best[fresh_id][0]:
                best[fresh_id] = (overlap, old_id)
        claim = {}                                    # old id → fresh id that wins it (max overlap)
        for fresh_id, (overlap, old_id) in best.items():
            if old_id not in claim or overlap > claim[old_id][0]:
                claim[old_id] = (overlap, fresh_id)
        for fresh_id, (overlap, old_id) in best.items():
            if claim[old_id][1] == fresh_id:
                remap[fresh_id] = old_id
    next_id = old_max_id + 1
    for j in range(1, count + 1):
        if remap[j] == 0:
            remap[j] = next_id
            next_id += 1
    labels = remap[fresh].astype(np.int32)

    areas = np.bincount(labels.ravel())               # per-id pixel area, one O(frame) pass (no regionprops)
    touched = {int(remap[i]) for i in np.unique(fresh[add_mask & ~base_keep]) if i}
    touched |= {int(remap[i]) for i in np.unique(fresh[erase_mask]) if i}
    base_by_id = {row["id"]: row for row in base.pore_rows}   # already-measured reported pores
    roi = base.roi                                    # enhanced ROI carried from the base detection
    edge_touch = np.zeros((height, width), bool)      # image-frame edge cull (same rule as the base:
    edge_touch[0, :] = edge_touch[-1, :] = edge_touch[:, 0] = edge_touch[:, -1] = True   # ImageJ Exclude-on-edges)
    if roi is not None and not roi.all():             # enhanced: also flag the ROI-boundary pores
        edge_touch |= ndi.binary_dilation(~roi)
    edge_ids = set(int(i) for i in np.unique(labels[edge_touch])) - {0}
    # A manually brushed/edited pore is a user assertion ("this IS a pore"), so it overrides
    # the automatic edge / outside-ROI exclusion: a pore the user painted in the background
    # would otherwise be silently dropped from the table and become unselectable. Auto pores
    # the brush never touched keep their normal edge status.
    edge_ids -= touched

    out_rows, keep_ids = [], []
    for label_id in np.nonzero(areas)[0]:
        label_id = int(label_id)
        if label_id == 0:
            continue
        area_px = int(areas[label_id])
        if not (min_area <= area_px <= max_area):       # ImageJ size filter
            continue
        keep_ids.append(label_id)                       # counted in porosity + overlay (incl. edge)
        if exclude_edges and label_id in edge_ids:      # edge pores excluded from table/PSD (optional)
            continue
        if label_id not in touched and label_id in base_by_id and base_by_id[label_id]["area_px"] == area_px:
            out_rows.append(dict(base_by_id[label_id]))  # unchanged → reuse measured row (area, d_eq, Feret)
        else:
            area_um2 = metrics.area_um2(area_px, um_per_px) if um_per_px else float(area_px)
            # A pore that kept its base id (e.g. one a stroke only shrank) keeps its
            # permanent number; a genuinely new id is numbered after the loop.
            out_rows.append({"id": label_id, "pore_no": base_by_id[label_id]["pore_no"] if label_id in base_by_id else None,
                             "area_px": area_px, "area_um2": area_um2,
                             "d_eq": metrics.d_eq_um(area_um2), "edge": False, "feret": None,
                             "minferet": None, "feret_angle": None, "feret_x": None, "feret_y": None})
    # Assign permanent numbers to brand-new pores, continuing past the base's highest
    # number so an existing pore's number is never reused. out_rows is still in
    # ascending-id (detection) order here, so the allocation is deterministic.
    next_no = max((row.get("pore_no") or 0 for row in base.pore_rows), default=0) + 1
    for row in out_rows:
        if row.get("pore_no") is None:
            row["pore_no"] = next_no
            next_no += 1
    out_rows.sort(key=lambda row: row["area_px"], reverse=True)
    for rank, row in enumerate(out_rows, 1):
        row["rank"] = rank

    # Feret only for reported pores we don't already have it for (the brushed/new ones)
    feret_rows = out_rows if feret_top_n is None else out_rows[:feret_top_n]
    need = [row["id"] for row in feret_rows if row.get("feret") is None]
    if need:
        scale = um_per_px if um_per_px else 1.0
        feret_map = feret.measures_for_labels(labels, need)
        for row in out_rows:
            if row["id"] in feret_map or row["id"] in need:
                feret_data = feret_map.get(row["id"])
                if feret_data is None:
                    row.update(feret=None, minferet=None, feret_angle=None, feret_x=None, feret_y=None)
                else:
                    row.update(feret=feret_data["feret_px"] * scale, minferet=feret_data["minferet_px"] * scale,
                               feret_angle=feret_data["angle"], feret_x=feret_data["x"], feret_y=feret_data["y"])

    lut = np.zeros(int(labels.max()) + 1, bool)
    if keep_ids:
        lut[np.asarray(keep_ids, dtype=int)] = True
    keep = lut[labels]
    labels_kept = np.where(keep, labels, 0)
    d_eqs = [row["d_eq"] for row in out_rows]
    if color_mode == "red":
        original, overlay = overlay_mod.render(gray, keep)
    else:
        original, overlay = overlay_mod.render_instances(gray, labels_kept)
    mask_img = np.where(keep, 0, 255).astype(np.uint8)
    if roi is not None and not roi.all():                  # enhanced: %Area over the specimen region
        porosity_pct = round(metrics.porosity(combined & roi, analyzed_px=int(roi.sum())), 3)
    else:
        porosity_pct = round(metrics.porosity(combined), 3)  # %Area of the full brushed mask (floor-independent)
    return AnalysisResult(
        gray=gray, original=original, overlay=overlay, mask_img=mask_img,
        labels_kept=labels_kept,
        porosity_full=porosity_pct, pore_rows=out_rows, d_eqs=d_eqs,
        um_per_px=um_per_px, bar_px=bar_px, warnings=base.warnings, roi=roi)


def manager_union(entries, shape):
    """Union of resolved crop entries (pins or kills) over a frame — local copy of
    manager._union so analysis stays manager-import-free at module load."""
    mask = np.zeros(shape, bool)
    for entry in entries:
        crop = entry["crop"]
        mask[entry["y0"]:entry["y0"] + crop.shape[0], entry["x0"]:entry["x0"] + crop.shape[1]] |= crop
    return mask


def compose(base, pinned, kills, min_area=0.0, max_area=math.inf,
            feret_top_n=FERET_TOP_N, color_mode="random", size_pixel_units=True,
            exclude_edges=False):
    """Lay curated pins back onto a freshly re-detected base. Base pores are carved by
    pinned ∪ kills, re-labeled and filtered (size + edge/ROI) normally; pins are appended
    as distinct labels that BYPASS those filters (a brushed pore is a user assertion), with
    µm fields re-derived from each pin's frozen pixel measures at the current scale."""
    gray = base.gray
    um_per_px, bar_px = base.um_per_px, base.bar_px
    height, width = gray.shape
    pin_mask = manager_union(pinned, (height, width))
    kill_mask_ = manager_union(kills, (height, width))

    base_keep = base.labels_kept > 0
    base_clean = base_keep & ~pin_mask & ~kill_mask_
    labels, _ = ndi.label(base_clean, CONN8)               # 8-conn, base pores only

    roi = base.roi                                          # enhanced ROI carried from the base detection
    exterior = (~roi) if (roi is not None and not roi.all()) else None
    rows = instances.pore_table(labels, exterior=exterior)
    size_lo, size_hi = _size_bounds_px(min_area, max_area, um_per_px, size_pixel_units)
    scale = um_per_px if um_per_px else 1.0

    out_rows, keep_ids = [], []
    for row in rows:
        if not (size_lo <= row["area_px"] <= size_hi):     # size filter — base pores only
            continue
        keep_ids.append(row["id"])
        if exclude_edges and row["edge"]:                  # edge exclusion (optional) — base only
            continue
        area_um2 = metrics.area_um2(row["area_px"], um_per_px) if um_per_px else float(row["area_px"])
        out_rows.append({"id": row["id"], "area_px": row["area_px"], "area_um2": area_um2,
                         "d_eq": metrics.d_eq_um(area_um2), "edge": row["edge"],
                         "feret": None, "minferet": None, "feret_angle": None,
                         "feret_x": None, "feret_y": None, "pore_no": None})

    # Feret for the reported base pores (lazy: largest feret_top_n, or all when None).
    base_feret = out_rows if feret_top_n is None else out_rows[:feret_top_n]
    feret_map = feret.measures_for_labels(labels, [row["id"] for row in base_feret])
    for row in out_rows:
        feret_data = feret_map.get(row["id"])
        if feret_data is not None:
            row.update(feret=feret_data["feret_px"] * scale, minferet=feret_data["minferet_px"] * scale,
                       feret_angle=feret_data["angle"], feret_x=feret_data["x"], feret_y=feret_data["y"])

    # Permanent numbers for base pores, detection order (as _measure does).
    for no, row in enumerate(sorted(out_rows, key=lambda x: x["id"]), 1):
        row["pore_no"] = no

    # Pins: distinct label ids past the base max; bypass filters; µm re-derived from area_px.
    out_labels = np.where(
        np.isin(labels, np.asarray(keep_ids or [0], dtype=int)), labels, 0
    ).astype(np.int32)
    next_id = int(out_labels.max()) + 1
    for entry in pinned:
        crop = entry["crop"]
        ys = slice(entry["y0"], entry["y0"] + crop.shape[0])
        xs = slice(entry["x0"], entry["x0"] + crop.shape[1])
        out_labels[ys, xs][crop] = next_id
        area_um2 = metrics.area_um2(entry["area_px"], um_per_px) if um_per_px else float(entry["area_px"])
        feret_px, minferet_px = entry.get("feret_px"), entry.get("minferet_px")
        out_rows.append({"id": next_id, "area_px": entry["area_px"], "area_um2": area_um2,
                         "d_eq": metrics.d_eq_um(area_um2), "edge": False, "pore_no": entry["pore_no"],
                         "feret": (feret_px * scale if feret_px else None),
                         "minferet": (minferet_px * scale if minferet_px else None),
                         "feret_angle": entry.get("feret_angle"),
                         "feret_x": entry.get("feret_x"), "feret_y": entry.get("feret_y")})
        next_id += 1

    out_rows.sort(key=lambda row: row["area_px"], reverse=True)
    for rank, row in enumerate(out_rows, 1):
        row["rank"] = rank

    keep = out_labels > 0
    labels_kept = out_labels
    d_eqs = [row["d_eq"] for row in out_rows]
    if color_mode == "red":
        original, overlay = overlay_mod.render(gray, keep, outline=pin_mask)
    else:
        original, overlay = overlay_mod.render_instances(gray, labels_kept, outline=pin_mask)
    mask_img = np.where(keep, 0, 255).astype(np.uint8)
    if roi is not None and not roi.all():                  # enhanced: %Area over the specimen region
        porosity_pct = round(metrics.porosity(keep & roi, analyzed_px=int(roi.sum())), 3)
    else:
        porosity_pct = round(metrics.porosity(keep), 3)    # %Area of the composed pore field
    return AnalysisResult(
        gray=gray, original=original, overlay=overlay, mask_img=mask_img,
        labels_kept=labels_kept,
        porosity_full=porosity_pct, pore_rows=out_rows, d_eqs=d_eqs,
        um_per_px=um_per_px, bar_px=bar_px, warnings=base.warnings, roi=roi)


def snapshot_touched(base, pinned, kills, add_mask, erase_mask):
    """Freeze the pores a brush stroke touches. Compose the current field (base carved by
    pins+kills, plus the pins), apply the stroke (union add, subtract erase), re-label, and
    snapshot every component the stroke intersects as a resolved pin (pixel measures only —
    compose converts to µm). Erase pixels that hit pore pixels become new kills so the base
    can't refill them. Returns (new_pins, kill_add_mask, touched_mask)."""
    height, width = base.gray.shape
    pin_mask = manager_union(pinned, (height, width))
    kill_mask_ = manager_union(kills, (height, width))
    add_mask = add_mask & ~erase_mask

    # Current pore field = carved base ∪ existing pins.
    field = ((base.labels_kept > 0) & ~pin_mask & ~kill_mask_) | pin_mask
    stroked = (field | add_mask) & ~erase_mask
    field_labels, _ = ndi.label(field, CONN8)        # pores BEFORE the stroke
    stroked_labels, _ = ndi.label(stroked, CONN8)    # pores AFTER the stroke

    # Components the ADD stroke grew or created.
    touched_ids = set(int(i) for i in np.unique(stroked_labels[add_mask]) if i)
    # Pores the ERASE stroke partially removed → pin their surviving remnant (read off the
    # ORIGINAL field, since the erased pixels themselves are now unlabeled in `stroked`).
    eroded = set(int(i) for i in np.unique(field_labels[erase_mask & field]) if i)
    if eroded:
        eroded_footprint = np.isin(field_labels, np.asarray(sorted(eroded), dtype=int))
        touched_ids |= set(int(i) for i in np.unique(stroked_labels[eroded_footprint]) if i)

    base_no = max([pin["pore_no"] for pin in pinned]
                  + [row.get("pore_no") or 0 for row in base.pore_rows] + [0])
    feret_map = feret.measures_for_labels(stroked_labels, list(touched_ids))
    new_pins, touched_mask = [], np.zeros((height, width), bool)
    for label_id in sorted(touched_ids):
        component = stroked_labels == label_id
        if not component.any():
            continue
        touched_mask |= component
        ys, xs = np.where(component)
        y0, x0, y1, x1 = int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1
        feret_data = feret_map.get(label_id)
        base_no += 1
        new_pins.append({
            "crop": component[y0:y1, x0:x1].copy(), "y0": y0, "x0": x0,
            "area_px": int(component.sum()),
            "feret_px": (feret_data["feret_px"] if feret_data else None),
            "minferet_px": (feret_data["minferet_px"] if feret_data else None),
            "feret_angle": (feret_data["angle"] if feret_data else None),
            "feret_x": (feret_data["x"] if feret_data else None),
            "feret_y": (feret_data["y"] if feret_data else None),
            "pore_no": base_no})
    kill_add_mask = erase_mask & field
    return new_pins, kill_add_mask, touched_mask


def _load_raw(name):
    """A bare reference filename loads through the reference-only `data` guard; an
    uploaded image arrives as an absolute filepath and is read directly (a user
    choosing a file is explicit — it never auto-reaches the held-out test split)."""
    if os.path.isabs(name) or os.sep in name or os.path.exists(name):
        img = cv2.imread(name, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"could not read uploaded image: {name}")
        return img
    return data.load(name)


def image_resolution(name):
    """The uploaded image's full pixel resolution as (width, height) — used to seed the
    Pores-tab resolution fields. Reads the original file (not the banner-cropped working
    image), so it reflects the actual capture size, not a fixed assumption."""
    raw = _load_raw(name)
    height, width = raw.shape[:2]
    return int(width), int(height)


def _segment_cached(name, method, enabled, fixed_t, median, k,
                    detector=calibrate_classical.detect_bar_px):
    """Load + calibrate + segment, memoised on everything but the floor. The
    despeckle flag is excluded from the key because it no longer changes the
    segmentation — only the post-filter floor in _measure."""
    key = (name, method, int(fixed_t), int(median), round(float(k), 3),
           frozenset(enabled - {"despeckle", "exclude_edges"}),   # neither changes the segmentation,
           (detector.__module__, detector.__name__))              # only the post-filter / measurement
    hit = _SEG_CACHE.get(key)
    if hit is not None:
        _SEG_CACHE.move_to_end(key)
        return hit

    raw = _load_raw(name)
    gray_full = preprocess.to_gray(raw)
    banner_top = calibration.find_banner_top(gray_full)
    gray = preprocess.crop_banner(gray_full, banner_top)
    warnings = []
    bar_px = detector(gray_full)                            # measured automatically
    if not bar_px:
        warnings.append("scale bar not found — uncalibrated (pixels)")
    seg = pipeline.segment(gray, method, enabled, fixed_t, median, k)
    roi, labels, rows = _resolve(gray, seg, enabled)   # pay regionprops (+ROI) once, then cache it

    result = (gray, seg, labels, rows, bar_px, warnings, roi)
    _SEG_CACHE[key] = result
    if len(_SEG_CACHE) > _CACHE_MAX:
        _SEG_CACHE.popitem(last=False)
    return result


def detect_um_per_px(name, bar_um=BAR_UM):
    """Auto-detected scale (units per pixel) from the SEM scale bar, or None if no
    bar is found. Used to seed the calibration field with a measured default."""
    raw = _load_raw(name)
    gray_full = preprocess.to_gray(raw)
    banner_top = calibration.find_banner_top(gray_full)
    try:
        return calibration.um_per_px(calibration.measure_scale_bar(gray_full, banner_top), bar_um)
    except ValueError:
        return None


def detect_scale_bar_px(name, detector=calibrate_classical.detect_bar_px):
    """The measured pixel length of the scale bar, or None if no bar is found, using the
    given `detector` (default: the classical banner detector in calibrate_classical; pass
    calibrate_onimage.detect_bar_px for on-image white bars). Seeds the ImageJ-style
    'Distance in pixels' field for the scale dialog."""
    raw = _load_raw(name)
    gray_full = preprocess.to_gray(raw)
    bar_px = detector(gray_full)
    return float(bar_px) if bar_px else None


def analyze(name, method, enabled, fixed_t=pipeline.FIXED_T_DEFAULT,
            median=pipeline.MEDIAN, min_area=0.0, max_area=math.inf,
            feret_top_n=FERET_TOP_N, color_mode="random", um_per_px=None,
            known_distance=None, k=pipeline.K,
            detector=calibrate_classical.detect_bar_px, size_pixel_units=True):
    """`min_area`/`max_area`: ImageJ Size (pixel²) filter bounds. `feret_top_n`:
    measure Feret for the largest N reported pores (fast, for the live UI); pass
    None to measure every pore — used by CSV export. `color_mode`: 'random' (per-pore
    colours) or 'red' (uniform).

    Scale (units/px) = `known_distance` ÷ the auto-measured scale-bar length in pixels.
    `known_distance` is the bar's printed value (defaults to BAR_UM=500 if not given).
    `um_per_px` is an explicit override that bypasses both."""
    gray, seg, labels, rows, bar_px, warnings, roi = _segment_cached(name, method, enabled, fixed_t, median, k, detector)
    if um_per_px and um_per_px > 0:
        effective_um_per_px = um_per_px
    elif bar_px:
        bar_um = known_distance if (known_distance and known_distance > 0) else BAR_UM
        effective_um_per_px = bar_um / bar_px
    else:
        effective_um_per_px = None        # no bar found and no override → pixels
    filtered_warnings = [warning for warning in warnings
                         if not (effective_um_per_px and "scale bar" in warning)]
    lo, hi = _size_range(enabled, min_area, max_area)
    return _measure(gray, seg, labels, rows, effective_um_per_px, lo, hi, filtered_warnings,
                    feret_top_n=feret_top_n, color_mode=color_mode, bar_px=bar_px,
                    size_pixel_units=size_pixel_units,
                    exclude_edges=_edge_drop(enabled), roi=roi)


def preview_overlay(name, crop, method, enabled, fixed_t=pipeline.FIXED_T_DEFAULT,
                    median=pipeline.MEDIAN, min_area=0.0, max_area=math.inf,
                    size_pixel_units=True, color_mode="random", known_distance=None,
                    k=pipeline.K, detector=calibrate_classical.detect_bar_px):
    """Fast, measurement-free overlay for the live detection-slider preview. Builds the
    SAME colored overlay as analyze() — same kept-pore set, same deterministic colors —
    but skips regionprops/Feret/table/histogram, so dragging K/Median repaints in ~0.2s.

    The size floor is applied straight from per-pore pixel areas (np.bincount), using the
    same _size_bounds_px conversion _measure uses, so the kept set matches the measured
    result. Scale (um/px) comes from the K-independent scale-bar detector, NOT from
    _segment_cached (which is keyed on k and would pay the 466ms regionprops on a miss).
    Returns (original_rgb, overlay_rgb, mask_img) — the image outputs only."""
    gray = np.ascontiguousarray(crop, dtype=np.uint8) if crop is not None else work_gray(name)
    bar_px = detect_scale_bar_px(name, detector)
    if bar_px:
        bar_um = known_distance if (known_distance and known_distance > 0) else BAR_UM
        effective_um_per_px = bar_um / bar_px
    else:
        effective_um_per_px = None
    enabled = set(enabled)
    seg = pipeline.segment(gray, method, enabled, int(fixed_t), int(median), k)
    if "exclude_edges_enhanced" in enabled:                  # enhanced: confine to the specimen ROI
        roi = roi_mod.particle_roi(gray)
        exterior = ~roi
    else:
        roi = np.ones(gray.shape, bool)                      # ImageJ parity: analyze the full frame
        exterior = None
    labels = ndi.label(seg.mask & roi, CONN8)[0]
    areas = np.bincount(labels.ravel())                      # area_px per label id
    lo, hi = _size_bounds_px(float(min_area), float(max_area), effective_um_per_px, size_pixel_units)
    keep = (areas >= lo) & (areas <= hi)
    keep[0] = False                                          # id 0 = background
    if _edge_drop(enabled):                                  # frame- (and, enhanced, ROI-boundary-)
        border = np.zeros(labels.shape, bool)                # touching pores out (preview parity)
        border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
        if exterior is not None:
            border |= ndi.binary_dilation(exterior)
        keep[np.unique(labels[border])] = False
    labels_kept = np.where(keep[labels], labels, 0)
    if color_mode == "red":
        original, overlay = overlay_mod.render(gray, labels_kept > 0)
    else:
        original, overlay = overlay_mod.render_instances(gray, labels_kept)
    mask_img = np.where(labels_kept > 0, 0, 255).astype(np.uint8)
    return original, overlay, mask_img
