"""Pore-tab event handlers: orchestrate segmentation, scale calibration, manual
edits (brush/erase/delete/undo), rescaling, sorting, histogram refresh, and export.
Each is wired to a Gradio event in app.py. Moved verbatim out of pore/app.py."""
import csv
import hashlib
import os
import re
import tempfile
from collections import OrderedDict
import numpy as np
import gradio as gr
import analysis
import calibrate_classical
import calibrate_onimage
import manager
import overlay as overlay_mod
from view import (
    DEFAULT_SORT, HIST_PLAIN, TABLE_HEADERS, _axis_box_updates, _axis_values, _histogram, _known_distance, _mult_note, _normalize_unit, _ordered_rows, _pore_line, _recolor, _res_cell, _scale_readout, _status, _table, _twin_overlay, parse_size_range,
)
from studio_kit.histogram_panel import build_axis_dict


# Scale-bar detector by UI mode. "Zeolite" = the microscope's black info-banner bar;
# "Other material" = a white bar sitting directly on a publication-style micrograph.
_SCALEBAR_DETECTORS = {
    "Zeolite": calibrate_classical.detect_bar_px,
    "Other material": calibrate_onimage.detect_bar_px,
}

def _detector(scalebar):
    """Map a 'Scale bar' selector value to its detector callable (default: Zeolite)."""
    return _SCALEBAR_DETECTORS.get(scalebar, calibrate_classical.detect_bar_px)

# Cache of the last few full base AnalysisResults (the un-brushed analysis). A brush
# Commit reuses the exact result the user is already looking at instead of recomputing
# the whole pipeline + re-measuring every pore — that recompute is what made a single
# brush edit "load all the segmentation". Keyed on everything that defines the result.
_BASE_CACHE: "OrderedDict[tuple, object]" = OrderedDict()

_BASE_CACHE_MAX = 4

def _analyze(name, crop, method, enabled, fixed_t, median, lo, hi, pixel_units, feret_top_n,
             color_mode, kd, k, scalebar="Zeolite"):
    """Dispatch to the crop-restricted analysis when a crop region is active, else the
    full-frame path. `crop` is a banner-cropped grayscale sub-array or None. The result
    is memoised so a following brush Commit reuses it instead of recomputing."""
    crop_key = None if crop is None else (crop.shape,
                                          hashlib.md5(np.ascontiguousarray(crop)).hexdigest())
    # color_mode is deliberately NOT in the key: pore colour (red ↔ random) only changes the
    # overlay RENDER, not the segmentation or any measurement. Caching colour-independently lets
    # a colour switch reuse the cached segmentation and just recolour the overlay (_recolor),
    # instead of paying a full re-segment + re-measure for a purely cosmetic toggle.
    key = (name, crop_key, method, frozenset(enabled), int(fixed_t), int(median),
           float(lo), float(hi), bool(pixel_units), feret_top_n, kd, round(float(k), 4), scalebar)
    hit = _BASE_CACHE.get(key)
    if hit is not None:
        _BASE_CACHE.move_to_end(key)
        return _recolor(hit, color_mode)
    detector = _detector(scalebar)
    if crop is not None:
        res = analysis.analyze_crop(name, crop, method, enabled, fixed_t, median,
                                    min_area=lo, max_area=hi, feret_top_n=feret_top_n,
                                    color_mode=color_mode, known_distance=kd, k=k,
                                    detector=detector, size_pixel_units=pixel_units)
    else:
        res = analysis.analyze(name, method, enabled, fixed_t, median,
                               min_area=lo, max_area=hi, feret_top_n=feret_top_n,
                               color_mode=color_mode, known_distance=kd, k=k,
                               detector=detector, size_pixel_units=pixel_units)
    res._color_mode = color_mode
    _BASE_CACHE[key] = res
    if len(_BASE_CACHE) > _BASE_CACHE_MAX:
        _BASE_CACHE.popitem(last=False)
    return res

def _new_source(name):
    """When the active image changes: clear any crop and load the full banner-cropped
    grayscale into the crop image (which always shows the WHOLE frame, so a drag-box is
    always in full-frame coordinates)."""
    if not name:
        return None, None                             # no image yet → nothing to load
    return None, analysis.work_gray(name)             # crop_state=None, crop_src=full gray

def _begin_segment(upload_path, prev_src, prev_crop):
    """Segment & Measure: adopt the uploaded image as the active source and (re)load the
    full-frame crop image. Preserve the current crop when re-segmenting the SAME image, so
    tweaking the crop then pressing Segment & Measure keeps it; a different upload clears it
    (the old crop's pixels belong to the previous frame). Returns (src_state, crop_state,
    crop_src)."""
    if not upload_path:
        return gr.update(), gr.update(), gr.update()
    keep = prev_crop if prev_src == upload_path else None
    return upload_path, keep, analysis.work_gray(upload_path)

def _show_scale_dialog():
    """Reveal the per-upload known-scale card (called after an image upload)."""
    return gr.update(visible=True)

def _hide_scale_dialog():
    """Dismiss the card without changing the scale (the Skip button)."""
    return gr.update(visible=False)

def _apply_scale(known, unit):
    """Apply the dialog's Known Distance + Unit to the Scale & units fields, then dismiss the
    card. The unit is normalised ('um' -> 'µm'); the raw distance value passes through
    (blank/non-positive falls back to uncalibrated downstream via _known_distance). The dialog
    never segments — the user still presses Segment & Measure."""
    return (gr.update(value=known), gr.update(value=_normalize_unit(unit)),
            gr.update(visible=False))

def _on_upload(path):
    """On upload: show the (banner-cropped) image straight away in the working preview, but
    keep src_state None so nothing is segmented until 'Segment & Measure'. Also auto-fill the
    image-resolution fields (width, height) from the actual file, with a caption + last-valid
    state for edit validation. Gives instant visual feedback that the image loaded."""
    if not path:
        return None, None, "**Upload an SEM image (with its scale bar) to begin.**", None, None, "", None
    width, height = analysis.image_resolution(path)
    caption = f"Resolution: {width} × {height} px"
    return (None, analysis.work_gray(path), "**Press “Segment & Measure” to run.**",
            width, height, caption, (width, height))

def _validate_res(width, height, last):
    """Validate an edited resolution field. `last` is the (w, h) last-valid tuple. A blank,
    non-numeric, or non-positive value pops a warning dialog and reverts THAT field to last;
    valid values update the caption and the last-valid state."""
    last_width, last_height = last if last else (None, None)

    def good(v):
        try:
            return v is not None and float(v) > 0
        except (TypeError, ValueError):
            return False

    width_ok, height_ok = good(width), good(height)
    if not (width_ok and height_ok):
        bad_field = "width" if not width_ok else "height"
        gr.Warning(f"Image {bad_field} must be a positive number.")
    valid_width = int(float(width)) if width_ok else last_width
    valid_height = int(float(height)) if height_ok else last_height
    caption = f"Resolution: {valid_width} × {valid_height} px" if (valid_width and valid_height) else ""
    return gr.update(value=valid_width), gr.update(value=valid_height), caption, (valid_width, valid_height)

def do_crop(coords, name):
    """Crop work_gray to the drag-selected box (x0,y0,x1,y1 in full-frame px, from the
    JS overlay) → the new crop ROI in crop_state. Ignores malformed / too-small boxes
    (leaves the current crop unchanged)."""
    if not name:
        return gr.update()
    try:
        x0, y0, x1, y1 = (int(float(value)) for value in str(coords).split(","))
    except (ValueError, TypeError):
        return gr.update()
    gray = analysis.work_gray(name)
    height, width = gray.shape
    x0, x1 = sorted((max(0, min(width, x0)), max(0, min(width, x1))))
    y0, y1 = sorted((max(0, min(height, y0)), max(0, min(height, y1))))
    if x1 - x0 < 8 or y1 - y0 < 8:                    # too small → ignore
        return gr.update()
    return np.ascontiguousarray(gray[y0:y1, x0:x1])

def _manager_recompute(state, name, crop, method, enabled_stages, fixed_t, median, k,
                       size_text, pixel_units, color_mode, known, unit, feret_top_n,
                       scalebar="Zeolite"):
    """Apply the manual-edit working set (added brushes + deleted ids) to the base result.
    feret_top_n=0 -> fast (image only); None -> full (table + histogram)."""
    enabled = set(enabled_stages)
    min_area, max_area = parse_size_range(size_text)
    size_min, size_max = analysis._size_range(enabled, min_area, max_area)
    known_distance, unit = _known_distance(known), _normalize_unit(unit)
    base = _analyze(name, crop, method, enabled, int(fixed_t), int(median),
                    min_area, max_area, pixel_units, analysis.FERET_TOP_N, color_mode, known_distance, float(k), scalebar)
    res = analysis.compose(base, state["pinned"], state["kills"], min_area=size_min,
                           max_area=size_max, feret_top_n=feret_top_n, color_mode=color_mode,
                           size_pixel_units=pixel_units, exclude_edges=analysis._edge_drop(enabled))
    return res, base, (unit if base.um_per_px else "px")

def _edits_full(state, name, crop, method, enabled_stages, fixed_t, median, k,
                size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite",
                hist_mode=HIST_PLAIN, sort_by=DEFAULT_SORT, mult=1.0):
    """Apply the working set and rebuild EVERYTHING (overlay, slider, status, table,
    histogram, mask) — the run-style 8-tuple. Manual edits are now applied immediately, so
    every edit handler goes through here (there is no deferred 'Update' step any more)."""
    res, _, label = _manager_recompute(state, name, crop, method, enabled_stages, fixed_t,
                                       median, k, size_text, pixel_units, color_mode, known, unit,
                                       feret_top_n=None, scalebar=scalebar)
    return (res.overlay, (res.original, res.overlay), _status(res, label, len(state["pinned"])),
            _table(res, label, sort_by, mult),
            _histogram(res.d_eqs, label, hist_mode, mult=mult), res.mask_img, "", _scale_readout(res, label),
            _twin_overlay(res, color_mode))   # last = hidden opposite-colour twin for the swap

_EMPTY_RUN = (gr.update(),) * 9   # run-style outputs incl. the scale readout + the colour twin

def _commit_brush(state, name, crop, method, enabled_stages, fixed_t, median, k,
                  size_text, pixel_units, color_mode, known, unit, scalebar, hist_mode,
                  add_url, erase_url, sort_by=DEFAULT_SORT, mult=1.0):
    """Ingest the painted add/erase layers, FREEZE the touched pores into pins (and any
    erased base pixels into kills) immediately, then rebuild everything in one recompute."""
    if not name:
        return _EMPTY_RUN + (state,)
    enabled = set(enabled_stages)
    min_area, max_area = parse_size_range(size_text)
    known_distance = _known_distance(known)
    base = _analyze(name, crop, method, enabled, int(fixed_t), int(median),
                    min_area, max_area, pixel_units, analysis.FERET_TOP_N, color_mode, known_distance, float(k), scalebar)
    add_mask = analysis.decode_brush_mask(add_url, base.gray.shape)
    erase_mask = analysis.decode_brush_mask(erase_url, base.gray.shape)
    if add_mask.any() or erase_mask.any():
        new_pins, kill_add, touched = analysis.snapshot_touched(
            base, state["pinned"], state["kills"], add_mask, erase_mask)
        manager.remove_pins_overlapping(state, touched)   # re-snapshot any pin the stroke hit
        manager.add_kill(state, kill_add)                 # erased base pixels → kills
        manager.add_pins(state, new_pins)                 # touched pores → frozen pins
    return _edits_full(state, name, crop, method, enabled_stages, fixed_t, median, k,
                       size_text, pixel_units, color_mode, known, unit, scalebar, hist_mode,
                       sort_by, mult) + (state,)

def do_apply(add_url, erase_url, state, name, crop, method, enabled_stages, fixed_t, median, k,
             size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite", hist_mode=HIST_PLAIN,
             sort_by=DEFAULT_SORT, mult=1.0):
    """✓ Apply edits: ingest BOTH the green add-layer and the red erase-layer in one round-trip
    and rebuild table/histogram/overlay. An add overlapping a pore merges into it; an erase
    carves/shrinks/splits whatever pixels it covers (committed pore or pending green alike)."""
    return _commit_brush(state, name, crop, method, enabled_stages, fixed_t, median, k,
                         size_text, pixel_units, color_mode, known, unit, scalebar, hist_mode,
                         add_url, erase_url, sort_by, mult)

def do_add(add_url, state, name, crop, method, enabled_stages, fixed_t, median, k,
           size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite", hist_mode=HIST_PLAIN,
           sort_by=DEFAULT_SORT, mult=1.0):
    """Ingest only the green add-layer (an overlapping brush merges into the existing pore)."""
    return _commit_brush(state, name, crop, method, enabled_stages, fixed_t, median, k,
                         size_text, pixel_units, color_mode, known, unit, scalebar, hist_mode,
                         add_url, "", sort_by, mult)

def do_erase(erase_url, state, name, crop, method, enabled_stages, fixed_t, median, k,
             size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite", hist_mode=HIST_PLAIN,
             sort_by=DEFAULT_SORT, mult=1.0):
    """Ingest only the red erase-layer (carve/shrink/split committed pores)."""
    return _commit_brush(state, name, crop, method, enabled_stages, fixed_t, median, k,
                         size_text, pixel_units, color_mode, known, unit, scalebar, hist_mode,
                         "", erase_url, sort_by, mult)

def do_delete_sel(sel_id, state, name, crop, method, enabled_stages, fixed_t, median, k,
                  size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite",
                  hist_mode=HIST_PLAIN, sort_by=DEFAULT_SORT, mult=1.0):
    """🗑 Delete selected pore: remove the pore last clicked (highlighted), whatever it is —
    an auto pore, a committed brushed pore, or a merge of both. Carve its footprint into a
    kill region (Option C) so it stays gone across re-detects, and drop any pin it overlaps."""
    if not name or sel_id is None:
        return _EMPTY_RUN + (state,)
    res, base, _ = _manager_recompute(state, name, crop, method, enabled_stages, fixed_t,
                                      median, k, size_text, pixel_units, color_mode, known, unit,
                                      feret_top_n=0, scalebar=scalebar)
    footprint = res.labels_kept == int(sel_id)
    if footprint.any():
        manager.remove_pins_overlapping(state, footprint)   # drop a pinned pore if clicked
        manager.add_kill(state, footprint)                  # carve its pixels permanently
    return _edits_full(state, name, crop, method, enabled_stages, fixed_t, median, k,
                       size_text, pixel_units, color_mode, known, unit, scalebar, hist_mode,
                       sort_by, mult) + (state,)

def do_undo_edit(state, name, crop, method, enabled_stages, fixed_t, median, k,
                 size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite",
                 hist_mode=HIST_PLAIN, sort_by=DEFAULT_SORT, mult=1.0):
    """↩ Undo last edit: drop the most recent curation op (pin OR kill) and rebuild."""
    if not name:
        return _EMPTY_RUN + (state,)
    state = manager.undo_last(state)
    return _edits_full(state, name, crop, method, enabled_stages, fixed_t, median, k,
                       size_text, pixel_units, color_mode, known, unit, scalebar, hist_mode,
                       sort_by, mult) + (state,)

def do_rescale(state, name, crop, method, enabled_stages, fixed_t, median, k,
               size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite",
               hist_mode=HIST_PLAIN, sort_by=DEFAULT_SORT, mult=1.0):
    """Scale 'Update' (Known Distance / Unit): re-apply scale + current edits to table,
    histogram and overlay. No edit-set change, so no state output."""
    if not name:
        return _EMPTY_RUN
    return _edits_full(state, name, crop, method, enabled_stages, fixed_t, median, k,
                       size_text, pixel_units, color_mode, known, unit, scalebar, hist_mode,
                       sort_by, mult)

def recolor_slider(state, name, crop, method, enabled_stages, fixed_t, median, k,
                   size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite"):
    """Pore-colour toggle (red ↔ random): re-render the original↔pores slider's overlay in the
    new colour so it tracks the working image. result_view + its hidden twin swap client-side
    (SWAP_COLOUR), but the slider has no twin — so it recolours here via the same cheap cache-hit
    recompute (feret_top_n=0, no re-segment). The slider always shows the plain overlay (no
    highlight), matching what run()/_edits_full feed it."""
    if not name:
        return gr.update()
    res, _, _ = _manager_recompute(state, name, crop, method, enabled_stages, fixed_t,
                                   median, k, size_text, pixel_units, color_mode, known, unit,
                                   feret_top_n=0, scalebar=scalebar)
    return (res.original, res.overlay)

def _sel_jump(res, sort_by, sel_id):
    """The scroll/tint signal ("pos|total|pore_no") for the currently-selected pore at its
    position in THIS sort order, so a re-render keeps the right row highlighted. Empty string
    clears the tint when nothing is selected or the pore no longer exists."""
    if sel_id is None:
        return ""
    ordered = _ordered_rows(res.pore_rows, sort_by)
    pos = next((i for i, row in enumerate(ordered) if row["id"] == int(sel_id)), None)
    return f"{pos}|{len(ordered)}|{ordered[pos]['pore_no']}" if pos is not None else ""

def do_sort(sort_by, sel_id, state, name, crop, method, enabled_stages, fixed_t, median, k,
            size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite", mult=1.0):
    """Re-render ONLY the Results table in the chosen order (no re-segmentation). Permanent
    numbers stay attached to each pore; only the row order changes. Re-emit the scroll signal
    so a pore selected before the re-sort stays highlighted at its NEW position."""
    if not name:
        return gr.update(), gr.update()
    res, _, label = _manager_recompute(state, name, crop, method, enabled_stages, fixed_t,
                                       median, k, size_text, pixel_units, color_mode, known, unit,
                                       feret_top_n=0, scalebar=scalebar)
    return _table(res, label, sort_by, mult), _sel_jump(res, sort_by, sel_id)

def do_remult(sel_id, state, name, crop, method, enabled_stages, fixed_t, median, k,
              size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite",
              hist_mode=HIST_PLAIN, sort_by=DEFAULT_SORT, mult=1.0):
    """Re-render the table AND histogram when the multiplier changes (no re-segmentation). Row
    order and permanent numbers are untouched; re-emit the scroll signal so the selected pore
    stays highlighted after the re-render. Also emits a note nudging the user to review the
    axis label (the unit may no longer match the scaled numbers)."""
    if not name:
        return gr.update(), gr.update(), gr.update(), ""
    res, _, label = _manager_recompute(state, name, crop, method, enabled_stages, fixed_t,
                                       median, k, size_text, pixel_units, color_mode, known, unit,
                                       feret_top_n=None, scalebar=scalebar)
    return (_table(res, label, sort_by, mult), _histogram(res.d_eqs, label, hist_mode, mult=mult),
            _sel_jump(res, sort_by, sel_id), _mult_note(mult))

def redraw_hist(hist_mode, state, name, crop, method, enabled_stages, fixed_t, median, k,
                size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite", mult=1.0):
    """Re-render ONLY the histogram when the 'Histogram type' selector changes — same data
    (current scale + edits), different fitted curve. Cheap (feret_top_n=0)."""
    if not name:                        # nothing uploaded yet → leave the (empty) histogram
        return gr.update()
    res, _, label = _manager_recompute(state, name, crop, method, enabled_stages, fixed_t,
                                       median, k, size_text, pixel_units, color_mode, known, unit,
                                       feret_top_n=0, scalebar=scalebar)
    return _histogram(res.d_eqs, label, hist_mode, mult=mult)

def update_hist(hist_mode, state, name, crop, method, enabled_stages, fixed_t, median, k,
                size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite", mult=1.0,
                x_min=None, x_max=None, x_interval=None, y_min=None, y_max=None, y_interval=None,
                auto_y=True, x_label="pore size — equivalent diameter (µm)", y_label="pore count"):
    """Apply the axis boxes + labels to the histogram (Update button) — same cached data as
    redraw_hist, no re-segmentation. Each X axis falls back to auto if its boxes are blank.
    auto_y=True ignores the Y boxes and fits Y to the bars within the chosen X range. The label
    boxes are used verbatim (unit=""), and the multiplier note is cleared (the user just
    re-rendered with their label). Returns (histogram_image, note)."""
    if not name:
        return gr.update(), ""
    res, _, label = _manager_recompute(state, name, crop, method, enabled_stages, fixed_t,
                                       median, k, size_text, pixel_units, color_mode, known, unit,
                                       feret_top_n=0, scalebar=scalebar)
    axis = build_axis_dict(x_min, x_max, x_interval, y_min, y_max, y_interval, auto_y)
    return _histogram(res.d_eqs, "", hist_mode, mult=mult, axis=axis,
                      xlabel=x_label, ylabel=y_label), ""

def autofill_axes(state, name, crop, method, enabled_stages, fixed_t, median, k,
                  size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite", mult=1.0):
    """After a fresh segmentation: recompute (cheap, feret_top_n=0) and return the six
    nice-number axis values plus the default X-axis label (carrying the resolved unit, so at
    the default multiplier it is already correct)."""
    if not name:
        return tuple(gr.update() for _ in range(6)) + (gr.update(),)
    res, _, label = _manager_recompute(state, name, crop, method, enabled_stages, fixed_t,
                                       median, k, size_text, pixel_units, color_mode, known, unit,
                                       feret_top_n=0, scalebar=scalebar)
    axis_values = _axis_values(res.d_eqs, mult)
    x_label = f"pore size — equivalent diameter ({label})"
    return _axis_box_updates(axis_values, label) + (gr.update(value=x_label),)

def _reset_manager():
    """A re-segment invalidates the working set; clear it and any pending selection."""
    return manager.new_state(), None

def _edit_enabled(state):
    """↩ Undo last edit is live only when curation exists. Wired to manager_state.change, so
    it tracks every edit (pin/kill) and every reset."""
    return gr.update(interactive=manager.has_curation(state))

def _selection_enabled(sel_id):
    """🗑 Delete selected pore is live only while a pore is selected. Wired to
    selected_id.change, so it follows every pick/highlight and every selection clear."""
    return gr.update(interactive=sel_id is not None)

# No detection control is ever disabled by editing. Curated pores are frozen as pins/kills the
# instant they're applied, so re-detection (any control EXCEPT Segment & Measure / crop) lays them
# back verbatim — there is nothing to lock and nothing to discard-prompt. The ONLY explicit
# discard path is 'Reset edits & re-tune', shown whenever curation exists.
def _reset_edits_state(state):
    """'Reset edits & re-tune': discard all curation + selection. The clean re-run is chained
    after this, and the button's visibility tracks has_curation."""
    return manager.new_state(), None

def run(name, crop, method, enabled_stages, fixed_t, median, k, size_text, pixel_units,
        color_mode, known, unit, scalebar="Zeolite", hist_mode=HIST_PLAIN, sort_by=DEFAULT_SORT, mult=1.0):
    if not name:                        # nothing uploaded yet → don't segment anything
        return (None, None, "**Upload an SEM image (with its scale bar) to begin.**",
                [], None, None, "", "", None)   # …, scale readout "", colour twin None
    enabled = set(enabled_stages)
    min_area, max_area = parse_size_range(size_text)
    known_distance, unit = _known_distance(known), _normalize_unit(unit)
    # Lazy Feret: every pore is still listed (Area + Diameter), but the costly caliper
    # is measured only for the largest FERET_TOP_N — so re-segmenting (e.g. the K slider)
    # doesn't pay ~1.6s of Feret on all ~12k pores each move. CSV export measures all.
    res = _analyze(name, crop, method, enabled, int(fixed_t), int(median),
                   min_area, max_area, pixel_units, analysis.FERET_TOP_N, color_mode, known_distance, float(k), scalebar)
    label = unit if res.um_per_px else "px"
    # result_view = clickable overlay (first image, where the highlight is drawn);
    # slider = the original↔pores wipe comparison; mask = the binary reference.
    # Histogram x-axis = pore size (equivalent diameter), y-axis = pore count.
    return (res.overlay, (res.original, res.overlay), _status(res, label), _table(res, label, sort_by, mult),
            _histogram(res.d_eqs, label, hist_mode, mult=mult), res.mask_img, "",   # "" clears the row band
            _scale_readout(res, unit),
            _twin_overlay(res, color_mode))   # last = hidden opposite-colour twin for the swap

def do_retune(state, name, crop, method, enabled_stages, fixed_t, median, k,
              size_text, pixel_units, color_mode, known, unit, scalebar="Zeolite",
              hist_mode=HIST_PLAIN, sort_by=DEFAULT_SORT, mult=1.0):
    """A detection-control change: re-detect the base with the new params but KEEP curation —
    pins are laid back verbatim and kills stay carved. Returns the run-style 9-tuple (no state
    change). Used by every detection control EXCEPT Segment & Measure / crop."""
    if not name:
        return _EMPTY_RUN
    return _edits_full(state, name, crop, method, enabled_stages, fixed_t, median, k,
                       size_text, pixel_units, color_mode, known, unit, scalebar, hist_mode,
                       sort_by, mult)

def preview_run(name, crop, method, enabled_stages, fixed_t, median, k, size_text, pixel_units,
                color_mode, known, unit, scalebar="Zeolite", hist_mode=HIST_PLAIN,
                sort_by=DEFAULT_SORT, mult=1.0):
    """Fast first stage for the K/Median sliders: repaint ONLY the overlay (no spinner),
    leaving the table/histogram/status/scale/twin untouched until the measured do_retune
    fills them in via .then(do_retune). Same signature as `run` so it shares run_inputs.
    The preview shows the base detection only; curated pins are restored by the measured
    second stage ~0.2s later (preview_overlay has no curation layer)."""
    if not name:
        return (gr.update(),) * 9                       # nothing uploaded → no preview
    min_area, max_area = parse_size_range(size_text)
    known_distance = _known_distance(known)
    original, overlay, mask_img = analysis.preview_overlay(
        name, crop, method, set(enabled_stages), int(fixed_t), int(median),
        min_area, max_area, pixel_units, color_mode, known_distance, float(k), _detector(scalebar))
    keep = gr.update()                                  # "no change" for the deferred outputs
    # order matches `outputs`: result_view, slider, status, table, hist, mask_view,
    #                          jump, scale_readout, result_alt
    return (overlay, (original, overlay), keep, keep, keep, mask_img, keep, keep, keep)

def _footprint_url(labels, lab):
    """PNG data-URL (white-on-transparent) of pore `lab`'s footprint, at the frame resolution —
    pushed to the browser so the 'limit erase to selected pore' toggle can clip strokes to it."""
    import base64
    import cv2
    mask = labels == int(lab)
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask] = (255, 255, 255, 255)
    encoded, buffer = cv2.imencode(".png", rgba)
    return "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode() if encoded else ""

def highlight(state, name, crop, method, enabled_stages, fixed_t, median, k, size_text, pixel_units,
              color_mode, known, unit, scalebar="Zeolite", sort_by=DEFAULT_SORT, mult=1.0,
              evt: gr.SelectData = None):
    """Click a table row → light up that one pore (bright) and fade the rest. Operates on the
    EDITED result (manual adds/deletes applied); the row index matches the displayed table in
    the current sort order. Also emits the pore's footprint mask (5th output) for erase-clip, and
    the highlighted-in-the-other-colour twin (6th) so a colour toggle keeps the selection."""
    if not name:
        return (gr.update(),) * 6
    res, _, label = _manager_recompute(state, name, crop, method, enabled_stages, fixed_t,
                                       median, k, size_text, pixel_units, color_mode, known, unit,
                                       feret_top_n=0, scalebar=scalebar)
    index = None
    if evt is not None and evt.index is not None:
        index = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    ordered = _ordered_rows(res.pore_rows, sort_by)
    if index is None or index >= len(ordered):
        return (gr.update(),) * 6
    row = ordered[index]
    pore_id = row["id"]
    _, highlighted = overlay_mod.render_highlight(res.gray, res.labels_kept, pore_id, color_mode)
    # jump = position | total | the pore's PERMANENT number (the value the table tints by), so
    # the tint tracks the pore by identity and survives any re-sort instead of a stale row index.
    return (highlighted, _pore_line(res, row, pore_id, "Selected pore →", label, mult),
            f"{index}|{len(ordered)}|{row['pore_no']}", pore_id, _footprint_url(res.labels_kept, pore_id),
            _twin_overlay(res, color_mode, pore_id))

def pick(state, name, crop, method, enabled_stages, fixed_t, median, k, size_text, pixel_units,
         color_mode, known, unit, scalebar="Zeolite", sort_by=DEFAULT_SORT, mult=1.0,
         evt: gr.SelectData = None):
    """Click a pore in the image → highlight it and report its table row. Operates on the EDITED
    result, so a committed brushed pore is clickable (and becomes the Delete target). The scroll
    target is the pore's position in the CURRENT sort order. Also emits the footprint (5th) and the
    highlighted-in-the-other-colour twin (6th) so a colour toggle keeps the selection."""
    if not name:
        return (gr.update(),) * 6
    res, _, label = _manager_recompute(state, name, crop, method, enabled_stages, fixed_t,
                                       median, k, size_text, pixel_units, color_mode, known, unit,
                                       feret_top_n=0, scalebar=scalebar)
    if evt is None or evt.index is None:
        return (gr.update(),) * 6
    x, y = int(evt.index[0]), int(evt.index[1])
    height, width = res.labels_kept.shape
    x, y = min(max(x, 0), width - 1), min(max(y, 0), height - 1)
    pore_id = int(res.labels_kept[y, x])
    ordered = _ordered_rows(res.pore_rows, sort_by)
    pos = next((i for i, row in enumerate(ordered) if row["id"] == pore_id), None) if pore_id else None
    row = ordered[pos] if pos is not None else None
    if row is None:
        return (gr.update(), "Clicked outside any pore — click on a coloured pore.",
                gr.update(), gr.update(), gr.update(), gr.update())
    _, highlighted = overlay_mod.render_highlight(res.gray, res.labels_kept, pore_id, color_mode)
    return (highlighted, _pore_line(res, row, pore_id, "Selected pore →", label, mult),
            f"{pos}|{len(ordered)}|{row['pore_no']}", pore_id, _footprint_url(res.labels_kept, pore_id),
            _twin_overlay(res, color_mode, pore_id))

def export_csv(name, crop, method, enabled_stages, fixed_t, median, k, size_text, pixel_units,
               color_mode, known, unit, scalebar="Zeolite", width=None, height=None,
               sort_by=DEFAULT_SORT, mult=1.0):
    if not name:
        return None
    enabled = set(enabled_stages)
    min_area, max_area = parse_size_range(size_text)
    res = _analyze(name, crop, method, enabled, int(fixed_t), int(median),
                   min_area, max_area, pixel_units, None, color_mode, _known_distance(known), float(k), scalebar)
    # URL-safe filename: reference names contain spaces ("SSZ 1 SEM X50 B_500um"), and
    # spaces in the served path break Gradio's download URL (404). basename strips any
    # upload directory; the regex keeps the download link valid.
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(os.path.basename(name))[0]) or "pore"
    fd, path = tempfile.mkstemp(prefix=f"{stem}_results_", suffix=".csv")
    multiplier = mult
    fmt = lambda v, p=multiplier: f"{v * p:.3f}" if isinstance(v, (int, float)) else ""   # Feret may be None for tiny pores
    with os.fdopen(fd, "w", newline="") as fh:
        writer = csv.writer(fh)
        # image-resolution metadata block (display/record only; not a measurement), then a
        # blank separator line, then the ImageJ-style results table.
        writer.writerow(["Image width (px)", "Image height (px)"])
        writer.writerow([_res_cell(width), _res_cell(height)])
        writer.writerow([])
        # The CSV mirrors the on-screen table: same column titles, same sort order and the same
        # display multiplier (a plain ×m on every measurement, angle excepted). Leading blank
        # column = the ImageJ index header; the value is each pore's permanent number.
        writer.writerow([""] + TABLE_HEADERS)
        for row in _ordered_rows(res.pore_rows, sort_by):
            writer.writerow([row["pore_no"], fmt(row["area_um2"]), fmt(row["d_eq"]), fmt(row["feret"]),
                             fmt(row["feret_x"]), fmt(row["feret_y"]), fmt(row["feret_angle"], 1.0), fmt(row["minferet"])])
    return path

def export_figures(name, method):
    """Render the cumulative pipeline (raw → +smooth → +threshold → ... → +despeckle)
    as labeled overlays in software/pore/out/, for thesis-presentation slides."""
    import cv2
    out_dir = os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(name)[0]
    captions = {
        "threshold": "threshold — the foreground decision",
        "smooth": "+ median blur (kill texture speckle)",
        "fill_holes": "+ fill dark holes (repair hollow pores)",
        "despeckle": "+ despeckle (drop sub-min-area specks)",
    }
    cumulative, paths = set(), []
    for stage in ["threshold", "smooth", "fill_holes", "despeckle"]:
        cumulative.add(stage)
        res = analysis.analyze(name, method, set(cumulative))
        img = cv2.cvtColor(res.overlay, cv2.COLOR_RGB2BGR)
        cv2.putText(img, captions[stage], (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    1.6, (0, 255, 255), 4)
        fig_path = os.path.join(out_dir, f"{stem}__{len(paths):02d}_{stage}.png")
        cv2.imwrite(fig_path, img)
        paths.append(fig_path)
    return f"Wrote {len(paths)} figures to {out_dir}"
