"""Particle-tab event handlers: segmentation cache, measurement, PSD compute/refilter,
click/crop/brush/erase/delete/undo edits, scale dialog, sort, and histogram refresh.
Wired to Gradio events in app.py. Moved verbatim out of particle/app.py."""
import csv
import hashlib
import re
import tempfile
from pathlib import Path
import cv2
import numpy as np
import gradio as gr
from core import calibration as _cal
from core import histogram
from software.particle import data, psd
import software.particle.measure as measure
import software.particle.edits as edits
from software.particle.view import (
    COLUMNS, DEFAULT_SORT, _axis_box_updates, _decode_brush_mask, _highlight_overlay, _mult_note, _multiplier, _ordered_rows, _parse_crop_box, _part_hist, _render, _stats_md, _table,
)
from studio_kit.histogram_panel import build_axis_dict


# Segmentation is the slow step. Masks are cached to disk keyed on the image's PIXEL
# CONTENT (not its path), so re-Computing the same upload — or re-uploading it in a new
# session — reuses the SAM2 result. (Upload-only Gradio gives each upload a fresh temp
# path, so a path-keyed cache would miss every time and re-run the 9-tile SAM2.) Delete
# this dir if the torch/transformers version changes, since SAM output is version-dependent.
CACHE_DIR = Path(__file__).resolve().parent / ".cache"
CACHE_DIR.mkdir(exist_ok=True)   # ensure the SAM2 mask cache dir exists

def _cache_path(image_name, rgb):
    """Cache file for one image's SAM2 masks (SAM2 ignores tuning params). The key is the
    pixel content; image_name only supplies a human-readable filename stem."""
    stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(image_name).stem)
    h = hashlib.md5(np.ascontiguousarray(rgb).tobytes()).hexdigest()[:8]
    return CACHE_DIR / f"{stem}__SAM2__{h}.npz"

def _calibrate(img_path, known, unit):
    """(um_per_px, calibrated?) from the typed value+unit and pore's classical scale-bar
    detector — `calibrate_classical.detect_bar_px`, the SAME one the pore tab runs (Otsu +
    horizontal-opening). Falls back to pixel units if the bar isn't found or value is blank."""
    import calibrate_classical                        # in software/pore (on sys.path via the shim)
    gray = cv2.cvtColor(data.load_rgb(img_path), cv2.COLOR_RGB2GRAY)
    bar_px = calibrate_classical.detect_bar_px(gray)
    upp = _cal.um_per_px_from_value(bar_px, known, unit)   # handles None/0 bar_px → None
    return (upp, True) if upp is not None else (1.0, False)

def _initial_labels(rgb, img_path, manual):
    """Label image to start from: all-zero in Manual mode (brush everything), else SAM."""
    if manual:
        return np.zeros(rgb.shape[:2], np.int32)
    return _labels_full(img_path, rgb)

def _segment_compact_cached(image_name, rgb):
    """SAM2 segment -> COMPACT (y0, x0, sub) masks, cached to disk so SAM only ever runs
    once per image. Staying compact (bbox crops, not full-size per-particle arrays) keeps
    a dense image's hundreds of masks at tens of MB instead of several GB — which is what
    used to OOM-kill long studio sessions."""
    path = _cache_path(image_name, rgb)
    if path.exists():
        return list(np.load(path, allow_pickle=True)["masks"])
    from software.particle.segment_sam import segment_compact
    masks = segment_compact(rgb)
    np.savez(path, masks=np.array(masks, dtype=object))
    return masks

def _write_csv(img_path, rows, sort_by=DEFAULT_SORT, mult=1.0):
    """CSV mirroring the on-screen table: same column titles, same sort order, same display
    multiplier (×mult on every measurement, FeretAngle excepted)."""
    name = Path(img_path).name
    path = tempfile.NamedTemporaryFile(suffix=".csv", delete=False, prefix="particle_psd_").name
    def s(v, p=mult):
        return v if v is None else round(float(v) * p, 3)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image"] + COLUMNS)
        for r in _ordered_rows(rows, sort_by):
            w.writerow([name, r["particle"]] + [
                (s(r[c], 1.0) if c == "FeretAngle" else s(r[c])) for c in COLUMNS[1:]])
    return path

def _labels_full(image_name, rgb):
    """Label image (int32, 0=bg, 1..N) for the WHOLE image, built DIRECTLY from compact
    SAM2 masks. Each crop is written into the shared label in mask order (later ids win on
    overlap, same as before) — the full-size per-particle masks are never materialized."""
    compact = _segment_compact_cached(image_name, rgb)
    lab = np.zeros(rgb.shape[:2], np.int32)
    for i, (y0, x0, sub) in enumerate(compact, start=1):
        h, w = sub.shape
        lab[y0:y0 + h, x0:x0 + w][sub] = i
    return lab

def _updated_manual_ids(old_labels, labels2, prev_manual):
    """Raw-label ids the user has deliberately created/edited. Keep previously-manual ids that
    still exist, plus every id present in the pixels THIS edit changed, then prune to ids still
    alive in labels2. Operates in raw-label space (stable across re-measure)."""
    prev = {int(v) for v in (prev_manual or [])}
    old_labels, labels2 = np.asarray(old_labels), np.asarray(labels2)
    changed = labels2 != old_labels
    touched = {int(v) for v in np.unique(labels2[changed]) if v > 0}
    alive = {int(v) for v in np.unique(labels2) if v > 0}
    return (prev | touched) & alive


def _measure_and_render(rgb, labels, upp, calibrated, img_path, size_text, hist_mode,
                        sort_by=DEFAULT_SORT, mult=1.0, keep_ids=None):
    """Gate the segmented `labels` by the px² Size filter + edge rule (ids in keep_ids are
    exempt — deliberate manual edits), render the Filled-color overlay, build the per-particle
    table + ECD histogram, and pack a state dict so Size/hist/sort/multiplier controls and
    manual edits re-run this step from cache."""
    unit_lbl = "µm" if calibrated else "px"
    size_lo, size_hi = measure.parse_size_range(size_text)
    out_label, centroids, rows = measure.measure_labels(labels, upp, size_lo, size_hi, COLUMNS,
                                                        keep_ids=keep_ids)
    ecds = [r["ECD"] for r in rows]
    stats = psd.stats(ecds)
    overlay = _render(rgb, out_label, centroids)
    ordered = _ordered_rows(rows, sort_by)
    table = _table(rows, sort_by, mult)
    calib_md = (f"**Calibration:** {upp:.5g} µm/px (bar measured, value typed)" if calibrated
                else "**Calibration:** uncalibrated → sizes in **pixels** (type Known Distance + Unit)")
    hist_img = _part_hist(ecds, unit_lbl, hist_mode, mult=mult)
    state = {"labels": labels, "out_label": out_label, "rgb": rgb, "upp": upp,
             "calibrated": calibrated, "img_path": img_path, "ecds": ecds, "unit": unit_lbl,
             "centroids": centroids, "rows": rows, "row_pids": [r["particle"] for r in ordered],
             "sort_by": sort_by, "mult": mult,
             "manual_ids": sorted(int(v) for v in (keep_ids or set()))}
    return (overlay, _stats_md(stats, unit_lbl, calibrated),
            table, hist_img, _write_csv(img_path, rows, sort_by, mult), calib_md, (rgb, overlay), state)

def _compute_psd(img_path, size_text, known, unit, hist_mode, manual):
    """Compute button ONLY: run SAM2 once on the uploaded image (unless Manual mode), then
    measure + render. SAM2 is the heavy/GPU step and runs NOWHERE else — the Size/hist controls
    re-use the cached masks via `_refilter`/`_redraw_hist` (no re-segmentation). Stows the full
    frame + its labels in state so the Crop tool can crop the original and ⤢ Full frame restore."""
    if not img_path:
        return (None, "**Upload an SEM image first.**", [], None, None, "", None, {})
    rgb = data.load_rgb(img_path)
    upp, calibrated = _calibrate(img_path, known, unit)
    labels = _initial_labels(rgb, img_path, manual)       # SAM2 (or empty in Manual mode)
    out = _measure_and_render(rgb, labels, upp, calibrated, img_path, size_text, hist_mode)
    out[7]["orig_rgb"] = rgb                               # full frame — Crop always crops this
    out[7]["orig_labels"] = labels                         # for ⤢ Full frame reset
    out[7]["orig_manual_ids"] = []
    out[7]["cropped"] = False
    if manual:
        gr.Info("Manual mode — brush particles, then they appear in the table.")
    return out

def _refilter(state, size_text, hist_mode):
    """Re-filter / re-render / re-measure from the CACHED segmentation — NO SAM2. Wired to the
    Size textbox so adjusting the filter never re-segments."""
    if not state or "labels" not in state:               # nothing computed yet → prompt, don't segment
        return (None, "Press **Segment & Measure** to run the analysis.",
                [], None, None, "", None, state or {})
    return _measure_and_render(state["rgb"], state["labels"], state["upp"], state["calibrated"],
                               state["img_path"], size_text, hist_mode,
                               keep_ids=state.get("manual_ids"))

def _redraw_hist(hist_mode, state):
    """Redraw ONLY the histogram in a new mode from the cached ECDs (no re-measure)."""
    state = state or {}
    return _part_hist(state.get("ecds", []), state.get("unit", "px"), hist_mode)

def update_hist(hist_mode, state, x_min=None, x_max=None, x_interval=None,
                y_min=None, y_max=None, y_interval=None, auto_y=True,
                mult=1.0, x_label=None, y_label=None):
    """Apply the axis boxes + labels + multiplier to the histogram (Update button) from cached
    ECDs. auto_y=True ignores the Y boxes and fits Y to the bars within the chosen X range. A
    blank label falls back to the default; a set label is used verbatim with unit=''."""
    state = state or {}
    axis = build_axis_dict(x_min, x_max, x_interval, y_min, y_max, y_interval, auto_y)
    m = _multiplier(mult)
    unit = state.get("unit", "px")
    xl = x_label or "particle size — equivalent diameter"
    yl = y_label or "particle count"
    if x_label or y_label:                               # explicit labels → verbatim, no unit suffix
        unit = ""
    return _part_hist(state.get("ecds", []), unit, hist_mode, axis, xlabel=xl, ylabel=yl, mult=m)

def do_sort(state, sort_by, sel_id):
    """Re-render ONLY the table in the chosen order from cached rows (no re-measure). Particle
    numbers stay attached; only row order changes. Update the cached order and re-emit the scroll
    signal so a particle selected before the sort stays highlighted at its new row."""
    state = state or {}
    rows = state.get("rows", [])
    ordered = _ordered_rows(rows, sort_by)
    state["row_pids"] = [r["particle"] for r in ordered]
    state["sort_by"] = sort_by
    table = _table(rows, sort_by, state.get("mult", 1.0))
    total = len(ordered)
    jump = (f"{_row_index_of(state, int(sel_id))}|{total}"
            if sel_id and total else gr.update())
    return table, jump, state

def do_remult(state, mult, sort_by, hist_mode, x_min, x_max, x_interval,
              y_min, y_max, y_interval, auto_y, x_label, y_label, sel_id):
    """Re-render the table + histogram + CSV when the multiplier changes (no re-measure). Row
    order and particle numbers are untouched; re-emit the scroll signal and nudge the user to
    review the axis label (the unit may no longer match the scaled numbers)."""
    state = state or {}
    m = _multiplier(mult)
    state["mult"] = m
    rows = state.get("rows", [])
    sort_by = sort_by or state.get("sort_by", DEFAULT_SORT)
    table = _table(rows, sort_by, m)
    hist = update_hist(hist_mode, state, x_min, x_max, x_interval, y_min, y_max, y_interval,
                       auto_y, m, x_label, y_label)
    csv_path = _write_csv(state.get("img_path", "particles.png"), rows, sort_by, m)
    total = len(rows)
    jump = (f"{_row_index_of(state, int(sel_id))}|{total}"
            if sel_id and total else gr.update())
    return table, hist, csv_path, jump, _mult_note(m), state

def _autofill_axes(state):
    """After Segment & Measure: six nice-number axis values for the boxes + the default X-axis
    label (carrying the cached unit, so at the default multiplier it is already correct)."""
    state = state or {}
    unit = state.get("unit", "px")
    vals = histogram.auto_axis(state.get("ecds", []))
    x_label = f"particle size — equivalent diameter ({unit})"
    return _axis_box_updates(vals, unit) + (gr.update(value=x_label),)

def _noop10(state):
    """No visible change: keep state, leave every component untouched."""
    return (gr.update(),) * 7 + (state, gr.update(), gr.update())

def _on_click(state, tool, size_text, hist_mode, evt: gr.SelectData):
    """Result-image click dispatched by the Click-tool radio: Select / Add / Remove.
    Add/Remove apply immediately and refresh the overlay + table + histogram + stats + CSV."""
    if not state or "labels" not in state or evt is None or evt.index is None:
        return _noop10(state)
    x, y = int(evt.index[0]), int(evt.index[1])
    if tool == "Add":
        from software.particle.point_predict import point_predict
        bb = point_predict(state["rgb"], x, y)
        if bb is None:
            gr.Warning("Add: SAM found nothing there — click the particle's centre. "
                       "SAM can miss small / faint / low-contrast particles.")
            return _noop10(state)
        labels2, ok, msg = edits.add_mask(state["labels"], bb)
        if not ok:
            gr.Warning(msg)
            return _noop10(state)
        keep = _updated_manual_ids(state["labels"], labels2, state.get("manual_ids"))
        out = _full_refresh_outputs(state, labels2,
                                    list(state.get("undo", [])) + [state["labels"]], size_text,
                                    hist_mode, keep_ids=keep)
        return _select_added(out, state["labels"], labels2)  # highlight + scroll to the affected grain
    if tool == "Remove":
        labels2, ok, msg = edits.remove_at(state["labels"], state["out_label"], x, y)
        if not ok:
            gr.Warning(msg)
            return _noop10(state)
        keep = _updated_manual_ids(state["labels"], labels2, state.get("manual_ids"))
        return _full_refresh_outputs(state, labels2,
                                     list(state.get("undo", [])) + [state["labels"]], size_text,
                                     hist_mode, keep_ids=keep)
    # Select (default): highlight the clicked particle + scroll its table row + record it.
    out_label = np.asarray(state["out_label"])
    h, w = out_label.shape
    xi, yi = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
    pid = int(out_label[yi, xi])
    if pid <= 0:
        return _noop10(state)
    return (_highlight_overlay(state, pid), gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), state, f"{_row_index_of(state, pid)}|{int(out_label.max())}", pid)

def _row_index_of(state, pid):
    """Display-row index (0-based) of particle `pid` under the current sort, for the scroll
    signal. Falls back to pid-1 when row order isn't cached (legacy/empty state)."""
    pids = (state or {}).get("row_pids")
    if pids and pid in pids:
        return pids.index(pid)
    return pid - 1

def _on_row_select(state, evt: gr.SelectData):
    """Click a table row → highlight that particle in the image + record it as selected.
    Rows can be in any sort order, so map the visible row index → pid via state['row_pids']."""
    if not state or "out_label" not in state or evt is None or evt.index is None:
        return gr.update(), gr.update()
    idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    pids = state.get("row_pids") or list(range(1, int(np.asarray(state["out_label"]).max()) + 1))
    if idx < 0 or idx >= len(pids):
        return gr.update(), gr.update()
    pid = int(pids[idx])
    return _highlight_overlay(state, pid), pid

def _full_refresh_outputs(state, labels2, new_undo, size_text, hist_mode, keep_ids=None):
    """Apply an edit AND refresh everything (overlay + table + histogram + stats + CSV). Used by
    Delete/Undo/Add/Remove/Apply, so the table updates immediately. `keep_ids` protects manual
    grains from the Size/edge filter."""
    out = _measure_and_render(state["rgb"], labels2, state["upp"], state["calibrated"],
                              state["img_path"], size_text, hist_mode, keep_ids=keep_ids)
    out[7]["undo"] = new_undo
    out[7]["orig_rgb"] = state.get("orig_rgb")           # carry the full frame across edits
    cropped = state.get("cropped", False)
    out[7]["cropped"] = cropped
    if cropped:
        out[7]["orig_labels"] = state.get("orig_labels")
        out[7]["orig_manual_ids"] = state.get("orig_manual_ids", [])
    else:
        out[7]["orig_labels"] = labels2                  # full-frame edit persists across ⤢ Full frame
        out[7]["orig_manual_ids"] = out[7]["manual_ids"]
    return out + (gr.update(), None)                     # jump unchanged, clear selected_id

def _select_added(out, old_labels, labels2):
    """Highlight + scroll to the particle just added, in the refreshed 10-output CLICK shape
    `out`. measure_labels renumbers 1..N by area, so an added particle lands at its area rank
    somewhere in the (long) table — without selecting it, the user can't see the add landed and
    the table looks unchanged. Find the new id by reading out_label over the pixels the edit
    changed. No-op if that region was filtered out (the caller's guard already reverts then)."""
    new_state = out[7]
    out_label = np.asarray(new_state["out_label"])
    changed = np.asarray(labels2) != np.asarray(old_labels)
    vals = out_label[changed]
    vals = vals[vals > 0]
    if vals.size == 0:
        return out
    pid = int(np.bincount(vals).argmax())                # most-covered id = the new particle
    overlay = _highlight_overlay(new_state, pid)
    # out = (overlay, stats, table, hist, csv, calib, slider, state, jump, selected_id)
    return (overlay,) + tuple(out[1:8]) + (f"{_row_index_of(new_state, pid)}|{int(out_label.max())}", pid)

def _on_crop(coords, state, size_text, hist_mode):
    """Crop tool: crop the ORIGINAL frame to the drawn box, re-run SAM on just that crop, and
    make it the working image. Scale (µm/px) is unchanged by cropping."""
    if not state or "orig_rgb" not in state:
        gr.Warning("Crop: press Segment & Measure first.")
        return _noop10(state or {})
    orig = np.asarray(state["orig_rgb"])
    box = _parse_crop_box(coords, orig.shape[:2])
    if box is None:
        gr.Warning("Crop: draw a larger box.")
        return _noop10(state)
    y0, y1, x0, x1 = box
    crop = orig[y0:y1, x0:x1].copy()
    try:
        labels = _labels_full(state["img_path"], crop)       # SAM on the crop (cached by content)
    except Exception as e:                                    # noqa: BLE001
        gr.Warning(f"Crop: segmentation failed ({e}).")
        return _noop10(state)
    out = _measure_and_render(crop, labels, state["upp"], state["calibrated"],
                              state["img_path"], size_text, hist_mode)
    out[7]["orig_rgb"] = state["orig_rgb"]
    out[7]["orig_labels"] = state["orig_labels"]
    out[7]["orig_manual_ids"] = state.get("orig_manual_ids", [])
    out[7]["cropped"] = True                              # edits now happen in crop space
    return out + (gr.update(), None)

def _on_crop_reset(state, size_text, hist_mode):
    """⤢ Full frame: restore the (possibly edited) full frame + its labels and re-measure,
    keeping manual grains protected from the Size/edge filter."""
    if not state or "orig_rgb" not in state:
        return _noop10(state or {})
    out = _measure_and_render(state["orig_rgb"], state["orig_labels"], state["upp"],
                              state["calibrated"], state["img_path"], size_text, hist_mode,
                              keep_ids=state.get("orig_manual_ids"))
    out[7]["orig_rgb"] = state["orig_rgb"]
    out[7]["orig_labels"] = state["orig_labels"]
    out[7]["orig_manual_ids"] = state.get("orig_manual_ids", [])
    out[7]["cropped"] = False
    return out + (gr.update(), None)

def _apply_edits(add_url, erase_url, state, size_text, hist_mode):
    """✓ Apply edits (pore-style): decode the green add-layer + red erase-layer, carve then add
    in ONE re-measure. Manual grains are protected from the Size/edge filter, refreshes the
    overlay + table + histogram + stats + CSV, and selects the affected grain."""
    if not state or "labels" not in state:
        gr.Warning("Apply edits: press Segment & Measure first.")
        return _noop10(state or {})
    shape = np.asarray(state["rgb"]).shape[:2]
    add = _decode_brush_mask(add_url, shape)
    erase = _decode_brush_mask(erase_url, shape)
    labels2, ok, msg = edits.apply_edits(state["labels"], add, erase)
    if not ok:
        gr.Warning(msg)
        return _noop10(state)
    keep = _updated_manual_ids(state["labels"], labels2, state.get("manual_ids"))
    out = _full_refresh_outputs(state, labels2,
                                list(state.get("undo", [])) + [state["labels"]], size_text,
                                hist_mode, keep_ids=keep)
    return _select_added(out, state["labels"], labels2)  # highlight + scroll to the affected grain

def _delete_selected(selected_id, state, size_text, hist_mode):
    """🗑 Delete the selected particle and refresh the table/histogram immediately."""
    if not state or "labels" not in state or selected_id in (None, ""):
        gr.Warning("Delete: select a particle first — click it in Select mode or click its table row.")
        return _noop10(state or {})
    labels2, ok, msg = edits.delete_id(state["labels"], state["out_label"], int(selected_id))
    if not ok:
        gr.Warning(msg)
        return _noop10(state)
    keep = _updated_manual_ids(state["labels"], labels2, state.get("manual_ids"))
    return _full_refresh_outputs(state, labels2,
                                 list(state.get("undo", [])) + [state["labels"]], size_text,
                                 hist_mode, keep_ids=keep)

def _undo(state, size_text, hist_mode):
    """↩ Revert the last Add/Remove/Delete/Apply and refresh the table/histogram immediately."""
    if not state or not state.get("undo"):
        gr.Warning("Nothing to undo.")
        return _noop10(state or {})
    restored = state["undo"][-1]
    keep = _updated_manual_ids(restored, restored, state.get("manual_ids"))
    return _full_refresh_outputs(state, restored, list(state["undo"][:-1]),
                                 size_text, hist_mode, keep_ids=keep)

def _show_scale_dialog():
    """Reveal the per-upload known-scale card (called after an image upload)."""
    return gr.update(visible=True)

def _hide_scale_dialog():
    """Dismiss the card without changing the scale (the Skip button)."""
    return gr.update(visible=False)

def _apply_scale(known, unit):
    """Apply the dialog's Known Distance + Unit to the Scale & units fields, then dismiss the
    card. The unit passes through raw (core.calibration maps aliases at compute time); a
    blank/non-positive distance falls back to pixel units. Never segments — the user still
    presses Segment & Measure."""
    return (gr.update(value=known), gr.update(value=unit), gr.update(visible=False))
