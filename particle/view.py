"""Particle-tab presenters: pure formatting of rows into tables, the histogram,
stats markdown, overlays, and crop/brush mask decoding. No event handling. Moved
verbatim out of particle/app.py."""
import base64
import io
import cv2
import numpy as np
from PIL import Image
from skimage.segmentation import find_boundaries
from core import histogram
import software.particle.measure as measure
from studio_kit.axes import axis_box_updates


COLUMNS = ["particle", "Area", "Feret", "FeretX", "FeretY", "FeretAngle", "MinFeret", "ECD"]

# The "particle" column is each particle's number (its area rank, 1 = largest), assigned by
# measure.measure_labels and kept through the table sort — sorting only reorders rows. Because
# ids ARE area-ranked, "# (number)" and "Area (largest first)" produce the same order; both are
# offered for parity with the pore tab. Default is "# (number)" (ImageJ Results default).
SORT_BY_NUMBER = "# (number)"

SORT_BY_AREA = "Area (largest first)"

SORT_BY_AREA_ASC = "Area (smallest first)"

SORT_CHOICES = [SORT_BY_NUMBER, SORT_BY_AREA, SORT_BY_AREA_ASC]

DEFAULT_SORT = SORT_BY_NUMBER

_SORT_KEYS = {                                   # choice → (row key, descending?)
    SORT_BY_NUMBER: ("particle", False),
    SORT_BY_AREA: ("Area", True),
    SORT_BY_AREA_ASC: ("Area", False),
}

def _ordered_rows(rows, sort_by):
    """The particle rows in the chosen display order. Shared by the table renderer and the
    click→row mapping so a click always lands on the row the user sees. Sort keys are base-unit
    values; a positive multiplier preserves order, so it's never applied before sorting."""
    key, desc = _SORT_KEYS.get(sort_by, _SORT_KEYS[DEFAULT_SORT])
    return sorted(rows, key=lambda r: (r.get(key) is None, r.get(key) or 0), reverse=desc)

def _multiplier(v):
    """Display multiplier: a positive float (e.g. 1000, 0.1); blank/non-numeric/≤0 → 1.0."""
    try:
        m = float(v)
        return m if m > 0 else 1.0
    except (TypeError, ValueError):
        return 1.0

def _mult_note(mult):
    """Reminder shown when the display multiplier is non-default: the histogram numbers are
    scaled, so the axis label may no longer match until the user edits it and presses Update."""
    if mult == 1.0:
        return ""
    return (f"⚠ Multiplier is now ×{mult:g} — the axis numbers are scaled; "
            f"review the **X axis label** and press **Update**.")

def _parse_crop_box(text, shape):
    """Parse a 'x0,y0,x1,y1' box (full-frame px) → (y0,y1,x0,x1) slice bounds clamped to
    shape (H,W). Returns None if malformed or smaller than 8 px on a side."""
    H, W = shape
    try:
        x0, y0, x1, y1 = (int(round(float(v))) for v in text.split(","))
    except (ValueError, AttributeError):
        return None
    x0, x1 = sorted((max(0, min(x0, W)), max(0, min(x1, W))))
    y0, y1 = sorted((max(0, min(y0, H)), max(0, min(y1, H))))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return (y0, y1, x0, x1)

def _decode_brush_mask(data_url, shape):
    """Canvas PNG data-URL → bool HxW mask (alpha>0), resized to shape (H,W) with
    nearest-neighbor so thin strokes / sharp edges survive a resolution mismatch."""
    if not data_url or "," not in data_url:
        return np.zeros(shape, bool)
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        img = Image.open(io.BytesIO(raw)).convert("RGBA").resize(
            (shape[1], shape[0]), Image.NEAREST)
    except Exception:                                    # noqa: BLE001 — malformed paint layer
        return np.zeros(shape, bool)
    return np.asarray(img)[:, :, 3] > 0

def _render(rgb, label, centroids):
    """Filled-color overlay: one random colour per particle id, blended 50/50."""
    if rgb is None or label is None:
        return rgb
    label = np.asarray(label)
    n = int(label.max())
    rng = np.random.default_rng(0)
    lut = rng.integers(60, 256, size=(n + 1, 3)).astype(np.float32)
    fg = label > 0
    out = rgb.astype(np.float32)
    out[fg] = out[fg] * 0.5 + lut[label][fg] * 0.5
    return out.clip(0, 255).astype(np.uint8)

def _stats_md(stats, unit, calibrated):
    if not stats:
        return "_No particles found._"
    note = "" if calibrated else "  \n_(uncalibrated — sizes in pixels; type Known Distance + Unit)_"
    return (f"**n = {stats['n']}**  \n"
            f"Equivalent-diameter D10/D50/D90 = "
            f"{stats['D10']:.3g} / {stats['D50']:.3g} / {stats['D90']:.3g} {unit}  \n"
            f"mean={stats['mean']:.3g} {unit}, min={stats['min']:.3g}, max={stats['max']:.3g}{note}")

def _table(rows, sort_by=DEFAULT_SORT, mult=1.0):
    """Per-particle table rows in display order. The particle number is verbatim; every
    measurement is ×mult except FeretAngle; lazily-missing cells stay blank (None)."""
    def s(v, p=mult):
        return round(float(v) * p, 3) if v is not None else None
    out = []
    for r in _ordered_rows(rows, sort_by):
        out.append([r["particle"]] + [
            s(r[c], 1.0) if c == "FeretAngle" else s(r[c]) for c in COLUMNS[1:]])
    return out

def _part_hist(ecds, unit, mode, axis=None,
               xlabel="particle size — equivalent diameter", ylabel="particle count", mult=1.0):
    """Render the ECD histogram. The display multiplier scales every value before plotting
    (so the bars + axis numbers move together); the unit/labels are caller-supplied."""
    vals = [e * mult for e in ecds] if mult != 1.0 else ecds
    return histogram.render(vals, unit, mode=mode, xlabel=xlabel, ylabel=ylabel,
                            title="Particle size distribution (n={n})", empty_msg="no particles",
                            **(axis or {}))

_axis_box_updates = axis_box_updates  # facade: shared impl in studio_kit.axes

def _highlight_overlay(state, pid):
    """Re-render the cached overlay with particle `pid` filled bright yellow + a thick
    yellow outline, so the selected particle clearly stands out on a downscaled view."""
    out_label = np.asarray(state["out_label"])
    base = _render(state["rgb"], out_label, state.get("centroids", []))
    sel = out_label == pid
    if sel.any():
        base = base.copy()
        yellow = np.array([255, 255, 0], np.float32)
        base[sel] = (base[sel].astype(np.float32) * 0.35 + yellow * 0.65).astype(np.uint8)
        outline = find_boundaries(sel, mode="outer").astype(np.uint8)
        outline = cv2.dilate(outline, np.ones((3, 3), np.uint8), iterations=2)
        base[outline > 0] = (255, 255, 0)
    return base
