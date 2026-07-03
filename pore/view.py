"""Pore-tab presenters: pure formatting of results into tables, histograms,
status strings, axis boxes, and recoloured overlays. No event handling, no
segmentation. Moved verbatim out of pore/app.py."""
import math
from core import feret, histogram
import overlay as overlay_mod
from studio_kit.axes import axis_box_updates


def parse_size_range(text):
    """ImageJ 'Size (pixel²)' field: 'min-max', max may be 'Infinity'. Lenient —
    a malformed entry falls back to 0–Infinity (include everything)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0.0, math.inf

    def parse_token(token, default):
        lowered = token.strip().lower()
        if lowered in ("infinity", "inf", "∞", ""):
            return math.inf
        try:
            return float(token)
        except ValueError:
            return default

    parts = [part for part in cleaned.split("-") if part.strip() != ""]
    min_area = parse_token(parts[0], 0.0) if parts else 0.0
    max_area = parse_token(parts[1], math.inf) if len(parts) > 1 else math.inf
    if min_area == math.inf:         # a lone 'Infinity' is nonsensical as a min
        min_area = 0.0
    if min_area > max_area:
        min_area, max_area = max_area, min_area
    return min_area, max_area

# Histogram display modes — the "Histogram type" selector above the plot, ported from the
# x2000 particle-size-distribution branch so the user can switch the fitted curve.
HIST_PLAIN, HIST_GAUSS, HIST_SKEW = histogram.HIST_PLAIN, histogram.HIST_GAUSS, histogram.HIST_SKEW

HIST_MODES = histogram.HIST_MODES

def _histogram(d_eqs, unit, mode=HIST_PLAIN, n_bins=30, mult=1.0, axis=None,
               xlabel="pore size — equivalent diameter", ylabel="pore count"):
    # Equivalent diameters are scaled by the display multiplier (a plain ×m) before plotting.
    if mult != 1.0:
        d_eqs = [d * mult for d in d_eqs]
    return histogram.render(d_eqs, unit, mode=mode, n_bins=n_bins,
                            xlabel=xlabel, ylabel=ylabel,
                            title="Pore size distribution (n={n})", empty_msg="no pores",
                            **(axis or {}))

def _axis_values(d_eqs, mult=1.0):
    """Auto-fill values for the six axis boxes, computed on the display-scaled diameters."""
    scaled = [d * mult for d in d_eqs] if mult != 1.0 else d_eqs
    return histogram.auto_axis(scaled)

# "Diameter" = equivalent circular diameter d_eq = 2·√(A/π) (the inverse of
# A = π(d/2)²) — the pore-size measure the PSD histogram uses. The rest mirror
# ImageJ's Set Measurements columns.
TABLE_HEADERS = ["Area", "Diameter", "Feret", "FeretX", "FeretY", "FeretAngle", "MinFeret"]

DISPLAY_HEADERS = ["#"] + TABLE_HEADERS          # leading permanent-number column (like ImageJ)

# The "#" column is each pore's PERMANENT detection number (pore_no), assigned once and kept
# through edits — it never changes when the table is sorted. The sort control only reorders
# rows. Default is detection order (ImageJ's Results default).
SORT_BY_NUMBER = "# (number)"

SORT_BY_AREA = "Area (largest first)"

SORT_BY_AREA_ASC = "Area (smallest first)"

SORT_CHOICES = [SORT_BY_NUMBER, SORT_BY_AREA, SORT_BY_AREA_ASC]

DEFAULT_SORT = SORT_BY_NUMBER

_SORT_KEYS = {                                   # choice → (row key, descending?)
    SORT_BY_NUMBER: ("pore_no", False),
    SORT_BY_AREA: ("area_um2", True),
    SORT_BY_AREA_ASC: ("area_um2", False),
}

def _ordered_rows(rows, sort_by):
    """The pore rows in the chosen display order. Shared by the table renderer and the
    click→row mapping so a click always lands on the row the user actually sees. Sort keys are
    base-unit values; a positive multiplier preserves order, so it's never applied before sorting."""
    key, desc = _SORT_KEYS.get(sort_by, _SORT_KEYS[DEFAULT_SORT])
    return sorted(rows, key=lambda r: (r.get(key) is None, r.get(key) or 0), reverse=desc)

def _multiplier(v):
    """Display multiplier: a positive float (e.g. 1000, 0.1); blank/non-numeric/≤0 → 1.0."""
    try:
        multiplier = float(v)
        return multiplier if multiplier > 0 else 1.0
    except (TypeError, ValueError):
        return 1.0

def _table(res, unit, sort_by=DEFAULT_SORT, mult=1.0):
    # permanent number + Area, equivalent Diameter, ImageJ columns, all to 3 decimal places.
    # The display multiplier is a plain factor: every measurement (Area included) is ×m; only
    # the angle is left alone. Feret is measured lazily (largest pores only in the live view),
    # so smaller pores' Feret cells are blank here — None renders as an empty cell. CSV has all.
    multiplier = mult
    def round3(value, factor=multiplier):
        return round(value * factor, 3) if value is not None else None
    return [[row["pore_no"], round3(row["area_um2"]), round3(row["d_eq"]), round3(row["feret"]),
             round3(row["feret_x"]), round3(row["feret_y"]), round3(row["feret_angle"], 1.0), round3(row["minferet"])]
            for row in _ordered_rows(res.pore_rows, sort_by)]

# Keyboards have no 'µ' key, so accept the spellings people actually type and fold
# them to the canonical micro sign (and likewise tidy nm/mm word forms).
_UNIT_ALIASES = {
    "um": "µm", "u": "µm", "μm": "µm", "μ": "µm", "µ": "µm", "mu": "µm", "mum": "µm",
    "micron": "µm", "microns": "µm", "micrometer": "µm", "micrometers": "µm",
    "micrometre": "µm", "micrometres": "µm",
    "nm": "nm", "nanometer": "nm", "nanometers": "nm", "nanometre": "nm", "nanometres": "nm",
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "px": "px", "pixel": "px", "pixels": "px",
}

def _normalize_unit(unit):
    """Map a typed unit to its canonical form: 'um'/'micron'/… → 'µm', etc."""
    cleaned = str(unit).strip()
    return _UNIT_ALIASES.get(cleaned.lower(), cleaned or "µm")

def _size_filter_label(pixel_units, unit):
    """Label for the size-filter textbox. Checked → raw px²; unchecked → the
    user's calibrated <unit>² (matches ImageJ's Analyze Particles Size field)."""
    if pixel_units:
        return "Pore size filter (px²)"
    return f"Pore size filter ({_normalize_unit(unit)}²)"

def _known_distance(known):
    """The scale-bar's printed value as a positive float, or None (→ uncalibrated).
    The bar's pixel length is measured automatically in analysis, so the user only
    supplies this value + the unit; scale = known_distance ÷ measured bar pixels."""
    try:
        value = float(known)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None

def _status(res, unit, n_pinned=0):
    if res.um_per_px:
        bar = f" · bar {res.bar_px:.0f} px" if res.bar_px else ""
        scale = f"scale {res.um_per_px:.4g} {unit}/px{bar}"
    else:
        scale = "uncalibrated (px) — set Known Distance + Unit, then press Update"
    pinned = f" ({n_pinned} pinned)" if n_pinned else ""
    text = (f"**{len(res.pore_rows)} pores**{pinned} · porosity {res.porosity_full:.1f}% "
            f"(%Area) · {scale}")
    if res.warnings:
        text += "\n\n⚠️ " + " · ".join(res.warnings)
    return text

def _scale_readout(res, unit):
    """ImageJ-style calibration line for the Scale & units panel, mirroring the
    Set Scale dialog's 'Scale: N pixels/unit'. Also shows the µm/px the app uses
    internally and the auto-measured bar length, to cross-check against ImageJ."""
    if not res.um_per_px:
        return "**Scale:** uncalibrated — set Known Distance + Unit, then Update"
    bar = f" · bar {res.bar_px:.0f} px" if res.bar_px else ""
    return (f"**Scale:** {1 / res.um_per_px:.2f} pixels/{unit}  "
            f"({res.um_per_px:.4g} {unit}/px){bar}")

def _recolor(res, color_mode):
    """Re-render ONLY the overlay for a colour switch (red ↔ random), reusing the cached
    segmentation. No-op if the cached result is already in the requested colour. Mutates the
    cached result in place so repeated calls in the same colour stay free."""
    if getattr(res, "_color_mode", None) == color_mode:
        return res
    if color_mode == "red":
        res.original, res.overlay = overlay_mod.render(res.gray, res.labels_kept > 0)
    else:
        res.original, res.overlay = overlay_mod.render_instances(res.gray, res.labels_kept)
    res._color_mode = color_mode
    return res

def _twin_overlay(res, color_mode, sel_id=None):
    """The OPPOSITE-colour version of EXACTLY what result_view shows — a plain overlay, or the
    same pore highlighted — so the browser can swap colours instantly (SWAP_COLOUR) with the
    selection intact. Every view handler returns this alongside its main overlay so the hidden
    #result_alt twin is always in lock-step: no separate event reading stale sibling outputs,
    hence no 'highlight lost / one selection behind' races. sel_id present (and still in the
    result) → highlight in the other colour; otherwise → the plain other-colour overlay."""
    other = "random" if color_mode == "red" else "red"
    if sel_id is not None and (res.labels_kept == int(sel_id)).any():
        _, ov = overlay_mod.render_highlight(res.gray, res.labels_kept, int(sel_id), other)
        return ov
    if other == "red":
        _, ov = overlay_mod.render(res.gray, res.labels_kept > 0)
    else:
        _, ov = overlay_mod.render_instances(res.gray, res.labels_kept)
    return ov

def _mult_note(mult):
    """Reminder shown when the display multiplier is non-default: the histogram numbers are
    scaled, so the axis label may no longer match until the user edits it and presses Update."""
    if mult == 1.0:
        return ""
    return (f"⚠ Multiplier is now ×{mult:g} — the axis numbers are scaled; "
            f"review the **X axis label** and press **Update**.")

_axis_box_updates = axis_box_updates  # facade: shared impl in studio_kit.axes

def _pore_line(res, row, lab, prefix, unit, mult=1.0):
    scale = res.um_per_px if res.um_per_px else 1.0
    feret_measures = feret.measures_for_labels(res.labels_kept, [lab]).get(lab, {})
    feret_um = feret_measures.get("feret_px", 0.0) * scale * mult
    minferet_um = feret_measures.get("minferet_px", 0.0) * scale * mult
    return (f"{prefix} **# {row['pore_no']}** · Area {row['area_um2'] * mult:.2f} {unit}² · "
            f"Diameter {row['d_eq'] * mult:.2f} {unit} · Feret {feret_um:.2f} {unit} · MinFeret {minferet_um:.2f} {unit}")

def _res_cell(v):
    """A resolution value as a CSV cell: the integer as a string, or '' if blank/invalid."""
    try:
        return str(int(float(v))) if v is not None and float(v) > 0 else ""
    except (TypeError, ValueError):
        return ""
