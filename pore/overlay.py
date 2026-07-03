"""Build the two images the comparison slider wipes between:
left = original gray photo, right = overlay.

Two overlay modes:
  render_instances — every pore in its own distinct colour (instance map).
  render_highlight — one selected pore bright, the rest faded to faint ghosts.
"""
import cv2
import numpy as np

GOLDEN = 0.61803398875   # golden-ratio hue spacing → adjacent ids look different


def _draw_outline(ov, outline):
    """Trace a 1-px cyan contour of `outline` (bool mask) onto an RGB overlay in place,
    marking the curated (pinned) pores so they read as locked."""
    if outline is None or not outline.any():
        return ov
    from scipy import ndimage as ndi
    ring = outline & ~ndi.binary_erosion(outline)
    ov[ring] = (0, 255, 255)
    return ov


def _color_lut(max_id):
    """Distinct, deterministic RGB per label id. Built vectorised via HSV so it is
    cheap even for tens of thousands of pores; id 0 (background) stays black."""
    ids = np.arange(max_id + 1)
    hsv = np.zeros((max_id + 1, 1, 3), np.uint8)
    hsv[:, 0, 0] = ((ids * GOLDEN * 180) % 180).astype(np.uint8)   # OpenCV hue 0–179
    hsv[:, 0, 1] = 200                                             # saturation
    hsv[:, 0, 2] = 255                                             # value
    lut = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[:, 0, :].astype(np.uint8)
    lut[0] = 0
    return lut


def render(gray, pore_mask, outline=None):
    """Plain single-colour (red) overlay — kept for callers/tests that want it."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    overlay = rgb.copy()
    pore = pore_mask.astype(bool)
    overlay[pore] = (0.45 * overlay[pore] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)
    _draw_outline(overlay, outline)
    return rgb, overlay


def render_instances(gray, labels_kept, outline=None):
    """Overlay with each pore in its own colour (so touching pores read as separate)."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    overlay = rgb.copy()
    max_id = int(labels_kept.max())
    if max_id > 0:
        colors = _color_lut(max_id)[labels_kept]            # (height, width, 3)
        pore = labels_kept > 0
        overlay[pore] = (0.40 * overlay[pore] + 0.60 * colors[pore]).astype(np.uint8)
    _draw_outline(overlay, outline)
    return rgb, overlay


def render_highlight(gray, labels_kept, sel_id, color_mode="random"):
    """The selected pore bright yellow + magenta outline; all other pores faded to faint
    ghosts so you keep context without them competing for attention. The ghost tint follows
    the active colour mode — faint red in 'red' mode, faint per-instance hue in 'random' —
    so highlighting a pore never silently switches the overlay's colour scheme."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    overlay = rgb.copy()
    max_id = int(labels_kept.max())
    other = (labels_kept > 0) & (labels_kept != sel_id)
    if max_id > 0 and other.any():
        if color_mode == "red":
            overlay[other] = (0.85 * overlay[other] + 0.15 * np.array([255, 0, 0])).astype(np.uint8)
        else:
            colors = _color_lut(max_id)[labels_kept]
            overlay[other] = (0.85 * overlay[other] + 0.15 * colors[other]).astype(np.uint8)  # faint ghosts
    selected = labels_kept == sel_id
    if selected.any():
        overlay[selected] = (0.20 * overlay[selected] + 0.80 * np.array([255, 255, 0])).astype(np.uint8)  # bright
        contours, _ = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 0, 255), 2)    # magenta outline
    return rgb, overlay
