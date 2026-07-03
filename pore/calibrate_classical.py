"""Classical (no-OCR) scale-bar calibration for SEM micrographs.

The microscope burns an info strip across the bottom of every image containing a solid
white scale bar plus text (e.g. "10 um", "x2,000"). This module measures the *length of
that bar in pixels* using only standard image operations — no deep learning, nothing
hardcoded about the bar's length. The numeric value + unit (e.g. "10 um") are supplied by
the user, since that is the most error-sensitive quantity and the operator always knows it.

Pipeline (each step documented in steps/TECHNIQUES_LOG.md):
  find the black info strip -> Otsu binarize -> horizontal opening (erase text, keep bar)
  -> bounding-box width = bar length in px.  Then  um_per_px = user_value / bar_px.
"""
import cv2
import numpy as np

BAND_DARK_MAX = 25   # a row is part of the black info strip if its median brightness is below this
MIN_BAR_PX = 60      # ignore white shapes narrower than this (text strokes); the bar is far longer


def find_band_top(gray):
    """Row index where the bottom black info strip begins.

    Sample rows are gray (median ~50-100); the strip's rows are mostly black (~0). We start
    at the bottom and walk up while rows stay near-black, stopping at the first gray (sample)
    row — so the strip is located automatically, with no hardcoded row number.
    """
    height = gray.shape[0]
    row_med = np.median(gray, axis=1)
    row = height - 1
    while row > 0 and row_med[row] < BAND_DARK_MAX:
        row -= 1
    return row + 1


def detect_bar_px(gray, min_bar_px=MIN_BAR_PX):
    """Measure the scale bar's length in pixels (8-bit grayscale image in)."""
    band = gray[find_band_top(gray):, :]          # 1. keep only the black info strip
    if band.size == 0:                            # no dark banner (e.g. white-framed figure)
        return None                               # -> uncalibrated; caller handles gracefully

    # 2. Otsu binarize: bar + text -> white, background -> black (auto threshold, no magic number)
    _threshold, white = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 3. horizontal opening: keep only white shapes wider than min_bar_px -> text erased, bar kept
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_bar_px, 1))
    bar = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)

    # 4. width of the largest remaining shape's bounding box = bar length
    contours, _ = cv2.findContours(bar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return cv2.boundingRect(max(contours, key=cv2.contourArea))[2]


def calibrate(gray, value, unit):
    """Calibrate from the user-supplied scale-bar reading.

    `value` + `unit` are whatever the operator entered, e.g. (10, "um") or (500, "nm").
    The result `units_per_px` is in the SAME unit the user gave — the unit is NOT assumed
    to be micrometres. It is returned alongside so the unit always travels with the number.

        units_per_px = value / bar_px        # e.g. 10 um / 400 px = 0.025 um/px
                                             #      500 nm / 400 px = 1.25  nm/px
    """
    bar_px = detect_bar_px(gray)
    if not bar_px:
        return {"bar_px": None, "value": value, "unit": unit, "units_per_px": None}
    return {"bar_px": bar_px, "value": value, "unit": unit,
            "units_per_px": value / bar_px}
