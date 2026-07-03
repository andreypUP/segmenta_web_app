"""On-image scale-bar calibration for publication-style micrographs.

Unlike calibrate_classical (which assumes the microscope's black info-banner), some figures
place a solid white scale bar directly ON the micrograph, with white "N um" text beside it
and white page margins/frame around the image — no dark banner at all. This module measures
that bar's length in pixels using only standard image operations.

Pipeline (mirrors calibrate_classical's shape):
  trim the bright frame/margins -> threshold bright pixels (bar + text) -> horizontal opening
  (erase text strokes, keep the wide bar) -> bounding-box width of the widest survivor = bar
  length in px.  The numeric value + unit are supplied by the user, exactly as in
  calibrate_classical.
"""
import cv2
import numpy as np

BRIGHT = 200       # a pixel is "white" (bar or text) at or above this 8-bit value
MIN_BAR_PX = 40    # ignore white shapes narrower than this (text glyphs); the bar is wider
FRAME_THR = 200    # a row/column whose median is >= this is uniform page margin


def _interior(gray, frame_thr=FRAME_THR):
    """Bounding box of the micrograph interior, trimming uniform-bright page margins.

    Rows/columns whose median brightness is >= frame_thr are white margin; the interior is the
    bounding box of the remaining (darker, image) rows and columns. Returns the cropped
    sub-array, or None if the whole image is bright (no interior to measure).
    """
    row_med = np.median(gray, axis=1)
    col_med = np.median(gray, axis=0)
    rows = np.where(row_med < frame_thr)[0]
    cols = np.where(col_med < frame_thr)[0]
    if not len(rows) or not len(cols):
        return None
    return gray[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def detect_bar_px(gray, bright=BRIGHT, min_bar_px=MIN_BAR_PX, frame_thr=FRAME_THR):
    """Measure the on-image scale bar's length in pixels (8-bit grayscale image in)."""
    interior = _interior(gray, frame_thr)          # 1. trim the white page frame/margins
    if interior is None:
        return None
    # 2. threshold bright pixels: bar + text glyphs -> white, grey matrix / dark features -> black
    white = (interior >= bright).astype(np.uint8) * 255
    # 3. horizontal opening: keep white shapes wider than min_bar_px -> text erased, bar kept
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_bar_px, 1))
    bar = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)
    # 4. width of the largest remaining shape's bounding box = bar length
    contours, _ = cv2.findContours(bar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return int(cv2.boundingRect(max(contours, key=cv2.contourArea))[2])
