import os

import cv2
import numpy as np

import calibrate_onimage

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "onimage_scalebar.jpg")


def _synthetic(bar_w=120):
    """A grey micrograph interior (value 80) with a white frame (255) around it, a white
    bar of width `bar_w`, and short white text glyphs that must be ignored."""
    img = np.full((300, 400), 255, np.uint8)        # white page
    img[20:260, 20:380] = 80                          # grey micrograph interior
    img[230:240, 40:40 + bar_w] = 255                 # the scale bar (wide, short)
    for i in range(3):                                # three ~15px "text" glyphs to the right
        img[228:248, 200 + i * 25:200 + i * 25 + 15] = 255
    return img


def test_detects_synthetic_bar_width():
    bar = calibrate_onimage.detect_bar_px(_synthetic(bar_w=120))
    assert bar is not None
    assert abs(bar - 120) <= 2          # opening may trim a pixel or two at the ends


def test_ignores_text_glyphs():
    # With only narrow glyphs and no wide bar, nothing should survive the opening.
    img = np.full((300, 400), 255, np.uint8)
    img[20:260, 20:380] = 80
    for i in range(3):
        img[228:248, 200 + i * 25:200 + i * 25 + 15] = 255
    assert calibrate_onimage.detect_bar_px(img) is None


def test_all_bright_returns_none():
    assert calibrate_onimage.detect_bar_px(np.full((100, 100), 255, np.uint8)) is None


def test_real_reference_image_bar_px():
    gray = cv2.imread(FIXTURE, cv2.IMREAD_GRAYSCALE)
    assert gray is not None
    bar = calibrate_onimage.detect_bar_px(gray)
    assert bar is not None
    assert abs(bar - 73) <= 3           # validated measurement on 1000010420.jpg
