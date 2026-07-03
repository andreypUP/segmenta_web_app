import os, sys
import cv2
import numpy as np
from software.particle import app, data
from software.particle import handlers

# the shared calibration helper the app now uses
_PORE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(app.__file__))), "pore")
if _PORE not in sys.path:
    sys.path.insert(0, _PORE)
from core import calibration as cal


def test_um_per_px_from_value_formula():
    assert abs(cal.um_per_px_from_value(200, 10, "µm") - 0.05) < 1e-9


def test_app_calibrate_on_reference_image_is_microns():
    path = str(data.reference_images()[0])           # _calibrate now takes an image PATH
    upp, calibrated = handlers._calibrate(path, 10, "µm")
    assert calibrated is True
    assert 0 < upp < 1            # 10 µm / ~399 px ≈ 0.025 µm/px


def test_app_calibrate_blank_value_falls_back_to_pixels():
    path = str(data.reference_images()[0])
    upp, calibrated = handlers._calibrate(path, "", "µm")
    assert calibrated is False and upp == 1.0
