import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert a SEM image to 8-bit grayscale using ITU-R BT.601 weighted luma
    (gray = 0.299·R + 0.587·G + 0.114·B). Already-gray (2D) input is returned as-is.

    cv2.imread loads colour as BGR (not RGB), so we use COLOR_BGR2GRAY / COLOR_BGRA2GRAY:
    these apply the SAME BT.601 weights as COLOR_RGB2GRAY, only with the channel order that
    matches our data. On these grey SEM frames R=G=B, so the result is identical either way —
    but BGR2GRAY is the correct call to document, since RGB2GRAY on BGR data would swap R and B."""
    if img.ndim == 2:
        return img
    channels = img.shape[2]
    code = cv2.COLOR_BGRA2GRAY if channels == 4 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(img, code)


def crop_banner(img: np.ndarray, banner_top: int) -> np.ndarray:
    """Return rows above banner_top (the SEM info banner is excluded)."""
    if banner_top is None or banner_top >= img.shape[0] or banner_top <= 0:
        return img
    return img[:banner_top, ...]
