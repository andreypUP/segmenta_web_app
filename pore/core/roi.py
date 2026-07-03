import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import morphology
from skimage.filters import threshold_otsu


def particle_roi(gray: np.ndarray, window: int = 21, close_radius: int = 15,
                 min_frac: float = 0.5) -> np.ndarray:
    """Boolean ROI mask of the textured particle (foreground).

    The particle surface is high-variance; the off-particle background is
    smooth. Local standard deviation -> Otsu -> close + fill holes -> keep the
    largest connected component. Falls back to the full frame (all True) if the
    result covers < ``min_frac`` of the image, so detection failure degrades to
    current full-frame behaviour, never worse.
    """
    gray_float = gray.astype(np.float32)
    mean = cv2.boxFilter(gray_float, -1, (window, window))
    mean_of_squares = cv2.boxFilter(gray_float * gray_float, -1, (window, window))
    std = np.sqrt(np.clip(mean_of_squares - mean * mean, 0, None))
    if std.max() <= std.min():                 # flat image: no texture signal
        return np.ones(gray.shape, dtype=bool)
    textured = std > threshold_otsu(std)
    # Morphological close with a disk SE. cv2.morphologyEx is bit-for-bit
    # identical to skimage's binary closing here (same dilate→erode, same
    # footprint) but ~90x faster on full-frame images — the dominant pipeline
    # cost, re-run on every dev toggle, so it must be fast.
    disk = morphology.disk(close_radius).astype(np.uint8)
    textured = cv2.morphologyEx(textured.astype(np.uint8), cv2.MORPH_CLOSE, disk).astype(bool)
    textured = ndi.binary_fill_holes(textured)
    labels, component_count = ndi.label(textured)
    if component_count == 0:
        return np.ones(gray.shape, dtype=bool)
    counts = np.bincount(labels.ravel())
    counts[0] = 0                              # ignore background label
    roi = labels == int(counts.argmax())       # largest connected component
    if roi.sum() < min_frac * gray.size:
        return np.ones(gray.shape, dtype=bool)
    return roi
