"""Path B: fresh classical particle segmentation (developed on reference images only).

Pipeline (each step documented in steps/TECHNIQUES_LOG.md):
  grayscale -> Gaussian blur -> CLAHE (local contrast) -> Otsu threshold
  -> morphological opening -> distance transform -> peak markers (size-matched)
  -> watershed -> per-label masks.

CLAHE evens out the uneven SEM brightness so Otsu cleanly separates particle
material from the dark inter-particle gaps. The watershed min-distance is the key
knob — it is the expected particle-centre spacing, so it must be matched to the
particle radius (too small over-segments, too large merges).

NEVER copied from feat/classical-porosity-spike. Constants below are the starting
point, tuned step-by-step on dataset/splits/x2000/reference/ only.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

BLUR_SIGMA = 1.0
CLAHE_CLIP = 2.0
OPEN_KERNEL = 3
MIN_DISTANCE = 11
MIN_AREA_PX = 30


def segment_labels(image_rgb, blur_sigma=BLUR_SIGMA, open_kernel=OPEN_KERNEL,
                   min_distance=MIN_DISTANCE, min_area_px=MIN_AREA_PX, clahe_clip=CLAHE_CLIP):
    """Run the pipeline and return an int32 label image (0=background, 1..N=particles).

    This is the fast path used by the app: it never materialises per-particle masks, so
    re-segmenting on every slider change is cheap. Small regions (< min_area_px) are
    removed vectorised and the survivors are relabelled 1..N contiguously.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), max(blur_sigma, 1e-6))
    if clahe_clip > 0:
        blur = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8)).apply(blur)
    _t, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.mean() > 127:
        binary = cv2.bitwise_not(binary)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    fg = binary > 0
    if fg.sum() == 0:
        return np.zeros(gray.shape, np.int32)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    peaks = peak_local_max(dist, min_distance=int(min_distance), labels=fg)
    if len(peaks) == 0:
        return np.zeros(gray.shape, np.int32)
    markers = np.zeros(dist.shape, np.int32)
    for i, (y, x) in enumerate(peaks, start=1):
        markers[y, x] = i
    labels = watershed(-dist, markers, mask=fg).astype(np.int32)
    # drop sub-min-area regions and relabel survivors 1..N (vectorised — no per-region loop)
    counts = np.bincount(labels.ravel())
    keep = counts >= int(min_area_px)
    keep[0] = False  # background
    remap = np.zeros(counts.size, np.int32)
    remap[np.where(keep)[0]] = np.arange(1, int(keep.sum()) + 1)
    return remap[labels]


def segment(image_rgb, blur_sigma=BLUR_SIGMA, open_kernel=OPEN_KERNEL,
            min_distance=MIN_DISTANCE, min_area_px=MIN_AREA_PX, clahe_clip=CLAHE_CLIP):
    """Return a list of uint8 masks, one per detected particle.

    Thin wrapper over segment_labels() for the measurement/test/compare consumers; the
    interactive app calls segment_labels() directly and avoids materialising masks.
    """
    labels = segment_labels(image_rgb, blur_sigma, open_kernel, min_distance, min_area_px, clahe_clip)
    masks = []
    for lab, slc in enumerate(ndi.find_objects(labels), start=1):
        if slc is None:
            continue
        full = np.zeros(labels.shape, np.uint8)
        full[slc] = (labels[slc] == lab).astype(np.uint8)
        masks.append(full)
    return masks
