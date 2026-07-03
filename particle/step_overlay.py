"""Full classical pipeline -> outlined, numbered overlay for the visual eye-test.

This renders the END result of the current pipeline on a reference image so a human can
judge it directly (we have no ground truth; visual judgement is the loop). Pipeline:

  grayscale -> crop info strip -> FFT bandpass (flatten bg) -> Otsu threshold
  -> morphological open -> distance transform -> peak seeds -> watershed -> outline + number.

Two views are saved:
  * a FULL-frame overlay (does it generalise across the whole image?)
  * a ZOOM crop (are individual separations sensible up close?)

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.step_overlay
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from . import data
from .calibrate_classical import find_band_top
from .step3_bandpass import fft_bandpass

# --- segmentation knobs (visually tuned on reference only) ---
OPEN_KERNEL = 3      # erase salt specks after threshold
MIN_DISTANCE = 28    # min spacing between particle-centre seeds (~one particle wide)
MIN_AREA_PX = 25     # drop anything smaller than this (noise blobs)


def segment_bandpass(gray):
    """Return int32 label image using the bandpass-first classical pipeline."""
    bp, _bg, _f = fft_bandpass(gray)                       # 1. flatten illumination
    _t, binary = cv2.threshold(bp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)  # 2. global Otsu
    if binary.mean() > 127:                                # particles must be the white class
        binary = cv2.bitwise_not(binary)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)   # 3. remove specks
    fg = binary > 0
    if fg.sum() == 0:
        return np.zeros(gray.shape, np.int32)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)   # 4. distance transform
    peaks = peak_local_max(dist, min_distance=MIN_DISTANCE, labels=fg)  # 5. one seed/particle
    markers = np.zeros(dist.shape, np.int32)
    for i, (y, x) in enumerate(peaks, start=1):
        markers[y, x] = i
    labels = watershed(-dist, markers, mask=fg).astype(np.int32)        # 6. separate
    counts = np.bincount(labels.ravel())                   # 7. drop sub-min-area, relabel 1..N
    keep = counts >= MIN_AREA_PX
    keep[0] = False
    remap = np.zeros(counts.size, np.int32)
    remap[np.where(keep)[0]] = np.arange(1, int(keep.sum()) + 1)
    return remap[labels]


def draw_overlay(gray, labels, number=False):
    """Yellow particle outlines on the grayscale image; optionally number each particle."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for lab, slc in enumerate(ndi.find_objects(labels), start=1):
        if slc is None:
            continue
        m = (labels[slc] == lab).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [c + [slc[1].start, slc[0].start] for c in cnts]   # back to full-frame coords
        cv2.drawContours(rgb, cnts, -1, (255, 255, 0), 1)
        if number:
            ys, xs = np.where(labels == lab)
            cv2.putText(rgb, str(lab), (int(xs.mean()) - 5, int(ys.mean()) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 80, 80), 1, cv2.LINE_AA)
    return rgb


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[: find_band_top(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))]

    labels = segment_bandpass(gray)
    n = int(labels.max())
    full = draw_overlay(gray, labels)

    # zoom crop, numbered, so individual separations are legible
    y0, x0, s = 850, 1050, 300
    zlab = labels[y0:y0+s, x0:x0+s].copy()
    zoom = draw_overlay(gray[y0:y0+s, x0:x0+s], zlab, number=True)

    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    ax[0].imshow(full)
    ax[0].set_title("FULL frame: %d particles\n(bandpass -> Otsu -> watershed, min_dist=%d)" % (n, MIN_DISTANCE))
    ax[1].imshow(zoom)
    ax[1].set_title("ZOOM (300x300): are these separations sensible?")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "step_overlay_eyetest.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)
    print("total particles:", n)


if __name__ == "__main__":
    main()
