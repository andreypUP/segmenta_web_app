"""min_distance sweep for the watershed step — visual tuning (no ground truth).

`min_distance` is the minimum spacing (px) between particle-centre seeds. Too small ->
multiple seeds land on one particle -> it gets cut into pieces (over-segmentation). Too
large -> neighbouring particles share one seed -> they merge (under-segmentation). With no
ground truth, the right value is the one whose outlines *look* most sensible to a human, so
this renders several values on the same zoom crop for a side-by-side eye test.

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.step_mindist_sweep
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
from .step_overlay import draw_overlay, OPEN_KERNEL, MIN_AREA_PX

SWEEP = [12, 16, 20, 24, 28, 32]   # min_distance values to compare


def labels_for(bp, min_distance):
    """Run threshold->open->watershed on an already-bandpassed image at one min_distance."""
    _t, binary = cv2.threshold(bp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.mean() > 127:
        binary = cv2.bitwise_not(binary)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    fg = binary > 0
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    peaks = peak_local_max(dist, min_distance=int(min_distance), labels=fg)
    markers = np.zeros(dist.shape, np.int32)
    for i, (y, x) in enumerate(peaks, start=1):
        markers[y, x] = i
    labels = watershed(-dist, markers, mask=fg).astype(np.int32)
    counts = np.bincount(labels.ravel())
    keep = counts >= MIN_AREA_PX
    keep[0] = False
    remap = np.zeros(counts.size, np.int32)
    remap[np.where(keep)[0]] = np.arange(1, int(keep.sum()) + 1)
    return remap[labels]


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = g[: find_band_top(g)]

    # bandpass the FULL frame once, then read out the zoom crop for each setting
    bp_full, _bg, _f = fft_bandpass(gray)
    y0, x0, s = 850, 1050, 300
    bp = bp_full.copy()
    gz = gray[y0:y0+s, x0:x0+s]

    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    for axi, md in zip(ax.ravel(), SWEEP):
        full_labels = labels_for(bp, md)
        # full-frame count (honest), but show the zoom crop relabelled for legibility
        n_full = int(full_labels.max())
        zlab = full_labels[y0:y0+s, x0:x0+s]
        ov = draw_overlay(gz, zlab)
        axi.imshow(ov)
        axi.set_title("min_distance=%d   (full-frame: %d particles)" % (md, n_full))
        axi.axis("off")

    fig.suptitle("Watershed min_distance sweep (zoom 300x300) — pick the most sensible separations",
                 fontsize=14)
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "step_mindist_sweep.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
