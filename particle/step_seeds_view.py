"""Visualise the watershed SEED DOTS at different min_distance values.

Each red dot is one seed (= one particle-to-be). This makes `min_distance` concrete: at a
small value many dots pile onto a single particle (it will be split); at a larger value the
dots thin out to ~one per particle. Same zoom crop, three settings, dots drawn on top.

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.step_seeds_view
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import peak_local_max

from . import data
from .calibrate_classical import find_band_top
from .step3_bandpass import fft_bandpass
from .step_overlay import OPEN_KERNEL

SHOW = [12, 20, 28]   # min_distance values to visualise as seed dots


def binary_and_dist(bp):
    _t, binary = cv2.threshold(bp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.mean() > 127:
        binary = cv2.bitwise_not(binary)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    return binary > 0, dist


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = g[: find_band_top(g)]
    bp, _bg, _f = fft_bandpass(gray)

    y0, x0, s = 850, 1050, 300
    fg = binary_and_dist(bp)[0][y0:y0+s, x0:x0+s]
    dist = binary_and_dist(bp)[1][y0:y0+s, x0:x0+s]
    gz = gray[y0:y0+s, x0:x0+s]

    fig, ax = plt.subplots(1, 3, figsize=(16, 6))
    for axi, md in zip(ax, SHOW):
        peaks = peak_local_max(dist, min_distance=md, labels=fg)
        axi.imshow(gz, cmap="gray", vmin=0, vmax=255)
        if len(peaks):
            axi.scatter(peaks[:, 1], peaks[:, 0], s=18, c="red",
                        edgecolors="yellow", linewidths=0.4)
        axi.set_title("min_distance=%d  ->  %d seed dots" % (md, len(peaks)))
        axi.axis("off")

    fig.suptitle("Each red dot = one watershed seed = one particle-to-be "
                 "(small dist = too many dots per particle)", fontsize=13)
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "step_seeds_view.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
