"""EXPLORATION SPIKE: sweep the seed-coarseness of the bright-cap marker watershed.

The candidate over-segmented because each particle threw off several brightness maxima. Two
knobs control how many seeds a particle produces:
  * SIGMA       -- how much we blur before finding caps (more blur -> fewer, cleaner maxima)
  * MIN_DISTANCE-- minimum spacing allowed between seeds (larger -> seeds thinned out)
We render a SIGMA x MIN_DISTANCE grid of outline overlays on the same zoom crop so a human can
pick the setting where it's ~one outline per visible particle (no ground truth; judge by eye).

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.test_seed_sweep
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from . import data
from .calibrate_classical import find_band_top
from .step3_bandpass import fft_bandpass
from .step_overlay import draw_overlay

SIGMAS = [2.0, 3.5, 5.0]
MIN_DISTS = [12, 18, 26]
BG_PCTL = 10


def candidate_labels(gray, sigma, min_distance):
    sm = cv2.GaussianBlur(gray, (0, 0), sigma)
    seeds = peak_local_max(sm, min_distance=min_distance, exclude_border=False)
    markers = np.zeros(sm.shape, np.int32)
    for i, (y, x) in enumerate(seeds, start=1):
        markers[y, x] = i
    nseed = len(seeds)
    bg = sm < np.percentile(sm, BG_PCTL)
    markers[bg & (markers == 0)] = nseed + 1
    labels = watershed((255 - sm).astype(np.float32), markers)
    labels[labels == nseed + 1] = 0
    return labels.astype(np.int32), nseed


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = g[: find_band_top(g)]

    y0, x0, s = 850, 1050, 300
    gz = gray[y0:y0+s, x0:x0+s]

    fig, ax = plt.subplots(len(SIGMAS), len(MIN_DISTS), figsize=(15, 15))
    for r, sigma in enumerate(SIGMAS):
        for c, md in enumerate(MIN_DISTS):
            labels, nseed = candidate_labels(gray, sigma, md)
            ov = draw_overlay(gz, labels[y0:y0+s, x0:x0+s].copy())
            axi = ax[r, c]
            axi.imshow(ov)
            axi.set_title("sigma=%.1f  min_dist=%d\n%d particles (full)" % (sigma, md, nseed))
            axi.axis("off")
            print("sigma=%.1f md=%d -> %d" % (sigma, md, nseed))
    fig.suptitle("Bright-cap marker watershed: seed-coarseness sweep (zoom 300x300)\n"
                 "pick where it's ~one outline per visible particle", fontsize=14)
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "test_seed_sweep.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
