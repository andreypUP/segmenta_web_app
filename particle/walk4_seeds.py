"""Pipeline walk, step 4: FIND SEEDS (one dot per particle).

On the median-denoised image we look for local brightness maxima -- the bright top of each
particle. Each maximum becomes a seed (red dot). MIN_DIST stops two dots landing on the same
particle (they must be at least ~one particle-radius apart). One dot = one particle-to-be.

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.walk4_seeds
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import peak_local_max

from . import data
from .calibrate_classical import find_band_top

MEDIAN_K = 9      # median window (odd); removes grain, keeps edges
MIN_DIST = 18     # min spacing between seeds (~one particle radius)


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = g[: find_band_top(g)]
    den = cv2.medianBlur(gray, MEDIAN_K)
    seeds = peak_local_max(den, min_distance=MIN_DIST, exclude_border=False)
    print("seeds (full image):", len(seeds))

    y0, x0, s = 850, 1050, 300
    gz = gray[y0:y0+s, x0:x0+s]
    in_crop = [(y - y0, x - x0) for y, x in seeds if y0 <= y < y0+s and x0 <= x < x0+s]
    print("seeds in crop:", len(in_crop))

    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    ax[0].imshow(gz, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("median-denoised crop (no dots)")
    ax[1].imshow(gz, cmap="gray", vmin=0, vmax=255)
    if in_crop:
        ys, xs = zip(*in_crop)
        ax[1].scatter(xs, ys, s=22, c="red", edgecolors="yellow", linewidths=0.5)
    ax[1].set_title("SEEDS: one red dot per particle (%d here)" % len(in_crop))
    for a in ax:
        a.axis("off")
    fig.suptitle("Step 4 - Find seeds (median k=%d, min_dist=%d)" % (MEDIAN_K, MIN_DIST), fontsize=14)
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "walk4_seeds.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
