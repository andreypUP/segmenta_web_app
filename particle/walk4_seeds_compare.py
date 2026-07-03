"""Pipeline walk, step 4 (compare): judge denoise by SEED QUALITY, not looks.

Median looked nicer to the eye, but the denoise is only an internal helper for seeding. The
real test is which gives ~one clean seed per particle. Same crop, same min_dist, seeds drawn on
top for median vs Gaussian.

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.walk4_seeds_compare
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import peak_local_max

from . import data
from .calibrate_classical import find_band_top

MIN_DIST = 18


def seeds_in_crop(den, y0, x0, s):
    pk = peak_local_max(den, min_distance=MIN_DIST, exclude_border=False)
    return [(y - y0, x - x0) for y, x in pk if y0 <= y < y0+s and x0 <= x < x0+s], len(pk)


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = g[: find_band_top(g)]
    med = cv2.medianBlur(gray, 9)
    gau = cv2.GaussianBlur(gray, (0, 0), 5.0)

    y0, x0, s = 850, 1050, 300
    gz = gray[y0:y0+s, x0:x0+s]
    med_pts, med_n = seeds_in_crop(med, y0, x0, s)
    gau_pts, gau_n = seeds_in_crop(gau, y0, x0, s)
    print("median seeds full:", med_n, " gaussian seeds full:", gau_n)

    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    for axi, (title, pts) in zip(ax, [("MEDIAN seeds (noisy, clumped)", med_pts),
                                       ("GAUSSIAN seeds (cleaner, ~1 per particle)", gau_pts)]):
        axi.imshow(gz, cmap="gray", vmin=0, vmax=255)
        if pts:
            ys, xs = zip(*pts)
            axi.scatter(xs, ys, s=22, c="red", edgecolors="yellow", linewidths=0.5)
        axi.set_title("%s\n%d dots in crop" % (title, len(pts)))
        axi.axis("off")
    fig.suptitle("Step 4 - judge denoise by SEEDS, not looks (min_dist=%d)" % MIN_DIST, fontsize=14)
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "walk4_seeds_compare.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
