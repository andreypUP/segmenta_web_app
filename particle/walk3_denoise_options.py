"""Pipeline walk, step 3 (options): compare denoisers on the zoom crop.

Gaussian smears edges; median and bilateral keep edges sharper. Shown so we can pick the one
that removes grain WITHOUT mushing the particle boundaries. (Final judgement is which gives one
clean seed per particle, but first just see what each does to the image.)

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.walk3_denoise_options
"""
import cv2
import matplotlib.pyplot as plt

from . import data
from .calibrate_classical import find_band_top


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = g[: find_band_top(g)]

    gauss = cv2.GaussianBlur(gray, (0, 0), 5.0)
    median = cv2.medianBlur(gray, 9)
    bilat = cv2.bilateralFilter(gray, d=9, sigmaColor=90, sigmaSpace=9)

    y0, x0, s = 850, 1050, 300
    crop = lambda im: im[y0:y0+s, x0:x0+s]
    panels = [("RAW (grainy)", gray), ("GAUSSIAN (smears edges)", gauss),
              ("MEDIAN (keeps edges)", median), ("BILATERAL (smart: keeps grooves)", bilat)]

    fig, ax = plt.subplots(1, 4, figsize=(20, 6))
    for axi, (title, im) in zip(ax, panels):
        axi.imshow(crop(im), cmap="gray", vmin=0, vmax=255)
        axi.set_title(title)
        axi.axis("off")
    fig.suptitle("Step 3 options - denoise without mushing edges", fontsize=14)
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "walk3_denoise_options.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
