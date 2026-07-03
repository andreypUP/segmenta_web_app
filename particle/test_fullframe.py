"""EXPLORATION SPIKE: show ONE candidate setting on the WHOLE micrograph (not a crop).

Left  = the raw image we are working on (SSZ 1 SEM X2000), info strip removed.
Right = the same image with the bright-cap marker-watershed outlines drawn on top.
One image, one setting, full frame -- so the result can be judged as a whole.

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.test_fullframe
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt

from . import data
from .calibrate_classical import find_band_top
from .step_overlay import draw_overlay
from .test_seed_sweep import candidate_labels

SIGMA = 5.0
MIN_DIST = 18


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = g[: find_band_top(g)]

    labels, nseed = candidate_labels(gray, SIGMA, MIN_DIST)
    ov = draw_overlay(gray, labels.copy())
    print("whole image:", nseed, "particles")

    fig, ax = plt.subplots(1, 2, figsize=(20, 11))
    ax[0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("RAW image: SSZ 1 SEM X2000")
    ax[1].imshow(ov)
    ax[1].set_title("CANDIDATE outlines (sigma=%.0f, min_dist=%d) -> %d particles" % (SIGMA, MIN_DIST, nseed))
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "test_fullframe.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
