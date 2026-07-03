"""Look at the BINARY MASK that Otsu produces on the bandpassed image.

The colored overlay looked wrong, so before tuning watershed we inspect the step that feeds
it: the threshold. Watershed can only ever be as good as this mask. If the mask grabs
background texture or fuses touching particles, no seeding choice can fix it.

We render the zoom crop three ways side by side:
  bandpass grayscale | Otsu binary (particle=white) | mask edges drawn on the grayscale
so a human can judge: does white == particle, and is the void network between particles
actually captured as black?

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.step_threshold_view
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt

from . import data
from .calibrate_classical import find_band_top
from .step3_bandpass import fft_bandpass
from .step_overlay import OPEN_KERNEL


def otsu_mask(bp):
    _t, binary = cv2.threshold(bp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.mean() > 127:
        binary = cv2.bitwise_not(binary)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    return binary, _t


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = g[: find_band_top(g)]
    bp, _bg, _f = fft_bandpass(gray)
    binary, t = otsu_mask(bp)

    frac = float((binary > 0).mean())
    print("Otsu cut value:", t)
    print("fraction of image called PARTICLE:", round(frac, 3))

    y0, x0, s = 850, 1050, 300
    bz = bp[y0:y0+s, x0:x0+s]
    mz = binary[y0:y0+s, x0:x0+s]

    # mask edges on grayscale, to see what boundary the threshold actually drew
    edges = cv2.Canny(mz, 50, 150)
    over = cv2.cvtColor(bz, cv2.COLOR_GRAY2RGB)
    over[edges > 0] = (255, 0, 0)

    fig, ax = plt.subplots(1, 3, figsize=(16, 6))
    ax[0].imshow(bz, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("bandpass (zoom)")
    ax[1].imshow(mz, cmap="gray")
    ax[1].set_title("Otsu mask: white=particle, black=void\n(%.0f%% of image called particle)" % (frac*100))
    ax[2].imshow(over)
    ax[2].set_title("mask boundary (red) on bandpass\ndoes red trace real particle edges?")
    for a in ax:
        a.axis("off")
    fig.suptitle("Inspect the THRESHOLD before watershed — is the particle/void mask sensible?",
                 fontsize=13)
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "step_threshold_view.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
