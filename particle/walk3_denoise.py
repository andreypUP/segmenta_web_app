"""Pipeline walk, step 3: DENOISE (Gaussian blur) = make the computer squint.

The raw image is grainy; every speck is a fake bright spot that would become a fake particle.
Blurring wipes the grain so each particle becomes ONE smooth blob with ONE bright top. Shown on
a zoom crop because the grain is only visible up close.

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.walk3_denoise
"""
import cv2
import matplotlib.pyplot as plt

from . import data
from .calibrate_classical import find_band_top

SIGMA = 5.0


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = g[: find_band_top(g)]                 # already cropped (step 2)
    blur = cv2.GaussianBlur(gray, (0, 0), SIGMA)

    y0, x0, s = 850, 1050, 300
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    ax[0].imshow(gray[y0:y0+s, x0:x0+s], cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("BEFORE: grainy (every speck = a fake bright spot)")
    ax[1].imshow(blur[y0:y0+s, x0:x0+s], cmap="gray", vmin=0, vmax=255)
    ax[1].set_title("AFTER: squinted (each particle = one smooth blob)")
    for a in ax:
        a.axis("off")
    fig.suptitle("Step 3 - Denoise (Gaussian blur, sigma=%.0f)" % SIGMA, fontsize=14)
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "walk3_denoise.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
