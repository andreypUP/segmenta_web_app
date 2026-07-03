"""Pipeline walk, step 1: GRAYSCALE.

SEM images come in as 3 color channels (R,G,B) that are basically identical (the image is
already gray). We collapse them to a single brightness number per pixel. It looks the same to
the eye, but every later step measures one number per pixel instead of three.

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.walk1_grayscale
"""
import cv2
import matplotlib.pyplot as plt

from . import data


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    ax[0].imshow(rgb)
    ax[0].set_title("BEFORE: original (3 color channels)")
    ax[1].imshow(gray, cmap="gray", vmin=0, vmax=255)
    ax[1].set_title("AFTER: grayscale (1 brightness number per pixel)")
    for a in ax:
        a.axis("off")
    fig.suptitle("Step 1 - Grayscale", fontsize=14)
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "walk1_grayscale.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
