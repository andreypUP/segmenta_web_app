"""EXPLORATION SPIKE: before/after sample, candidate run two ways (blur vs bandpass).

Three panels on the same zoom crop so the difference is judgeable by eye:
  BEFORE        = raw grayscale crop (no outlines)
  AFTER (blur)  = candidate using a plain Gaussian blur as the denoise step
  AFTER (bandpass) = candidate using the FFT bandpass as the denoise step
Only the denoise source differs; seeds + watershed are identical, so this isolates whether
bandpass changes the outlines vs a plain blur.

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.test_bandpass_vs_blur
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

SIGMA = 5.0
MIN_DIST = 18
BG_PCTL = 10


def labels_from_source(src, sigma=SIGMA, md=MIN_DIST):
    """Same candidate pipeline; `src` is whichever denoise input we feed it."""
    sm = cv2.GaussianBlur(src, (0, 0), sigma)
    seeds = peak_local_max(sm, min_distance=md, exclude_border=False)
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
    bp, _bg, _f = fft_bandpass(gray)

    blur_lab, n_blur = labels_from_source(gray)
    band_lab, n_band = labels_from_source(bp)
    print("blur candidate:", n_blur, " bandpass candidate:", n_band)

    y0, x0, s = 850, 1050, 300
    gz = gray[y0:y0+s, x0:x0+s]
    blur_ov = draw_overlay(gz, blur_lab[y0:y0+s, x0:x0+s].copy())
    band_ov = draw_overlay(gz, band_lab[y0:y0+s, x0:x0+s].copy())

    fig, ax = plt.subplots(1, 3, figsize=(19, 7))
    ax[0].imshow(gz, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("BEFORE: raw crop")
    ax[1].imshow(blur_ov)
    ax[1].set_title("AFTER (blur denoise) -> %d particles" % n_blur)
    ax[2].imshow(band_ov)
    ax[2].set_title("AFTER (bandpass denoise) -> %d particles" % n_band)
    for a in ax:
        a.axis("off")
    fig.suptitle("Before / after - does bandpass or plain blur give better particle outlines?", fontsize=13)
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "test_bandpass_vs_blur.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
