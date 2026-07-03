"""EXPLORATION SPIKE (not product): bake-off of segmentation candidates on the real image.

We compare, as outline overlays on the same crop:
  LEFT  baseline  = the faithful ImageJ flow (bandpass -> Otsu -> connected blobs, NO watershed).
                    This is what the expert would judge the software against.
  RIGHT candidate = marker-controlled watershed where each particle's BRIGHT CAP is the seed.
                    Smooth -> find one brightness peak per particle (the lit cap) -> flood the
                    -smoothed surface outward from each cap down to the dark inter-particle
                    grooves. The dark flank gets pulled back into its own particle instead of
                    being thresholded away (which was the bright-cap failure of the baseline).

No ground truth exists, so the judgement is visual: which outlines hug whole particles and
separate touching ones more sensibly?

Run from repo root:
  PYTHONPATH=. software/particle/.venv/bin/python -m software.particle.test_marker_watershed
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from . import data
from .calibrate_classical import find_band_top
from .step3_bandpass import fft_bandpass
from .step_overlay import draw_overlay, OPEN_KERNEL

SEED_SIGMA = 2.0     # blur so each particle has ONE bright-cap maximum (denoise + merge)
MIN_DISTANCE = 10    # min spacing between cap-seeds (~one particle radius) -- the one knob
BG_PCTL = 10         # darkest this-% of pixels seed the "void/background" basin


def baseline_labels(bp):
    """Faithful ImageJ flow: bandpass -> Otsu -> open -> connected components (no watershed)."""
    _t, b = cv2.threshold(bp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if b.mean() > 127:
        b = cv2.bitwise_not(b)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, k)
    _n, lab = cv2.connectedComponents(b)
    return lab.astype(np.int32)


def marker_ws_labels(gray):
    """Bright-cap-seeded marker-controlled watershed on the -smoothed surface."""
    sm = cv2.GaussianBlur(gray, (0, 0), SEED_SIGMA)
    seeds = peak_local_max(sm, min_distance=MIN_DISTANCE, exclude_border=False)
    markers = np.zeros(sm.shape, np.int32)
    for i, (y, x) in enumerate(seeds, start=1):
        markers[y, x] = i
    nseed = len(seeds)
    bg = sm < np.percentile(sm, BG_PCTL)          # darkest pixels = the void basin
    markers[bg & (markers == 0)] = nseed + 1
    elevation = (255 - sm).astype(np.float32)     # bright caps = valleys, grooves = ridges
    labels = watershed(elevation, markers)
    labels[labels == nseed + 1] = 0               # drop the void basin
    return labels.astype(np.int32), seeds


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = g[: find_band_top(g)]
    bp, _bg, _f = fft_bandpass(gray)

    base = baseline_labels(bp)
    cand, seeds = marker_ws_labels(gray)
    print("baseline particles (full):", int(base.max()))
    print("candidate particles (full):", int(cand.max()), "from", len(seeds), "cap-seeds")

    y0, x0, s = 850, 1050, 300
    gz = gray[y0:y0+s, x0:x0+s]
    base_ov = draw_overlay(gz, base[y0:y0+s, x0:x0+s].copy())
    cand_ov = draw_overlay(gz, cand[y0:y0+s, x0:x0+s].copy())

    fig, ax = plt.subplots(1, 2, figsize=(14, 7))
    ax[0].imshow(base_ov)
    ax[0].set_title("BASELINE: bandpass -> Otsu -> blobs (no watershed)\n= the manual ImageJ result")
    ax[1].imshow(cand_ov)
    ax[1].set_title("CANDIDATE: bright-cap-seeded marker watershed\n(flank pulled back into its particle)")
    for a in ax:
        a.axis("off")
    fig.suptitle("Segmentation bake-off (zoom 300x300) - which outlines look clearly better?", fontsize=13)
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "test_marker_watershed.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
