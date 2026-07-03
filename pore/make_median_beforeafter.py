"""A clean, two-panel BEFORE / AFTER for the median blur — zoomed into the region
the blur changed most (the full-frame version looks identical at slide scale, so a
side-by-side of the whole image is pointless). Drop straight onto a slide.

Usage:
    python make_median_beforeafter.py                       # first reference image
    python make_median_beforeafter.py "SSZ 1.8 SEM x50.png" # a specific image
"""
import argparse
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pipeline
import data
from export_steps import _load_gray


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", default=None)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "out", "steps"))
    parser.add_argument("--crop", type=int, default=120, help="zoom-window size in px")
    args = parser.parse_args()

    name = args.image or data.list_reference()[0]
    gray = _load_gray(name)
    blurred = cv2.medianBlur(gray, pipeline.MEDIAN)        # the median blur

    # Centre the zoom on the most-changed region so the speckle removal is visible.
    crop_size = args.crop
    diff = cv2.absdiff(gray, blurred).astype(np.float32)
    diff_sum = cv2.boxFilter(diff, -1, (crop_size, crop_size), normalize=False)
    cy, cx = np.unravel_index(int(np.argmax(diff_sum)), diff_sum.shape)
    height, width = gray.shape
    y0 = int(np.clip(cy - crop_size // 2, 0, height - crop_size)); x0 = int(np.clip(cx - crop_size // 2, 0, width - crop_size))
    crop_slice = (slice(y0, y0 + crop_size), slice(x0, x0 + crop_size))

    fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(11, 5.8))
    ax_before.imshow(gray[crop_slice], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax_before.set_title("Before", fontsize=18)
    ax_after.imshow(blurred[crop_slice], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax_after.set_title(f"After  ({pipeline.MEDIAN}×{pipeline.MEDIAN} median blur)", fontsize=18)
    for ax in (ax_before, ax_after):
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Median blur — before vs after (zoomed)", fontsize=20, fontweight="bold")
    fig.text(0.5, 0.02, "Single-pixel speckle is removed; the pore stays defined and its edges intact.",
             ha="center", fontsize=12)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(name))[0]
    path = os.path.join(args.out, f"{stem}__median_before_after.png")
    fig.savefig(path, dpi=150)
    print("Wrote " + path)


if __name__ == "__main__":
    main()
