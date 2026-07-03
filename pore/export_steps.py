"""Export before/after slide figures for each segmentation technique, in the exact
order the app applies them — for the thesis presentation (the slides that pick up
*after* the calibration step).

Each technique gets one PNG: a labelled "before → after" panel plus a one-line
justification caption. The frames are produced by calling the SAME pipeline
functions the live app uses (median blur, Niblack threshold, hole-fill,
connected-component labelling, size filter), so what's on the slide is exactly
what the tool does — nothing re-implemented for show.

Usage:
    python export_steps.py                       # first reference image
    python export_steps.py "SSZ 1.8 SEM x50.png" # a specific reference image
    python export_steps.py /abs/path/to/img.png  # any image file
    python export_steps.py "..." --out out/steps # choose output folder
"""
import argparse
import os

import cv2
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")            # headless: write files, never open a window
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import pipeline
import overlay as overlay_mod
import analysis
from core import preprocess, calibration, instances


def _load_gray(name):
    """Reproduce the app's pre-segmentation prep: read → BT.601 grayscale →
    crop the SEM info banner. This banner-cropped gray is the starting point the
    first technique (median blur) operates on."""
    raw = analysis._load_raw(name)
    gray_full = preprocess.to_gray(raw)
    banner_top = calibration.find_banner_top(gray_full)
    return preprocess.crop_banner(gray_full, banner_top)


def _red(gray, mask):
    """Single-colour (red) pore overlay on the grey image — the app's `render`."""
    return overlay_mod.render(gray, mask)[1]


def _instances(gray, labels):
    """Per-pore distinct-colour overlay — the app's `render_instances`."""
    return overlay_mod.render_instances(gray, labels)[1]


def _save_panel(path, technique, caption, panels, dpi=150):
    """Write one slide figure: a row of titled panels under a technique heading,
    with a justification caption beneath. `panels` is a list of
    (image, subtitle, is_gray)."""
    count = len(panels)
    fig, axes = plt.subplots(1, count, figsize=(5.2 * count, 5.4))
    if count == 1:
        axes = [axes]
    for ax, (img, subtitle, is_gray) in zip(axes, panels):
        if is_gray:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img)
        ax.set_title(subtitle, fontsize=14)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(technique, fontsize=18, fontweight="bold", y=0.99)
    fig.text(0.5, 0.02, caption, ha="center", va="bottom", fontsize=11, wrap=True)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _save_median(path, gray, work, dpi=150):
    """The median-blur slide. At a 3-px kernel the change is invisible at full-frame
    resolution, so this figure auto-locates the region the blur changed MOST, marks
    it on the full frames (top row), and zooms into it nearest-neighbour (bottom row)
    so the individual speckle pixels that were removed are actually visible."""
    diff = cv2.absdiff(gray, work)
    diff_amp = np.clip(diff.astype(np.int16) * 8, 0, 255).astype(np.uint8)
    # Pick the crop window with the most total change (box-sum of the difference).
    crop_size = 90
    diff_sum = cv2.boxFilter(diff.astype(np.float32), -1, (crop_size, crop_size), normalize=False)
    center_y, center_x = np.unravel_index(int(np.argmax(diff_sum)), diff_sum.shape)
    height, width = gray.shape
    y0 = int(np.clip(center_y - crop_size // 2, 0, height - crop_size))
    x0 = int(np.clip(center_x - crop_size // 2, 0, width - crop_size))
    crop = (slice(y0, y0 + crop_size), slice(x0, x0 + crop_size))

    fig, axes = plt.subplots(2, 3, figsize=(15.6, 10.6))
    top = [(gray, "before", "gray"), (work, "after", "gray"),
           (diff_amp, "removed speckle (×8)", "inferno")]
    for ax, (img, subtitle, cmap) in zip(axes[0], top):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        ax.add_patch(Rectangle((x0, y0), crop_size, crop_size, fill=False, edgecolor="yellow", lw=2))
        ax.set_title(subtitle, fontsize=14)
        ax.set_xticks([]); ax.set_yticks([])
    zoom = [(gray[crop], "before (zoom)", "gray"), (work[crop], "after (zoom)", "gray"),
            (diff_amp[crop], "difference (zoom)", "inferno")]
    for ax, (img, subtitle, cmap) in zip(axes[1], zoom):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(subtitle, fontsize=14)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("1 · Median blur (texture de-speckle)", fontsize=18, fontweight="bold", y=0.99)
    fig.text(0.5, 0.015,
             f"cv2.medianBlur, {pipeline.MEDIAN}×{pipeline.MEDIAN} kernel. The yellow box marks the "
             "most-changed region; the bottom row zooms into it (nearest-neighbour — no smoothing) so "
             "the individual speckle pixels the blur removed are visible. Pore edges stay intact.",
             ha="center", fontsize=11, wrap=True)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def export(name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    method = next((method_name for method_name in pipeline.method_names() if "Niblack" in method_name),
                  pipeline.method_names()[-1])
    stem = os.path.splitext(os.path.basename(name))[0]
    paths = []

    def out(idx, stage):
        return os.path.join(out_dir, f"{stem}__{idx:02d}_{stage}.png")

    # --- the pipeline, recomputed step-by-step with the real functions ---
    gray = _load_gray(name)                                   # starting point (post-calibration)
    work = cv2.medianBlur(gray, pipeline.MEDIAN)              # 1. median blur (smooth)
    mask_thresholded = pipeline.THRESHOLD_METHODS[method](work, pipeline.FIXED_T_DEFAULT, pipeline.K)  # 2. threshold
    mask_filled = pipeline._fill_holes(mask_thresholded)     # 3. fill holes
    region = mask_filled
    labels, _ = ndi.label(region, np.ones((3, 3), int))      # 4. connected-component labelling (8-conn, like ImageJ)
    rows = instances.pore_table(labels)                      # 5. size filter inputs (area + edge)
    keep_ids = [row["id"] for row in rows
                if row["area_px"] >= pipeline.MIN_AREA_PX and not row["edge"]]
    keep_lut = np.zeros(int(labels.max()) + 1, bool)
    if keep_ids:
        keep_lut[np.asarray(keep_ids, int)] = True
    labels_kept = np.where(keep_lut[labels], labels, 0)

    # 1 · MEDIAN BLUR — grey→grey, with an auto-located zoom so the subtle 3×3
    # speckle removal is actually visible (it isn't at full-frame resolution).
    _save_median(out(1, "median_blur"), gray, work)
    paths.append(out(1, "median_blur"))

    # 2 · NIBLACK THRESHOLD — grey→binary (shown as red pore overlay).
    _save_panel(out(2, "threshold"), "2 · Niblack local-contrast threshold",
                f"pore = pixel < local_mean − K·local_std  (K={pipeline.K}, "
                f"{pipeline.BLOCK}×{pipeline.BLOCK} window). A local rule, so it adapts to "
                "uneven SEM illumination where one global threshold fails across the frame.",
                [(work, "before (grayscale)", True),
                 (_red(gray, mask_thresholded), "after (pore = red)", False)])
    paths.append(out(2, "threshold"))

    # 3 · FILL HOLES — bright specks inside a pore would fragment it.
    _save_panel(out(3, "fill_holes"), "3 · Fill interior holes",
                "ndi.binary_fill_holes. Bright texture specks on a pore's floor would split it "
                "into a main blob plus dozens of tiny false pores; filling the enclosed holes "
                "makes each pore one solid object. Matrix pores are not holes, so they're untouched.",
                [(_red(gray, mask_thresholded), "before", False),
                 (_red(gray, mask_filled), "after (holes filled)", False)])
    paths.append(out(3, "fill_holes"))

    # 4 · LABELLING — single blob colour → per-pore colours.
    _save_panel(out(4, "labelling"), "4 · Connected-component labelling",
                "ndi.label. Each connected void becomes one pore (ImageJ's Analyze "
                "Particles default — no subdivision). Distinct colours show "
                "that touching voids are read as a single pore.",
                [(_red(gray, region), "before (one foreground)", False),
                 (_instances(gray, labels), "after (one colour per pore)", False)])
    paths.append(out(4, "labelling"))

    # 5 · SIZE FILTER — drop sub-floor noise + edge-touching incomplete pores.
    _save_panel(out(5, "size_filter"), "5 · Size filter (despeckle + edge cull)",
                f"Keep pores with area ≥ {pipeline.MIN_AREA_PX} px² (~7 µm) and drop pores "
                "touching the image frame (incomplete, ImageJ Exclude-on-edges). Removes "
                "residual noise and partial pores before measurement (area, diameter, Feret).",
                [(_instances(gray, labels), "before (all components)", False),
                 (_instances(gray, labels_kept), "after (measured pores)", False)])
    paths.append(out(5, "size_filter"))

    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", default=None,
                    help="reference image name or a path to an image file")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "out", "steps"))
    args = parser.parse_args()
    import data
    name = args.image or data.list_reference()[0]
    paths = export(name, args.out)
    print(f"Wrote {len(paths)} step figures for '{name}' to {args.out}:")
    for path in paths:
        print("  " + os.path.basename(path))


if __name__ == "__main__":
    main()
