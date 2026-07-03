"""The segmentation algorithm, as an ordered list of toggleable stages.

This is the ONLY module that changes as the algorithm is redefined. Each
development step from TECHNIQUES_LOG.md is a threshold-method entry; each
plumbing operation is a toggleable stage. Downstream measurement (analysis.py)
is identical regardless of which method is chosen, so step comparisons are fair.
"""
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

# --- tuning constants (calibrated on the reference set; see TECHNIQUES_LOG.md) ---
MEDIAN = 3         # texture-kill smoothing kernel (px, odd) — gentlest real
                   # smoothing: kills single-pixel noise but preserves small pores.
                   # Intensity check: pixels recovered going 5->3 are pore-dark
                   # (mean grey ~50 vs matrix ~135), and ROI porosity stays flat
                   # while the <10µm pore count rises — real voids, not texture.
BLOCK = 301        # local-contrast window (px, odd) — ~largest common pore
BLOCK_SMALL = 51   # second window for the multi-scale step (catches small pores)
K = 0.3            # Niblack margin in local-std units
MIN_AREA_PX = 40   # despeckle floor (px²) — ~7µm at 1µm/px; keeps the smallest
                   # resolvable pores while culling 1-2px noise

STAGE_ORDER = ["smooth", "threshold", "fill_holes", "despeckle"]


@dataclass
class Segmentation:
    """The heavy, floor-independent result: everything that has to be recomputed
    when the image, method, or smoothing changes. The minimum-pore-size floor is
    deliberately NOT applied here — it is a cheap post-filter at measurement time
    (analysis.py), so dragging that slider never re-runs this stage."""
    work: np.ndarray            # gray actually thresholded (smoothed or raw)
    mask: np.ndarray            # bool foreground (threshold + fill, no floor)


# ---------- local-contrast helpers (from step7_recipe.py) ----------
def _local_stats(img32, block):
    mean = cv2.boxFilter(img32, -1, (block, block), borderType=cv2.BORDER_REFLECT)
    mean_of_squares = cv2.boxFilter(img32 * img32, -1, (block, block), borderType=cv2.BORDER_REFLECT)
    var = np.clip(mean_of_squares - mean * mean, 0, None)
    return mean, np.sqrt(var)


def _niblack(work, block, k=K):
    work_float = work.astype(np.float32)
    mean, std = _local_stats(work_float, block)
    return work_float < mean - k * std


# ---------- threshold methods (the dropdown / development steps) ----------
# All take (work, fixed_t); only the fixed-threshold baseline uses fixed_t, the
# rest ignore it so run_pipeline can call them uniformly.
FIXED_T_DEFAULT = 40   # the manual baseline wall from TECHNIQUES_LOG.md (steps 3-4)


# Every method takes (work, fixed_t, k) so segment() can call them uniformly; only
# the local-contrast methods use `k` (the Niblack sensitivity), the rest ignore it.
def _fixed(work, fixed_t=FIXED_T_DEFAULT, k=None):
    """Manual single global wall: pore = pixel <= t. The rejected baseline —
    a fixed t does not transfer across exposures (same sample, 44pp spread)."""
    return work <= fixed_t


def _otsu(work, fixed_t=None, k=None):
    from skimage.filters import threshold_otsu
    return work <= threshold_otsu(work)


def _adaptive(work, fixed_t=None, k=None):
    from skimage.filters import threshold_local
    return work <= threshold_local(work, block_size=151, offset=0.0)


def _local_contrast(work, fixed_t=None, k=K):
    return _niblack(work, BLOCK, k)


def _multiscale(work, fixed_t=None, k=K):
    return _niblack(work, BLOCK, k) | _niblack(work, BLOCK_SMALL, k)


THRESHOLD_METHODS = OrderedDict([
    ("1 · otsu (auto, REJECTED)", _otsu),
    ("3 · fixed global t (manual, REJECTED)", _fixed),
    ("5 · adaptive mean", _adaptive),
    ("7 · local-contrast (Niblack, SURVIVOR)", _local_contrast),
    ("9 · multi-scale local-contrast (CURRENT)", _multiscale),
])


def method_names() -> list[str]:
    return list(THRESHOLD_METHODS)


# ---------- mask plumbing stages ----------
def _fill_holes(mask):
    """Fill every interior hole of each pore (ImageJ Analyze-Particles 'Include
    Holes'): the bright texture specks on a big pore's floor would otherwise
    fragment it into a main blob plus dozens of tiny separate instances. Filling
    the enclosed holes makes each pore one solid object. Small matrix pores are
    not holes of anything, so they are untouched."""
    return ndi.binary_fill_holes(mask)


# ---------- the heavy segmentation (floor-independent) ----------
def segment(gray: np.ndarray, method: str, enabled: set[str],
            fixed_t: int = FIXED_T_DEFAULT, median: int = MEDIAN,
            k: float = K) -> Segmentation:
    """Run the expensive stages — `threshold` always runs, the rest are gated by
    `enabled`. `gray` is the banner-cropped 8-bit image. `fixed_t` is used only
    by the fixed-global-threshold method; ignored by the others. `median` is the
    smoothing-window size (the `smooth` stage). The minimum-pore-size floor is
    applied later, in analysis._measure, so it can be tuned without re-running
    this.

    Manual mode (`"manual"` in enabled): skip the whole automatic pipeline and return an
    empty mask. Nothing is auto-detected — the user paints every pore by hand (brush → Add).
    Scale calibration is measured separately (analysis._segment_cached), so it still works."""
    if "manual" in enabled:
        empty = np.zeros(gray.shape, bool)
        return Segmentation(work=gray, mask=empty)
    ksize = max(1, int(median))
    if ksize % 2 == 0:                   # cv2.medianBlur requires an odd kernel
        ksize += 1
    work = cv2.medianBlur(gray, ksize) if "smooth" in enabled and ksize >= 3 else gray
    mask = THRESHOLD_METHODS[method](work, fixed_t, k)
    if "fill_holes" in enabled:
        mask = _fill_holes(mask)
    return Segmentation(work=work, mask=mask.astype(bool))
