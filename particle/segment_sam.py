"""SAM2 automatic mask generation for x2000 SEM particle images.

Uses SAM 2's automatic-mask-generator (the HF `mask-generation` pipeline) over an explicit
3x3 grid of overlapping tiles (9 tiles, no full-frame crop). SAM's own AMG offers crop layering
(crops_n_layers) to recover small/dense objects, but the bundled transformers 5.11.0
implementation crashes for crops_n_layers>0 (it torch.stack()s differently-sized crop tiles, then
the decoder mismatches the per-crop batch dim). So we tile ourselves (tiled_masks) and call AMG on
each tile with crops_n_layers=0 — the path that runs — at a higher prompt density to recover the
small grains the full frame would lose.

Pipeline (segment_compact):
  tiled_masks   -> AMG on each of the 3x3 overlapping tiles; masks touching an INTERNAL tile edge
                   are dropped (the neighbouring tile captures that grain whole via the overlap),
                   which removes straight tile-seam artifacts.
  keep_particles-> drop masks over bright, near-white regions (out-of-focus / too-close material).
  dedup         -> occupancy-greedy merge: largest mask first, drop a mask whose pixels are
                   already mostly claimed by kept masks (removes cross-tile duplicates).

Parameters:
  NX, NY = 3, 3                # 3x3 tile grid (9 tiles, no full-frame crop)
  OVERLAP = 0.10              # tile overlap as a fraction of the tile, so seam grains stay whole
  EDGE_MARGIN = 2 px          # drop masks touching an internal tile edge
  DEDUP_FRAC = 0.50          # drop a mask >50% already claimed by a larger kept mask
  points_per_crop = 64        # prompt-grid density per tile (points-per-side); recovers the
                              #   dense sub-micron grains a 32-grid under-samples
  points_per_batch = 64       # decoder batch size; throughput only
  pred_iou_thresh = 0.70      # mask-quality gate (relaxed for low-contrast SEM grains)
  stability_score_thresh = 0.85  # mask-stability gate (relaxed, same reason)
  crops_n_layers = 0          # per-tile AMG never uses native crop layering (the 5.11.0 bug)

Mask representation (compact form): (y0, x0, sub) where `sub` is a small bool array that
maps to the full-image region [y0:y0+h, x0:x0+w]. Heavy deps (torch, transformers) are
imported lazily inside get_pipe() so this module imports without torch installed.
"""
import cv2
import numpy as np
from PIL import Image

MODEL = "facebook/sam2.1-hiera-small"

# --- Tiling -----------------------------------------------------------------------------------
NX, NY = 3, 3                # 3x3 tile grid over the full image (9 tiles, no full-frame crop)
OVERLAP = 0.10               # tile overlap fraction (so boundary particles aren't split)
EDGE_MARGIN = 2              # px: drop masks touching an internal tile edge (removes seam artifacts)
DEDUP_FRAC = 0.50            # drop a mask if >this fraction is already claimed by a larger one

# --- Per-tile AMG -----------------------------------------------------------------------------
POINTS_PER_CROP = 64         # prompt-grid density per tile (points-per-side)
POINTS_PER_BATCH = 64        # decoder batch size; throughput only, no effect on output
PRED_IOU_THRESH = 0.70       # mask-quality gate
STABILITY_SCORE_THRESH = 0.85  # mask-stability gate

# Per-tile AMG call: NO native crop layering (crops_n_layers=0 is the only path that runs on
# transformers 5.11.0). We do the tiling ourselves in tiled_masks().
AMG_KW = dict(
    points_per_crop=POINTS_PER_CROP,
    points_per_batch=POINTS_PER_BATCH,
    crops_n_layers=0,
    pred_iou_thresh=PRED_IOU_THRESH,
    stability_score_thresh=STABILITY_SCORE_THRESH,
)

# Exclude bright "white" regions (out-of-focus / too-close-to-lens material — NOT valid
# particles). Brightness/saturation based, regardless of sharpness, because some white
# clumps are in focus (sharp) and a focus-only rule lets them through.
# These three thresholds are the user's data-derived domain choice for the x2000 SEM set.
BRIGHT_EXCL = 205.0          # drop a mask if mean grayscale intensity exceeds this ...
WHITE_LEVEL = 230            # ... OR if > WHITE_FRAC of its pixels are near-white (>WHITE_LEVEL)
WHITE_FRAC = 0.30

_pipe = None


def _mps_available():
    import torch
    return getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if _mps_available():
        return "mps"
    return "cpu"


def empty_cache():
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif _mps_available():
        torch.mps.empty_cache()


def get_pipe():
    global _pipe
    if _pipe is None:
        import torch
        from transformers import pipeline
        _pipe = pipeline("mask-generation", model=MODEL, device=pick_device(),
                         dtype=torch.float32)
    return _pipe


# Masks are stored compactly as (y0, x0, sub) where `sub` is a small bool array placed
# at full-image [y0:y0+h, x0:x0+w] — avoids holding hundreds of full-size masks in RAM.
def _crop_to_bbox(m):
    ys, xs = np.where(m)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return int(y0), int(x0), m[y0:y1, x0:x1]


def _tile_boxes(h, w):
    """The NX x NY grid of overlapping tile boxes [(x0, y0, x1, y1), ...] — no full-frame crop.
    Each tile is (w//NX) x (h//NY) grown by OVERLAP of the tile on every shared edge, so a grain
    on a seam is captured whole by a neighbouring tile."""
    tile_w, tile_h = w // NX, h // NY
    ov_x, ov_y = int(tile_w * OVERLAP), int(tile_h * OVERLAP)
    boxes = []
    for tile_row in range(NY):
        for tile_col in range(NX):
            x0, x1 = max(0, tile_col * tile_w - ov_x), min(w, (tile_col + 1) * tile_w + ov_x)
            y0, y1 = max(0, tile_row * tile_h - ov_y), min(h, (tile_row + 1) * tile_h + ov_y)
            boxes.append((x0, y0, x1, y1))
    return boxes


def _amg_one(pipe, arr):
    """Native AMG on a single image/tile (crops_n_layers=0) -> list of compact (y0, x0, sub)."""
    res = pipe(Image.fromarray(arr), **AMG_KW)
    masks = []
    for m in res["masks"]:
        bb = _crop_to_bbox(np.asarray(m, dtype=bool))
        if bb is not None:
            masks.append(bb)
    del res
    empty_cache()
    return masks


def tiled_masks(arr):
    """Run SAM AMG on each overlapping tile; return list of compact (y0, x0, sub).

    Masks touching an INTERNAL tile edge are dropped: such a particle is cut by the tile boundary
    and is captured whole by the neighbouring tile (via OVERLAP), so dropping the partial removes
    the straight tile-seam artifacts. Masks on the true image border are kept. Each tile is run
    with crops_n_layers=0 (see AMG_KW) to dodge the transformers 5.11.0 crop-layering bug."""
    pipe = get_pipe()
    height, width = np.asarray(arr).shape[:2]
    masks = []
    for (x0, y0, x1, y1) in _tile_boxes(height, width):
        actual_h, actual_w = y1 - y0, x1 - x0
        crop = np.ascontiguousarray(arr[y0:y1, x0:x1])
        for (cy, cx, sub) in _amg_one(pipe, crop):
            sub_h, sub_w = sub.shape
            if ((cy <= EDGE_MARGIN and y0 > 0)
                    or (cy + sub_h >= actual_h - EDGE_MARGIN and y1 < height)
                    or (cx <= EDGE_MARGIN and x0 > 0)
                    or (cx + sub_w >= actual_w - EDGE_MARGIN and x1 < width)):
                continue  # cut by an internal tile edge -> neighbour tile has it whole
            masks.append((y0 + cy, x0 + cx, sub))
    return masks


def keep_particles(arr, masks):
    """Drop masks over bright 'white' regions (out-of-focus / too-close material); keep the
    gray in-focus particles. A white region is very bright OR mostly near-white pixels —
    judged regardless of sharpness, since some white clumps are in focus.

    Returns (kept_masks, n_excluded) — callers must unpack.
    """
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    kept, n_excl = [], 0
    for (y0, x0, sub) in masks:
        h, w = sub.shape
        g = gray[y0:y0 + h, x0:x0 + w][sub]
        if g.mean() > BRIGHT_EXCL or (g > WHITE_LEVEL).mean() > WHITE_FRAC:
            n_excl += 1
        else:
            kept.append((y0, x0, sub))
    return kept, n_excl


def dedup(masks, height, width):
    """Occupancy-greedy dedup: largest mask first; drop a mask whose pixels are already mostly
    claimed by kept masks (> DEDUP_FRAC overlap). Removes the duplicate detections the tile
    overlap creates. masks are compact (y0, x0, sub)."""
    claimed = np.zeros((height, width), dtype=bool)
    kept = []
    for (y0, x0, sub) in sorted(masks, key=lambda t: int(t[2].sum()), reverse=True):
        area = int(sub.sum())
        if area == 0:
            continue
        sub_h, sub_w = sub.shape
        region = claimed[y0:y0 + sub_h, x0:x0 + sub_w]
        if int((sub & region).sum()) / area > DEDUP_FRAC:
            continue
        region |= sub
        kept.append((y0, x0, sub))
    return kept


def _to_full(mask_tuple, H, W):
    y0, x0, sub = mask_tuple
    full = np.zeros((H, W), np.uint8)
    h, w = sub.shape
    full[y0:y0 + h, x0:x0 + w][sub] = 1
    return full


def segment_compact(image_rgb):
    """Tiled SAM2 auto-mask generation -> list of COMPACT (y0, x0, sub) masks.

    `sub` is a small bool bbox crop. This is the memory-light form: a dense image's hundreds of
    masks stay at tens of MB total, vs several GB if each were expanded to a full-size array."""
    arr = np.asarray(image_rgb)
    height, width = arr.shape[:2]
    masks = tiled_masks(arr)
    masks, _ = keep_particles(arr, masks)   # drop bright/out-of-focus regions
    return dedup(masks, height, width)      # merge cross-tile duplicates


def segment(image_rgb):
    """Tiled SAM2 auto-mask generation -> list of full-size uint8 masks.

    Thin wrapper over segment_compact() for callers that want full-size masks. Memory
    heavy for dense images — prefer segment_compact() + direct label writes."""
    H, W = np.asarray(image_rgb).shape[:2]
    return [_to_full(m, H, W) for m in segment_compact(image_rgb)]
