"""SAM 2 single-point-prompt predictor for manual Add.

Separate from the AMG path in segment_sam.py: AMG segments the whole image;
this segments one particle from a single click. Lazy-loaded so the model only
enters memory on the first Add.

Interface:
    get_predictor() -> (Sam2Model, Sam2Processor, device_str)
    point_predict(seg_arr, x, y) -> (y0, x0, sub bool) | None
"""
import numpy as np

from software.particle.segment_sam import MODEL, pick_device, empty_cache

_predictor = None


def get_predictor():
    """Lazy singleton — loads Sam2Model+Sam2Processor on first call."""
    global _predictor
    if _predictor is None:
        from transformers import Sam2Model, Sam2Processor
        dev = pick_device()
        model = Sam2Model.from_pretrained(MODEL).to(dev).eval()
        proc = Sam2Processor.from_pretrained(MODEL)
        _predictor = (model, proc, dev)
    return _predictor


def _crop_to_bbox(mask):
    """Return (y0, x0, sub_bool) where sub is the mask cropped to its bounding box."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    y0, x0 = int(ys.min()), int(xs.min())
    y1, x1 = int(ys.max()) + 1, int(xs.max()) + 1
    return (y0, x0, mask[y0:y1, x0:x1])


def point_predict(seg_arr, x, y):
    """SAM 2 single-point prompt at pixel (x, y) in seg_arr.

    Args:
        seg_arr: H×W×3 uint8 RGB image (the full SEM image or a crop).
        x: horizontal pixel coordinate of the click (column index).
        y: vertical pixel coordinate of the click (row index).

    Returns:
        (y0, x0, sub) where sub is a 2-D bool array for the best mask
        cropped to its bounding box, or None if the mask is empty.
    """
    import torch
    from PIL import Image

    model, proc, dev = get_predictor()

    # SAM 2 Processor expects input_points shaped [batch, num_objects, num_points, 2]
    # and input_labels shaped [batch, num_objects, num_points].
    inputs = proc(
        images=Image.fromarray(seg_arr),
        input_points=[[[[float(x), float(y)]]]],
        input_labels=[[[1]]],
        return_tensors="pt",
    ).to(dev)

    with torch.no_grad():
        out = model(**inputs, multimask_output=True)

    # post_process_masks(masks, original_sizes) -> list[tensor] [num_objects, num_masks, H, W]
    masks = proc.post_process_masks(
        out.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
    )[0][0]  # [num_masks, H, W] for the single object

    scores = out.iou_scores.cpu()[0][0]  # [num_masks]
    best = int(scores.argmax())
    m = np.asarray(masks[best], dtype=bool)

    empty_cache()
    return _crop_to_bbox(m)
