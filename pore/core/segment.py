import numpy as np
from skimage import morphology
from skimage.filters import (
    threshold_isodata,
    threshold_li,
    threshold_local,
    threshold_otsu,
)

METHODS = {}


def register(name):
    def deco(fn):
        METHODS[name] = fn
        return fn
    return deco


def clean_mask(mask: np.ndarray, min_size_px: int = 10, radius: int = 1) -> np.ndarray:
    """Open/close, fill small holes, drop small regions. Returns bool mask."""
    cleaned = mask.astype(bool)
    disk = morphology.disk(radius)
    cleaned = morphology.opening(cleaned, disk)
    cleaned = morphology.closing(cleaned, disk)
    cleaned = morphology.remove_small_holes(cleaned, max_size=min_size_px)
    # skimage 0.26 `max_size` drops regions of size <= value (old `min_size`
    # dropped strictly < value); negligible at this 10 px noise floor.
    cleaned = morphology.remove_small_objects(cleaned, max_size=min_size_px)
    return cleaned.astype(bool)


@register("otsu")
def _otsu(gray, min_size_px: int = 10, **_):
    return clean_mask(gray <= threshold_otsu(gray), min_size_px)


@register("li")
def _li(gray, min_size_px: int = 10, **_):
    return clean_mask(gray <= threshold_li(gray), min_size_px)


@register("isodata")
def _isodata(gray, min_size_px: int = 10, **_):
    return clean_mask(gray <= threshold_isodata(gray), min_size_px)


@register("adaptive")
def _adaptive(gray, min_size_px: int = 10, block_size: int = 151, offset: float = 0.0, **_):
    if block_size % 2 == 0:
        block_size += 1
    local_threshold = threshold_local(gray, block_size=block_size, offset=offset)
    return clean_mask(gray <= local_threshold, min_size_px)
