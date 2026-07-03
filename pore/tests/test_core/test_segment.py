import numpy as np
from core import segment


def _disk_image(size=80, radius=15, bg=200, fg=20):
    img = np.full((size, size), bg, dtype=np.uint8)
    yy, xx = np.ogrid[:size, :size]
    disk = (yy - size // 2) ** 2 + (xx - size // 2) ** 2 <= radius ** 2
    img[disk] = fg
    return img, disk


def test_registry_contains_pure_methods():
    for name in ("otsu", "li", "isodata", "adaptive"):
        assert name in segment.METHODS


def test_otsu_finds_dark_disk():
    img, disk = _disk_image()
    mask = segment.METHODS["otsu"](img)
    # the detected mask should overlap the disk strongly and not flood the field
    overlap = (mask & disk).sum() / disk.sum()
    assert overlap > 0.9
    assert mask.sum() < disk.sum() * 1.5


def test_clean_mask_removes_small_specks():
    m = np.zeros((50, 50), dtype=bool)
    m[10:20, 10:20] = True       # 100-px region, kept
    m[0, 0] = True               # 1-px speck, removed
    cleaned = segment.clean_mask(m, min_size_px=10)
    assert cleaned[15, 15]
    assert not cleaned[0, 0]
