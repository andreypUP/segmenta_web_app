import numpy as np


def find_banner_top(gray: np.ndarray, dark_value: int = 40,
                    dark_frac: float = 0.6, fallback_frac: float = 0.92) -> int:
    """Top row of the bottom info banner.

    The SEM banner is a near-black strip at the bottom. Scanning up from the
    bottom, a banner row has more than `dark_frac` of its pixels below
    `dark_value`. Returns the first (topmost) banner row. If no dark band is
    found at the bottom, falls back to `fallback_frac` of the height.
    """
    height = gray.shape[0]
    dark_row = (gray < dark_value).mean(axis=1) > dark_frac
    if not dark_row[-1]:
        return int(height * fallback_frac)
    top = height
    for row_index in range(height - 1, -1, -1):
        if dark_row[row_index]:
            top = row_index
        else:
            break
    return int(top)


def measure_scale_bar(gray: np.ndarray, banner_top: int, bright_value: int = 200) -> int:
    """Length in px of the longest horizontal bright run inside the banner."""
    banner = gray[banner_top:, :]
    bright = banner >= bright_value
    best = 0
    for row in bright:
        run = 0
        for pixel_value in row:
            run = run + 1 if pixel_value else 0
            if run > best:
                best = run
    return int(best)


def um_per_px(bar_px: int, bar_um: float = 500.0) -> float:
    """Micrometres per pixel from the scale-bar pixel length and its value."""
    if bar_px <= 0:
        raise ValueError("bar_px must be positive; supply a manual scale instead")
    return bar_um / bar_px


_UNIT_TO_UM = {"nm": 0.001, "um": 1.0, "µm": 1.0, "μm": 1.0, "micron": 1.0,
               "microns": 1.0, "micrometer": 1.0, "mm": 1000.0}


def um_per_px_from_value(bar_px: float, value: float, unit: str = "µm"):
    """µm/px from a typed scale-bar value+unit and the measured bar pixel length.
    Returns None if either is non-positive (→ uncalibrated)."""
    try:
        bar_px, value = float(bar_px), float(value)
    except (TypeError, ValueError):
        return None
    if bar_px <= 0 or value <= 0:
        return None
    scale = _UNIT_TO_UM.get(str(unit).strip().lower(), 1.0)
    return (value * scale) / bar_px
