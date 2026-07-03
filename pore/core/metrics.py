import math

import numpy as np


def porosity(pore_mask: np.ndarray, analyzed_px: int | None = None) -> float:
    """Total porosity % = pore pixels / analyzed pixels * 100. Scale-independent."""
    pore_px = int(np.count_nonzero(pore_mask))
    if analyzed_px is None:
        analyzed_px = int(pore_mask.size)
    if analyzed_px == 0:
        return 0.0
    return 100.0 * pore_px / analyzed_px


def area_um2(n_px: int, um_per_px: float) -> float:
    """Physical area of a region given its pixel count and the scale factor."""
    return n_px * (um_per_px ** 2)


def d_eq_um(area_um2_value: float) -> float:
    """Equivalent circular diameter: d_eq = 2*sqrt(A/pi)."""
    return 2.0 * math.sqrt(area_um2_value / math.pi)


def psd_bins(d_eqs, bin_edges):
    """Histogram of equivalent diameters. Returns (counts, edges)."""
    counts, edges = np.histogram(np.asarray(d_eqs, dtype=float), bins=bin_edges)
    return counts, edges
