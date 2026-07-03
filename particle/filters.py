"""Shared Size gating, matching ImageJ Analyze Particles' Size filter.

Applied identically to masks from any segmentation path so counting rules are
equal. The pore track has no circularity gate, so neither does this one.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class GateConfig:
    min_area_um2: float = 0.0
    max_area_um2: float = float("inf")


def keep(mask, um_per_px, cfg):
    """True if the mask's area (µm²) is within the configured range."""
    m = (np.asarray(mask) > 0)
    area_um2 = int(m.sum()) * (um_per_px ** 2)
    return cfg.min_area_um2 <= area_um2 <= cfg.max_area_um2
