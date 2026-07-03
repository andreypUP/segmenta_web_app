"""Particle-size distribution summary statistics.

D10/D50/D90 and basic moments for a list of per-particle equivalent-circle
diameters. The diameters themselves are produced upstream by the shared
measurement code (core.metrics / core.feret, via measure.py), so the area and
equivalent-diameter formulas live in core.metrics rather than being duplicated here.
"""
import numpy as np


def stats(diameters):
    """Summary stats incl. D10/D50/D90 (number-weighted) for a list of diameters."""
    a = np.asarray(diameters, dtype=float)
    if a.size == 0:
        return {}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "max": float(a.max()),
        "D10": float(np.percentile(a, 10)),
        "D50": float(np.percentile(a, 50)),
        "D90": float(np.percentile(a, 90)),
    }
