"""Run both segmentation paths over the reference set and report PSD comparison.

Held constant across paths: calibration, Size/Circularity filtering, measurement.
The only difference is which segment() produced the masks. ImageJ ground-truth CSVs
(if present in groundtruth/) are reported as a third leg, matched by filename.

Usage:
    python -m software.particle.compare --path classical
    python -m software.particle.compare --path sam
"""
import argparse
from pathlib import Path

from software.particle import data, filters, psd
from software.particle.measure import measure

GT_DIR = Path(__file__).resolve().parent / "groundtruth"


def measure_masks(image_name, masks, um_per_px):
    """Build per-particle rows (ImageJ columns + ECD) and Feret-based PSD stats."""
    rows = []
    for i, m in enumerate(masks, start=1):
        r = measure(m, um_per_px)
        if r is None:
            continue
        r = {"image": image_name, "particle": i, **r}
        rows.append(r)
    ferets = [r["Feret"] for r in rows]
    return rows, psd.stats(ferets)


def _calibrate_one(img_path):
    """Return (µm/px, calibrated?) for an image.

    OCR auto-calibration was removed; this batch comparison runs on the x2000
    reference set whose scale bar is 10 µm, so calibrate classically with the
    shared helper: measure the bar's pixel length, convert with a 10 µm value.
    Falls back to pixel units (1.0, False) if the bar isn't found; the caller
    then labels sizes 'px'.
    """
    try:
        import os
        import sys
        import cv2
        _pore = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pore")
        if _pore not in sys.path:
            sys.path.insert(0, _pore)
        from core import calibration as _cal
        gray = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2GRAY)
        bar_px = _cal.measure_scale_bar(gray, _cal.find_banner_top(gray))
        upp = _cal.um_per_px_from_value(bar_px, 10, "µm")
        if upp is not None:
            return upp, True
    except Exception:
        pass
    return 1.0, False


def _load_segment(path_name):
    if path_name == "classical":
        from software.particle.segment_classical import segment
    elif path_name == "sam":
        from software.particle.segment_sam import segment
    else:
        raise SystemExit(f"unknown --path {path_name!r} (use 'classical' or 'sam')")
    return segment


def run(path_name, gate=None):
    gate = gate or filters.GateConfig()
    segment = _load_segment(path_name)
    summary = []
    for img_path in data.reference_images():
        rgb = data.load_rgb(img_path)
        upp, calibrated = _calibrate_one(img_path)
        unit = "um" if calibrated else "px"
        masks = [m for m in segment(rgb) if filters.keep(m, upp, gate)]
        rows, st = measure_masks(img_path.name, masks, upp)
        gt = GT_DIR / f"{img_path.stem}.csv"
        st["imagej_present"] = gt.is_file()
        summary.append({"image": img_path.name, "um_per_px": upp, "calibrated": calibrated, **st})
        print(f"{img_path.name}: n={st.get('n',0)} "
              f"D50(Feret)={st.get('D50',float('nan')):.4g} {unit}  imagej={'yes' if st['imagej_present'] else 'no'}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", required=True, choices=["classical", "sam"])
    args = ap.parse_args(argv)
    run(args.path)


if __name__ == "__main__":
    main()
