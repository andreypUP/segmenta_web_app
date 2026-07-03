import math
import numpy as np
import data
import analysis
import pipeline
import app


def _base(name):
    return analysis.analyze(name, pipeline.method_names()[3], app.PROD_STAGES,
                            pipeline.FIXED_T_DEFAULT, pipeline.MEDIAN, color_mode="random",
                            known_distance=500.0, k=pipeline.K)


def _disk(shape, cy, cx, r):
    ys, xs = np.ogrid[: shape[0], : shape[1]]
    return (ys - cy) ** 2 + (xs - cx) ** 2 <= r * r


def _pin_from_mask(mask, no):
    ys, xs = np.where(mask)
    y0, x0, y1, x1 = ys.min(), xs.min(), ys.max() + 1, xs.max() + 1
    return {"crop": mask[y0:y1, x0:x1].copy(), "y0": int(y0), "x0": int(x0),
            "area_px": int(mask.sum()), "feret_px": None, "minferet_px": None,
            "feret_angle": None, "feret_x": None, "feret_y": None, "pore_no": no}


def test_compose_with_no_curation_matches_base():
    name = data.list_reference()[0]
    base = _base(name)
    res = analysis.compose(base, [], [])
    assert abs(res.porosity_full - base.porosity_full) < 1e-6
    assert len(res.pore_rows) == len(base.pore_rows)


def test_pinned_pore_survives_size_filter():
    # A small pinned disk in the background is dropped by a high size floor for AUTO pores,
    # but the pin is kept because pins bypass the size filter.
    name = data.list_reference()[0]
    base = _base(name)
    keep = base.labels_kept > 0
    from scipy import ndimage as ndi
    dist = ndi.distance_transform_edt(~keep)
    cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
    disk = _disk(base.gray.shape, int(cy), int(cx), 5)         # ~80 px
    pin = _pin_from_mask(disk, 1)
    res = analysis.compose(base, [pin], [], min_area=10_000.0)  # floor way above the disk
    pin_label = int(res.labels_kept[int(cy), int(cx)])
    assert pin_label != 0                                       # pin present despite the floor
    assert int((res.labels_kept == pin_label).sum()) == int(disk.sum())  # exact frozen shape


def test_killed_region_is_absent():
    name = data.list_reference()[0]
    base = _base(name)
    keep = base.labels_kept > 0
    ys, xs = np.where(keep)
    cy, cx = int(ys[0]), int(xs[0])               # a pixel inside some auto pore
    bid = int(base.labels_kept[cy, cx])
    foot = base.labels_kept == bid
    ys2, xs2 = np.where(foot)
    y0, x0, y1, x1 = ys2.min(), xs2.min(), ys2.max() + 1, xs2.max() + 1
    kill = {"crop": foot[y0:y1, x0:x1].copy(), "y0": int(y0), "x0": int(x0)}
    res = analysis.compose(base, [], [kill])
    assert int(res.labels_kept[cy, cx]) == 0      # carved out, stays empty
