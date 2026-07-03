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


def test_add_in_background_makes_one_pin():
    name = data.list_reference()[0]
    base = _base(name)
    keep = base.labels_kept > 0
    from scipy import ndimage as ndi
    dist = ndi.distance_transform_edt(~keep)
    cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
    add = _disk(base.gray.shape, int(cy), int(cx), 5)
    pins, kill_add, touched = analysis.snapshot_touched(base, [], [], add, np.zeros_like(add))
    assert len(pins) == 1
    assert pins[0]["area_px"] == int(add.sum())
    assert not kill_add.any()


def test_erase_on_base_pore_adds_kill():
    name = data.list_reference()[0]
    base = _base(name)
    keep = base.labels_kept > 0
    ys, xs = np.where(keep)
    cy, cx = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
    erase = _disk(base.gray.shape, cy, cx, 2)
    no_add = np.zeros_like(erase)
    pins, kill_add, touched = analysis.snapshot_touched(base, [], [], no_add, erase)
    assert (kill_add & keep).any()                 # erased base pixels become kills
