import numpy as np
from software.particle import edits


def _labels():
    lab = np.zeros((40, 40), np.int32)
    lab[10:15, 10:15] = 1
    lab[20:25, 20:25] = 2
    return lab


def test_add_mask_appends_new_id():
    lab = _labels()
    sub = np.ones((4, 4), bool)
    lab2, ok, _ = edits.add_mask(lab, (30, 30, sub))
    assert ok and lab2.max() == 3 and (lab2[30:34, 30:34] == 3).all()
    assert lab[30, 30] == 0           # original untouched (no in-place mutation)


def test_add_mask_extends_overlapped_particle():
    # brush over particle 1 + open area -> the same id grows (no new particle)
    lab = _labels()
    lab2, ok, _ = edits.add_mask(lab, (10, 10, np.ones((5, 10), bool)))
    assert ok and int(lab2.max()) == 2 and int((lab2 == 1).sum()) == 50


def test_add_mask_merges_bridged_particles():
    # a stroke spanning two particles fuses them into one id
    lab = np.zeros((40, 40), np.int32)
    lab[10:15, 5:10] = 1
    lab[10:15, 20:25] = 2
    lab2, ok, _ = edits.add_mask(lab, (11, 5, np.ones((3, 20), bool)))
    assert ok and set(int(v) for v in np.unique(lab2) if v > 0) == {1}


def test_add_mask_inside_existing_is_noop():
    # painting entirely inside a particle changes nothing (no rejection, no growth)
    lab = _labels()
    lab2, ok, _ = edits.add_mask(lab, (10, 10, np.ones((5, 5), bool)))
    assert ok and np.array_equal(lab2, lab)


def test_add_mask_empty_is_rejected():
    lab = _labels()
    lab2, ok, msg = edits.add_mask(lab, (30, 30, np.zeros((4, 4), bool)))
    assert ok is False and np.array_equal(lab2, lab)


def test_delete_id_zeros_source_pixels():
    lab = _labels()
    out_label = lab.copy()            # here reported ids == source ids
    lab2, ok, _ = edits.delete_id(lab, out_label, 1)
    assert ok and not (lab2 == 1).any() and (lab2 == 2).any()
    assert (lab == 1).any()           # original untouched


def test_delete_id_unknown_is_noop():
    lab = _labels()
    out_label = lab.copy()
    lab2, ok, _ = edits.delete_id(lab, out_label, 99)
    assert ok is False and np.array_equal(lab2, lab)


def test_remove_at_deletes_clicked_particle():
    lab = _labels()
    out_label = lab.copy()
    lab2, ok, _ = edits.remove_at(lab, out_label, 12, 12)   # (x,y) inside particle 1
    assert ok and not (lab2 == 1).any() and (lab2 == 2).any()


def test_remove_at_background_is_noop():
    lab = _labels()
    out_label = lab.copy()
    lab2, ok, _ = edits.remove_at(lab, out_label, 0, 0)
    assert ok is False and np.array_equal(lab2, lab)


def test_commit_brush_adds_region():
    lab = _labels()
    brush = np.zeros((40, 40), bool)
    brush[30:35, 30:35] = True
    lab2, ok, _ = edits.commit_brush(lab, brush)
    assert ok and lab2.max() == 3 and (lab2[30:35, 30:35] == 3).all()


def test_commit_brush_keeps_largest_blob():
    lab = _labels()
    brush = np.zeros((40, 40), bool)
    brush[30:36, 30:36] = True          # 36 px (largest)
    brush[2:4, 2:4] = True              # 4 px stray speck
    lab2, ok, _ = edits.commit_brush(lab, brush)
    assert ok and (lab2[30:36, 30:36] == 3).all()
    assert not (lab2[2:4, 2:4] != 0).any()   # the stray speck is dropped


def test_commit_brush_empty_is_noop():
    lab = _labels()
    lab2, ok, _ = edits.commit_brush(lab, np.zeros((40, 40), bool))
    assert ok is False and np.array_equal(lab2, lab)


def test_erase_carve_shrinks():
    labels = np.zeros((50, 50), np.int32); labels[5:15, 5:15] = 1          # 100 px
    erase = np.zeros((50, 50), bool); erase[5:15, 5:8] = True              # shave 30 px
    out, ok, _ = edits.erase_carve(labels, erase)
    assert ok and int(out.max()) == 1 and int((out == 1).sum()) == 70


def test_erase_carve_splits_into_two():
    labels = np.zeros((50, 50), np.int32); labels[5:15, 5:25] = 1          # wide bar
    erase = np.zeros((50, 50), bool); erase[5:15, 14:16] = True            # cut a channel
    out, ok, _ = edits.erase_carve(labels, erase)
    assert ok and len(sorted(int(v) for v in np.unique(out) if v > 0)) == 2


def test_erase_carve_removes_whole_grain():
    labels = np.zeros((50, 50), np.int32); labels[5:15, 5:15] = 1
    erase = np.zeros((50, 50), bool); erase[5:15, 5:15] = True
    out, ok, _ = edits.erase_carve(labels, erase)
    assert ok and int(out.max()) == 0


def test_erase_carve_nothing_to_remove():
    labels = np.zeros((50, 50), np.int32); labels[5:15, 5:15] = 1
    erase = np.zeros((50, 50), bool); erase[30:40, 30:40] = True
    out, ok, _ = edits.erase_carve(labels, erase)
    assert not ok


def test_apply_edits_add_and_erase_together():
    labels = np.zeros((50, 50), np.int32); labels[5:15, 5:15] = 1   # 100 px grain to shrink
    erase = np.zeros((50, 50), bool); erase[5:15, 5:8] = True       # shave 30 px off grain 1
    add = np.zeros((50, 50), bool); add[30:35, 30:35] = True        # a brand-new grain
    out, ok, _ = edits.apply_edits(labels, add, erase)
    assert ok
    assert int((out == 1).sum()) == 70                              # erase subtracted area from grain 1
    assert int(out.max()) >= 2 and (out[30:35, 30:35] != 0).all()   # new grain added


def test_apply_edits_erase_only():
    labels = np.zeros((50, 50), np.int32); labels[5:15, 5:15] = 1
    erase = np.zeros((50, 50), bool); erase[5:15, 5:8] = True
    out, ok, _ = edits.apply_edits(labels, np.zeros((50, 50), bool), erase)
    assert ok and int((out == 1).sum()) == 70


def test_apply_edits_nothing_is_noop():
    labels = np.zeros((20, 20), np.int32); labels[2:5, 2:5] = 1
    out, ok, _ = edits.apply_edits(labels, np.zeros((20, 20), bool), np.zeros((20, 20), bool))
    assert ok is False and np.array_equal(out, labels)
