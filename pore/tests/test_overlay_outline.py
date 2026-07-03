import numpy as np
import overlay


def test_outline_marks_boundary_cyan():
    gray = np.zeros((40, 40), np.uint8)
    labels = np.zeros((40, 40), np.int32)
    labels[10:20, 10:20] = 1
    pin = labels == 1
    _, ov_plain = overlay.render_instances(gray, labels)
    _, ov_out = overlay.render_instances(gray, labels, outline=pin)
    assert not np.array_equal(ov_plain, ov_out)        # outline changed pixels
    # the ring color is cyan somewhere on the boundary
    diff = np.any(ov_plain != ov_out, axis=2)
    assert (ov_out[diff] == np.array([0, 255, 255])).all(axis=1).any()
