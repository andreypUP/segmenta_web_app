import numpy as np
import cv2
from software.particle.filters import GateConfig, keep


def _circle(r, h=600, w=600):
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (300, 300), r, 1, -1)
    return m


def test_size_gate_rejects_too_small():
    cfg = GateConfig(min_area_um2=10.0, max_area_um2=1e9)
    assert keep(_circle(2), um_per_px=0.1, cfg=cfg) is False


def test_size_gate_accepts_in_range():
    cfg = GateConfig(min_area_um2=1.0, max_area_um2=1e9)
    assert keep(_circle(100), um_per_px=0.1, cfg=cfg) is True


def test_default_gate_keeps_everything():
    assert keep(_circle(2), um_per_px=1.0, cfg=GateConfig()) is True


def test_gateconfig_has_no_circularity_fields():
    cfg = GateConfig()
    assert not hasattr(cfg, "min_circularity")
    assert not hasattr(cfg, "max_circularity")


def test_circularity_symbol_removed():
    import software.particle.filters as f
    assert not hasattr(f, "circularity")
