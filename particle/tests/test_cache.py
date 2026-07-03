"""SAM2 mask caching: content-keyed AND memory-light.

Two guarantees, both torch-free (segment is stubbed):
  1. Cache key = pixel CONTENT, not the upload path — re-uploading the same image
     (fresh Gradio temp path) reuses the result instead of re-running SAM2.
  2. Masks stay COMPACT (y0, x0, sub bbox crops) end-to-end — never materialized as
     full-size per-particle arrays. A dense image has hundreds of masks; full-size
     each is ~5 MB, so holding them all spiked RAM to several GB and OOM-killed long
     studio sessions. The label image is built directly from the compact form.
"""
import numpy as np
import pytest

from software.particle import app, handlers


@pytest.fixture
def img():
    rgb = np.zeros((8, 8, 3), np.uint8)
    rgb[2:5, 2:5] = 200
    return rgb


def _stub_segment_compact(monkeypatch, calls):
    """Stub segment_compact to return one compact mask: a 3x3 block at (2, 2)."""
    import software.particle.segment_sam as ss

    def fake(arr):
        calls.append(1)
        return [(2, 2, np.ones((3, 3), bool))]

    monkeypatch.setattr(ss, "segment_compact", fake)


def test_cache_key_is_content_not_path(img):
    p1 = handlers._cache_path("/tmp/gradio/aaaa/SSZ 1.8 x2000.png", img)
    p2 = handlers._cache_path("/tmp/gradio/bbbb/SSZ 1.8 x2000.png", img)
    assert p1 == p2


def test_different_content_different_cache_file(img):
    other = img.copy()
    other[0, 0] = 1
    assert handlers._cache_path("/tmp/x/a.png", img) != handlers._cache_path("/tmp/x/a.png", other)


def test_segment_runs_once_across_paths(img, tmp_path, monkeypatch):
    """A second Compute on the same image hits the cache — SAM2 runs exactly once."""
    monkeypatch.setattr(handlers, "CACHE_DIR", tmp_path)  # CACHE_DIR lives in handlers now
    calls = []
    _stub_segment_compact(monkeypatch, calls)

    handlers._segment_compact_cached("/tmp/gradio/aaaa/img.png", img)
    handlers._segment_compact_cached("/tmp/gradio/bbbb/img.png", img)  # different path, same pixels

    assert calls == [1]


def test_masks_stay_compact_not_full_size(img, tmp_path, monkeypatch):
    """The memory fix: cached masks are bbox crops, never full-image arrays."""
    monkeypatch.setattr(handlers, "CACHE_DIR", tmp_path)  # CACHE_DIR lives in handlers now
    _stub_segment_compact(monkeypatch, [])

    masks = handlers._segment_compact_cached("/tmp/a/img.png", img)
    H, W = img.shape[:2]
    for (y0, x0, sub) in masks:
        assert sub.size < H * W  # a crop, not a full 8x8 (let alone 2560x2048) array


def test_labels_match_expected(img, tmp_path, monkeypatch):
    """Output identical: label built from compact masks == the full-size expansion."""
    monkeypatch.setattr(handlers, "CACHE_DIR", tmp_path)  # CACHE_DIR lives in handlers now
    _stub_segment_compact(monkeypatch, [])

    lab = handlers._labels_full("/tmp/a/img.png", img)
    expected = np.zeros(img.shape[:2], np.int32)
    expected[2:5, 2:5] = 1  # the one 3x3 particle, id 1
    assert np.array_equal(lab, expected)
