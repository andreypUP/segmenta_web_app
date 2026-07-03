import os

from software import guide


def test_guide_covers_both_tabs_and_core_flow():
    md = guide.GUIDE_MD
    assert "Pores tab" in md and "Particles tab" in md
    assert "Segment & Measure" in md and "Export PSD CSV" in md and "Download CSV" in md


def test_guide_documents_per_pore_measurements():
    md = guide.GUIDE_MD
    for col in ("Area", "Diameter", "Feret", "MinFeret", "FeretAngle"):
        assert col in md


def test_guide_explains_the_editing_lock():
    md = guide.GUIDE_MD
    assert "Discard your manual edits?" in md and "Reset edits & re-tune" in md


def test_guide_inlines_all_screenshots_no_missing_files():
    md = guide.GUIDE_MD
    assert md.count("data:image/png;base64,") == 8     # 8 annotated figures
    assert "not found — run" not in md                  # every screenshot present


def test_guide_figure_pngs_exist():
    for name in ("pores_workspace", "pores_settings", "pores_scale", "pores_results",
                 "pores_histogram", "particles_workspace", "particles_settings",
                 "particles_results"):
        assert os.path.exists(os.path.join(guide.GUIDE_DIR, name + ".png")), name
