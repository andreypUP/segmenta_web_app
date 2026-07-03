import numpy as np

from software.particle import app
from software.particle import view, handlers


def _rows():
    # particle id == area rank (1 = largest). Area descending matches id ascending.
    return [
        {"particle": 1, "Area": 9.0, "Feret": 3.0, "FeretX": 1, "FeretY": 1,
         "FeretAngle": 10.0, "MinFeret": 2.0, "ECD": 3.4},
        {"particle": 2, "Area": 4.0, "Feret": 2.0, "FeretX": 2, "FeretY": 2,
         "FeretAngle": 20.0, "MinFeret": 1.0, "ECD": 2.3},
        {"particle": 3, "Area": 1.0, "Feret": 1.0, "FeretX": 3, "FeretY": 3,
         "FeretAngle": 30.0, "MinFeret": 0.5, "ECD": 1.1},
    ]


def test_sort_choices_shape():
    assert app.SORT_CHOICES == [view.SORT_BY_NUMBER, view.SORT_BY_AREA, view.SORT_BY_AREA_ASC]
    assert app.DEFAULT_SORT == view.SORT_BY_NUMBER


def test_ordered_rows_number_and_area_largest_coincide():
    nums = [r["particle"] for r in view._ordered_rows(_rows(), view.SORT_BY_NUMBER)]
    area = [r["particle"] for r in view._ordered_rows(_rows(), view.SORT_BY_AREA)]
    assert nums == [1, 2, 3] == area


def test_ordered_rows_area_smallest_reverses():
    order = [r["particle"] for r in view._ordered_rows(_rows(), view.SORT_BY_AREA_ASC)]
    assert order == [3, 2, 1]


def test_multiplier_parsing():
    assert view._multiplier(1000) == 1000.0
    assert view._multiplier("0") == 1.0       # non-positive → 1.0
    assert view._multiplier("") == 1.0        # blank → 1.0
    assert view._multiplier(None) == 1.0


def test_mult_note_blank_at_default():
    assert view._mult_note(1.0) == ""
    assert "review" in view._mult_note(1000).lower()


def test_table_orders_and_scales_except_particle_and_angle():
    # COLUMNS = particle, Area, Feret, FeretX, FeretY, FeretAngle, MinFeret, ECD
    tbl = view._table(_rows(), view.SORT_BY_AREA_ASC, mult=10.0)
    assert [row[0] for row in tbl] == [3, 2, 1]          # particle numbers, smallest-area first
    top = tbl[0]                                          # particle 3 row
    assert top[0] == 3                                    # particle id NOT scaled
    assert top[1] == 10.0                                 # Area 1.0 ×10
    assert top[5] == 30.0                                 # FeretAngle NOT scaled (×1.0)
    assert top[7] == 11.0                                 # ECD 1.1 ×10


def test_write_csv_honors_sort_and_mult(tmp_path):
    path = handlers._write_csv("img.png", _rows(), view.SORT_BY_AREA_ASC, mult=10.0)
    import csv as _csv
    with open(path) as f:
        body = list(_csv.reader(f))
    assert body[0] == ["image"] + app.COLUMNS
    # first data row = particle 3 (smallest area first); Area 1.0 ×10 = "10.0"
    assert body[1][1] == "3"
    assert float(body[1][2]) == 10.0


def test_on_row_select_uses_row_pids_after_sort():
    # out_label: pixel 0,0 belongs to particle 3; rows sorted smallest-first so row 0 == pid 3
    out_label = np.array([[3, 1], [2, 0]], dtype=np.int32)
    state = {"out_label": out_label, "rgb": np.zeros((2, 2, 3), np.uint8),
             "centroids": [], "row_pids": [3, 2, 1]}

    class _Evt:
        index = [0]                                       # user clicked the FIRST visible row
    _overlay, pid = app._on_row_select(state, _Evt())
    assert pid == 3                                       # row 0 → pid 3 (not idx+1 == 1)


def test_row_index_of_falls_back_without_row_pids():
    assert handlers._row_index_of({}, 5) == 4                  # pid-1 fallback
    assert handlers._row_index_of({"row_pids": [3, 2, 1]}, 1) == 2


def _state_with_rows():
    out_label = np.array([[1, 2], [3, 0]], dtype=np.int32)
    return {"rows": _rows(), "ecds": [r["ECD"] for r in _rows()], "unit": "µm",
            "img_path": "img.png", "out_label": out_label, "rgb": np.zeros((2, 2, 3), np.uint8),
            "centroids": [], "row_pids": [1, 2, 3], "sort_by": app.DEFAULT_SORT, "mult": 1.0}


def test_do_sort_reorders_and_updates_row_pids():
    table, jump, state = app.do_sort(_state_with_rows(), view.SORT_BY_AREA_ASC, 1)
    assert [row[0] for row in table] == [3, 2, 1]
    assert state["row_pids"] == [3, 2, 1]
    assert jump.startswith("2|")                          # pid 1 now at row index 2


def test_do_remult_scales_table_csv_and_notes():
    table, hist, csv_path, jump, note, state = app.do_remult(
        _state_with_rows(), 10.0, app.DEFAULT_SORT, app.histogram.HIST_PLAIN,
        None, None, None, None, None, None, True, None, None, None)
    assert table[0][1] == 90.0                            # particle 1 Area 9.0 ×10
    assert state["mult"] == 10.0
    assert "review" in note.lower()
    assert hist.shape[2] == 3
    import csv as _csv
    with open(csv_path) as f:
        body = list(_csv.reader(f))
    assert float(body[1][2]) == 90.0                      # CSV Area also ×10


def test_do_remult_default_clears_note():
    *_, note, _state = app.do_remult(
        _state_with_rows(), 1.0, app.DEFAULT_SORT, app.histogram.HIST_PLAIN,
        None, None, None, None, None, None, True, None, None, None)
    assert note == ""


def test_part_hist_accepts_labels_and_mult():
    img = view._part_hist([0.01, 0.05, 0.09], "µm", app.histogram.HIST_PLAIN,
                         xlabel="custom X", ylabel="custom Y", mult=1000.0)
    assert img.ndim == 3 and img.shape[2] == 3


def test_update_hist_accepts_mult_and_labels_after_auto_y():
    state = {"ecds": [0.01, 0.03, 0.05], "unit": "µm"}
    img = app.update_hist(app.histogram.HIST_PLAIN, state,
                          0.0, 0.1, 0.02, 0.0, 5.0, 1.0, True, 1000.0, "X (mm)", "count")
    assert img.shape[2] == 3


def test_update_hist_empty_state_no_crash():
    img = app.update_hist(app.histogram.HIST_PLAIN, {"ecds": [], "unit": "px"},
                          0.0, 0.1, 0.02, 0.0, 5.0, 1.0)
    assert img.ndim == 3 and img.shape[2] == 3


def test_update_hist_with_data_applies_axes():
    state = {"ecds": [0.01, 0.03, 0.05, 0.05, 0.09], "unit": "µm"}
    img = app.update_hist(app.histogram.HIST_PLAIN, state,
                          0.0, 0.1, 0.02, 0.0, 5.0, 1.0, False)
    assert img.shape[2] == 3


def test_update_hist_auto_y_fits_data():
    # auto_y=True → Y boxes ignored, axis fits the data within the X-range
    state = {"ecds": [0.01, 0.03, 0.05, 0.05, 0.09], "unit": "µm"}
    img = app.update_hist(app.histogram.HIST_PLAIN, state,
                          0.0, 0.1, 0.02, 999.0, 999.0, 999.0, True)
    assert img.shape[2] == 3


def test_autofill_axes_labels_carry_unit():
    ups = app._autofill_axes({"ecds": [0.01, 0.05, 0.09], "unit": "µm"})
    assert "µm" in ups[0]["label"] and "µm" in ups[2]["label"]


def test_autofill_axes_returns_label_update_with_unit():
    ups = app._autofill_axes({"ecds": [0.01, 0.05, 0.09], "unit": "µm"})
    assert len(ups) == 7                                  # 6 axis boxes + X label
    assert "µm" in ups[6]["value"]                        # X label carries the unit


def test_build_into_constructs_with_axis_controls():
    import gradio as gr
    with gr.Blocks() as demo:
        app.build_into(demo)
    assert demo is not None


def test_module_import_does_not_build_app():
    # Regression: a module-level `demo = build()` registers this app's events on a throwaway
    # Blocks at import time and pollutes Gradio's global dependency state. When studio.py then
    # mounts this app as a tab via build_into(), the frontend/backend event indices desync and
    # the Particle "Segment & Measure" button raises "function has no backend method". The app
    # must be built only on demand (build()/build_into), never as an import side effect.
    assert not hasattr(app, "demo"), "particle app must not build a Blocks at import time"


def test_apply_scale_sets_fields_and_hides_card():
    # Apply writes Known Distance + Unit through to the Scale & units fields (unit raw —
    # core.calibration maps aliases at compute time) and hides the scale card.
    known_u, unit_u, card_u = app._apply_scale(10, "um")
    assert known_u["value"] == 10
    assert unit_u["value"] == "um"
    assert card_u["visible"] is False


def test_show_and_hide_scale_dialog_toggle_visibility():
    assert app._show_scale_dialog()["visible"] is True
    assert app._hide_scale_dialog()["visible"] is False
