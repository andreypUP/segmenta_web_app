"""Gradio app for the x2000 particle PSD pipeline (reference images only).

A tuning + viewing tool: step through the 14 reference images, auto-segment with
the Classical (or SAM2) path, and see the overlay, per-particle ImageJ-style table,
Feret histogram, and PSD stats. Live sliders expose the classical pipeline params so
the algorithm can be tuned with a before/after visual comparison.

Run:  software/particle/.venv/bin/python -m software.particle.app
      then open the printed http://127.0.0.1:7860 URL.

test/ images are never loaded — only dataset/splits/x2000/reference/.
"""
import base64
import csv
import hashlib
import io
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
from skimage.segmentation import find_boundaries

import os, sys
_SOFTWARE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PORE = os.path.join(_SOFTWARE, "pore")
for _p in (_PORE, _SOFTWARE):                   # _PORE → `core.*`; _SOFTWARE → bare `studio_kit`
    if _p not in sys.path:
        sys.path.insert(0, _p)
from core import calibration as _cal            # pore's classical scale-bar detection (reused)
from core import histogram                       # shared selectable-histogram renderer
from studio_kit.axes import axis_box_updates     # shared histogram-axis helper
from software.particle.assets import PART_SCROLL_JS, PART_TOOLBAR_HTML, PART_TOOLS_JS
from software.particle.view import (
    COLUMNS, DEFAULT_SORT, SORT_CHOICES,
)
from software.particle.handlers import (
    _apply_scale, _autofill_axes, _apply_edits, _compute_psd, _delete_selected, _hide_scale_dialog, _on_click, _on_crop, _on_crop_reset, _on_row_select, _refilter, _show_scale_dialog, _undo, do_remult, do_sort, update_hist,
)

from software.particle import data, psd
import software.particle.measure as measure
import software.particle.edits as edits

























































# --- manual correction: the result image is a Select / Add / Remove tool. A single click
# either highlights (Select), SAM-point-segments a missed particle (Add), or deletes the
# clicked particle (Remove). Every edit mutates the cached state["labels"] and re-runs
# _measure_and_render, so the table/histogram/CSV/overlay stay in sync (no re-segmentation).
# All click/edit handlers share the 10-output CLICK_OUTPUTS shape below.




































def build_into(demo):
    """Particle tab — pore-style two-column layout (SAM2-only, upload-driven). Upload →
    type the scale-bar value+unit → Compute (SAM2 runs only here). After Compute, changing
    the Size filter re-runs from the cached masks (no re-segment); Histogram type redraws
    instantly from cached ECDs. No app-load event."""
    gr.Markdown("## Particle Size Distribution")
    # Self-contained styles (the studio also injects these via pore's CALIB_CSS — harmless dup).
    gr.HTML("<style>.bridge{display:none!important}"
            ".tool-btn{padding:5px 12px;border:1px solid #2563eb;border-radius:7px;"
            "background:transparent;color:#2563eb;cursor:pointer}"
            ".tool-btn.tool-on{background:#2563eb;color:#fff}"
            ".tbar-btn{background:#2563eb;color:#fff;border:1px solid #2563eb;border-radius:7px;"
            "padding:5px 10px;cursor:pointer}</style>")
    last_state = gr.State({"ecds": [], "unit": "px"})
    selected_id = gr.State(None)                 # the particle last clicked/selected (for Delete)
    # Per-upload known-scale dialog: a centered modal toggled by Gradio `visible`. It's a
    # gr.Column (single DOM element, hides cleanly), so position:fixed works; the huge box-shadow
    # spread is the dimming backdrop. Self-contained CSS (studio also ships .scale-card via CALIB_CSS).
    gr.HTML("<style>"
            ".scale-card{position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);"
            "z-index:1001;width:min(440px,92vw);max-height:90vh;overflow:auto;"
            "border:1px solid var(--border-color-primary,#d0d7de);border-radius:12px;"
            "padding:14px 20px 18px;background:var(--background-fill-primary,#fff);"
            "box-shadow:0 0 0 100vmax rgba(0,0,0,0.5),0 16px 50px rgba(0,0,0,0.4)}"
            ".scale-card h3{margin-top:6px}</style>")
    with gr.Column(elem_classes=["scale-card"], visible=False) as scale_card:
        gr.Markdown("### Set the scale for this image")
        dlg_known = gr.Number(value=10.0, label="Known Distance")
        dlg_unit = gr.Textbox(value="µm", label="Unit (type 'um' for µm)")
        with gr.Row():
            scale_apply_btn = gr.Button("Apply", variant="primary")
            scale_skip_btn = gr.Button("Skip")
    IMG_BTNS = ["fullscreen", "download"]
    with gr.Row():
        with gr.Column(scale=3):
            upload = gr.Image(label="Upload an SEM image (with its scale bar)",
                              type="filepath", sources=["upload"], height=300)
            tool = gr.Radio(["Select", "Add", "Remove", "Brush", "Erase", "Crop"], value="Select",
                            label="Tool — Select/Add/Remove: click the image · "
                                  "Brush/Erase: paint · Crop: drag a box (re-runs SAM on the crop)")
            gr.HTML(PART_TOOLBAR_HTML)            # Full frame / undo / redo / clear + brush size
            full_img = gr.Image(label="Particles — segmentation", type="numpy", buttons=IMG_BTNS,
                                elem_id="part_result_view")
            apply_edits_btn = gr.Button("✓ Apply edits", elem_id="part_apply_btn",
                                        variant="primary", interactive=False)
            with gr.Accordion("More views — original ↔ result", open=False):
                slider = gr.ImageSlider(label="original ↔ result (drag to compare)",
                                        type="numpy", buttons=[])
            # Hidden bridges between the canvas (TOOLS_JS) and the server.
            part_crop_src = gr.Image(elem_id="part_crop_src", type="numpy", interactive=False,
                                     visible=False)
            part_crop_coords = gr.Textbox(elem_id="part_crop_coords", elem_classes=["bridge"])
            part_crop_btn = gr.Button(elem_id="part_crop_btn", elem_classes=["bridge"])
            part_crop_reset_btn = gr.Button(elem_id="part_crop_reset_btn", elem_classes=["bridge"])
            part_brush_add = gr.Textbox(elem_id="part_brush_add", elem_classes=["bridge"])
            part_brush_erase = gr.Textbox(elem_id="part_brush_erase", elem_classes=["bridge"])
            part_brush_commit_btn = gr.Button(elem_id="part_brush_commit_btn",
                                              elem_classes=["bridge"])
        with gr.Column(scale=2):
            with gr.Group(elem_classes=["panel"]):
                gr.Markdown("### Processing")
                size_text = gr.Textbox(value="0.10-Infinity", label="Size (pixel²) — min-max")
                manual_cbx = gr.Checkbox(value=False,
                    label="Manual mode — auto-detection OFF; brush every particle yourself")
            with gr.Accordion("Scale & units", open=True):
                with gr.Row():
                    known_num = gr.Number(value=10.0, label="Known Distance")
                    unit_box = gr.Textbox(value="µm", label="Unit (type 'um' for µm)")
            compute_btn = gr.Button("Segment & Measure", variant="primary")
            with gr.Group(elem_classes=["panel"]):
                calib_md = gr.Markdown()
                full_stats = gr.Markdown()
                sort_dropdown = gr.Dropdown(SORT_CHOICES, value=DEFAULT_SORT,
                                            label="Sort table by", interactive=True)
                table = gr.Dataframe(headers=COLUMNS, datatype=["number"] * len(COLUMNS),
                                     label="Per-particle measurements", wrap=False,
                                     column_widths=["8%", "13%", "13%", "12%", "12%", "15%", "15%", "12%"])
                with gr.Row():
                    delete_btn = gr.Button("🗑 Delete selected")
                    undo_btn = gr.Button("↩ Undo")
                hist_mode = gr.Radio(histogram.HIST_MODES, value=histogram.HIST_PLAIN,
                                     label="Histogram type")
                hist = gr.Image(label="Particle size distribution (equivalent diameter)",
                                type="numpy", buttons=IMG_BTNS)
                with gr.Accordion("Axis settings", open=False):
                    with gr.Row():
                        x_min_box = gr.Number(label="X min", value=None)
                        x_max_box = gr.Number(label="X max", value=None)
                        x_int_box = gr.Number(label="X interval", value=None)
                    auto_y_cbx = gr.Checkbox(value=True, label="Auto-fit Y to data")
                    with gr.Row():
                        y_min_box = gr.Number(label="Y min", value=None, interactive=False)
                        y_max_box = gr.Number(label="Y max", value=None, interactive=False)
                        y_int_box = gr.Number(label="Y interval", value=None, interactive=False)
                    with gr.Row():
                        x_label_box = gr.Textbox(value="particle size — equivalent diameter (µm)",
                                                 label="X axis label")
                        y_label_box = gr.Textbox(value="particle count", label="Y axis label")
                    update_btn = gr.Button("Update", variant="primary")
                with gr.Row():
                    multiplier = gr.Number(value=1.0, label="× multiplier", minimum=0,
                                           interactive=True, scale=0, min_width=130)
                    mult_btn = gr.Button("Update", variant="primary", scale=0, min_width=90)
                mult_note = gr.Markdown("")
                csv_dl = gr.DownloadButton("⬇ Download CSV")
                jump = gr.Textbox(visible=False)   # carries "rowIdx|total" to the scroll JS

    compute_inputs = [upload, size_text, known_num, unit_box, hist_mode, manual_cbx]
    compute_outputs = [full_img, full_stats, table, hist, csv_dl, calib_md, slider, last_state]
    axis_boxes = [x_min_box, x_max_box, x_int_box, y_min_box, y_max_box, y_int_box]
    # Click + edit handlers share this 10-output shape (compute_outputs + jump + selected_id).
    click_outputs = compute_outputs + [jump, selected_id]
    refilter_inputs = [last_state, size_text, hist_mode]
    # Canvas-signal JS (re-anchor/redraw the overlay; the crop tool returns to Select).
    REFRESH_WIPE = "() => window.partBrush && window.partBrush.refreshBg(true)"
    REFRESH_KEEP = "() => window.partBrush && window.partBrush.refreshBg(false)"
    CROP_DONE = ("() => { if (window.partBrush) { window.partBrush.setTool('select'); "
                 "window.partBrush.refreshBg(true); } }")
    # SAM2 runs ONLY here (or Crop), one at a time. After compute, seed the Crop source with the
    # full original frame and re-anchor the brush canvas (wiping any old paint).
    compute_btn.click(_compute_psd, compute_inputs, compute_outputs, concurrency_limit=1).then(
        _autofill_axes, last_state, axis_boxes + [x_label_box]).then(
        lambda p: data.load_rgb(p) if p else None, upload, part_crop_src).then(
        None, None, None, js=REFRESH_WIPE)
    # Upload reveals the per-image known-scale card (the tab still computes only on the
    # Segment & Measure button). Apply pushes the entered scale into the Scale & units fields +
    # hides the card; Skip just hides (auto-measured bar fallback). Neither segments.
    upload.upload(_show_scale_dialog, None, scale_card)
    scale_apply_btn.click(_apply_scale, [dlg_known, dlg_unit], [known_num, unit_box, scale_card])
    scale_skip_btn.click(_hide_scale_dialog, None, scale_card)
    # Tool radio drives the client canvas (Select/Add/Remove pass-through; Brush/Erase/Crop capture).
    tool.change(None, tool, None,
                js="(t) => window.partBrush && window.partBrush.setTool((t||'Select').toLowerCase())")
    # Size filter change re-uses the CACHED segmentation (no SAM2): re-filter + re-render.
    size_text.submit(_refilter, refilter_inputs, compute_outputs).then(None, None, None, js=REFRESH_WIPE)
    # Histogram type + Update button: redraw only, from the cached ECDs (no re-measure),
    # honoring the axis boxes (Y ignored while Auto-fit Y is on), the display multiplier, and the
    # editable X/Y axis labels.
    hist_extra = [multiplier, x_label_box, y_label_box]
    hist_mode.change(update_hist, [hist_mode, last_state] + axis_boxes + [auto_y_cbx] + hist_extra, hist)
    update_btn.click(update_hist, [hist_mode, last_state] + axis_boxes + [auto_y_cbx] + hist_extra, hist)
    # Sort dropdown: reorder the table from cached rows (no re-measure); keep the selection
    # highlighted at its new row. Multiplier Update: rescale table + histogram + CSV and nudge
    # the user to review the axis label.
    sort_dropdown.change(do_sort, [last_state, sort_dropdown, selected_id],
                         [table, jump, last_state]).then(None, None, None, js=REFRESH_KEEP)
    mult_inputs = ([last_state, multiplier, sort_dropdown, hist_mode] + axis_boxes
                   + [auto_y_cbx, x_label_box, y_label_box, selected_id])
    mult_btn.click(do_remult, mult_inputs,
                   [table, hist, csv_dl, jump, mult_note, last_state]).then(
                   None, None, None, js=REFRESH_KEEP)
    # Auto-fit Y greys out the manual Y boxes (they're ignored while it's on).
    auto_y_cbx.change(lambda on: [gr.update(interactive=not on)] * 3, auto_y_cbx,
                      [y_min_box, y_max_box, y_int_box])
    # Result-image click is a Select/Add/Remove tool (Add runs SAM point-prompt → serialize on GPU).
    full_img.select(_on_click, [last_state, tool, size_text, hist_mode], click_outputs,
                    concurrency_limit=1).then(None, None, None, js=REFRESH_KEEP)
    # Click a table row → highlight that particle + mark it selected (for Delete).
    table.select(_on_row_select, [last_state], [full_img, selected_id])
    delete_btn.click(_delete_selected, [selected_id, last_state, size_text, hist_mode],
                     click_outputs).then(None, None, None, js=REFRESH_KEEP)
    undo_btn.click(_undo, [last_state, size_text, hist_mode], click_outputs).then(
        None, None, None, js=REFRESH_KEEP)
    # Crop: the canvas writes the box to #part_crop_coords + clicks #part_crop_btn → re-segment crop.
    part_crop_btn.click(_on_crop, [part_crop_coords, last_state, size_text, hist_mode],
                        click_outputs, concurrency_limit=1).then(
        lambda: gr.update(value="Select"), None, tool).then(None, None, None, js=CROP_DONE)
    part_crop_reset_btn.click(_on_crop_reset, [last_state, size_text, hist_mode], click_outputs).then(
        lambda: gr.update(value="Select"), None, tool).then(None, None, None, js=CROP_DONE)
    # ✓ Apply edits: the button triggers the client commit (writes BOTH layers + clicks the
    # hidden bridge), which runs _apply_edits (carve then add in one round-trip); then the canvas
    # clears the committed green + red.
    apply_edits_btn.click(None, None, None,
                          js="() => window.partBrush && window.partBrush._doCommit()")
    part_brush_commit_btn.click(_apply_edits,
                                [part_brush_add, part_brush_erase, last_state, size_text, hist_mode],
                                click_outputs).then(
        None, None, None, js="() => window.partBrush && window.partBrush.afterApply()")
    jump.change(None, jump, None, js=PART_SCROLL_JS)
    demo.load(None, None, None, js=PART_TOOLS_JS)        # install the Brush/Erase/Crop overlay


def build():
    with gr.Blocks(title="Particle PSD") as demo:
        build_into(demo)
    return demo


if __name__ == "__main__":
    # Build only when run directly. Building at import time registers this app's events on a
    # throwaway Blocks and pollutes Gradio's global dependency state, which desyncs the
    # frontend/backend event indices when studio.py mounts this app as a tab (its Compute
    # button then raises "function has no backend method"). The pore app guards its build the
    # same way.
    build().launch()
