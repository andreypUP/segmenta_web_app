"""x50 pore PSD app — per-image, reference-only, classical, pluggable steps."""
import argparse
import csv
import hashlib
import math
import os
import re
import tempfile
from collections import OrderedDict

import gradio as gr
import numpy as np
from matplotlib.figure import Figure   # pyplot-free: no global figure registry to leak
from matplotlib.backends.backend_agg import FigureCanvasAgg   # rasterise fig → image array

import data
import pipeline
import analysis
import calibrate_classical
import calibrate_onimage
import manager
import overlay as overlay_mod
from core import feret, histogram
from studio_kit.theme import CALIB_CSS
from assets import SCROLL_JS, TOOLS_JS, TOOLBAR_HTML, ENTER_COMMIT_JS
from studio_kit.axes import axis_box_updates
from handlers import (
    _apply_scale, _begin_segment, _edit_enabled, _hide_scale_dialog, _new_source, _on_upload, _reset_edits_state, _reset_manager, _selection_enabled, _show_scale_dialog, _validate_res, autofill_axes, do_apply, do_crop, do_delete_sel, do_remult, do_rescale, do_retune, do_sort, do_undo_edit, export_csv, export_figures, highlight, pick, preview_run, recolor_slider, run, update_hist,
)
from view import (
    DEFAULT_SORT, DISPLAY_HEADERS, HIST_MODES, HIST_PLAIN, SORT_CHOICES, _size_filter_label,
)

DEV = os.environ.get("PORE_DEV") == "1"      # overridden by --dev in main()
# Connected-component labelling = each connected void is one pore, which is also
# ImageJ's default (Analyze Particles does no subdivision). Exclude-on-edges (frame-touching
# pores dropped from the table/PSD, kept in porosity) is an optional "exclude_edges" stage,
# OFF by default — like ImageJ's Analyze Particles checkbox. core.instances.pore_table always
# flags the edge pores; the stage decides whether the measurement drops them.
# "despeckle" is dropped from the UI stages: it was only an on/off switch for the
# Size (pixel²) filter, which is now ALWAYS applied straight from the "Pore size filter"
# field (default 0.10–Infinity = keep everything; raise the min to drop specks).
DEFAULT_STAGES = [s for s in pipeline.STAGE_ORDER if s != "despeckle"]
PROD_STAGES = set(DEFAULT_STAGES)
# Size filter default (px² area, min-max). 0.10-Infinity keeps essentially everything
# (no meaningful floor); widen/narrow in the UI as needed.
SIZE_DEFAULT = "0.10-Infinity"
DEFAULT_UNIT = "µm"                          # length unit shown until the user changes it




# Scale is automatic: the bar's pixel length is auto-measured and the x50 bar value
# defaults to BAR_UM (500 µm), so the app calibrates with no input. The right-column
# Known Distance / Unit + Update fields are there to correct it when needed.

























































































































def build_into(demo):
    names = data.list_reference()
    methods = pipeline.method_names()
    default_known = analysis.BAR_UM         # 500 µm — the ×50 SEM scale-bar length (editable)
    gr.Markdown("# Pore Size Distribution")
    # Per-upload known-scale card (see .scale-card CSS). Revealed after each image upload by
    # _show_scale_dialog; Apply writes into known_num/unit_box below + hides, Skip just hides.
    # Hidden until the first upload. Defined here so the wiring (further down) references it.
    with gr.Column(elem_classes=["scale-card"], visible=False) as scale_card:
        gr.Markdown("### Set the scale for this image")
        dlg_known = gr.Number(value=default_known, label="Known Distance")
        dlg_unit = gr.Textbox(value=DEFAULT_UNIT, label="Unit (type 'um' for µm)")
        with gr.Row():
            scale_apply_btn = gr.Button("Apply", variant="primary")
            scale_skip_btn = gr.Button("Skip")
    # Gradio 6 dataframes pop "Select row" / "Select column" arrow buttons (and a ⋮ cell menu)
    # whenever a cell is selected; they re-render and visibly flash in the table's top-right on
    # every re-segment. The app highlights pores via the cell .select event, so these affordances
    # are unused — hide them so nothing flashes.
    gr.HTML("<style>.selection-button,.cell-menu-button{display:none!important;}</style>")
    src_state = gr.State(None)          # active image path; None until the user uploads (no auto-segment)
    res_state = gr.State(None)          # last-valid (width, height) for resolution-field revert
    # The segmentation step is settled (Niblack local-contrast survivor), so it's a
    # fixed constant rather than a user dropdown; the fixed-global-t baseline only
    # fed the rejected method, so it's a constant too. Both flow through the handlers
    # as hidden State (keeping their `method` / `fixed_t` parameters) with no UI.
    default_method = next((m for m in methods if "Niblack" in m), methods[-1])
    method_state = gr.State(default_method)
    t_state = gr.State(pipeline.FIXED_T_DEFAULT)
    # Crop ROI: None = whole frame; otherwise a banner-cropped grayscale sub-array
    # (from the crop editor). When set, only this region is segmented and every
    # result (table, histogram, porosity, fit) reflects just the crop.
    crop_state = gr.State(None)
    manager_state = gr.State(manager.new_state())   # working set: added brushes + deleted ids
    selected_id = gr.State(None)       # last pore id highlighted via pick/highlight (Delete target)

    # Scale is automatic (bar px auto-measured × 500 µm default), so there's no
    # calibration dialog — the image segments on load. The right-column Known Distance
    # / Unit + Update fields correct the scale when the bar is missing or non-x50.

    # Per-image toolbar. Every result image gets fullscreen + download (IMG_BUTTONS); the
    # original↔pores slider gets fullscreen only (IMG_ZOOM) — an ImageSlider has no single
    # image to download. The upload preview gets NO toolbar (buttons=[]): Gradio's
    # FullscreenButton throws on an editable upload image ("e.onclick is not a function"), and
    # the small input thumbnail needs no toolbar — the working image (result_view) is the one
    # to fullscreen.
    IMG_BUTTONS = ["fullscreen", "download"]   # zoom + download
    IMG_ZOOM = ["fullscreen"]                  # zoom only (the slider)
    with gr.Row():
        with gr.Column(scale=3):
            gr.HTML(TOOLBAR_HTML)   # Select/Brush/Erase/Crop + Full frame + undo/redo + size
            # The single working image. TOOLS_JS overlays one transparent canvas here and
            # the tool toggle decides what the pointer does: Select clicks pass through to
            # highlight a pore; Brush/Erase paint/wipe the green add-layer; Crop drags a box
            # (the canvas then shows the whole frame from #crop_src so the box is full-frame).
            result_view = gr.Image(elem_id="result_view",
                                   label="pores — pick a tool above, then click / brush / drag here",
                                   type="numpy", buttons=IMG_BUTTONS)
            # Hidden twin holding the OTHER colour's overlay, rendered by every view handler in
            # lock-step (via _twin_overlay). The colour toggle swaps #result_view's <img> src with
            # this one entirely in the browser (SWAP_COLOUR) — a seamless, zero-round-trip recolour.
            # CSS keeps it loaded but off-screen (display:none would still load, but visually-hidden).
            result_alt = gr.Image(elem_id="result_alt", type="numpy", buttons=[],
                                  show_label=False, container=False)
            # Direct manual-correction actions, right under the image. No working-set / pending /
            # Update step: each one rebuilds the table + histogram + overlay immediately.
            #   ✓ Apply edits   — commit the green add-brush AND the red erase-brush in one
            #                      re-measure (enabled by the brush JS whenever EITHER layer is
            #                      painted; an add merges into an overlapping pore, an erase
            #                      carves/shrinks/splits whatever it covers)
            #   🗑 Delete selected pore — remove the pore you last clicked (highlighted)
            #   ↩ Undo last edit — drop the most recent brush edit (add or erase)
            with gr.Row():
                add_btn = gr.Button("✓ Apply edits", interactive=False,
                                    elem_id="add_btn", variant="primary")
                # Both start disabled and are gated by state: Delete needs a selected pore
                # (selected_id.change → _selection_enabled), Undo needs an edit in the working
                # set (manager_state.change → _edit_enabled). Wired near the bottom of build_into.
                delete_btn = gr.Button("🗑 Delete selected pore", interactive=False)
                undo_add_btn = gr.Button("↩ Undo last edit", interactive=False)
            # Shown only when curation exists (manager_state.change → has_curation): the explicit
            # discard path that clears all pins/kills and re-runs a clean detection.
            reset_edits_btn = gr.Button("↺ Reset edits & re-tune", visible=False,
                                        elem_id="reset_edits_btn")
            # Erase scope: when ticked, an Erase stroke is clipped to the currently selected
            # (highlighted) pore — so you can refine one pore's edge without nicking neighbours.
            # The clip is done client-side against the selected pore's footprint mask (#sel_mask),
            # so the cyan preview matches exactly what ✓ Apply will carve. Off → erase is global.
            erase_limit_cbx = gr.Checkbox(value=False, elem_id="erase_limit",
                label="Limit erase to the selected pore",
                info="Click a pore to select it, then Erase only carves inside it "
                     "(nothing happens until a pore is selected).")
            # Secondary read-only views, collapsed so the working image stays prominent.
            with gr.Accordion("More views — original ↔ pores · pore mask", open=False):
                # ImageSlider's native "fullscreen" button is broken in this Gradio build (its
                # FullscreenButton gets no onclick handler → "e.onclick is not a function"), so
                # supply a custom toolbar button wired to the browser Fullscreen API on the
                # slider container instead. (Plain output Images below/above fullscreen fine.)
                slider_fs_btn = gr.Button("⛶", elem_id="slider_fs_btn")
                slider = gr.ImageSlider(label="original ↔ pores (drag to compare)", type="numpy",
                                        elem_id="pore_slider", buttons=[slider_fs_btn])
                mask_view = gr.Image(label="pore mask (black = pore) — click a pore to highlight it",
                                     type="numpy", buttons=IMG_BUTTONS)   # fullscreen + download
            # Hidden bridges: #crop_src holds the full frame the Crop tool shows + maps the box
            # against; the canvas writes the box to #crop_coords + clicks #crop_btn (do_crop),
            # the toolbar's ⤢ Full frame clicks #crop_reset_btn, and ✓ Apply pushes the green
            # add-layer to #brush_add + the red erase-layer to #brush_erase, then clicks
            # #brush_commit_btn (do_apply → ROI manager) to ingest both at once.
            crop_src = gr.Image(elem_id="crop_src", type="numpy", interactive=False,
                                elem_classes=["bridge"])
            crop_coords = gr.Textbox(elem_id="crop_coords", elem_classes=["bridge"])
            crop_btn = gr.Button(elem_id="crop_btn", elem_classes=["bridge"])
            crop_reset = gr.Button(elem_id="crop_reset_btn", elem_classes=["bridge"])
            brush_add = gr.Textbox(elem_id="brush_add", elem_classes=["bridge"])
            brush_erase = gr.Textbox(elem_id="brush_erase", elem_classes=["bridge"])
            brush_commit_btn = gr.Button(elem_id="brush_commit_btn", elem_classes=["bridge"])
            # Selected pore's footprint mask (PNG data-URL), pushed by pick/highlight → the
            # canvas loads it as the erase clip region for the "limit erase" toggle.
            sel_mask = gr.Textbox(elem_id="sel_mask", elem_classes=["bridge"])
        with gr.Column(scale=2):
            with gr.Group(elem_classes=["panel"]):
                gr.Markdown("### Input")
                # The editable upload Image's native FullscreenButton is broken in this Gradio
                # build ("e.onclick is not a function"), and a custom toolbar Button does NOT
                # render for an editable Image (unlike the ImageSlider), so there's no working
                # fullscreen to offer here — drop the dead button (buttons=[]). It's a small
                # input thumbnail anyway; the working image (result_view) is the one to enlarge.
                upload = gr.Image(label="Upload an SEM image (with its scale bar)",
                                  type="filepath", sources=["upload"], height=140, buttons=[])
                with gr.Row():
                    width_num = gr.Number(label="Image width (px)", precision=0)
                    height_num = gr.Number(label="Image height (px)", precision=0)
                res_caption = gr.Markdown("")     # "Resolution: W × H px" (auto-filled on upload)
                segment_btn = gr.Button("Segment & Measure", variant="primary")
            with gr.Accordion("Processing", open=True):
                # Manual mode: turn OFF all automatic segmentation (only the scale stays) so the
                # user brushes every pore by hand. When on, the canonical stage set becomes
                # ["manual"] → segment() returns an empty mask, and the auto-tuning controls
                # below are greyed out. Brush → ✓ Add is then the only source of pores.
                manual_cbx = gr.Checkbox(value=False, elem_id="manual_cbx",
                    label="Manual mode — auto-detection OFF; brush every pore yourself",
                    info="Disables all automatic segmentation (scale calibration stays on). "
                         "Use the Brush tool, then ✓ Apply edits, to mark pores by hand.")
                # Median blur reads as one unit: its on/off checkbox sits directly above its
                # slider. This checkbox + the stages_visible group below sync into the hidden
                # canonical stage_cbx (the value every handler reads), so no handler changes.
                smooth_cbx = gr.Checkbox(value="smooth" in DEFAULT_STAGES,
                                         label="Median blur (kill texture speckle)")
                median_slider = gr.Slider(1, 25, value=pipeline.MEDIAN, step=1,
                                          label="Smoothing window (px)",
                                          info="median-blur kernel — larger = more texture "
                                               "smoothing before thresholding (must be odd; an "
                                               "even value uses the next odd size)",
                                          interactive="smooth" in DEFAULT_STAGES)
                # The one per-image processing knob; plain language, K value stays visible.
                k_slider = gr.Slider(0.0, 1.0, value=pipeline.K, step=0.01,
                                     label="Pore detection level (K)",
                                     info="◀ left: more & smaller pores (higher porosity)  ·  "
                                          "right: fewer, only clear pores ▶")
                size_field = gr.Textbox(value=SIZE_DEFAULT, elem_id="size_field",
                                        label="Pore size filter (µm²)",
                                        info="min-max area")
                pixel_units_cbx = gr.Checkbox(value=False, label="Pixel units",
                                              elem_id="pixel_units_cbx")
                color_radio = gr.Radio(["red", "random"], value="red", label="Pore colour")
                # Pipeline-stage toggles (friendly labels → internal stage keys). Median blur
                # lives in smooth_cbx (with its slider) above; the rest sit here. Unchecking
                # disables a step on the next re-segment.
                stages_visible = gr.CheckboxGroup(
                    [("Thresholding", "threshold"), ("Fill holes", "fill_holes"),
                     ("Exclude on edges", "exclude_edges"),
                     ("Exclude Edges (Enhanced)", "exclude_edges_enhanced")],
                    elem_id="stages_visible",
                    value=[s for s in DEFAULT_STAGES if s != "smooth"], label="Pipeline stages",
                    info="“Exclude on edges” drops pores touching the image frame from the table "
                         "and histogram (ImageJ-style); they still count toward porosity. "
                         "“Exclude Edges (Enhanced)” additionally detects the specimen region and "
                         "drops pores at its boundary, reporting region-of-interest porosity. Both off by default.")
                # Canonical enabled-stage set fed to every handler. Hidden: smooth_cbx +
                # stages_visible sync into it (despeckle is gone — the size filter is always
                # applied from the field above).
                stage_cbx = gr.CheckboxGroup(
                    [("Median blur", "smooth"), ("Thresholding", "threshold"),
                     ("Fill holes", "fill_holes"), ("Exclude on edges", "exclude_edges"),
                     ("Exclude Edges (Enhanced)", "exclude_edges_enhanced"),
                     ("Manual", "manual")],   # "manual" set alone by Manual mode → empty segmentation
                    value=DEFAULT_STAGES, label="Pipeline stages", visible=False)
            # Scale: editable any time; applied by either Update button (re-scales the table,
            # histogram x-axis and unit labels). Bar pixels are auto-measured.
            with gr.Accordion("Scale & units", open=True):
                scalebar_radio = gr.Radio(
                    ["Zeolite", "Other material"], value="Zeolite", label="Scale bar",
                    elem_id="scalebar_radio",
                    info="Zeolite: white bar inside the microscope's black banner. "
                         "Other material: white bar sitting directly on the image.")
                with gr.Row():
                    known_num = gr.Number(value=default_known, label="Known Distance")
                    unit_box = gr.Textbox(value=DEFAULT_UNIT, label="Unit (type 'um' for µm)")
                    scale_btn = gr.Button("Update", variant="primary", scale=0, min_width=90,
                                          elem_id="scale_update_btn")
                # ImageJ-style calibration readout (Set Scale's "Scale: N pixels/unit").
                scale_readout = gr.Markdown()
            with gr.Group(elem_classes=["panel"]):
                gr.Markdown("### Results")
                status = gr.Markdown()
                jump = gr.Textbox(visible=False)   # carries "pos|total|pore#" to the scroll JS
                with gr.Row():
                    # The "#" column is each pore's PERMANENT number (stable through edits); this
                    # only reorders the rows on screen, it never renumbers a pore.
                    sort_dropdown = gr.Dropdown(SORT_CHOICES, value=DEFAULT_SORT, label="Sort table by",
                                                interactive=True, scale=1, min_width=200)
                    # Display multiplier: a plain factor applied to every measurement (Area
                    # included) — e.g. 1000 turns Area 3 into 3000. Column labels are left
                    # unchanged. Applied by its Update button (like Known Distance / Unit).
                    multiplier = gr.Number(value=1.0, label="× multiplier", minimum=0,
                                           interactive=True, scale=0, min_width=130)
                    mult_btn = gr.Button("Update", variant="primary", scale=0, min_width=90)
                # Read-only: these are computed measurements, not user-editable. interactive=False
                # also removes the per-cell number-spinner arrows (which otherwise flash on every
                # re-render); row-click → highlight still works via .select.
                table = gr.Dataframe(headers=DISPLAY_HEADERS,
                                     datatype=["number"] * len(DISPLAY_HEADERS),
                                     interactive=False,
                                     label="Results (ImageJ measurements)")
                hist_mode = gr.Radio(HIST_MODES, value=HIST_PLAIN, label="Histogram type")
                hist = gr.Image(label="Pore size distribution (equivalent diameter)",
                                type="numpy", buttons=IMG_BUTTONS)   # fullscreen + download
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
                    x_label_box = gr.Textbox(value="pore size — equivalent diameter (µm)",
                                             label="X axis label")
                    y_label_box = gr.Textbox(value="pore count", label="Y axis label")
                    mult_note = gr.Markdown("")
                    update_btn = gr.Button("Update", variant="primary")
                export_btn = gr.DownloadButton("Export PSD CSV")
    fig_status = gr.Markdown(visible=DEV)
    fig_btn = gr.Button("Export step-by-step figures (dev)", visible=DEV)
    fig_btn.click(export_figures, [src_state, method_state], fig_status)

    inputs = [src_state, crop_state, method_state, stage_cbx, t_state, median_slider, k_slider,
              size_field, pixel_units_cbx, color_radio, known_num, unit_box, scalebar_radio]
    # result_alt (last) = the hidden opposite-colour twin every view handler renders alongside the
    # main overlay, so the client-side colour swap (SWAP_COLOUR) is instant and always in sync.
    outputs = [result_view, slider, status, table, hist, mask_view, jump, scale_readout, result_alt]
    # run/Update also take the Histogram-type selector, the table Sort-by choice and the unit
    # multiplier (all trailing optional args), so a rebuild keeps the chosen order + scaling.
    run_inputs = inputs + [hist_mode, sort_dropdown, multiplier]
    axis_boxes = [x_min_box, x_max_box, x_int_box, y_min_box, y_max_box, y_int_box]
    edit_outputs = outputs + [manager_state]   # add/delete/undo rebuild everything + state
    roi_reset_out = [manager_state, selected_id]
    # No detection control locks: curation is frozen as pins/kills on apply, so every control stays
    # interactive and a re-tune preserves it (do_retune). "Reset edits & re-tune" is shown whenever
    # curation exists (driven by manager_state.change below) and is the only explicit discard.
    # After any re-segment the working-image overlay must resize to the new frame and
    # wipe pending green; after a crop it also snaps back to the Select tool. A manual edit
    # (add/delete/undo) only re-anchors the canvas to the new <img> WITHOUT wiping paint.
    REFRESH_WIPE = "() => window.brush && window.brush.refreshBg(true)"
    REFRESH_KEEP = "() => window.brush && window.brush.refreshBg(false)"
    CROP_DONE = ("() => { if (window.brush) { window.brush.setTool('select'); "
                 "window.brush.refreshBg(true); } }")
    # Seamless colour toggle: ping-pong the <img> src between the shown #result_view and the
    # hidden #result_alt twin (rendered in lock-step by the view handlers) — pure DOM, no server
    # round-trip. Both images are already decoded, so the swap is instant. Re-anchor the brush
    # canvas (the <img> element is reused, so paint/zoom stay put).
    # The colour toggle only swapped the shown <img> src — NOT the download <a> href, which
    # keeps pointing at the originally-served (old colour) file. So a download right after a
    # toggle saved the wrong colour until a later server round-trip refreshed the link. Repoint
    # the download anchor at the now-shown src so the saved image always matches what's on screen.
    SWAP_COLOUR = ("() => { const v = document.querySelector('#result_view img');"
                   " const a = document.querySelector('#result_alt img');"
                   " if (!v || !a || !a.getAttribute('src')) return;"
                   " const t = v.src; v.src = a.src; a.src = t;"
                   " const dl = document.querySelector('#result_view a[href*=\"file=\"]');"
                   " if (dl) dl.href = v.src;"
                   " if (window.brush && window.brush.refreshBg) window.brush.refreshBg(false); }")
    # Uploading an image sets the active source, clears any crop + reloads the full-frame
    # source the Crop tool draws against, then runs.
    # Uploading shows the image but does NOT segment; pressing "Segment & Measure" starts it.
    # Keeping src_state None until then leaves every control inert (the guards no-op).
    upload.upload(_on_upload, [upload],
                  [src_state, result_view, status, width_num, height_num, res_caption, res_state]).then(
        None, None, None, js=REFRESH_WIPE)   # anchor/resize the brush canvas to the preview
    # Separate listener: reveal the per-image scale card on upload.
    upload.upload(_show_scale_dialog, None, scale_card)
    # Card buttons: Apply pushes the entered scale into the Scale & units fields + hides the card;
    # Skip just hides (the auto-measured bar fallback applies on Segment & Measure). Neither segments.
    scale_apply_btn.click(_apply_scale, [dlg_known, dlg_unit], [known_num, unit_box, scale_card])
    scale_skip_btn.click(_hide_scale_dialog, None, scale_card)
    # Resolution fields are display/CSV metadata only (decoupled from segmentation): validate
    # edits, warn + revert on bad input, and keep the caption + last-valid state in sync.
    for res_field in (width_num, height_num):
        res_field.change(_validate_res, [width_num, height_num, res_state],
                         [width_num, height_num, res_caption, res_state])
    # Adopt the upload as the active source + load the full-frame crop image, but KEEP an
    # existing crop when re-segmenting the same image (a new upload clears it). Then run.
    segment_btn.click(_begin_segment, [upload, src_state, crop_state],
                      [src_state, crop_state, crop_src]).then(run, run_inputs, outputs).then(
        autofill_axes, [manager_state] + inputs + [multiplier], axis_boxes + [x_label_box]).then(
        _reset_manager, None, roi_reset_out).then(None, None, None, js=REFRESH_WIPE)
    # Crop: the tool canvas writes the box to #crop_coords and clicks #crop_btn → do_crop
    # slices the region into crop_state; Full frame clears it. Both re-run on the region,
    # then snap back to Select and resize the overlay to the new frame.
    crop_btn.click(do_crop, [crop_coords, src_state], crop_state).then(run, run_inputs, outputs).then(
        _reset_manager, None, roi_reset_out).then(None, None, None, js=CROP_DONE)
    crop_reset.click(_new_source, [src_state], [crop_state, crop_src]).then(run, run_inputs, outputs).then(
        _reset_manager, None, roi_reset_out).then(None, None, None, js=CROP_DONE)
    # ✓ Apply edits: the green add-layer → #brush_add and the red erase-layer → #brush_erase,
    # then #brush_commit_btn is clicked → do_apply ingests both and rebuilds the table/
    # histogram/overlay in one round-trip; the canvas then clears both committed layers
    # (afterCommit).
    brush_commit_btn.click(do_apply, [brush_add, brush_erase, manager_state] + run_inputs,
                           edit_outputs).then(
        None, None, None, js="() => window.brush && window.brush.afterCommit()")
    add_btn.click(None, None, None, js="() => window.brush && window.brush.commit()")
    # Both visible stage controls sync the hidden canonical stage_cbx, then do a FULL re-segment
    # (table + histogram). Median blur lives with its slider but toggles the pipeline exactly like
    # the other stage checkboxes — immediate table update.
    def _sync_stages(smooth_on, vis):
        return gr.update(value=list(vis) + (["smooth"] if smooth_on else []))
    for ctrl in (smooth_cbx, stages_visible):
        ctrl.change(_sync_stages, [smooth_cbx, stages_visible], stage_cbx).then(
            do_retune, [manager_state] + run_inputs, outputs).then(
            None, None, None, js=REFRESH_WIPE)
    # Grey out the smoothing slider when Median blur is off so the UI matches the pipeline.
    smooth_cbx.change(lambda on: gr.update(interactive=on), smooth_cbx, median_slider)
    # Manual mode: tick → canonical stage set becomes ["manual"] (empty auto-segmentation) and
    # every auto-tuning control greys out; untick → restore the previous stages + interactivity.
    # Either way re-run (empty when on, real when off) and clear the working set. Scale, colour,
    # and the brush tools stay live, so the user paints pores by hand and they're measured in µm.
    auto_controls = [smooth_cbx, median_slider, k_slider, size_field, stages_visible]
    def _toggle_manual(manual_on, smooth_on, vis):
        stages = ["manual"] if manual_on else (list(vis) + (["smooth"] if smooth_on else []))
        on = not manual_on
        return (gr.update(value=stages),
                gr.update(interactive=on),                 # smooth_cbx
                gr.update(interactive=on and smooth_on),   # median_slider (also follows Median blur)
                gr.update(interactive=on),                 # k_slider
                gr.update(interactive=on),                 # size_field
                gr.update(interactive=on))                 # stages_visible
    manual_cbx.change(_toggle_manual, [manual_cbx, smooth_cbx, stages_visible],
                      [stage_cbx] + auto_controls).then(
        do_retune, [manager_state] + run_inputs, outputs).then(
        None, None, None, js=REFRESH_WIPE)
    # Pore colour (red ↔ random) is a render-only choice — NEVER a re-segment or edit wipe.
    # The swap is fully client-side and instant: SWAP_COLOUR just ping-pongs the shown overlay
    # (#result_view) with the hidden #result_alt twin that every view handler already rendered in
    # the other colour. No server round-trip, no separate twin-refresh event (which previously read
    # a stale sibling selected_id and dropped the highlight) — the handlers keep both in lock-step.
    # result_view (+ its hidden twin and download link) swap instantly client-side; the slider
    # has no twin, so a second listener recolours its pores overlay server-side (cheap cache hit)
    # so the original↔pores comparison matches the working image.
    color_radio.change(None, None, None, js=SWAP_COLOUR)
    color_radio.change(recolor_slider, [manager_state] + inputs, slider)
    # Custom slider fullscreen: the native ImageSlider FullscreenButton is broken in this Gradio
    # build ("e.onclick is not a function"), so toggle the browser Fullscreen API on the slider
    # container instead. Plain output Images (result_view, mask, histogram) keep their working
    # native fullscreen.
    slider_fs_btn.click(None, None, None, js=(
        "() => { const el = document.querySelector('#pore_slider');"
        " if (!el) return;"
        " if (document.fullscreenElement) { document.exitFullscreen(); }"
        " else if (el.requestFullscreen) { el.requestFullscreen(); } }"))
    size_field.submit(do_retune, [manager_state] + run_inputs, outputs).then(
        None, None, None, js=REFRESH_WIPE)
    # "Pixel units" toggle: relabel the size field (px² ↔ <unit>², ImageJ-style) and re-run so
    # the new unit interpretation takes effect immediately. The Unit field only relabels (its
    # own value change re-analyses via the Update button / its handlers).
    def _relabel_size(pixel_units, unit):
        return gr.update(label=_size_filter_label(pixel_units, unit))

    pixel_units_cbx.change(_relabel_size, [pixel_units_cbx, unit_box], size_field).then(
        do_retune, [manager_state] + run_inputs, outputs).then(
        None, None, None, js=REFRESH_WIPE)
    unit_box.change(_relabel_size, [pixel_units_cbx, unit_box], size_field)
    # The K / Median sliders preview on release in two stages, no blocking spinner:
    #   1) preview_run repaints ONLY the overlay (~0.2s, no regionprops/Feret/table),
    #   2) .then(do_retune) fills in the measured table/histogram/numbers AND lays curated
    #      pins back (curation survives a re-tune — no _reset_manager, no control locking).
    # Releasing fires once, so paying the full measure in stage 2 is fine.
    for slider_ctrl in (median_slider, k_slider):
        slider_ctrl.release(preview_run, run_inputs, outputs, show_progress="hidden").then(
            do_retune, [manager_state] + run_inputs, outputs, show_progress="hidden").then(
            None, None, None, js=REFRESH_WIPE)
    # Switching the scale-bar detector re-measures the bar and rebuilds the table/histogram
    # (same full-segment path as the K slider). The cache key includes the mode, so the new
    # detector's bar_px is used rather than a stale cached one.
    scalebar_radio.change(do_retune, [manager_state] + run_inputs, outputs).then(
        None, None, None, js=REFRESH_WIPE)
    # The scale 'Update' beside Known Distance / Unit re-applies the scale + current edits to
    # the table, histogram and overlay (no edit-set change).
    scale_btn.click(do_rescale, [manager_state] + run_inputs, outputs)
    # Switching the Histogram type redraws ONLY the histogram from the current data
    # (same scale + edits), with the chosen fitted curve.
    hist_mode.change(update_hist,
                     [hist_mode, manager_state] + inputs + [multiplier] + axis_boxes
                     + [auto_y_cbx, x_label_box, y_label_box],
                     [hist, mult_note])
    update_btn.click(update_hist,
                     [hist_mode, manager_state] + inputs + [multiplier] + axis_boxes
                     + [auto_y_cbx, x_label_box, y_label_box],
                     [hist, mult_note])
    # Auto-fit Y greys out the manual Y boxes (they're ignored while it's on).
    auto_y_cbx.change(lambda on: [gr.update(interactive=not on)] * 3, auto_y_cbx,
                      [y_min_box, y_max_box, y_int_box])
    # 🗑 Delete the last-clicked pore; ↩ Undo the most recent brush edit (add OR erase). Both
    # rebuild immediately and re-anchor the canvas without wiping any in-progress paint. After a
    # delete the pore is gone, so clear the selection (→ Delete disables itself via
    # selected_id.change). The lock itself is driven by manager_state.change below.
    delete_btn.click(do_delete_sel, [selected_id, manager_state] + run_inputs, edit_outputs).then(
        lambda: None, None, selected_id).then(
        None, None, None, js=REFRESH_KEEP)
    undo_add_btn.click(do_undo_edit, [manager_state] + run_inputs, edit_outputs).then(
        None, None, None, js=REFRESH_KEEP)
    # Everything keyed off manager_state / selected_id, via Gradio's deep-hash .change (fires on
    # every real edit and every reset, even when the state dict is mutated in place):
    #   • Undo button live only when curation exists (_edit_enabled)
    #   • Delete button live only when a pore is selected (_selection_enabled)
    #   • Reset button shown only when curation exists — its sole purpose now (no control locking).
    manager_state.change(_edit_enabled, manager_state, undo_add_btn)
    manager_state.change(lambda s: gr.update(visible=manager.has_curation(s)),
                         manager_state, reset_edits_btn)
    selected_id.change(_selection_enabled, selected_id, delete_btn)
    # ↺ Reset edits & re-tune: discard all curation + selection, then re-run the clean segmentation.
    reset_edits_btn.click(_reset_edits_state, manager_state,
        [manager_state, selected_id]).then(
        run, run_inputs, outputs).then(None, None, None, js=REFRESH_WIPE)
    # The highlight effect is only ever drawn on the FIRST image (result_view). The result
    # image and the mask are both click targets for selecting a pore; the transparent tool
    # canvas (pointer-events:none in Select mode) lets those clicks through and shows the
    # result underneath, so a highlight needs no brush sync. selected_id is the Delete target.
    # pick/highlight resolve clicks on the EDITED result; sort_dropdown + multiplier let them
    # map a clicked row/pore through the same ordering/scaling the table is displayed in.
    sel_inputs = [manager_state] + inputs + [sort_dropdown, multiplier]
    # + footprint for the erase clip, + result_alt = the same pore highlighted in the other colour
    # so a colour toggle keeps the selection (rendered in the SAME handler → never one pick behind).
    sel_outputs = [result_view, status, jump, selected_id, sel_mask, result_alt]
    # Re-sorting re-renders ONLY the table (no re-segment); permanent numbers stay glued to their
    # pores, and the scroll signal is re-emitted so a selected pore stays highlighted at its new
    # position. The × multiplier (Update button / Enter) re-renders table + histogram likewise.
    sort_dropdown.change(do_sort, [sort_dropdown, selected_id, manager_state] + inputs + [multiplier],
                         [table, jump])
    mult_btn.click(do_remult, [selected_id, manager_state] + run_inputs, [table, hist, jump, mult_note])
    multiplier.submit(do_remult, [selected_id, manager_state] + run_inputs, [table, hist, jump, mult_note])
    # Selecting/inspecting a pore is a cheap cache-hit recompute (no re-segment); hide the
    # spinner so clicking a pore feels as smooth as the live slider preview — no flash of
    # "loading" just to highlight a pore and scroll to its row.
    table.select(highlight, sel_inputs, sel_outputs, show_progress="hidden")    # row → highlight + scroll target
    result_view.select(pick, sel_inputs, sel_outputs, show_progress="hidden")   # first-image click → highlight here
    mask_view.select(pick, sel_inputs, sel_outputs, show_progress="hidden")     # mask click → highlight on first image
    # Push the selected pore's footprint to the canvas as the erase clip region.
    sel_mask.change(None, sel_mask, None, js="(u) => window.brush && window.brush.setClip(u)")
    # Scroll the (virtualised) Results table to the clicked pore's row and tint it.
    jump.change(None, jump, None, js=SCROLL_JS)
    # CSV mirrors the table exactly: same active sort order and unit multiplier as on screen.
    export_btn.click(export_csv, inputs + [width_num, height_num, sort_dropdown, multiplier], export_btn)
    demo.load(None, None, None, js=TOOLS_JS)       # install the unified Select/Brush/Erase/Crop overlay
    demo.load(None, None, None, js=ENTER_COMMIT_JS)      # Enter in a slider number box applies the value
    # Upload-first: nothing is segmented on load. The image, scale (auto), table and
    # histogram only appear once the user uploads — the upload handler runs + calibrates.


def build():
    with gr.Blocks(title="Pore PSD") as demo:
        build_into(demo)
    return demo


def main():
    global DEV
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--dev", action="store_true", help="show per-operation stage toggles + figure export")
    arg_parser.add_argument("--port", type=int, default=7861)
    args = arg_parser.parse_args()
    DEV = DEV or args.dev
    # allowed_paths: the CSV export writes to the OS temp dir (tempfile.mkstemp);
    # Gradio 5/6 refuses to serve files outside its own temp/cache or an explicit
    # allow-list (returns 403), so the download button silently fails without this.
    build().launch(server_name="127.0.0.1", server_port=args.port, show_error=True,
                   css=CALIB_CSS, allowed_paths=[tempfile.gettempdir()])


if __name__ == "__main__":
    main()
