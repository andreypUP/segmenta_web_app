"""Shared Gradio theme for the Segmenta studio.

CALIB_CSS is the one frontend asset genuinely shared across both tabs
(the studio injects it app-wide; the pore tab also uses it standalone).
Moved verbatim out of pore/app.py — no behavior change.
"""

CALIB_CSS = """
:root { --tool-accent: #2563eb; --tool-accent-hover: #1d4ed8; }   /* the Select-tool blue, shared */
.bridge { display: none !important; }
/* Tool toggle (Select / Brush / Erase / Crop): bluish outline when inactive, solid blue
   when active so the selected tool still reads. */
.tool-btn { padding: 5px 12px; border: 1px solid var(--tool-accent); border-radius: 7px;
  background: var(--background-fill-secondary); color: var(--tool-accent); cursor: pointer;
  font-weight: 600; }
.tool-btn.tool-on { background: var(--tool-accent); color: #fff; border-color: var(--tool-accent); }
/* Toolbar utility buttons (Full frame / Undo / Redo / Clear): solid blue. */
.tbar-btn { background: var(--tool-accent); color: #fff; border: 1px solid var(--tool-accent);
  border-radius: 7px; cursor: pointer; }
/* All Gradio buttons (ROI actions, Update, scale, export) → the same blue, via the theme
   variables. Sliders match too: Gradio's filled track reads --slider-color, the native
   brush-size range reads accent-color. */
.gradio-container {
  --slider-color: var(--tool-accent);
  --button-primary-background-fill: var(--tool-accent);
  --button-primary-background-fill-hover: var(--tool-accent-hover);
  --button-primary-text-color: #fff;
  --button-secondary-background-fill: var(--tool-accent);
  --button-secondary-background-fill-hover: var(--tool-accent-hover);
  --button-secondary-text-color: #fff;
  /* checkboxes + radios use the accent, not the button fills — point them at the blue too */
  --color-accent: var(--tool-accent);
  --checkbox-background-color-selected: var(--tool-accent);
  --checkbox-border-color-selected: var(--tool-accent);
}
input[type="range"] { accent-color: var(--tool-accent); }
/* The scale Update button sits in a row with two labelled inputs; bottom-align it so it
   lines up with the input boxes (which sit under their labels) rather than the labels. */
#scale_update_btn { align-self: flex-end; }
/* Card panels grouping a section (ROI Manager, Input, Results). */
.panel { border: 1px solid var(--border-color-primary, #d0d7de); border-radius: 10px;
  padding: 6px 12px 10px; }
.panel h3 { margin-top: 4px; }
#app-intro { opacity: .8; margin-top: -6px; }
/* Hidden twin of the result image holding the OTHER pore colour, kept decoded for an instant
   colour swap. Visually-hidden (not display:none) so the browser always loads/decodes it. */
#result_alt { position: absolute !important; width: 1px; height: 1px; opacity: 0;
  pointer-events: none; overflow: hidden; z-index: -1; }
/* First image (#result_view): the transparent tools-canvas (z-index:5) overlays Gradio's
   image toolbar and, in Brush/Erase/Crop (pointer-events:auto), swallows clicks on the
   fullscreen/download buttons (aria-label "full-screen"). Lift the toolbar above the canvas
   so it stays clickable in every tool. (Wheel-zoom clipping is set on the image's parent in
   JS — bindZoom.) */
#result_view .icon-button-wrapper, #result_view .icon-button,
#result_view button[aria-label*="full" i],
#result_view button[aria-label*="download" i] { z-index: 6 !important; }
/* Per-upload known-scale dialog: a centered modal toggled by Gradio `visible`. It's a
   gr.Column (single DOM element, hides cleanly), so position:fixed works here; the huge
   box-shadow spread is the dimming backdrop (no separate element needed). */
.scale-card { position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%);
  z-index: 1001; width: min(440px, 92vw); max-height: 90vh; overflow: auto;
  border: 1px solid var(--border-color-primary, #d0d7de); border-radius: 12px;
  padding: 14px 20px 18px; background: var(--background-fill-primary, #fff);
  box-shadow: 0 0 0 100vmax rgba(0,0,0,0.5), 0 16px 50px rgba(0,0,0,0.4); }
.scale-card h3 { margin-top: 6px; }
"""
