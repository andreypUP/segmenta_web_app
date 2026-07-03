"""The ⓘ guide tab content for the Segmenta studio.

A detailed, feature-by-feature reference for both tabs, illustrated with annotated screenshots
(numbered markers ①②③… drawn by docs/guide/annotate.py; the legends below MUST match that order).
Screenshots are base64-inlined at import time so the guide is self-contained — no static-file
serving or allowed_paths config, and it renders the same in the studio or a standalone app.
"""
import base64
import os

GUIDE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "guide")


def _img(name, alt, max_w=680):
    """A committed guide PNG as an inline <img> (base64 data-URI). Missing file → a visible note
    rather than a broken image, so the guide still renders if a screenshot wasn't regenerated."""
    path = os.path.join(GUIDE_DIR, name + ".png")
    try:
        with open(path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode()
    except OSError:
        return f"\n> _(screenshot `{name}.png` not found — run `software/docs/guide/annotate.py`)_\n"
    return (f'\n<img src="data:image/png;base64,{b64}" alt="{alt}" '
            f'style="max-width:{max_w}px;width:100%;border:1px solid #d0d7de;'
            f'border-radius:8px;margin:6px 0" />\n')


# Each section: prose + annotated screenshot + a numbered legend that matches the badges.
_PORES = f"""
## ⬤ Pores tab — pore size distribution (×50 SEM)

Detects pores with a classical computer-vision pipeline (no AI): median blur → local-contrast
threshold → fill holes → connected-component labelling, with a size filter and edge exclusion.
Everything is tunable, and you can correct the result by hand.

### The working image & its tools
{_img("pores_workspace", "Pores working image and toolbar")}
1. **▣ Select** — click a pore to highlight it (it lights up bright, the rest fade) and read its row.
2. **🖌 Brush** — paint a pore the detector missed. Painting over an existing pore *extends/merges* it.
3. **🩹 Erase** — carve a pore's edge or split one in two. The cyan preview shows what will be removed.
4. **⛶ Crop** — drag a box to analyse only that region (the table, histogram and porosity then describe just the crop).
5. **⤢ Full frame** — clear the crop and go back to the whole image.
6–7. **↩ Undo / ↪ Redo** — step through your in-canvas brush/erase strokes *before* you commit them.
8. **✕ Clear** — wipe all pending (uncommitted) paint.
9. **Working image** — click / brush / drag here. **Scroll** to zoom, **middle-drag** or **Space-drag** to pan, **double-click** or **0** to reset zoom. Brush size: the **[** and **]** keys.
10. **✓ Apply edits** — commit the painted add + erase layers into the measured result.
11. **🗑 Delete selected pore** — remove the pore you clicked (enabled only once a pore is selected).
12. **↩ Undo last edit** — drop the most recent committed add/erase (enabled only once an edit exists).
13. **Limit erase to the selected pore** — tick so an Erase stroke only carves inside the highlighted pore (refine one without nicking neighbours).

> The **More views** accordion (under the image) holds the **original ↔ pores** comparison slider and the **pore mask** (black = pore) — both are also click targets for selecting a pore.

### Input & processing
{_img("pores_settings", "Pores input and processing controls")}
1. **Upload an SEM image** — drag-drop or click. A scale dialog then asks for the bar's Known Distance + Unit (or Skip to use the auto-measured bar).
2–3. **Image width / height (px)** — auto-filled from the file; recorded in the CSV header.
4. **Segment & Measure** — run detection on the uploaded image.
5. **Manual mode** — turn *all* auto-detection OFF and brush every pore by hand (scale calibration stays on).
6. **Median blur** — smooth texture speckle before thresholding.
7. **Smoothing window (px)** — the blur kernel; larger = more smoothing (odd values).
8. **Pore detection level (K)** — the single main knob. ◀ left = more & smaller pores (higher porosity); right = fewer, only clear pores ▶.
9. **Pore size filter (µm²)** — min–max area. Raise the minimum to drop specks; default keeps essentially everything.
10. **Pixel units** — measure in raw px² instead of calibrated units (relabels the size filter).
11. **Pore colour** — **red** (all one colour) or **random** (a distinct colour per pore). Purely a display choice — never re-detects.
12. **Pipeline stages** — toggle **Thresholding**, **Fill holes**, **Exclude on edges**, and **Exclude Edges (Enhanced)** on/off. *Exclude on edges* (off by default) drops pores touching the image frame from the table and histogram — ImageJ-style — while still counting them toward porosity. *Exclude Edges (Enhanced)* (off by default) goes further: it detects the textured specimen region, confines the analysis to it, drops pores sitting on that region's boundary, and reports region-of-interest porosity.

### Scale & units
{_img("pores_scale", "Pores scale and units")}
1. **Scale bar** — which bar detector to use: **Zeolite** (white bar inside the microscope's black banner) or **Other material** (white bar sitting on the image).
2–3. **Known Distance / Unit** — the scale bar's real length and unit. The bar's *pixel* length is auto-measured; press **Update** to re-calibrate (scale = Known Distance ÷ measured pixels). The line below reads back the resolved `pixels/unit`.

### Results, histogram & export
{_img("pores_results", "Pores results table and export")}
1. **Sort table by** — # (detection order), Area largest-first, or Area smallest-first. Re-sorting never renumbers a pore.
2. **× multiplier** — scale every measurement by a factor (e.g. 1000); press **Update**.
3. **Results table** — one row per pore. **Click a row** to highlight that pore in the image (and vice-versa).
4. **Histogram type** — plain histogram, **+ Gaussian** fit, or **+ skew-normal** fit.
5. **Export PSD CSV** — download the full per-pore measurements (all pores, full Feret).

**The pore size distribution histogram** (counts of equivalent diameter, with the optional fitted curve):
{_img("pores_histogram", "Pore size distribution histogram", max_w=560)}
Open **Axis settings** to set X/Y min·max·interval, toggle **Auto-fit Y to data**, and edit the axis labels, then press **Update**.

### Per-pore measurements (the table columns)
- **#** — the pore's *permanent* detection number, kept stable through edits and re-sorts.
- **Area** — pore area (calibrated unit², or px²).
- **Diameter** — *equivalent circular diameter* d = 2·√(A/π); this is the value the PSD histogram uses.
- **Feret** — maximum caliper (longest distance across the pore).
- **FeretX / FeretY** — the start coordinate of that Feret span.
- **FeretAngle** — its angle (degrees).
- **MinFeret** — minimum caliper (narrowest width).

Clicking a pore also prints a one-line summary (**# · Area · Diameter · Feret · MinFeret**) just above the table.

### How editing protects your work
Once you make any manual edit (brush / erase / delete), only the **Pore detection level (K)** and
**Median blur** controls freeze — re-running those would change the detection underneath your
edits. The other re-detecting controls (size filter, pipeline stages, Manual mode, Pixel units,
Scale bar) stay usable, but changing one pops a **"Discard your manual edits?"** confirm:
**Keep my edits** leaves everything as is; **Discard & re-detect** applies the change and clears
your edits. **↺ Reset edits & re-tune** (appears while editing) is the deliberate way to clear
edits and unlock K + Median blur again.
"""

_PARTICLES = f"""
## ⬤ Particles tab — particle size distribution (×2000 SEM)

Detects particles with **SAM2** (Segment Anything 2) rather than thresholding — better for
densely packed grains. You can refine the result with point prompts or by hand.

### The working image & its tools
{_img("particles_workspace", "Particles working image and tools")}
1. **Upload an SEM image** (×2000, with its scale bar). A scale dialog asks for the bar length + unit.
2. **Tool** — **Select** (inspect a particle) · **Add / Remove** (SAM2 *point prompts* — click to add or remove a particle) · **Brush / Erase** (paint a particle / carve one by hand) · **Crop** (drag a box → re-runs SAM2 on just that region).
3. **⤢ Full frame** — clear the crop.
4–6. **↩ Undo / ↪ Redo / ✕ Clear** — step through or wipe pending paint / prompts.
7. **Segmentation image** — the SAM2 result (one colour per particle); click it according to the active tool.
8. **✓ Add brushed particle** — commit a hand-painted particle.
9. **🩹 Apply erase** — commit a hand-painted erase (shrink or split a particle).

### Input, processing & scale
{_img("particles_settings", "Particles processing and scale controls")}
1. **Size (pixel²) — min-max** — the area filter (drop specks / huge blobs).
2. **Manual mode** — auto-detection OFF; brush every particle yourself.
3–4. **Known Distance / Unit** — the scale bar's real length + unit.
5. **Segment & Measure** — run SAM2 over the image (this is the heavy compute step).
6. **Calibration readout** — the resolved scale (e.g. `pixels/µm`) plus the measured bar length.

### Results, histogram & export
{_img("particles_results", "Particles results, histogram and export")}
1. **Sort table by** — # / Area, like the Pores tab.
2. **Per-particle measurements** — one row per particle; **click a row** to highlight it.
3. **🗑 Delete selected** — remove the highlighted particle.
4. **↩ Undo** — drop the most recent edit.
5. **Histogram type** — plain / + Gaussian / + skew-normal, with the **particle size distribution** histogram shown directly below it.
6. **× multiplier** — scale every measurement (press **Update**).
7. **⬇ Download CSV** — the full per-particle measurements.

**Per-particle measurements** mirror the Pores tab: **#**, **Area**, **Diameter** (equivalent
circular diameter, the PSD measure), **Feret**, **FeretX/Y**, **FeretAngle**, **MinFeret**.
The **Axis settings** accordion shapes the histogram exactly as in the Pores tab.
"""

GUIDE_MD = f"""
# ⓘ How to use Segmenta

Segmenta measures **pore** size distribution (×50 SEM) and **particle** size distribution
(×2000 SEM) from a micrograph. The two tabs share the same shape — **Upload → set scale →
Segment & Measure → review the table + histogram → correct by hand → Export CSV** — but use
different detectors (classical CV for pores, SAM2 for particles). This page documents every
control in each tab; jump to a section:

- [Pores tab](#pores-tab-pore-size-distribution-50-sem): working image & tools · input & processing · scale & units · results, histogram & export · per-pore measurements · how editing protects your work
- [Particles tab](#particles-tab-particle-size-distribution-2000-sem): working image & tools · input, processing & scale · results, histogram & export

> The numbered markers ①②③… in each screenshot correspond to the numbered list beneath it.
{_PORES}
{_PARTICLES}
"""
