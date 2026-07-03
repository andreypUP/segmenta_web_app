#!/usr/bin/env python3
"""Draw numbered callout markers on the guide screenshots.

Inputs (committed under _raw/): full-page PNGs of the Pores and Particles tabs at CSS-pixel
resolution (Playwright `scale: 'css'`, so 1 px == 1 CSS px == 1 bbox unit), plus a directly
rendered pore-size histogram. TARGETS holds each control's absolute-page bounding box (captured
live via element.getBoundingClientRect()); FIGURES slices those into per-panel crops and lists,
in order, which controls get badge ①②③… The legends that explain each number live in
software/guide.py and MUST stay in the same order as the lists here.

Re-run after a UI change: re-capture _raw/*.png + refresh TARGETS, then `python annotate.py`.
Outputs the annotated PNGs next to this file (one per figure), which guide.py base64-inlines.
"""
import os
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "_raw")

# Absolute-page bounding boxes (CSS px) of each control, captured from the running studio.
TARGETS = {
    "pores": {
        "tool_select": (132, 162, 85, 34), "tool_brush": (221, 162, 85, 34),
        "tool_erase": (311, 162, 83, 34), "tool_crop": (397, 162, 75, 38),
        "full_frame": (479, 162, 103, 34), "brush_undo": (132, 206, 78, 34),
        "brush_redo": (216, 206, 76, 34), "clear": (299, 206, 73, 34),
        "result_view": (120, 364, 566, 425), "apply_edits": (120, 805, 178, 40),
        "delete_pore": (314, 805, 178, 64), "undo_last": (508, 805, 178, 40),
        "limit_erase": (121, 886, 564, 62), "upload": (728, 190, 326, 140),
        "width": (740, 341, 138, 69), "height": (904, 341, 138, 69),
        "segment": (728, 445, 326, 40), "manual": (716, 562, 350, 99),
        "median_blur": (716, 661, 350, 40), "smoothing": (716, 701, 350, 106),
        "k_level": (716, 806, 350, 106), "size_filter": (716, 912, 350, 104),
        "pixel_units": (716, 1017, 350, 40), "pore_colour": (716, 1056, 350, 83),
        "stages": (716, 1139, 350, 126), "scalebar": (716, 1332, 350, 116),
        "known": (728, 1477, 151, 69), "unit": (891, 1466, 175, 89),
        "sort": (728, 1763, 326, 88), "multiplier": (740, 1862, 106, 69),
        "table": (728, 1983, 326, 534), "hist_type": (728, 2518, 326, 169),
        "export": (728, 2741, 326, 40),
    },
    "particles": {
        "upload": (120, 181, 566, 300), "tool": (133, 555, 540, 78),
        "full_frame": (132, 672, 103, 34), "undo_tb": (256, 672, 78, 34),
        "redo_tb": (341, 672, 76, 34), "clear": (423, 672, 73, 34),
        "seg_img": (120, 820, 566, 454), "add_brushed": (120, 1290, 566, 40),
        "apply_erase": (120, 1346, 566, 40), "size_filter": (728, 220, 326, 88),
        "manual": (728, 309, 326, 59), "known": (728, 456, 151, 69),
        "unit": (891, 446, 175, 89), "segment": (702, 563, 378, 40),
        "calib": (728, 633, 326, 23), "sort": (728, 749, 326, 88),
        "table": (728, 837, 326, 534), "delete": (728, 1372, 162, 40),
        "undo_res": (896, 1372, 158, 40), "hist_type": (728, 1413, 326, 169),
        "multiplier": (740, 1844, 106, 69), "csv": (728, 1924, 326, 40),
    },
}

# figure name -> (raw image, crop (x0,y0,x1,y1), [control names in badge order])
FIGURES = {
    "pores_workspace": ("pores.png", (108, 150, 700, 962), [
        "tool_select", "tool_brush", "tool_erase", "tool_crop", "full_frame",
        "brush_undo", "brush_redo", "clear", "result_view", "apply_edits",
        "delete_pore", "undo_last", "limit_erase"]),
    "pores_settings": ("pores.png", (706, 178, 1076, 1272), [
        "upload", "width", "height", "segment", "manual", "median_blur", "smoothing",
        "k_level", "size_filter", "pixel_units", "pore_colour", "stages"]),
    "pores_scale": ("pores.png", (706, 1322, 1076, 1560), ["scalebar", "known", "unit"]),
    "pores_results": ("pores.png", (706, 1740, 1076, 2790), [
        "sort", "multiplier", "table", "hist_type", "export"]),
    "pores_histogram": ("pores_hist.png", None, []),
    "particles_workspace": ("particles.png", (108, 165, 700, 1400), [
        "upload", "tool", "full_frame", "undo_tb", "redo_tb", "clear", "seg_img",
        "add_brushed", "apply_erase"]),
    "particles_settings": ("particles.png", (706, 205, 1076, 660), [
        "size_filter", "manual", "known", "unit", "segment", "calib"]),
    "particles_results": ("particles.png", (706, 735, 1076, 1980), [
        "sort", "table", "delete", "undo_res", "hist_type", "multiplier", "csv"]),
}

R = 14                       # badge radius
BADGE = (220, 20, 60)        # crimson
WIDE = 200                   # controls at least this wide get the badge on the top-right


def _font(size):
    for p in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/Library/Fonts/Arial Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _tab_of(raw):
    return "pores" if raw.startswith("pores") else "particles"


def annotate():
    font = _font(18)
    for name, (raw, crop, order) in FIGURES.items():
        img = Image.open(os.path.join(RAW, raw)).convert("RGB")
        if crop:
            img = img.crop(crop)
        d = ImageDraw.Draw(img)
        ox, oy = (crop[0], crop[1]) if crop else (0, 0)
        tgt = TARGETS.get(_tab_of(raw), {})
        for i, key in enumerate(order, 1):
            x, y, w, h = tgt[key]
            cx = (x + w - R - 4) if w >= WIDE else (x + R + 4)   # wide → right, narrow → left
            cy = y + R + 4
            cx -= ox; cy -= oy
            d.ellipse((cx - R, cy - R, cx + R, cy + R), fill=BADGE, outline=(255, 255, 255), width=2)
            s = str(i)
            tb = d.textbbox((0, 0), s, font=font)
            d.text((cx - (tb[2] - tb[0]) / 2, cy - (tb[3] - tb[1]) / 2 - tb[1]), s,
                   fill=(255, 255, 255), font=font)
        out = os.path.join(HERE, name + ".png")
        img.save(out)
        print("wrote", os.path.relpath(out, HERE), img.size)


if __name__ == "__main__":
    annotate()
