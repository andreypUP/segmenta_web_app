"""Slide visual for AREA: a pore's area is simply the COUNT of pixels it covers,
converted to µm² with the scale. (Same pore as pore_size_calc.py, so the slides
share one example.)"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

N = 15
UM_PER_PX = 1.0

yy, xx = np.mgrid[0:N, 0:N]
angle = np.arctan2(yy - 7.0, xx - 7.0)
radius = np.hypot(xx - 7.0, yy - 7.0)
mask = radius <= 5 + 1.2 * np.sin(3 * angle) + 0.9 * np.cos(5 * angle)
area_px = int(mask.sum())
area_um2 = area_px * UM_PER_PX ** 2

fig, (ax_grid, ax_text) = plt.subplots(1, 2, figsize=(12.5, 6.2))

ax_grid.set_xlim(0, N); ax_grid.set_ylim(0, N); ax_grid.set_aspect("equal"); ax_grid.axis("off")
for r in range(N):
    for c in range(N):
        ax_grid.add_patch(Rectangle((c, N - 1 - r), 1, 1,
                               facecolor="#e03131" if mask[r, c] else "white",
                               edgecolor="#dee2e6", lw=0.8))
ax_grid.set_title(f"Count the red pixels  =  {area_px} px²", fontsize=14)

ax_text.axis("off"); ax_text.set_xlim(0, 1); ax_text.set_ylim(0, 1)
rows = [
    ("Area = number of pixels the pore covers", ""),
    ("", f"= {area_px} px²"),
    ("Convert with the scale  (1 px = 1 µm here):", ""),
    ("area = pixels × scale²", f"= {area_px} × {UM_PER_PX:g}²"),
    ("", f"= {area_um2:g} µm²"),
]
y = 0.82
for label, val in rows:
    if label:
        label_fontsize = 13 if not val else 12.5
        ax_text.text(0.5, y, label, ha="center", va="center", fontsize=label_fontsize)
    if val:
        ax_text.text(0.5, y - (0.05 if label else 0.0), val, ha="center", va="center",
                fontsize=15, fontweight="bold", color="#1c3d5a")
    y -= 0.15
ax_text.set_title("Area", fontsize=14)

fig.suptitle("Measuring AREA: just count the pore's pixels (× scale²)",
             fontsize=17, fontweight="bold", y=0.99)
fig.text(0.5, 0.02, "This is exactly how ImageJ measures Area — pixel count times the pixel size squared.",
         ha="center", fontsize=11)
fig.tight_layout(rect=[0, 0.05, 1, 0.93])

out_dir = os.path.join(os.path.dirname(__file__), "out", "steps")
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "area_example.png")
fig.savefig(path, dpi=150)
print(f"Wrote {path}  (area={area_px} px²)")
