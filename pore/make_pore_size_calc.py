"""Detailed 'how we size an irregular pore' slide: take a pixelated pore, COUNT its
pixels (= area), convert to µm², then compute the equivalent diameter and draw the
equal-area circle over it. Every number on the slide is computed from the shape."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

N = 15
UM_PER_PX = 1.0                                   # x50 SEM scale (≈1 µm/px)

# a wobbly, irregular pore on a pixel grid
yy, xx = np.mgrid[0:N, 0:N]
center_x = center_y = 7.0
angle = np.arctan2(yy - center_y, xx - center_x)
radius = np.hypot(xx - center_x, yy - center_y)
radius_profile = 5 + 1.2 * np.sin(3 * angle) + 0.9 * np.cos(5 * angle)
mask = radius <= radius_profile

area_px = int(mask.sum())
area_um2 = area_px * UM_PER_PX ** 2
radius_eq = np.sqrt(area_um2 / np.pi)
diameter_eq = 2 * radius_eq
mask_rows, mask_cols = np.where(mask)
centroid_y, centroid_x = mask_rows.mean(), mask_cols.mean()


def cell_ll(r, c):
    return (c, N - 1 - r)                          # lower-left corner of a cell


def grid(ax, faint=False):
    ax.set_xlim(0, N); ax.set_ylim(0, N); ax.set_aspect("equal"); ax.axis("off")
    fill_color = "#ffd0d0" if faint else "#e03131"
    for r in range(N):
        for c in range(N):
            x, y = cell_ll(r, c)
            face = fill_color if mask[r, c] else "white"
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=face,
                                   edgecolor="#dee2e6", lw=0.8))


fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2))

# Panel 1 — count the pixels
grid(axes[0])
axes[0].set_title(f"1 · Count the pore's pixels\narea = {area_px} px²", fontsize=14)

# Panel 2 — the arithmetic
ax = axes[1]; ax.axis("off")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
lines = [
    ("Area  (count pixels)", f"= {area_px} px²"),
    ("Scale", f"= {UM_PER_PX:g} µm/px"),
    ("Area in µm²  = px² × scale²", f"= {area_px} × {UM_PER_PX:g}² = {area_um2:g} µm²"),
    ("Equal-area circle radius  r = √(A/π)", f"= √({area_um2:g}/π) = {radius_eq:.2f} µm"),
    ("Pore size  d = 2·√(A/π)", f"= 2 × {radius_eq:.2f} = {diameter_eq:.1f} µm"),
]
y = 0.86
for label, val in lines:
    ax.text(0.5, y, label, ha="center", va="center", fontsize=12.5)
    ax.text(0.5, y - 0.055, val, ha="center", va="center", fontsize=13.5,
            fontweight="bold", color="#1c3d5a")
    y -= 0.17
ax.set_title("2 · Turn area into a size", fontsize=14)

# Panel 3 — the equal-area circle over the same pore
grid(axes[2], faint=True)
circle_center = (centroid_x + 0.5, N - 1 - centroid_y + 0.5)
axes[2].add_patch(Circle(circle_center, radius_eq, fill=False, edgecolor="#1971c2", lw=3))
axes[2].add_patch(FancyArrowPatch((circle_center[0] - radius_eq, circle_center[1]), (circle_center[0] + radius_eq, circle_center[1]),
                                  arrowstyle="<->", mutation_scale=16, color="#1971c2", lw=2))
axes[2].text(circle_center[0], circle_center[1] + 0.4, f"d ≈ {diameter_eq:.1f} µm", ha="center", va="bottom",
             fontsize=13, fontweight="bold", color="#1971c2")
axes[2].set_title("3 · Circle with the SAME area\n(its diameter = pore size)", fontsize=14)

fig.suptitle("Sizing an irregular pore: count pixels → area → equivalent diameter",
             fontsize=17, fontweight="bold", y=1.0)
fig.text(0.5, 0.015,
         "The pore's area is just its pixel count. We report the diameter of the circle with that "
         "same area as the pore's size — one number per pore for the distribution.",
         ha="center", fontsize=11)
fig.tight_layout(rect=[0, 0.05, 1, 0.93])

out_dir = os.path.join(os.path.dirname(__file__), "out", "steps")
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "pore_size_calc.png")
fig.savefig(path, dpi=150)
print(f"Wrote {path}  (area={area_px} px², d_eq={diameter_eq:.2f} µm)")
