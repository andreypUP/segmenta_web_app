"""Render the median-blur worked-example slide visual: a noisy 3x3 neighbourhood →
the 9 values sorted → the median replaces the centre pixel (vs the mean, which the
speck corrupts). One PNG to drop next to the before/after zoom in the presentation."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

VALS = [[50, 52, 48], [51, 255, 50], [47, 50, 51]]
SORTED = [47, 48, 50, 50, 50, 51, 51, 52, 255]
MEDIAN = 50


def draw_grid(ax, vals, hl, hl_color, title):
    ax.set_xlim(0, 3); ax.set_ylim(0, 3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=15, pad=12)
    for r in range(3):
        for c in range(3):
            face = hl_color if (r, c) == hl else "white"
            ax.add_patch(Rectangle((c, 2 - r), 1, 1, facecolor=face,
                                   edgecolor="black", lw=1.6))
            ax.text(c + 0.5, 2 - r + 0.5, str(vals[r][c]), ha="center", va="center",
                    fontsize=17, fontweight="bold")


fig = plt.figure(figsize=(13, 4.6))
grid_spec = fig.add_gridspec(1, 3, width_ratios=[1, 1.5, 1])

# 1. noisy input — the fake 255 speck in red
ax_input = fig.add_subplot(grid_spec[0])
draw_grid(ax_input, VALS, (1, 1), "#ff6b6b", "Noisy input (3×3)\nspeck = 255")

# 2. sort the 9 values, take the middle
ax_sort = fig.add_subplot(grid_spec[1]); ax_sort.axis("off")
ax_sort.set_xlim(0, 9); ax_sort.set_ylim(0, 3)
ax_sort.set_title("Sort the 9 values → keep the middle", fontsize=15, pad=12)
mid = len(SORTED) // 2
for i, value in enumerate(SORTED):
    face = "#8ce99a" if i == mid else ("#ffd6d6" if value == 255 else "white")
    ax_sort.add_patch(Rectangle((i, 1.4), 1, 1, facecolor=face, edgecolor="black", lw=1.4))
    ax_sort.text(i + 0.5, 1.9, str(value), ha="center", va="center", fontsize=13, fontweight="bold")
ax_sort.text(mid + 0.5, 1.15, "▲", ha="center", va="top", fontsize=14)
ax_sort.text(mid + 0.5, 0.7, "median = 50  ✓", ha="center", va="center",
         fontsize=14, color="#2b8a3e", fontweight="bold")
ax_sort.text(4.5, 0.15, "mean = 73  ✗  (the 255 speck drags the average up)",
         ha="center", va="center", fontsize=12, color="#c92a2a")

# 3. output pixel — centre replaced by the median, in green
ax_output = fig.add_subplot(grid_spec[2])
output_grid = [row[:] for row in VALS]; output_grid[1][1] = MEDIAN
draw_grid(ax_output, output_grid, (1, 1), "#8ce99a", "Output pixel\ncentre → 50")

fig.suptitle("Median blur: each pixel ← middle value of its 3×3 neighbourhood",
             fontsize=17, fontweight="bold", y=1.02)
fig.tight_layout()
out_dir = os.path.join(os.path.dirname(__file__), "out", "steps")
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "median_explainer.png")
fig.savefig(path, dpi=150, bbox_inches="tight")
print("Wrote " + path)
