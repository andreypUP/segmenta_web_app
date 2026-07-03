"""Step-by-step 'how labelling works' slide: watch one blob get numbered as the
label spreads from cell to touching cell (flood fill), then the next blob gets the
next number. Four frames, left to right."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# codes: 0 = background, -1 = pore not yet numbered (grey), 1/2 = numbered pore
G = -1
FRAMES = [
    ([[0, 1, G, 0, 0],
      [0, G, G, 0, 0],
      [0, 0, 0, 0, 0],
      [0, 0, G, G, 0],
      [0, 0, 0, G, 0]], "1 · pick a pore cell → call it 1"),
    ([[0, 1, 1, 0, 0],
      [0, 1, G, 0, 0],
      [0, 0, 0, 0, 0],
      [0, 0, G, G, 0],
      [0, 0, 0, G, 0]], "2 · spread to touching cells"),
    ([[0, 1, 1, 0, 0],
      [0, 1, 1, 0, 0],
      [0, 0, 0, 0, 0],
      [0, 0, G, G, 0],
      [0, 0, 0, G, 0]], "3 · blob 1 complete"),
    ([[0, 1, 1, 0, 0],
      [0, 1, 1, 0, 0],
      [0, 0, 0, 0, 0],
      [0, 0, 2, 2, 0],
      [0, 0, 0, 2, 0]], "4 · next blob → call it 2"),
]
COL = {0: "white", -1: "#ced4da", 1: "#1c7ed6", 2: "#f76707"}


def draw(ax, grid, title):
    grid = np.array(grid)
    height, width = grid.shape
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=12.5, pad=8)
    for r in range(height):
        for c in range(width):
            value = grid[r][c]
            ax.add_patch(Rectangle((c, height - 1 - r), 1, 1, facecolor=COL[value],
                                   edgecolor="#adb5bd", lw=1.2))
            if value > 0:
                ax.text(c + 0.5, height - 1 - r + 0.5, str(value), ha="center", va="center",
                        fontsize=15, fontweight="bold", color="white")


fig, axes = plt.subplots(1, 4, figsize=(15, 5.0))
for ax, (grid, title) in zip(axes, FRAMES):
    draw(ax, grid, title)
fig.suptitle("How labelling works: a number spreads to every touching pore cell (one 'island' = one pore)",
             fontsize=14, fontweight="bold", y=0.98)
fig.text(0.5, 0.04,
         "Grey = pore not numbered yet.  The number floods outward to touching cells until it can't spread — "
         "that whole island is one pore.  Then the next island gets the next number.",
         ha="center", fontsize=11)
fig.tight_layout(rect=[0, 0.07, 1, 0.90])

out_dir = os.path.join(os.path.dirname(__file__), "out", "steps")
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "labelling_flood.png")
fig.savefig(path, dpi=150)
print("Wrote " + path)
