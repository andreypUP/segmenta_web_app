"""A worked-example slide for fill-holes: a pore whose floor has bright specks
(holes) becomes one solid object, while real background (touching the edge) is left
alone. Shows what 'enclosed hole' vs 'outside background' means, no jargon."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

# 0 = background/matrix (touches edge), 1 = pore, 2 = enclosed hole (bright speck inside)
BEFORE = np.array([
    [0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 0],
    [0, 1, 2, 1, 2, 1, 0],
    [0, 1, 1, 2, 1, 1, 0],
    [0, 1, 2, 1, 2, 1, 0],
    [0, 1, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0],
])
AFTER = np.where(BEFORE == 2, 1, BEFORE)        # holes (2) become pore (1)

COL = {0: "white", 1: "#e03131", 2: "#ffe066"}   # bg=white, pore=red, hole=yellow


def draw(ax, grid, title):
    height, width = grid.shape
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=15, pad=10)
    for r in range(height):
        for c in range(width):
            ax.add_patch(Rectangle((c, height - 1 - r), 1, 1, facecolor=COL[grid[r][c]],
                                   edgecolor="#adb5bd", lw=1.2))


fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(12, 6.4))
draw(ax_before, BEFORE, "Before — pore with specks on its floor")
draw(ax_after, AFTER, "After — one solid pore")

legend = [Patch(facecolor="#e03131", edgecolor="#adb5bd", label="pore"),
          Patch(facecolor="#ffe066", edgecolor="#adb5bd", label="hole (bright speck, enclosed)"),
          Patch(facecolor="white", edgecolor="#adb5bd", label="background / matrix (touches edge)")]
fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=11, frameon=False)
fig.suptitle("Fill holes: background trapped INSIDE a pore is filled in; "
             "background touching the edge is left alone",
             fontsize=15, fontweight="bold", y=0.99)
fig.text(0.5, 0.10,
         "The yellow specks are surrounded on all sides by pore → 'holes' → filled. "
         "The white border background can reach the edge → real matrix → untouched.",
         ha="center", fontsize=11)
fig.tight_layout(rect=[0, 0.14, 1, 0.95])

out_dir = os.path.join(os.path.dirname(__file__), "out", "steps")
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "fillholes_example.png")
fig.savefig(path, dpi=150)
print("Wrote " + path)
