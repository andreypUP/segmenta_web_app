"""Worked-example slide for connected-component labelling: a binary pore mask (just
pore / not-pore) becomes separate NUMBERED objects, one per connected blob — so each
pore can be counted and measured. Touching pixels share a number (the merge caveat)."""
import os
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# 1 = pore, 0 = background
MASK = np.array([
    [0, 1, 1, 0, 0, 0, 1],
    [0, 1, 1, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 1, 1, 0, 0],
    [1, 0, 0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 0],
])
labels, label_count = ndi.label(MASK, np.ones((3, 3), int))   # 8-connectivity, matching ImageJ Analyze Particles
CMAP = plt.get_cmap("tab10")


def draw(ax, grid, title, colored):
    height, width = grid.shape
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=15, pad=10)
    for r in range(height):
        for c in range(width):
            value = grid[r][c]
            if value == 0:
                face = "white"
            elif colored:
                face = CMAP((value - 1) % 10)
            else:
                face = "#495057"                # all pore = one grey (binary)
            ax.add_patch(Rectangle((c, height - 1 - r), 1, 1, facecolor=face,
                                   edgecolor="#adb5bd", lw=1.2))
            if colored and value > 0:
                ax.text(c + 0.5, height - 1 - r + 0.5, str(value), ha="center", va="center",
                        fontsize=14, fontweight="bold", color="white")


fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(12, 6.6))
draw(ax_before, MASK, "Before — binary mask (just pore / not)", colored=False)
draw(ax_after, labels, f"After — {label_count} numbered pores (one colour each)", colored=True)
fig.suptitle("Connected-component labelling: each connected blob becomes one numbered pore",
             fontsize=15, fontweight="bold", y=0.99)
fig.text(0.5, 0.04,
         "Touching pixels share a number (one pore); separate blobs get different numbers.",
         ha="center", fontsize=11.5)
fig.tight_layout(rect=[0, 0.07, 1, 0.95])

out_dir = os.path.join(os.path.dirname(__file__), "out", "steps")
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "labelling_example.png")
fig.savefig(path, dpi=150)
print("Wrote " + path)
