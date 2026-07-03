"""Slide visual for 'pore size = equivalent diameter': an irregular pore has no
single diameter, so we report the diameter of a CIRCLE with the same area.
Left: the irregular pore (area A). Right: equal-area circle, diameter d = 2√(A/π)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, FancyArrowPatch

# an irregular pore outline (wobbly blob)
angle = np.linspace(0, 2 * np.pi, 13)[:-1]
radius = np.array([1.0, 1.35, 0.85, 1.25, 0.7, 1.3, 0.95, 1.15, 0.75, 1.4, 0.9, 1.2])
points = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])


def poly_area(p):                       # shoelace
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


area = poly_area(points)
radius_eq = np.sqrt(area / np.pi)
diameter_eq = 2 * radius_eq

fig, (ax_pore, ax_circle) = plt.subplots(1, 2, figsize=(11.5, 6))
for ax in (ax_pore, ax_circle):
    ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.7, 1.7); ax.set_aspect("equal"); ax.axis("off")

ax_pore.add_patch(Polygon(points, closed=True, facecolor="#e03131", edgecolor="#a51111", lw=2))
ax_pore.set_title("An irregular pore\n(area A = count its pixels)", fontsize=14)

ax_circle.add_patch(Circle((0, 0), radius_eq, facecolor="#e03131", edgecolor="#a51111", lw=2, alpha=0.85))
ax_circle.add_patch(FancyArrowPatch((-radius_eq, 0), (radius_eq, 0), arrowstyle="<->",
                             mutation_scale=18, color="white", lw=2))
ax_circle.text(0, 0.16, "d", ha="center", va="bottom", fontsize=18, color="white", fontweight="bold")
ax_circle.set_title("Circle with the SAME area\n→ diameter is the pore size", fontsize=14)

fig.suptitle("Pore size = equivalent diameter:  d = 2·√(A / π)",
             fontsize=17, fontweight="bold", y=0.99)
fig.text(0.5, 0.04,
         "No single 'diameter' for a blob → report the diameter of the equal-area circle.  "
         "Bigger area → bigger d.  This d is the PSD's x-axis.",
         ha="center", fontsize=11.5)
fig.tight_layout(rect=[0, 0.06, 1, 0.94])

out_dir = os.path.join(os.path.dirname(__file__), "out", "steps")
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "diameter_example.png")
fig.savefig(path, dpi=150)
print("Wrote " + path)
