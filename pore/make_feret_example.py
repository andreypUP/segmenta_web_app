"""Slide visual for FERET measures: Feret (max caliper = longest width across the
pore) and MinFeret (min caliper = narrowest width). These are ImageJ's built-in
caliper diameters — different from the equal-area equivalent diameter."""
import os
import numpy as np
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch

# an elongated, slightly irregular pore so max vs min caliper clearly differ
angle = np.linspace(0, 2 * np.pi, 17)[:-1]
wobble = 1 + 0.10 * np.sin(4 * angle + 0.6)
points = np.column_stack([3.0 * wobble * np.cos(angle), 1.6 * wobble * np.sin(angle)])
rotation = np.deg2rad(22)
rotation_matrix = np.array([[np.cos(rotation), -np.sin(rotation)], [np.sin(rotation), np.cos(rotation)]])
points = points @ rotation_matrix.T

hull = ConvexHull(points)
hull_points = points[hull.vertices]                # CCW hull vertices

# max Feret = largest distance between any two hull vertices
max_feret, feret_p1, feret_p2 = 0, None, None
for i in range(len(hull_points)):
    for j in range(i + 1, len(hull_points)):
        dist = np.hypot(*(hull_points[i] - hull_points[j]))
        if dist > max_feret:
            max_feret, feret_p1, feret_p2 = dist, hull_points[i], hull_points[j]

# min Feret = smallest hull width over all edge directions (rotating calipers)
min_feret, min_base, min_dir, min_far = np.inf, None, None, None
for i in range(len(hull_points)):
    edge_p1, edge_p2 = hull_points[i], hull_points[(i + 1) % len(hull_points)]
    edge_unit = (edge_p2 - edge_p1) / np.hypot(*(edge_p2 - edge_p1))
    normal = np.array([-edge_unit[1], edge_unit[0]])
    projection = (hull_points - edge_p1) @ normal
    if projection.mean() < 0:
        normal, projection = -normal, -projection
    width = projection.max()
    if width < min_feret:
        min_feret = width
        min_base, min_dir = edge_p1, edge_unit
        min_far = edge_p1 + projection.max() * normal

fig, ax = plt.subplots(figsize=(9.5, 7.2))
ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Polygon(points, closed=True, facecolor="#ffd0d0", edgecolor="#e03131", lw=2.5))

# max Feret arrow (label lifted off the line, perpendicular)
ax.add_patch(FancyArrowPatch(feret_p1, feret_p2, arrowstyle="<->", mutation_scale=18, color="#1971c2", lw=2.5))
mid = (feret_p1 + feret_p2) / 2
feret_unit = (feret_p2 - feret_p1) / np.hypot(*(feret_p2 - feret_p1))
perp = np.array([-feret_unit[1], feret_unit[0]])
label_pt = mid - 0.85 * perp                        # nudge below-left of the diagonal
ax.text(label_pt[0], label_pt[1], f"Feret (max caliper) = {max_feret:.1f} µm",
        ha="center", va="center", fontsize=13, fontweight="bold", color="#1971c2",
        rotation=np.degrees(np.arctan2(feret_unit[1], feret_unit[0])), rotation_mode="anchor")

# min Feret: two parallel tangent lines + perpendicular arrow
min_normal = np.array([-min_dir[1], min_dir[0]])
if (np.dot(min_far - min_base, min_normal)) < 0:
    min_normal = -min_normal
proj_along = (hull_points - min_base) @ min_dir
t0, t1 = proj_along.min() - 0.2, proj_along.max() + 0.2
for offset in (0.0, min_feret):
    tangent_pt = min_base + offset * min_normal
    segment = np.array([tangent_pt + t0 * min_dir, tangent_pt + t1 * min_dir])
    ax.plot(segment[:, 0], segment[:, 1], color="#2f9e44", lw=2, ls="--")
t_mid = (t0 + t1) / 2
arrow_start = min_base + t_mid * min_dir
arrow_end = arrow_start + min_feret * min_normal
ax.add_patch(FancyArrowPatch(arrow_start, arrow_end, arrowstyle="<->", mutation_scale=16, color="#2f9e44", lw=2.5))
arrow_mid = (arrow_start + arrow_end) / 2
ax.text(arrow_mid[0] - 0.3, arrow_mid[1], f"MinFeret = {min_feret:.1f} µm", ha="right", va="center",
        fontsize=13, fontweight="bold", color="#2f9e44")

pad = 1.0
ax.set_xlim(points[:, 0].min() - pad, points[:, 0].max() + pad)
ax.set_ylim(points[:, 1].min() - pad, points[:, 1].max() + pad)
fig.suptitle("Feret diameters: longest and shortest caliper width across the pore",
             fontsize=15, fontweight="bold", y=0.97)
fig.text(0.5, 0.03,
         "Feret = the widest the pore measures in ANY direction (max caliper).  "
         "MinFeret = the narrowest.  These are ImageJ's caliper diameters — a max/min width, "
         "not the equal-area circle diameter.",
         ha="center", fontsize=10.5, wrap=True)
fig.tight_layout(rect=[0, 0.07, 1, 0.93])

out_dir = os.path.join(os.path.dirname(__file__), "out", "steps")
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "feret_example.png")
fig.savefig(path, dpi=150)
print(f"Wrote {path}  (Feret={max_feret:.2f}, MinFeret={min_feret:.2f})")
