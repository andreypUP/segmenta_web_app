"""A worked-example slide for the Niblack threshold: the SAME test pixel (124)
lands in two different areas — a busy/textured one and a smooth one — and gets
opposite verdicts, because std changes the cutoff. Shows what mean, std, K and the
cutoff actually do, with no statistics jargon."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import pipeline

K = pipeline.K
TEST = 124

BUSY = [[100, 160, 130], [160, TEST, 100], [130, 100, 160]]   # std ~ 30
SMOOTH = [[132, 128, 130], [129, TEST, 131], [130, 132, 129]]  # std ~ 6


def draw_case(ax, grid, mean, std, title):
    cutoff = mean - K * std
    is_pore = TEST < cutoff
    ax.set_xlim(0, 3); ax.set_ylim(-2.7, 3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=15, pad=10)
    for r in range(3):
        for c in range(3):
            center = (r, c) == (1, 1)
            face = ("#8ce99a" if is_pore else "#ffc9c9") if center else "white"
            ax.add_patch(Rectangle((c, 2 - r), 1, 1, facecolor=face,
                                   edgecolor="black", lw=1.6))
            ax.text(c + 0.5, 2 - r + 0.5, str(grid[r][c]), ha="center", va="center",
                    fontsize=16, fontweight="bold")
    verdict = "PORE  ✓" if is_pore else "not a pore"
    verdict_color = "#2b8a3e" if is_pore else "#c92a2a"
    lines = (f"average (mean) = {mean}\n"
             f"wobble (std) ≈ {std}\n"
             f"margin = K·std = {K}×{std} = {K*std:.0f}\n"
             f"cutoff = {mean} − {K*std:.0f} = {cutoff:.0f}")
    ax.text(1.5, -0.55, lines, ha="center", va="top", fontsize=12)
    ax.text(1.5, -2.15, f"test pixel {TEST}  vs  cutoff {cutoff:.0f}  →  {verdict}",
            ha="center", va="top", fontsize=13.5, fontweight="bold", color=verdict_color)


fig, (ax_busy, ax_smooth) = plt.subplots(1, 2, figsize=(12, 6.2))
draw_case(ax_busy, BUSY, 130, 30, "Busy / textured area")
draw_case(ax_smooth, SMOOTH, 130, 6, "Smooth area")
fig.suptitle(f"Same pixel (={TEST}), opposite verdict — that's what std does  (K={K})",
             fontsize=16, fontweight="bold", y=0.99)
fig.text(0.5, 0.02,
         "Rule: pore if  pixel < mean − K·std.   Busy area → must be much darker;   "
         "smooth area → even a little darker counts.",
         ha="center", fontsize=11.5)
fig.tight_layout(rect=[0, 0.05, 1, 0.96])

out_dir = os.path.join(os.path.dirname(__file__), "out", "steps")
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "threshold_example.png")
fig.savefig(path, dpi=150)
print("Wrote " + path)
