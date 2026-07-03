"""Render the Niblack-threshold explainer: a 1-D brightness profile across an image
with UNEVEN illumination, showing why a single GLOBAL threshold can't work (it both
false-flags matrix and misses pores) while the LOCAL threshold T = mean − K·std
follows the illumination and separates every pore correctly. One slide visual."""
import os
import numpy as np
from scipy.ndimage import uniform_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pipeline

np.random.seed(7)                                # reproducible profile
N = 600
x = np.arange(N)
illumination = 100 + 95 * x / N                   # uneven illumination: dark left → bright right
signal = illumination.copy()
# pores = downward dips of varying depth/position
for cx, depth, width in [(110, 74, 22), (300, 80, 26), (470, 44, 22)]:
    signal -= depth * np.exp(-((x - cx) ** 2) / (2 * width ** 2))
signal += np.random.normal(0, 1.2, N)             # faint texture (kept clean for the slide)
signal = np.clip(signal, 0, 255)
signal_smooth = uniform_filter1d(signal, 5)       # lightly smoothed, for tidy highlight bands

# Niblack local threshold (same formula as the pipeline)
W = 121
mean = uniform_filter1d(signal, W)
mean_sq = uniform_filter1d(signal * signal, W)
std = np.sqrt(np.clip(mean_sq - mean * mean, 0, None))
K = pipeline.K
threshold_local = mean - K * std
threshold_global = 124                            # one fixed value for the whole line

fig, ax = plt.subplots(figsize=(12, 6.0))
TOP = 285
# highlight bands first (under the curves)
caught = signal_smooth < threshold_local                          # local → genuine pores
ax.fill_between(x, 0, TOP, where=caught, color="#b2f2bb", alpha=0.6, lw=0)
false_positive = (signal_smooth < threshold_global) & (x < 70)   # global false-flags dim-left matrix
ax.fill_between(x, 0, TOP, where=false_positive, color="#ffc9c9", alpha=0.7, lw=0)

ax.plot(x, signal, color="#444", lw=1.8, label="image brightness along a line")
ax.axhline(threshold_global, color="#c92a2a", ls="--", lw=2.2,
           label="GLOBAL threshold (one fixed value)")
ax.plot(x, threshold_local, color="#2b8a3e", ls="--", lw=2.6,
         label="NIBLACK local threshold = mean − K·std")

# global failure 1: dim matrix on the left sits under the flat line → false pore
ax.annotate("GLOBAL: false pore\n(matrix, just dim)", xy=(35, threshold_global),
            xytext=(15, 250), color="#c92a2a", fontsize=11.5,
            arrowprops=dict(color="#c92a2a", arrowstyle="->"))
# global failure 2: shallow pore on the bright right stays above the flat line → missed
ax.annotate("GLOBAL: missed pore\n(real, but on a bright area)", xy=(470, signal_smooth[470]),
            xytext=(360, 215), color="#c92a2a", fontsize=11.5,
            arrowprops=dict(color="#c92a2a", arrowstyle="->"))
# local success
ax.annotate("LOCAL: pore caught", xy=(300, signal_smooth[300]),
            xytext=(225, 30), color="#2b8a3e", fontsize=11.5,
            arrowprops=dict(color="#2b8a3e", arrowstyle="->"))

ax.set_xlim(0, N); ax.set_ylim(0, TOP)
ax.set_xlabel("position across the image  (dim left  →  bright right)", fontsize=12)
ax.set_ylabel("brightness (0 = black)", fontsize=12)
ax.set_title("Why local, not global: the Niblack threshold follows the illumination",
             fontsize=16, fontweight="bold")
ax.legend(loc="upper center", ncol=3, fontsize=10.5, framealpha=0.95)
fig.text(0.5, 0.005,
         f"Green band = pixels darker than their LOCAL mean by K·std (K={pipeline.K}) → pore. "
         "No single flat (red) line can both spare the dim-left matrix and catch the bright-right pore.",
         ha="center", fontsize=11)
fig.tight_layout(rect=[0, 0.04, 1, 1])

out_dir = os.path.join(os.path.dirname(__file__), "out", "steps")
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "threshold_explainer.png")
fig.savefig(path, dpi=150)
print("Wrote " + path)
