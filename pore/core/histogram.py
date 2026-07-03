"""Selectable PSD histogram renderer shared by the pore + particle tabs: linear bins
plus an optional fitted curve (none / Gaussian / skew-normal), rendered to a numpy RGB
image (so it gets the same fullscreen+download toolbar as the image panels)."""
import math

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

HIST_PLAIN = "Histogram"
HIST_GAUSS = "Histogram + Gaussian curve"
HIST_SKEW = "Histogram + skew-normal curve"
HIST_MODES = [HIST_PLAIN, HIST_GAUSS, HIST_SKEW]

TARGET_BINS = 20          # auto-fill aims for ~this many bars across the data range


def _nice_step(raw):
    """Snap a positive raw value UP to a clean 1/2/2.5/5 ×10ⁿ step (always > 0)."""
    if not math.isfinite(raw) or raw <= 0:
        return 1.0
    base = 10.0 ** math.floor(math.log10(raw))
    for multiplier in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= multiplier * base:
            return multiplier * base
    return 10.0 * base


def auto_axis(values):
    """Nice-number (x_min, x_max, x_interval, y_min, y_max, y_interval) defaults for a
    histogram of the positive `values`, or six None when there is no positive data."""
    positive_values = np.asarray([value for value in values if value > 0], dtype=float)
    if positive_values.size == 0:
        return (None, None, None, None, None, None)
    x_min = 0.0
    x_max = _nice_step(float(positive_values.max()))         # data max → round nice number
    x_interval = _nice_step((x_max - x_min) / TARGET_BINS)
    x_max = math.ceil(x_max / x_interval) * x_interval       # keep max a whole # of bins
    edges = np.arange(x_min, x_max + x_interval * 0.5, x_interval)
    counts, _ = np.histogram(positive_values, bins=edges)
    peak = int(counts.max()) if counts.size else 1
    y_min = 0.0
    y_interval = _nice_step(max(peak, 1) / 10.0)
    y_max = math.ceil(max(peak, 1) / y_interval) * y_interval
    return (x_min, float(x_max), float(x_interval), y_min, float(y_max), float(y_interval))


def _overlay_gaussian(ax, data, edges):
    """Fit N(mean, SD) and draw its bell, scaled to bar height (count ≈ N·pdf·Δbin)."""
    samples = np.asarray(data, dtype=float)
    if samples.size < 2:
        return
    mean, std = float(samples.mean()), float(samples.std(ddof=1))
    if std <= 0:
        return
    bin_width = float(edges[1] - edges[0])
    x_coords = np.linspace(float(edges[0]), float(edges[-1]), 200)
    pdf = np.exp(-0.5 * ((x_coords - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))
    ax.plot(x_coords, samples.size * pdf * bin_width, color="#e8590c", lw=2, label="Gaussian fit")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"Gaussian fit: mean ≈ {mean:.2f} · SD ≈ {std:.2f} · n={samples.size}", fontsize=9)


def _overlay_skewnormal(ax, data, edges):
    """Fit a skew-normal (Gaussian + lean α) by MLE, scaled to bar height."""
    from scipy.stats import skewnorm
    samples = np.asarray(data, dtype=float)
    if samples.size < 3 or float(samples.std()) <= 0:
        return
    try:
        alpha, loc, scale = skewnorm.fit(samples)
    except Exception:
        return
    if not np.isfinite([alpha, loc, scale]).all() or scale <= 0:
        return
    bin_width = float(edges[1] - edges[0])
    x_coords = np.linspace(float(edges[0]), float(edges[-1]), 200)
    pdf = skewnorm.pdf(x_coords, alpha, loc=loc, scale=scale)
    ax.plot(x_coords, samples.size * pdf * bin_width, color="#2f9e44", lw=2, label="skew-normal fit")
    ax.legend(fontsize=8, loc="upper right")
    lean = "right" if alpha > 0 else ("left" if alpha < 0 else "none")
    ax.set_title(f"skew-normal: α ≈ {alpha:.2f} ({lean} skew) · mean ≈ {samples.mean():.2f} · "
                 f"n={samples.size}", fontsize=9)


def render(values, unit, mode=HIST_PLAIN, n_bins=30, *, xlabel, ylabel, title, empty_msg,
           x_min=None, x_max=None, x_interval=None, y_min=None, y_max=None, y_interval=None):
    """Linear histogram of `values` (only > 0) with the chosen fitted curve, as an RGB
    image. `title` may contain `{n}`, filled with the count of positive values. The six
    axis params override the auto range/binning; each axis falls back to auto if its
    params are missing or degenerate (interval <= 0 or min >= max)."""
    fig = Figure(figsize=(6.5, 4.0), dpi=140)
    ax = fig.subplots()
    positive_values = [value for value in values if value > 0]
    if positive_values:
        use_x = (None not in (x_min, x_max, x_interval)
                 and x_interval > 0 and x_max > x_min)
        if use_x:
            bins = np.arange(x_min, x_max + x_interval * 0.5, x_interval)
            # Only the pores inside the chosen X window are drawn — so n and the fitted
            # curve must count that same visible subset, not every measured pore.
            window_low, window_high = float(bins[0]), float(bins[-1])
            visible_values = [value for value in positive_values if window_low <= value <= window_high]
        else:
            bins = n_bins
            visible_values = positive_values
        _, edges, _ = ax.hist(visible_values, bins=bins, color="#4C8BF5", edgecolor="white")
        if use_x:
            ax.set_xlim(x_min, x_max)
            ax.set_xticks(np.arange(x_min, x_max + x_interval * 0.5, x_interval))
        if None not in (y_min, y_max, y_interval) and y_interval > 0 and y_max > y_min:
            ax.set_ylim(y_min, y_max)
            ax.set_yticks(np.arange(y_min, y_max + y_interval * 0.5, y_interval))
        ax.set_xlabel(f"{xlabel} ({unit})" if unit else xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title.format(n=len(visible_values)))
        if mode == HIST_GAUSS:
            _overlay_gaussian(ax, visible_values, edges)
        elif mode == HIST_SKEW:
            _overlay_skewnormal(ax, visible_values, edges)
    else:
        ax.text(0.5, 0.5, empty_msg, ha="center", va="center")
        ax.axis("off")
    fig.tight_layout()
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()
