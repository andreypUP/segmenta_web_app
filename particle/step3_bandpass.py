"""Slide figure: Step 3 (first pre-processing) = FFT bandpass as BACKGROUND FLATTENING.

Honest framing for the thesis: the bandpass does NOT find invisible edges. Its job is to
remove the slow large-scale brightness gradient (so a single global threshold works
image-wide) and suppress fine pixel noise. We make that gradient *visible* in the figure
(the low-pass "background" panel) so a panelist can see exactly what is being subtracted.

Pipeline of this one step:
  grayscale -> FFT -> high-pass (kill background > `large` px) * low-pass (kill noise < `small` px)
  -> inverse FFT -> normalize to 8-bit.

Run from repo root:  software/particle/.venv/bin/python -m software.particle.step3_bandpass
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt

from . import data

# ImageJ-equivalent bandpass band (px): keep structures between `small` and `large`.
LARGE_PX = 60   # remove brightness variation larger than this (the background gradient)
SMALL_PX = 10   # remove features smaller than this (pixel noise)


def _gaussian_radius_mask(shape, sigma_px):
    """Radial Gaussian in the frequency domain, sigma expressed in *image* pixels.

    A structure of size D px lives at frequency radius ~ N/D, so to cut features
    larger/smaller than D we place the Gaussian cutoff at radius N/D.
    """
    R, C = shape
    cy, cx = R / 2.0, C / 2.0
    y, x = np.ogrid[:R, :C]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    # sigma_px is a feature size in image px -> cutoff radius in freq px
    cutoff = max(R, C) / float(sigma_px)
    return np.exp(-(r ** 2) / (2.0 * cutoff ** 2))


def fft_bandpass(gray, large=LARGE_PX, small=SMALL_PX):
    """Return (bandpassed_8bit, background_8bit).

    background = the low-frequency illumination the bandpass removes (shown for the slide).
    """
    f = gray.astype(np.float32)
    F = np.fft.fftshift(np.fft.fft2(f))

    low = _gaussian_radius_mask(gray.shape, large)   # passes ONLY the big slow background
    lp_noise = _gaussian_radius_mask(gray.shape, small)  # passes everything down to `small`

    high = 1.0 - low                                 # high-pass: removes the background
    band = high * lp_noise                           # band-pass: background gone, noise gone

    bp = np.fft.ifft2(np.fft.ifftshift(F * band)).real
    bg = np.fft.ifft2(np.fft.ifftshift(F * low)).real    # the removed illumination

    def norm(a):
        # clip to 1-99th percentile first so a few blown-out specks don't crush the
        # particle contrast during the 0-255 stretch (display only).
        lo, hi = np.percentile(a, 1), np.percentile(a, 99)
        a = np.clip(a, lo, hi)
        return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return norm(bp), norm(bg), bp   # third = raw float bandpass (for scale-invariant metric)


def flatness(gray_or_signal):
    """Scale-invariant background-drift ratio: std(row-median profile) / std(all pixels).

    A high ratio means the row-to-row brightness drift (the illumination gradient) is a
    big fraction of the image's variation; a low ratio means the background is flat and the
    variation is the *particles*, not the lighting. Lower is flatter.
    """
    a = gray_or_signal.astype(np.float32)
    prof = np.median(a, axis=1)
    return float(np.std(prof) / (np.std(a) + 1e-9))


def main():
    path = data.REFERENCE_DIR / "SSZ 1 SEM X2000.png"
    rgb = data.load_rgb(path)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Crop off the bottom info strip so the figure shows only the sample.
    from .calibrate_classical import find_band_top
    top = find_band_top(gray)
    gray = gray[:top, :]

    bp, bg, bp_float = fft_bandpass(gray)

    # Row-median brightness profile: shows the gradient flattening objectively.
    raw_prof = np.median(gray, axis=1)
    bp_prof = np.median(bp, axis=1)

    fig, ax = plt.subplots(2, 3, figsize=(15, 9))

    ax[0, 0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    ax[0, 0].set_title("RAW grayscale\n(uneven illumination, weak boundaries)")

    ax[0, 1].imshow(bg, cmap="gray")
    ax[0, 1].set_title("Removed: low-frequency background\n(the >%d px illumination gradient)" % LARGE_PX)

    ax[0, 2].imshow(bp, cmap="gray", vmin=0, vmax=255)
    ax[0, 2].set_title("AFTER bandpass\n(background flattened, noise gone)")

    # Brightness profiles down the image (left axis raw, same axis bandpass)
    ax[1, 0].plot(raw_prof, np.arange(len(raw_prof)), color="tab:red", lw=1.5)
    ax[1, 0].invert_yaxis()
    ax[1, 0].set_title("RAW row brightness\n(slopes = illumination drift)")
    ax[1, 0].set_xlabel("median gray"); ax[1, 0].set_ylabel("row")

    ax[1, 1].plot(bp_prof, np.arange(len(bp_prof)), color="tab:green", lw=1.5)
    ax[1, 1].invert_yaxis()
    ax[1, 1].set_title("AFTER row brightness\n(flat = single threshold now valid)")
    ax[1, 1].set_xlabel("median gray")

    # Zoomed crop so the texture/noise suppression is visible up close.
    y0, x0, s = 850, 1050, 300
    ax[1, 2].imshow(np.hstack([gray[y0:y0+s, x0:x0+s], bp[y0:y0+s, x0:x0+s]]),
                    cmap="gray", vmin=0, vmax=255)
    ax[1, 2].set_title("Zoom: raw | bandpass\n(same particles, cleaner blobs)")

    for a in [ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 2]]:
        a.axis("off")

    fig.suptitle("Step 3 - First pre-processing: FFT bandpass = background flattening "
                 "(large=%dpx, small=%dpx)" % (LARGE_PX, SMALL_PX), fontsize=14)
    fig.tight_layout()
    out = data.REPO / "software" / "particle" / "figures" / "step3_bandpass_flatten.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)
    print("background-drift ratio  RAW :", round(flatness(gray), 3))
    print("background-drift ratio  BAND:", round(flatness(bp_float), 3), "(lower = flatter)")


if __name__ == "__main__":
    main()
