# How the Particle PSD Pipeline Works

A plain-language walkthrough of `software/particle/` — the automated x2000
particle size distribution (PSD) tool that challenges the manual ImageJ workflow.

> **Note on terminology:** neither segmentation path is "trained" on this data.
> SAM2 and TrOCR are used **pretrained / zero-shot** — no weights were modified.
> The classical path uses only hand-set thresholds and morphological constants.
> All tunable values are listed where they appear.

---

## 1. Purpose

The manual workflow measures particle PSD by hand in ImageJ: draw an ROI,
threshold, run *Analyze Particles*, and export a Results table. It is the current
laboratory standard but it is operator-subjective — different operators choose
different thresholds and ROI boundaries, and the process does not scale.

This tool does the same measurement automatically. To make the comparison as
clean as possible, **only the segmentation step is swapped** between the
automated paths and the manual baseline; calibration, filtering, and measurement
are held identical across all three. Any difference in the reported PSD is
therefore attributable to segmentation choices, not to differences in how area or
Feret diameter are computed.

---

## 2. The two segmentation paths

### Path A — SAM2 (neural, `segment_sam.py`)

Uses SAM2 (`facebook/sam2.1-hiera-small`) in automatic-mask-generation mode. The
image is first split into a 3×3 grid of overlapping tiles (10% overlap) so that
SAM2 operates at native resolution on small regions — the particles are tiny and
densely packed, and a single downscaled pass would miss them. After collecting
masks from all nine tiles, three cleaning steps run in sequence:

1. **Drop tile-edge fragments.** A mask that touches an internal tile boundary
   (within 2 px) is discarded; the neighboring tile captured the same particle
   whole via the overlap. Masks at the true image border are kept.
2. **Exclude bright/white regions** (`keep_particles`). A mask is dropped if its
   mean grayscale intensity exceeds 205, or if more than 30% of its pixels are
   brighter than 230. These thresholds target out-of-focus bright material and
   over-exposed clumps that are not valid particles.
3. **Remove duplicates** (`dedup`). Masks are sorted largest-first; a mask is
   dropped if more than 50% of it is already covered by a previously kept larger
   mask.

Requires: `torch`, `transformers` (optional; skipped in tests if absent).

### Path B — Classical Otsu + watershed (`segment_classical.py`)

A fully classical pipeline that runs without torch:

1. Convert to grayscale.
2. Gaussian blur (sigma = 1.0).
3. Otsu threshold → binary image.
4. Invert if the binary image is predominantly white (mean > 127), so particles
   are always foreground.
5. Morphological opening with a 3×3 elliptical kernel to remove thin noise.
6. Euclidean distance transform (L2, 5×5 mask) on the foreground.
7. Local-maximum peak detection (minimum inter-peak distance = 10 px) as
   watershed seeds.
8. Watershed on the negated distance transform, one label per seed.
9. Each label ≥ 30 px is returned as a separate uint8 mask.

Everything downstream (calibration, filtering, measurement) is identical to
Path A.

---

## 3. The shared back-end

### 3.1 Calibration (`calibrate.py`)

The automatic equivalent of ImageJ's *Set Scale* (draw a line along the scale
bar, type the known length):

1. Crop the bottom-right of the image (below 80% of height, right of 45% of
   width) — that is where the SEM banner lives.
2. Threshold the crop at brightness 200 and find connected components.
3. Keep the largest bright component with aspect ratio ≥ 8 (long and thin) and
   width ≥ 30 px. That is the scale bar. Record its pixel width (`bar_px`).
4. Crop the text label to the right of the bar and read it with **TrOCR**
   (`microsoft/trocr-base-printed`). TrOCR has no `µ` glyph so "10 µm" arrives
   as "10 PM"; `normalize_unit()` maps all µ-misreads back to µm.
5. Compute: **µm/px = (bar value in µm) ÷ bar_px**.

If bar detection or OCR fails, `µm/px` is returned as `None` and `compare.py`
falls back to 1.0 (pixel units, with all lengths in px rather than µm).

### 3.2 Size filter and edge exclusion (`measure.py`)

After segmentation, every particle passes through two gates that match the
pore pipeline's filtering rules:

- **Size gate (px²)**: a single `Size (pixel²)` textbox (`0.10-Infinity` by
  default) sets the minimum and maximum particle area in raw pixels. The
  format is `min-max`; either bound can be `Infinity` to leave it open. This
  replaces the old Min-area slider and Min-circularity slider — circularity is
  no longer a filtering criterion.
- **Edge exclusion**: any particle whose bounding box touches the image border
  (row 0, row H-1, column 0, or column W-1) is discarded. This is the same
  rule the pore pipeline applies and prevents partial particles at the image
  edges from biasing the PSD.

Both gates are applied inside `measure.measure_labels()`, which also delegates
the per-particle measurement to the shared `core.metrics` and `core.feret`
modules — the identical computation the pore track uses. Particles that survive
both gates are renumbered 1..M in the output label image.

### 3.3 Measurement (`measure.py`)

For each kept mask, `measure()` returns the same seven columns that ImageJ
exports under *Set Measurements → Area + Feret's Diameter*:

| Column | Formula | Notes |
|---|---|---|
| **Area** | pixel_count × (µm/px)² | same as ImageJ's pixel-count method |
| **Feret** | max caliper distance (µm) | longest diameter, no shape assumption |
| **FeretX** | x coordinate of Feret start (px) | top-left hull vertex |
| **FeretY** | y coordinate of Feret start (px) | |
| **FeretAngle** | angle of Feret axis (°, 0–180) | measured from +x axis |
| **MinFeret** | min caliper width (µm) | shortest width across the particle |
| **ECD** | 2√(Area/π) (µm) | equivalent-circle diameter |

The Feret family uses the **convex hull + rotating calipers** — the same
geometric construction ImageJ uses.

**Headline size metric is Feret.** It makes no circularity assumption, which
matters for irregular particles, and it matches ImageJ's preferred column for
non-spherical shapes. ECD is reported alongside as a cross-check. Area is the
primary validation anchor because it is the simplest count-based number and
the easiest to verify.

### 3.4 PSD statistics (`psd.py`)

From the per-particle Feret values:
- count (n), mean, std, min, max
- **D10 / D50 / D90** — the Feret diameters below which 10%, 50%, 90% of
  particles fall (number-weighted, i.e. `np.percentile`).

---

## 4. Reference-only discipline (`data.py`)

During development all work uses only `dataset/splits/x2000/reference/` (14 PNG
images). `data.reference_images()` returns only that folder. `data.load_rgb()`
**raises an error** if asked to load any path containing `test/` in its
components. The test split is never seen during algorithm development or
threshold tuning.

---

## 5. The ImageJ comparison — and honest caveats

`compare.py` runs one path over all 14 reference images, applies the shared
filter, measures, and prints per-image PSD stats. If a manually produced
ground-truth CSV exists in `groundtruth/` for that image, the comparison leg is
noted (`imagej=yes`).

**Important: ImageJ is not perfect ground truth.** Manual ImageJ (threshold +
*Analyze Particles*) is itself a classical, operator-subjective method. Different
threshold choices and ROI boundaries produce different results. It is the current
manual standard, not a gold standard. The automated paths aim to match it while
removing that subjectivity; they do not aim to be more accurate than it — the
accuracy of the reference itself is unknown.

Ground-truth CSVs (one per reference image, named to match the PNG, placed in
`groundtruth/`) are produced manually by the user. Only a subset of the 14
images is required; the comparison leg only activates for images that have a CSV.
No CSV from `test/` may ever appear here.

---

## 6. Known limitations (be honest)

1. **Classical path over-segments.** The current constants (blur sigma = 1.0,
   opening kernel = 3, min-distance = 10 px) are a starting point, not a tuned
   result. Watershed tends to split particles along faint intensity gradients,
   producing more detections than ImageJ. Constants are tuned step-by-step on
   the reference set and recorded in `steps/TECHNIQUES_LOG.md`.

2. **SAM path misses particles silently.** If SAM2 does not produce a mask for a
   real in-focus particle, that particle simply does not appear in the results
   and nothing warns the user. This biases the count downward and can shift D50
   if the missed particles are systematically large or small.

3. **Bright-cloud rejection is imperfect.** The brightness thresholds (205 mean
   grayscale, 230/30% white-pixel rule) were chosen by inspection and are not
   validated. A bright-gray cloud can slip through and be counted as one very
   large particle, inflating the large-size tail (D90, max). A sharp but
   over-saturated clump that happens to fall below the threshold is also kept.

4. **Calibration depends on OCR.** If the scale bar is occluded or the label
   cannot be parsed, sizes fall back to pixel units and Feret/MinFeret/ECD are
   reported in pixels rather than µm. No comparison with ImageJ µm values is
   meaningful in that case.

5. **No ground-truth validation has happened yet.** No quantitative comparison
   against ImageJ results has been completed. Do not claim agreement or
   disagreement until the comparison is run and documented.

---

## 7. How to run

```
# Path B — classical (no torch required)
software/particle/.venv/bin/python -m software.particle.compare --path classical

# Path A — SAM2 (requires torch + transformers)
software/particle/.venv/bin/python -m software.particle.compare --path sam
```

Output: one line per reference image — particle count, D50 (Feret, µm), and
whether an ImageJ ground-truth CSV is present.

### 7.1 Running on Windows with an NVIDIA GPU

The classical (Path B) and the whole pore tab need no GPU at all. SAM2 (Path A)
uses one if it's there and falls back to CPU if not — `pick_device()` in
`segment_sam.py` returns `"cuda"` whenever `torch.cuda.is_available()`, with no
code change. So getting the GPU working is purely about *which torch wheel you
install*.

**You do NOT need to install the CUDA Toolkit or cuDNN.** PyTorch's pip wheels
bundle their own CUDA runtime. The only system requirement is a reasonably
current **NVIDIA driver** (install/update it from nvidia.com if the GPU is new,
then reboot). "No CUDA installed yet" is fine.

The trap: a plain `pip install -r requirements.txt` on Windows pulls the
**CPU-only** torch wheel, so SAM2 runs but ignores the GPU (slow). To use the
GPU, install the CUDA build from PyTorch's index instead:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r software\particle\requirements.txt
# then REPLACE the CPU torch with the CUDA build (pick the cuXXX matching a
# driver you have; the wheel brings the CUDA runtime with it):
pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu124
```

(`torch` and `torchvision` versions must match. If that exact pin has no Windows
`cuXXX` wheel, bump both to the nearest matching pair on
`download.pytorch.org/whl/cuXXX`.)

Confirm the GPU is visible, then run the studio:

```powershell
python -c "import torch; print(torch.cuda.is_available())"   # must print True
python software\studio.py
```

First Compute downloads the `sam2.1-hiera-small` model from Hugging Face
(~hundreds of MB, cached afterwards), so it needs internet once.

---

## One-line summary

> Segment particles with either SAM2 (neural) or Otsu-watershed (classical) →
> calibrate pixels to µm from the scale bar → filter by px² size range and
> drop edge-touching particles → measure 6 ImageJ columns + ECD per particle
> (via shared `core` measurement, identical to the pore pipeline) →
> report ECD-based PSD (D10/D50/D90) → compare against manual ImageJ exports
> where available.
