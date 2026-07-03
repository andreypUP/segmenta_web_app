# x50 Pore Size Distribution App

Per-image, reference-only Gradio tool that measures porosity and pore-size
distribution from ×50 SEM images of NaX-type self-supporting zeolite composites.
Reads **only** `dataset/splits/x50/reference/`; the `test/` split is never touched.

Classical, CPU-only (no SAM/torch). Segmentation is a pluggable pipeline of
toggleable stages (`smooth → threshold → fill_holes → despeckle → roi → watershed`);
the `threshold` step is selectable (otsu / adaptive / local-contrast / multi-scale),
mapping 1:1 to the development steps in
`software/classical/steps/TECHNIQUES_LOG.md`.

> **Status:** the segmentation algorithm is not yet finalized (multi-scale step 9
> awaits sign-off; watershed not yet validated on the new foreground), so the
> per-pore PSD numbers are **provisional** — useful for comparing steps, not yet
> thesis-final.

## Setup
```bash
cd software/pore
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run
```bash
.venv/bin/python app.py            # production UI → http://127.0.0.1:7861
.venv/bin/python app.py --dev      # + per-operation stage toggles & figure export
```

## Test
```bash
.venv/bin/python -m pytest -q
```
