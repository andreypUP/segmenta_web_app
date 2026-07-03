# Classical particle segmentation — techniques log (reference-only)

Every CV operation applied, in order, with why and the parameter chosen. Tuned ONLY
on dataset/splits/x2000/reference/. test/ never seen.

| Step | Technique | Why | Param (start) |
|------|-----------|-----|---------------|
| 1 | RGB→grayscale | particle/background contrast is intensity-based | — |
| 2 | Gaussian blur | suppress SEM speckle before thresholding | sigma=1.0 |
| 3 | Otsu threshold | data-driven global fg/bg split | auto |
| 4 | invert-if-needed | ensure particles are foreground | mean>127 |
| 5 | morphological opening | remove specks, smooth edges | ellipse k=3 |
| 6 | distance transform | basis for separating touching particles | L2 |
| 7 | peak_local_max seeds | one seed per particle core | min_distance=10 |
| 8 | watershed | split touching particles along ridges | markers from step 7 |
| 9 | min-area drop | discard sub-particle fragments | 30 px |

## Refinement notes
(append observations + parameter changes here as you tune on reference images;
record before/after with the step scripts that write to steps/out/)
