# ImageJ ground-truth exports (manual, reference images only)

Produce in ImageJ: 8-bit → Set Scale (line on the scale bar) → ROI → Threshold →
Analyze Particles, with Set Measurements = Area + Feret's Diameter.

Save one CSV per reference image you measure, named exactly after the image
(e.g. `SSZ 1.1 X2000.csv`), placed in this folder. Columns (one row per particle):

    image, particle, Area, Feret, FeretX, FeretY, FeretAngle, MinFeret

- Area in µm², Feret/MinFeret in µm, FeretX/FeretY in px, FeretAngle in degrees.
- `image` = the source PNG filename. `particle` = ImageJ row number.
- Only a subset of the 14 reference images is fine; compare.py includes the ImageJ
  leg only for images that have a CSV here. test/ images must NEVER appear.
