# Landsat two-date cloud composite

The three panels show the same 19.2 km × 19.2 km window in two Landsat
acquisitions and in the composite. The raster has 640 × 640 pixels at
30 m resolution. The composite keeps each clear pixel from image A. Where
A is cloudy or otherwise unusable, it takes the corresponding clear pixel
from image B. Pixels with no usable observation in either date remain
unknown. Landsat Collection 2 quality flags screen fill, cloud, cirrus,
dilated cloud, shadow, snow, and relevant band saturation.
[USGS Landsat quality bands](https://www.usgs.gov/landsat-missions/landsat-collection-2-quality-assessment-bands)

![Two dated Landsat acquisitions and the resulting clear-pixel composite](comparison.png)

| Source | Acquisition | Pixels in the composite |
| --- | --- | ---: |
| Image A, Landsat 9 | 27 September 2026 | 143,279 (35.0%) |
| Image B, Landsat 8 | 5 October 2026 | 266,321 (65.0%) |
| Unknown | No usable observation on either date | 0 |

The result uses measured reflectance from two dates eight days apart.
Changes between dates and residual haze can create visible transitions.
For event analysis, use the source-date layer to check which acquisition
supplied a location. The [Sentinel‑1 change-mapping example](../radar_porto_alegre/README.md)
shows the separate workflow for radar measured during an event.

- [Composite GeoTIFF](composite.tif) contains blue, green, red, and near-infrared reflectance.
- [Source-date GeoTIFF](source_date.tif) records 1 for image A, 2 for image B, and 0 for unknown.
- [Summary JSON](summary.json) records the dates and pixel counts.

## Run the example

Activate the Python environment from the main README, then run the commands
below from the repository root. The example downloads two aligned Landsat
Collection 2 Level-2 windows from Microsoft Planetary Computer using nearest
sampling so the quality bits are retained. Together the windows take about
10 MB. [Landsat data source](https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2)

```bash
python examples/fetch_landsat_composite.py --output outputs/composite_inputs
python compose_landsat.py \
  --first outputs/composite_inputs/A.tif --first-date 2026-09-27 \
  --second outputs/composite_inputs/B.tif --second-date 2026-10-05 \
  --output outputs/two_date_composite
open outputs/two_date_composite/comparison.png
```

For another site, supply two six-band Landsat uint16 GeoTIFFs in B2, B3, B4,
B5, QA_PIXEL, and QA_RADSAT order. They must share a CRS, dimensions, and
pixel transform. Put the preferred date first. The script runs on CPU
without loading model weights. The published example was verified on Linux.
