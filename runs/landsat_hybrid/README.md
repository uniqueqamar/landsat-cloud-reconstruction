# Two-date Landsat mosaic with SAR-guided GAN gap filling

The pipeline keeps every usable pixel from the 27 September 2026 Landsat
image. If that pixel is covered or otherwise unusable, it tries the
5 October image taken eight days later. The GAN estimates the remaining
gaps where 29 September Sentinel‑1 VV and VH radar is available. Unfilled
locations receive an unknown code.

![Two Landsat inputs, the measured mosaic, and the SAR-guided hybrid output](comparison.png)

This demo uses a 640 × 640 window at 30 m from the same two Landsat
acquisitions as the original composite, at a different location where
both optical dates leave gaps. The separate M3R‑CR checkpoint is trained
for PlanetScope. The Landsat checkpoint uses the same lightweight fusion
architecture and was trained for Landsat pixel values.

| Source | Pixels | Share |
| --- | ---: | ---: |
| 27 September optical | 26,052 | 6.4% |
| 5 October optical | 357,609 | 87.3% |
| GAN estimate | 25,939 | 6.3% |
| Unknown | 0 | 0.0% |

## Held-out gap scores

A third Landsat acquisition on 21 October provided usable reference
reflectance for 24,382 of the 25,939 estimated pixels. It was read only
for scoring and visualization. The table excludes every pixel carried over
from either optical input. Since the reference comes later, these scores
measure agreement over time as well as reconstruction error.

| Method | MAE ↓ | PSNR ↑ | Spectral angle ↓ | NDVI MAE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Mean fill | 0.02230 | 29.94 dB | 4.97° | 0.10268 |
| Spatial interpolation | 0.02043 | 30.31 dB | **3.94°** | **0.07743** |
| SAR-guided GAN | **0.01758** | **32.12 dB** | 4.90° | 0.10089 |

The GAN reduced mean reflectance error by 14.0% relative to interpolation.
Interpolation gave better spectral and vegetation-index agreement. Fine
ground structure remains weak in the GAN-filled areas. This experiment
covers one held-out window in the same regional acquisitions as training.

![Close-up showing the gaps, GAN estimates, and later clear reference](detail.png)

[Hybrid GeoTIFF](hybrid.tif) · [Pixel-source GeoTIFF](pixel_source.tif) · [Full scores](summary.json)

The pixel-source GeoTIFF uses 0 for unknown, 1 for 27 September, 2 for
5 October, and 3 for GAN estimates. All four bands at source 1 and 2
were verified to match the input reflectance exactly.

## Reproduce on CPU

Activate the Python environment in the main README, install
`requirements-gan.txt`, and run this from the repository root.
With the included checkpoint, download only the held-out window.
Training uses 46 patches from three disjoint windows
and validation uses 20 patches from a fourth window. Landsat A is the
training input and usable Landsat B values provide the labels. The hybrid
test window is spatially separate from those four windows. The [split
manifest](split_manifest.json) records their locations.

```bash
python examples/fetch_landsat_hybrid.py --test-only --output outputs/hybrid_inputs
python landsat_hybrid.py run --inputs outputs/hybrid_inputs/test \
  --weights runs/landsat_hybrid/best.pt --output outputs/landsat_hybrid
open outputs/landsat_hybrid/comparison.png
```

To retrain, download all windows (approximately 79 MB), prepare the
training and validation samples, then train with
the same settings. Epoch 4 gave the lowest validation MAE among the
adversarial epochs. This was run on Linux CPU. Mac runtime is unmeasured.

```bash
python examples/fetch_landsat_hybrid.py --output outputs/hybrid_inputs
python landsat_hybrid.py prepare --inputs outputs/hybrid_inputs \
  --output outputs/hybrid_training_data
python multimodal_gan.py train --dataset landsat --data outputs/hybrid_training_data \
  --epochs 8 --output outputs/hybrid_weights
```

[Landsat Collection 2 input data](https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2) ·
[Sentinel‑1 RTC input data](https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc)
