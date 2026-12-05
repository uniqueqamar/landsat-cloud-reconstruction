# Multimodal cloud reconstruction with optical imagery and radar

This project combines two Landsat images taken **eight days apart**. It
keeps clear observations from either date, then uses a **Sentinel‑1
SAR-guided GAN** to estimate pixels where both optical images have gaps.
The project also includes a separate M3R‑CR experiment based on the
multimodal, multiresolution cloud-removal problem studied by Xu et al.
[Research paper](https://arxiv.org/abs/2301.03432)

## Presentation demo

Download the ZIP, extract it, and open `landsat-demo.html` in a browser.
Use the four steps to walk through the result. The divider compares the
mosaic with the GAN output, and the highlight shows which pixels were
estimated. All images are included for offline use.
[Download the demo](runs/landsat_hybrid/presentation-demo.zip)

## Final output

![Two Landsat images, their combined mosaic with gaps, and the radar-guided GAN gap fill](runs/landsat_hybrid/comparison.png)

The four panels show the 27 September and 5 October 2026 Landsat inputs,
the mosaic built from those measured pixels, and the final result after
GAN gap filling. The GAN uses Sentinel‑1 radar acquired on 29 September.
The output keeps the 30 m Landsat grid.

| Pixel source | Pixels | Share of output |
| --- | ---: | ---: |
| Image A · 27 September | 26,052 | 6.4% |
| Image B · 5 October | 357,609 | 87.3% |
| GAN estimate | 25,939 | 6.3% |
| Unknown | 0 | 0.0% |

**93.7% of the output is measured optical data.** Each of those pixels
matches its source exactly. The source layer records whether a pixel came
from Image A, Image B, or the GAN. The two optical dates can show different
conditions on the ground.

[Close-up with the clear reference](runs/landsat_hybrid/detail.png) ·
[Hybrid GeoTIFF](runs/landsat_hybrid/hybrid.tif) ·
[Pixel-source GeoTIFF](runs/landsat_hybrid/pixel_source.tif)

## How well did the GAN fill the gaps?

A third image from **21 October 2026** provided the reference for 24,382
estimated pixels in one spatially held-out window. Training and inference
used the earlier observations. All three methods were scored on the same
pixels. Changes between dates can contribute to the error.

| Gap-fill method | Reflectance MAE ↓ | PSNR ↑ | Spectral angle ↓ | NDVI error ↓ |
| --- | ---: | ---: | ---: | ---: |
| Mean fill | 0.02230 | 29.94 dB | 4.97° | 0.10268 |
| Spatial interpolation | 0.02043 | 30.31 dB | **3.94°** | **0.07743** |
| SAR-guided GAN | **0.01758** | **32.12 dB** | 4.90° | 0.10089 |

The GAN lowered average reflectance error by **14.0%** compared with
spatial interpolation. Interpolation gave better spectral and vegetation
index agreement. The close-up shows that fine ground details remain weak
in the estimated areas. [Full scores and experiment details](runs/landsat_hybrid/README.md)

## Run the final example

Use Python 3.11 or 3.12. The included checkpoint runs on CPU and needs
only the held-out window. Download the full dataset to reproduce the
[model training](runs/landsat_hybrid/README.md#reproduce-on-cpu).

```bash
git clone --depth 1 https://github.com/uniqueqamar/landsat-cloud-reconstruction.git
cd landsat-cloud-reconstruction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gan.txt

python examples/fetch_landsat_hybrid.py --test-only --output outputs/hybrid_inputs
python landsat_hybrid.py run --inputs outputs/hybrid_inputs/test \
  --weights runs/landsat_hybrid/best.pt --output outputs/landsat_hybrid
open outputs/landsat_hybrid/comparison.png
```

## How this connects to Align‑CR

The paper's Align‑CR model uses lower-resolution radar to reconstruct
higher-resolution optical images and learns to warp and fuse their
features. Our M3R‑CR pilot combines 10 m Sentinel‑1 and 3 m PlanetScope
with geospatial alignment and a lightweight GAN. The final Landsat demo
trains that GAN architecture on 30 m Landsat data and adds a second optical
date before filling gaps. The two experiments have separate checkpoints.
[M3R‑CR and SEN12MS‑CR results](runs/multimodal_gan/README.md)

## Other examples

- [Two-date optical composite](runs/two_date_composite/README.md)
- [Sentinel‑1 flood change mapping](runs/radar_porto_alegre/README.md)
- [Earlier research and experiments](https://github.com/uniqueqamar/landsat-cloud-reconstruction/tree/research-archive)
