# Multimodal, multiresolution cloud reconstruction

This project estimates optical reflectance beneath clouds using **3 m
PlanetScope imagery and 10 m Sentinel‑1 radar**. It follows the research
problem defined by Xu et al. in *Multimodal and Multiresolution Data Fusion
for High-Resolution Cloud Removal*. The paper's Align‑CR model progressively
warps and fuses features. Our pilot uses geospatial SAR alignment and a
lightweight conditional GAN that fuses optical and radar features at two
scales. [Research paper](https://arxiv.org/abs/2301.03432) · [Upstream M3R‑CR and Align‑CR](https://github.com/zhu-xlab/M3R-CR)

## M3R‑CR result

The generator receives cloudy optical bands, the cloud mask, and radar
reprojected to the optical grid. It estimates four bands inside the mask and
copies the original clear pixels. The optical-only control uses the same GAN
with the radar inputs disabled.

![M3R-CR test patch showing cloudy input, mean-fill baseline, SAR-guided GAN output, and clear reference](runs/multimodal_gan/m3r_sar/comparison.png)

| Method | Masked reflectance MAE ↓ | PSNR ↑ | Spectral angle ↓ | NDVI error ↓ |
| --- | ---: | ---: | ---: | ---: |
| Mean fill | 0.04306 | 26.89 dB | **7.94°** | **0.08438** |
| Optical-only GAN | 0.03782 | 27.55 dB | 16.13° | 0.20218 |
| SAR-guided GAN | **0.03775** | **27.56 dB** | 16.06° | 0.20109 |

The public pilot has one training patch and one test patch from different
sites. Radar produced a small MAE improvement over the optical-only GAN.
Mean fill preserved spectral shape and NDVI better. The example shows where
the GAN still misses ground structures. A separate 20-patch SEN12MS‑CR
experiment also found that mean fill had lower overall error. The GAN reached
7.82% under the fixed four-band tolerance, below the 97% target.
[GAN weights, full scores, and SEN12MS‑CR experiment](runs/multimodal_gan/README.md)

## Run the M3R‑CR example

Use Python 3.11 or 3.12. A shallow clone keeps the checkout small. The
reconstruction runs on CPU using the included checkpoint.

```bash
git clone --depth 1 https://github.com/uniqueqamar/landsat-cloud-reconstruction.git
cd landsat-cloud-reconstruction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gan.txt

git clone https://github.com/zhu-xlab/M3R-CR.git ../M3R-CR
git -C ../M3R-CR checkout --detach 372d34bbae6ad5703ad6ee5b050699be618c13e3
python multimodal_gan.py evaluate --dataset m3r --data ../M3R-CR/M3M-CR \
  --weights runs/multimodal_gan/m3r_sar/best.pt --output outputs/m3r_gan
open outputs/m3r_gan/comparison.png
```

For training, the optical-only control, or inference on a new aligned patch
without a clear reference, see the model guide. [Model guide](runs/multimodal_gan/README.md)

## Combine the GAN with two real Landsat images

The Landsat hybrid keeps clear pixels from the two optical dates eight days
apart and uses a Landsat-trained SAR GAN only on the remaining gaps. In the
held-out example, **93.7% of pixels came from measured optical data** and
**6.3% were estimated by the GAN**. The pixel-source map records the
difference. [Comparison, scores, and downloads](runs/landsat_hybrid/README.md)

## Supporting examples

These workflows use `requirements.txt` and have separate inputs and results.

- **Landsat two-date composite.** Fills gaps with clear optical observations
  from a second acquisition and records the date of each pixel.
  [Preview and GeoTIFFs](runs/two_date_composite/README.md)
- **Sentinel‑1 flood change map.** Uses event-time radar to flag surface
  changes through cloud cover. The Porto Alegre result is evaluated against
  published flood polygons. [Radar example and scores](runs/radar_porto_alegre/README.md)

Earlier Landsat training experiments, data, and browser demo source remain
available in the tagged snapshot.
[Research archive](https://github.com/uniqueqamar/landsat-cloud-reconstruction/tree/research-archive)
