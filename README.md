# Landsat cloud compositing and radar flood mapping

Create a clearer optical image from two Landsat dates, or compare Sentinel-1
radar observations to look for surface changes during a flood. Both workflows
run on CPU and export georeferenced files for QGIS.

## 1. Landsat cloud composite

The composite keeps usable pixels from Image A and fills gaps with clear
observations from Image B. In this 640 × 640 example, Image A supplied **35%**
of the pixels and Image B supplied **65%**. All pixels passed the quality mask
on at least one date. The acquisitions are eight days apart, and the source
layer records the date of every pixel.

![Two Landsat acquisitions and the resulting composite](runs/two_date_composite/comparison.png)

[Composite GeoTIFF](runs/two_date_composite/composite.tif) ·
[Source-date layer](runs/two_date_composite/source_date.tif) ·
[Example details](runs/two_date_composite/README.md)

## 2. Sentinel-1 flood change map

On the May 2024 Porto Alegre example, flagging a pixel when **either VV or VH
darkened by at least 3 dB** gave the best overlap among the four rules tested.
It reached **73.1% precision**, **47.3% recall**, and **0.403 IoU** against the
published flood extent from about 11 hours before the radar pass. The result
highlights places to investigate. An unflagged area can still be flooded.

[Radar band comparison](runs/radar_porto_alegre/band_comparison/comparison.png) ·
[Four-band change GeoTIFF](runs/radar_porto_alegre/band_comparison/darkening_by_band.tif) ·
[Example details and scores](runs/radar_porto_alegre/README.md)

## Run on a Mac

Use Python 3.11 or 3.12. For a fresh checkout, a shallow clone downloads the
current files without the historical training datasets.

```bash
git clone --depth 1 https://github.com/uniqueqamar/landsat-cloud-reconstruction.git
cd landsat-cloud-reconstruction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Create the Landsat composite.**

```bash
python examples/fetch_landsat_composite.py --output outputs/composite_inputs
python compose_landsat.py \
  --first outputs/composite_inputs/A.tif --first-date 2026-09-27 \
  --second outputs/composite_inputs/B.tif --second-date 2026-10-05 \
  --output outputs/composite
open outputs/composite/comparison.png
```

**Reproduce the radar band comparison.**

```bash
python examples/fetch_porto_alegre.py --both-bands --output outputs/radar_inputs
python compare_radar_bands.py --inputs outputs/radar_inputs --output outputs/radar
open outputs/radar/comparison.png
```

## Earlier research

The GAN and SRGAN runs, model weights, training data, and browser demo source
are available in the tagged research snapshot. The ground-detail audit and
multimodal evaluation explain the limitations of the learned fills.
[Research archive](https://github.com/uniqueqamar/landsat-cloud-reconstruction/tree/research-archive) ·
[GAN results](https://github.com/uniqueqamar/landsat-cloud-reconstruction/tree/research-archive/runs/multimodal_gan) ·
[Ground-detail audit](https://github.com/uniqueqamar/landsat-cloud-reconstruction/tree/research-archive/runs/ground_detail)
