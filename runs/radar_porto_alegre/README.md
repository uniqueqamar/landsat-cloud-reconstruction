# Porto Alegre flood radar example

The May 2024 flood example compares Sentinel-1A VV and VH backscatter over
part of Porto Alegre and the Guaíba floodplain in Brazil. The two descending
passes used relative orbit 24 and were acquired on **25 November 2023 at
08:49 UTC** and **11 May 2024 at 08:49 UTC**. The public terrain-corrected
crops share a 520 × 480 grid at approximately 30 m. The baseline is nearly
six months earlier, so seasonal changes can also affect the comparison.
[Sentinel-1 RTC data](https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc) ·
[Copernicus event summary](https://emergency.copernicus.eu/news/rio-grande-do-sul-flooding-brazil-april-to-june-2024/)

![Event-time VV and VH radar images with four darkening maps](band_comparison/comparison.png)

## Comparison

Each rule uses the same threshold, at least 3 dB darker than the baseline.
We compared 164,804 pixels where both radar bands were usable on both dates
inside the published mapping area. The Copernicus flood polygons are from
10 May 2024 at 22:00 UTC, about 11 hours before the event radar pass.
[Copernicus EMSN194 mapping](https://riskandrecovery.emergency.copernicus.eu/EMSN194/?section=products)

| Darkening rule | Precision | Recall | Intersection over union |
| --- | ---: | ---: | ---: |
| VV | 72.7% | 41.0% | 0.355 |
| VH | 89.0% | 32.8% | 0.315 |
| Either VV or VH | 73.1% | **47.3%** | **0.403** |
| Both VV and VH | **92.8%** | 26.5% | 0.259 |

The either-band rule had the best overlap on this case. Requiring both bands
flagged fewer pixels and improved precision. Radar darkness can have causes
other than flooding, and built-up or vegetated areas can remain bright even
when flooded. For individual sites, check the acquisition time and seek
independent confirmation. [Flood-mapping limitations](https://activations.zki.dlr.de/images/activations/ACT154/dlr_disclaimer_sentinel1-flood-service_20221020.pdf)

## Files and reproduction

- [Four-layer darkening GeoTIFF](band_comparison/darkening_by_band.tif) contains VV, VH, either, and both in that order. Value 1 marks darkening, 0 means the threshold was not crossed, and 255 indicates missing observations.
- [Event backscatter](event_backscatter_db.tif) is the measured VV image in dB.
- [VV backscatter change](backscatter_change_db.tif) stores event minus baseline in dB.
- [Scores JSON](band_comparison/summary.json) records dates, thresholds, and comparison counts.

Activate the environment from the main README and run these commands from the
repo root:

```bash
python examples/fetch_porto_alegre.py --both-bands --output outputs/radar_inputs
python compare_radar_bands.py --inputs outputs/radar_inputs --output outputs/radar
open outputs/radar/comparison.png
```

Use Singleband pseudocolor in QGIS and select the layer to view. For a different
site, `python radar_flood.py --help` lists the single-polarization interface.
It expects two terrain-corrected rasters in linear power with the same orbit
direction, relative track, polarization, and pixel grid. Use the scene metadata
to verify the pair before supplying the dates and track. The reference map is
optional for a new site.
