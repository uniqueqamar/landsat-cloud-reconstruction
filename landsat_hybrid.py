"""Combine measured Landsat pixels and a SAR-guided GAN on the remaining gaps."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import array_bounds
import torch

from compose_landsat import BAND_NAMES, mosaic, read_acquisition
from multimodal_gan import Sample, load_weights, reconstructed
from quality_metrics import MaskedQuality
from spatial_fill import spatial_fill


DATES = dict(image_a='2026-09-27', image_b='2026-10-05', radar='2026-09-29',
             reference='2026-10-21')
SOURCES = {0: 'Unknown', 1: 'Image A', 2: 'Image B', 3: 'GAN estimate'}


def grid(profile):
    return profile['crs'], profile['transform'], profile['height'], profile['width']


def optical(directory, name, expected=None):
    bands, usable, profile = read_acquisition(directory / f'{name}.tif')
    if expected is not None and grid(profile) != grid(expected):
        raise ValueError(f'{directory}/{name}.tif: expected the shared optical grid')
    return bands, usable, profile


def radar_features(path, expected):
    with rasterio.open(path) as source:
        if grid(source.profile) != grid(expected):
            raise ValueError(f'{path}: expected the shared optical grid')
        if source.count != 3 or source.colorinterp[-1] != ColorInterp.alpha:
            raise ValueError(f'{path}: expected VV, VH, and alpha bands')
        power = source.read((1, 2), masked=True, out_dtype='float32').filled(np.nan)
        valid = np.isfinite(power).all(axis=0) & (power > 0).all(axis=0) & (source.read(3) > 0)
    # The terrain-corrected source stores linear power. Convert to dB, then
    # use the same VV/VH normalization as the M3R-CR data loader.
    db = np.zeros_like(power)
    np.log10(power, out=db, where=valid)
    db *= 10
    floor = np.array([-25, -32.5], dtype=np.float32)[:, None, None]
    normalized = np.where(valid, np.clip((db - floor) / -floor, 0, 1) - .5, 0)
    return np.concatenate((normalized, valid[None]), axis=0)


def verify_disjoint(windows):
    bounds = {}
    crs = None
    for window in windows:
        with rasterio.open(window / 'A.tif') as image:
            if crs is not None and image.crs != crs:
                raise ValueError('Experiment windows must use the same CRS')
            crs = image.crs
            bounds[window.name] = array_bounds(image.height, image.width, image.transform)
    for (a, aa), (b, bb) in combinations(bounds.items(), 2):
        if max(aa[0], bb[0]) < min(aa[2], bb[2]) and max(aa[1], bb[1]) < min(aa[3], bb[3]):
            raise ValueError(f'Experiment windows overlap: {a} and {b}')
    return {name: list(value) for name, value in bounds.items()}


def prepare(inputs, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose an empty prepared-data directory')
    splits = {'train': ['train_1', 'train_2', 'train_3'], 'validation': ['validation']}
    windows = verify_disjoint([inputs / name for names in splits.values() for name in names] + [inputs / 'test'])
    manifest = {}
    for split, names in splits.items():
        directory = output / split
        directory.mkdir(parents=True, exist_ok=True)
        manifest[split] = []
        for name in names:
            source = inputs / name
            a, clear_a, profile = optical(source, 'A')
            b, clear_b, _ = optical(source, 'B', profile)
            radar = radar_features(source / 'radar.tif', profile)
            reference = np.where(clear_b & (radar[2] > 0), b, np.nan)
            for y in range(0, a.shape[1] - 127, 128):
                for x in range(0, a.shape[2] - 127, 128):
                    window = np.s_[..., y:y + 128, x:x + 128]
                    mask = ~clear_a[window]
                    labels = clear_b[window] & (radar[2][window] > 0)
                    if not .05 <= mask.mean() <= .90 or (mask & labels).mean() < .05:
                        continue
                    identifier = f'{name}_{y}_{x}'
                    np.savez_compressed(directory / f'{identifier}.npz', observed=a[window],
                                        target=reference[window], mask=mask, radar=radar[window])
                    manifest[split].append(identifier)
        if not manifest[split]:
            raise ValueError(f'No eligible {split} patches')
    (output / 'manifest.json').write_text(json.dumps(dict(windows=windows, samples=manifest), indent=2) + '\n')


def font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def rgb_image(bands):
    rgb = np.moveaxis(bands[[2, 1, 0]], 0, -1)
    pixels = (np.clip(np.nan_to_num(rgb, nan=0) / .35, 0, 1) ** (1 / 1.8) * 255).astype('uint8')
    pixels[~np.isfinite(rgb).all(axis=-1)] = (98, 102, 106)
    return Image.fromarray(pixels)


def comparison(path, panels, title, caption):
    size = 348
    canvas = Image.new('RGB', (16 + len(panels) * (size + 16), size + 115), '#132124')
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 10), title, fill='#eef6f5', font=font(23))
    for index, (name, bands) in enumerate(panels):
        x = 16 + index * (size + 16)
        draw.text((x, 49), name, fill='#e0e9e8', font=font(15))
        canvas.paste(rgb_image(bands).resize((size, size), Image.Resampling.BILINEAR), (x, 74))
    draw.text((16, size + 84), caption, fill='#c7d6d4', font=font(13))
    canvas.save(path)


def detail_preview(output, composite, result, source, reference):
    size = min(128, *source.shape)
    height, width = source.shape
    window = max(
        (np.s_[..., y:y + size, x:x + size]
         for y in range(0, height - size + 1, size) for x in range(0, width - size + 1, size)),
        key=lambda window: int((source[window] == 3).sum()),
    )
    panels = [('Two-date mosaic', composite[window]), ('Mosaic plus SAR GAN', result[window])]
    if reference is not None:
        panels.append(('Clear reference | Oct 21', reference[window]))
    comparison(output, panels, 'Detail | crop with the most GAN-filled pixels',
               'Same display scale in each panel. Gray marks unavailable observations.')


@torch.inference_mode()
def run(inputs, weights, output, optical_weights=None):
    a, clear_a, profile = optical(inputs, 'A')
    b, clear_b, _ = optical(inputs, 'B', profile)
    composite, source = mosaic(a, b, clear_a, clear_b)
    result = composite.copy()
    report = dict(acquisitions=DATES, total_pixels=int(source.size))
    reference = None
    missing = source == 0
    report['gap_pixels_before_fill'] = int(missing.sum())
    report['gap_pixels_with_radar'] = 0
    if missing.any():
        radar = radar_features(inputs / 'radar.tif', profile)
        estimate_here = missing & (radar[2] > 0)
        report['gap_pixels_with_radar'] = int(estimate_here.sum())
        if estimate_here.any() and (~missing).any():
            model, checkpoint = load_weights(weights, 'landsat')
            if not checkpoint['guided']:
                raise ValueError('The hybrid example requires the SAR-guided Landsat checkpoint')
            report['gan_checkpoint_epoch'] = checkpoint['epoch']
            sample = Sample('hybrid', composite, None, missing, radar, profile)
            prediction, mean = reconstructed(model, checkpoint['guided'], sample)
            result[:, estimate_here] = prediction[:, estimate_here]
            source[estimate_here] = 3
            if (inputs / 'reference.tif').is_file():
                third, clear_reference, _ = optical(inputs, 'reference', profile)
                reference = np.where(clear_reference, third, np.nan)
                optical_prediction = None
                if optical_weights is not None:
                    optical_model, optical_checkpoint = load_weights(optical_weights, 'landsat')
                    if optical_checkpoint['guided']:
                        raise ValueError('The comparison requires an optical-only Landsat checkpoint')
                    for key in ('train_ids', 'seed'):
                        if optical_checkpoint[key] != checkpoint[key]:
                            raise ValueError(f'Comparison checkpoints must share {key}')
                    optical_prediction, _ = reconstructed(optical_model, False, sample)
                    report['optical_checkpoint_epoch'] = optical_checkpoint['epoch']
                report['held_out_scores'] = evaluate_gaps(
                    reference, composite, result, source, mean, optical_prediction,
                )
    np.testing.assert_array_equal(result[:, source == 1], a[:, source == 1])
    np.testing.assert_array_equal(result[:, source == 2], b[:, source == 2])
    report['pixel_counts'] = {label: int((source == code).sum()) for code, label in SOURCES.items()}
    output.mkdir(parents=True, exist_ok=True)
    metadata = {**profile, 'compress': 'deflate'}
    with rasterio.open(output / 'hybrid.tif', 'w', **dict(metadata, count=4, dtype='float32', nodata=np.nan)) as raster:
        raster.write(result)
        raster.descriptions = BAND_NAMES
        raster.update_tags(**DATES, source_codes=json.dumps(SOURCES))
    with rasterio.open(output / 'pixel_source.tif', 'w', **dict(metadata, count=1, dtype='uint8', nodata=0)) as raster:
        raster.write(source, 1)
        raster.write_colormap(1, {0: (98, 102, 106), 1: (38, 139, 184), 2: (237, 168, 65), 3: (199, 89, 180)})
        raster.update_tags(**DATES, source_codes=json.dumps(SOURCES))
    comparison(output / 'comparison.png',
               [('Image A | Sep 27', a), ('Image B | Oct 5', b),
                ('Two-date mosaic', composite), ('Mosaic plus SAR GAN', result)],
               'Landsat and Sentinel-1 | held-out window',
               'Gray marks unavailable observations. The GAN fills only gaps with radar cover.')
    if (source == 3).any():
        detail_preview(output / 'detail.png', composite, result, source, reference)
    (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def evaluate_gaps(reference, composite, result, source, mean, optical_prediction=None):
    scored = (source == 3) & np.isfinite(reference).all(axis=0)
    if not scored.any():
        return None
    mask = (source == 0) | (source == 3)
    observed = torch.from_numpy(np.nan_to_num(composite)[None])
    interpolation = spatial_fill(observed, torch.from_numpy(mask[None, None]).float())[0].numpy()
    scores = {}
    methods = {
        'gan': result,
        'mean_fill': np.broadcast_to(mean, result.shape),
        'spatial_interpolation': interpolation,
    }
    if optical_prediction is not None:
        methods['optical_gan'] = optical_prediction
    for name, image in methods.items():
        metric = MaskedQuality()
        metric.add(image, reference, scored)
        scores[name] = metric.result()
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'run'))
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument(
        '--optical-weights', type=Path,
        help='Optional matched optical-only Landsat checkpoint for scoring on the same gaps',
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.optical_weights is not None and (
        args.mode != 'run' or not (args.inputs / 'reference.tif').is_file()
    ):
        parser.error('--optical-weights requires run mode and an aligned reference.tif')
    if args.mode == 'prepare':
        prepare(args.inputs, args.output)
    else:
        if args.weights is None:
            parser.error('Run requires --weights for gaps')
        run(args.inputs, args.weights, args.output, args.optical_weights)


if __name__ == '__main__':
    main()
