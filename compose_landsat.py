"""Fill a Landsat optical mosaic with observed pixels from a second date."""
import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rasterio

BAND_NAMES = ('blue', 'green', 'red', 'near infrared')
BAD_QUALITY = sum(1 << bit for bit in (0, 1, 2, 3, 4, 5))  # Fill, cloud/shadow, snow.
SATURATION_BITS = sum(1 << bit for bit in (1, 2, 3, 4, 11))  # B2–B5 and terrain occlusion.


def read_acquisition(path):
    with rasterio.open(path) as source:
        if source.crs is None or source.count != 6 or set(source.dtypes) != {'uint16'}:
            raise ValueError(f'{path}: expected a georeferenced six-band Landsat uint16 patch')
        if source.width * source.height > 4_000_000:
            raise ValueError(f'{path}: crop to a window of at most 4 million pixels')
        optical = source.read((1, 2, 3, 4))
        qa, sat = source.read((5, 6))
        present = (optical != 0).all(axis=0) & (source.read_masks((1, 2, 3, 4)) != 0).all(axis=0)
        clear = present & ((qa & BAD_QUALITY) == 0) & ((sat & SATURATION_BITS) == 0)
        profile = source.profile
    return optical.astype(np.float32) * .0000275 - .2, clear, profile


def mosaic(first, second, first_clear, second_clear):
    source = np.zeros(first_clear.shape, dtype=np.uint8)
    source[second_clear] = 2
    source[first_clear] = 1
    composite = np.full_like(first, np.nan)
    composite[:, source == 1] = first[:, source == 1]
    composite[:, source == 2] = second[:, source == 2]
    return composite, source


def preview(path, panels, dates, gap):
    span = 480
    height = max(1, round(span * panels[0].shape[1] / panels[0].shape[2]))
    if height > span:
        span, height = max(1, round(span * span / height)), span
    background = '#101b1c'
    canvas = Image.new('RGB', (max(640, 3 * span + 4 * 16), height + 142), background)
    draw = ImageDraw.Draw(canvas)

    def font(size):
        try:
            return ImageFont.truetype('DejaVuSans.ttf', size)
        except OSError:
            return ImageFont.load_default()

    draw.text((16, 14), 'Landsat two-date cloud composite', fill='#f1f6f4', font=font(25))
    labels = (f'Image A | {dates[0]}', f'Image B | {dates[1]}', 'Result | clear observations')
    for index, (bands, label) in enumerate(zip(panels, labels)):
        x = 16 + (span + 16) * index
        draw.text((x, 59), label, fill='#cfe4df', font=font(16))
        rgb = np.moveaxis(bands[[2, 1, 0]], 0, -1)
        display = (np.clip(np.nan_to_num(rgb, nan=0) / .35, 0, 1) ** (1 / 1.8) * 255).astype('uint8')
        display[~np.isfinite(rgb).all(axis=-1)] = (105, 105, 105)
        image = Image.fromarray(display).resize((span, height), Image.Resampling.BILINEAR)
        canvas.paste(image, (x, 85))
    draw.text((16, height + 101), f'{gap} days between acquisitions. Gray in the result marks gaps with no clear observation.',
              fill='#b8c8c5', font=font(13))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first', type=Path, required=True)
    parser.add_argument('--second', type=Path, required=True)
    parser.add_argument('--first-date', type=date.fromisoformat, required=True)
    parser.add_argument('--second-date', type=date.fromisoformat, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.first.resolve() == args.second.resolve() or args.first_date == args.second_date:
        parser.error('Supply distinct acquisitions and dates')
    first, first_clear, profile = read_acquisition(args.first)
    second, second_clear, other = read_acquisition(args.second)
    for key in ('crs', 'transform', 'width', 'height'):
        if profile[key] != other[key]:
            parser.error('Acquisitions must use the same CRS, pixel transform, and dimensions')
    result, source = mosaic(first, second, first_clear, second_clear)
    dates = (args.first_date.isoformat(), args.second_date.isoformat())
    tags = dict(first_date=dates[0], second_date=dates[1],
                first_input=args.first.name, second_input=args.second.name)
    gap = abs((args.second_date - args.first_date).days)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(driver='GTiff', crs=profile['crs'], transform=profile['transform'],
                    width=profile['width'], height=profile['height'], compress='deflate')
    with rasterio.open(args.output / 'composite.tif', 'w', count=4, dtype='float32', nodata=np.nan, **metadata) as out:
        out.write(result)
        out.descriptions = BAND_NAMES
        out.update_tags(**tags, method='clear observations from two dates; see source_date.tif')
    with rasterio.open(args.output / 'source_date.tif', 'w', count=1, dtype='uint8', nodata=0, **metadata) as out:
        out.write(source, 1)
        out.write_colormap(1, {0: (105, 105, 105), 1: (38, 139, 184), 2: (237, 168, 65)})
        out.update_tags(**tags, classes='0: unknown; 1: image A; 2: image B')
    summary = dict(**tags, days_between_acquisitions=gap, pixels=int(source.size),
                   source_a_pixels=int((source == 1).sum()), source_b_pixels=int((source == 2).sum()),
                   unknown_pixels=int((source == 0).sum()))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    preview(args.output / 'comparison.png', (first, second, result), dates, gap)


if __name__ == '__main__':
    main()
