"""Download the aligned Landsat and Sentinel-1 crops for the hybrid experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from fetch_landsat_composite import BANDS, CRS, SCENES


RADAR = 'S1D_IW_GRDH_1SDV_20260929T002000_20260929T002025_004785_008F91_rtc'
REFERENCE = 'LC08_L2SP_141044_20261021_02_T1'
WINDOWS = {'train_1': (192, 64), 'train_2': (256, 64), 'train_3': (320, 0),
           'validation': (384, 64), 'test': (72, 40)}


def fetch(job):
    path, collection, item, bands, bounds = job
    query = urlencode([
        ('collection', collection), ('item', item),
        ('dst_crs', CRS), ('coord_crs', CRS),
        *(('assets', band) for band in bands),
        ('resampling', 'nearest'), ('reproject', 'nearest'),
        ('return_mask', 'true' if collection == 'sentinel-1-rtc' else 'false'),
    ])
    endpoint = f'https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/{bounds}/640x640.tif'
    limit = 10 * 1024 * 1024
    with urlopen(f'{endpoint}?{query}', timeout=90) as response:
        data = response.read(limit + 1)
    if len(data) > limit or data[:4] not in (b'II*\x00', b'MM\x00*'):
        raise ValueError(f'{item}: expected a TIFF response within 10 MiB')
    path.write_bytes(data)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--test-only', action='store_true',
                        help='Download only the held-out window for inference with the included checkpoint')
    args = parser.parse_args()
    jobs = []
    windows = {'test': WINDOWS['test']} if args.test_only else WINDOWS
    for name, (x, y) in windows.items():
        directory = args.output / name
        directory.mkdir(parents=True, exist_ok=True)
        left, top = 105195 + 300 * x, 2609265 - 300 * y
        bounds = f'{left},{top - 19200},{left + 19200},{top}'
        items = [*SCENES.items(), ('radar', RADAR)]
        if name == 'test':
            items.append(('reference', REFERENCE))
        for label, item in items:
            radar = label == 'radar'
            jobs.append((directory / f'{label}.tif', 'sentinel-1-rtc' if radar else 'landsat-c2-l2',
                         item, ('vv', 'vh') if radar else BANDS, bounds))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, jobs))


if __name__ == '__main__':
    main()
