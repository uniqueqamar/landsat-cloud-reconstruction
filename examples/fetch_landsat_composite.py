"""Download aligned optical and QA bands for the Landsat composite example."""
import argparse
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


SCENES = {
    'A': 'LC09_L2SP_141044_20260927_02_T1',
    'B': 'LC08_L2SP_141044_20261005_02_T1',
}
BANDS = ('blue', 'green', 'red', 'nir08', 'qa_pixel', 'qa_radsat')
CRS = 'EPSG:32645'
ENDPOINT = ('https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/'
            '155085,2526555,174285,2545755/640x640.tif')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    limit = 10 * 1024 * 1024
    for name, item in SCENES.items():
        query = urlencode([
            ('collection', 'landsat-c2-l2'), ('item', item),
            ('dst_crs', CRS), ('coord_crs', CRS),
            *(('assets', band) for band in BANDS),
            ('resampling', 'nearest'), ('reproject', 'nearest'), ('return_mask', 'false'),
        ])
        with urlopen(f'{ENDPOINT}?{query}', timeout=60) as response:
            data = response.read(limit + 1)
        if len(data) > limit or data[:4] not in (b'II*\x00', b'MM\x00*'):
            raise ValueError(f'{item}: expected a TIFF response within 10 MiB')
        path = args.output / f'{name}.tif'
        path.write_bytes(data)
        print(path)


if __name__ == '__main__':
    main()
