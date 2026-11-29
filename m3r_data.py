"""Read M3R-CR optical, mask, and SAR inputs on one georeferenced grid."""
import csv

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


def read_optical(path, expected_grid=None):
    with rasterio.open(path) as image:
        if image.crs is None or image.count != 4 or max(image.shape) > 512:
            raise ValueError(f"{path}: expected a georeferenced four-band patch up to 512×512")
        actual_grid = image.crs, image.transform, image.height, image.width
        if expected_grid is not None and actual_grid != expected_grid:
            raise ValueError(f"{path}: CRS, affine transform or shape differs from the reference")
        bands = image.read(masked=True, out_dtype="float32").filled(np.nan)
    return bands, actual_grid


def radar_on_grid(path, reference_grid):
    crs, transform, height, width = reference_grid
    with rasterio.open(path) as source:
        if source.crs is None or source.count != 2:
            raise ValueError(f"{path}: expected a georeferenced two-band SAR TIFF")
        raw = source.read(masked=True, out_dtype="float32").filled(np.nan)
        floor = np.array([-25, -32.5], dtype=np.float32)[:, None, None]
        normalized = np.clip((raw - floor) / -floor, 0, 1)
        projected = np.full((2, height, width), np.nan, dtype=np.float32)
        for channel in range(2):
            reproject(
                normalized[channel], projected[channel],
                src_crs=source.crs, src_transform=source.transform, src_nodata=np.nan,
                dst_crs=crs, dst_transform=transform, dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
    valid = np.isfinite(projected).all(axis=0)
    if not valid.any():
        raise ValueError(f"{path}: SAR has no valid overlap with the optical patch")
    projected[:, ~valid] = 0.5
    return projected - 0.5, valid[None]


def read_cloud_mask(path, shape):
    mask = np.load(path, allow_pickle=False)
    if mask.shape != shape or not np.isin(mask, (0, 1)).all():
        raise ValueError(f"{path}: expected a binary mask matching the optical grid")
    return mask.astype(bool)


def load_m3r_sample(root, split):
    """Load the unique public example and check the cloudy and clear grids."""
    with (root / f"one_{split}_sample.csv").open(newline="") as source:
        entries = {tuple(row) for row in csv.reader(source) if row}
    if len(entries) != 1:
        raise ValueError(f"Expected one unique upstream {split} example")
    reference, cloudy, sar, _, cloud_mask = [root / split / name for name in entries.pop()]
    target, optical_grid = read_optical(reference)
    observed, _ = read_optical(cloudy, optical_grid)
    observed = np.clip(observed, 0, 10000) / 10000
    target = np.clip(target, 0, 10000) / 10000
    mask = read_cloud_mask(cloud_mask, observed.shape[1:])
    if not mask.any():
        raise ValueError(f"{cloud_mask}: no masked pixels")
    radar, valid = radar_on_grid(sar, optical_grid)
    with rasterio.open(reference) as source:
        profile = source.profile
    return reference.stem, observed, target, mask, np.concatenate((radar, valid), axis=0), profile
