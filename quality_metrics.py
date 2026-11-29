"""Masked spectral and spatial metrics for optical cloud reconstruction."""
import numpy as np


class MaskedQuality:
    def __init__(self):
        self.absolute = self.squared = self.sam = self.ndvi = 0.0
        self.band_absolute = np.zeros(4, dtype=np.float64)
        self.pixels = 0
        self.spectral_pixels = 0
        self.ndvi_pixels = 0

    def add(self, prediction, reference, mask):
        p = np.asarray(prediction, dtype=np.float64)
        r = np.asarray(reference, dtype=np.float64)
        m = np.asarray(mask, dtype=bool)
        if p.shape != r.shape or p.ndim != 3 or p.shape[0] != 4 or m.shape not in (p.shape[1:], (1, *p.shape[1:])):
            raise ValueError('Expected matching (4,H,W) reflectance and (H,W) mask')
        selected = m.reshape(p.shape[1:])
        if not np.any(selected):
            return
        a, b = p[:, selected], r[:, selected]
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Nonfinite reflectance inside mask')
        diff = a - b
        self.absolute += np.abs(diff).sum()
        self.squared += np.square(diff).sum()
        self.band_absolute += np.abs(diff).sum(axis=1)
        self.pixels += a.shape[1]
        norms = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
        good = norms > 1e-12
        if np.any(good):
            cos = np.clip(np.sum(a[:, good] * b[:, good], axis=0) / norms[good], -1, 1)
            self.sam += np.arccos(cos).sum()
            self.spectral_pixels += int(good.sum())
        # Band indices two and three store red and near infrared.
        dp, dr = a[3] + a[2], b[3] + b[2]
        good = (np.abs(dp) > 1e-8) & (np.abs(dr) > 1e-8)
        if np.any(good):
            self.ndvi += np.abs((a[3, good] - a[2, good]) / dp[good] - (b[3, good] - b[2, good]) / dr[good]).sum()
            self.ndvi_pixels += int(good.sum())

    def result(self):
        if not self.pixels:
            raise ValueError('No masked pixels available for quality metrics')
        n = self.pixels * 4
        return dict(masked_mae=self.absolute / n,
                    masked_rmse=float(np.sqrt(self.squared / n)),
                    masked_psnr_unit_range_db=float(-10 * np.log10(max(self.squared / n, 1e-12))),
                    per_band_masked_mae=dict(zip(('blue', 'green', 'red', 'near_infrared'), (self.band_absolute / self.pixels).tolist())),
                    masked_sam_degrees=float(np.degrees(self.sam / self.spectral_pixels)) if self.spectral_pixels else None,
                    masked_ndvi_mae=self.ndvi / self.ndvi_pixels if self.ndvi_pixels else None,
                    masked_pixel_count=self.pixels,
                    sam_valid_pixel_count=self.spectral_pixels,
                    ndvi_valid_pixel_count=self.ndvi_pixels)


class InteriorDetail:
    """Score signed reflectance gradients between neighboring interior pixels."""

    def __init__(self):
        self.values = np.zeros(6, dtype=np.float64)

    def add(self, prediction, reference, interior):
        for axis in (0, 1):
            along = np.moveaxis(interior, axis, -1)
            pairs = along[..., 1:] & along[..., :-1]
            pairs = np.moveaxis(pairs, -1, axis)
            estimate = np.diff(prediction, axis=axis + 1)[:, pairs].astype(np.float64)
            truth = np.diff(reference, axis=axis + 1)[:, pairs].astype(np.float64)
            self.values += (
                estimate.size, np.abs(estimate - truth).sum(), np.vdot(estimate, truth),
                np.square(estimate).sum(), np.square(truth).sum(), np.abs(truth).sum(),
            )

    def result(self):
        count, error, dot, estimated_energy, reference_energy, mean_baseline_error = self.values
        return {
            'gradient_values': int(count),
            'gradient_mae': float(error / count) if count else None,
            'zero_gradient_baseline_mae': float(mean_baseline_error / count) if count else None,
            'gradient_cosine': float(dot / np.sqrt(estimated_energy * reference_energy))
            if estimated_energy and reference_energy else None,
            'gradient_rms_ratio': float(np.sqrt(estimated_energy / reference_energy))
            if reference_energy else None,
        }
