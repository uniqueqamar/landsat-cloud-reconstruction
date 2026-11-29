import numpy as np
import pytest

from landsat_hybrid import evaluate_gaps
from multimodal_gan import samples, training_crop


def test_landsat_training_excludes_uncovered_targets_and_hides_unlabelled_gaps(tmp_path):
    split = tmp_path / 'train'
    split.mkdir()
    observed = np.full((4, 4, 4), .7, dtype=np.float32)
    target = np.full_like(observed, .35)
    radar = np.ones((3, 4, 4), dtype=np.float32)
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, :2] = True
    radar[2, 1, 1] = 0
    np.savez(split / 'patch.npz', observed=observed, target=target, radar=radar, mask=mask)

    sample = next(samples(tmp_path, 'landsat', 'train'))
    assert np.isnan(sample.target[:, 1, 1]).all()
    assert np.isfinite(sample.target[:, 1, 0]).all()

    for guided in (False, True):
        features, labels, context, truth, _ = training_crop(
            sample, np.random.default_rng(42), guided,
        )
        unlabelled = features[:, 4:5].bool() & ~labels
        assert labels.sum() == 1
        assert unlabelled.sum() == 1
        assert not (context * unlabelled).any()
        assert not (truth * unlabelled).any()


def test_optical_ablation_uses_the_same_reference_valid_gaps():
    source = np.array([[1, 3, 3], [2, 0, 1]], dtype=np.uint8)
    composite = np.full((4, *source.shape), .4, dtype=np.float32)
    composite[:, (source == 0) | (source == 3)] = np.nan
    reference = np.full_like(composite, .5)
    reference[:, 0, 2] = np.nan
    guided = np.full_like(composite, .6)
    optical = np.full_like(composite, .75)
    mean = np.full((4, 1, 1), .4, dtype=np.float32)

    scores = evaluate_gaps(reference, composite, guided, source, mean, optical)
    assert {score['masked_pixel_count'] for score in scores.values()} == {1}
    assert scores['optical_gan']['masked_mae'] == pytest.approx(.25)
    assert scores['gan']['masked_mae'] == pytest.approx(.1)
