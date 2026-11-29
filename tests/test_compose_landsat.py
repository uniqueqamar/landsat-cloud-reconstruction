import numpy as np

from compose_landsat import mosaic


def test_mosaic_prefers_primary_clear_values_and_preserves_missing_pixels():
    a = np.full((4, 2, 2), .125, dtype=np.float32)
    b = np.full_like(a, .5)
    first_clear = np.array([[True, False], [True, False]])
    second_clear = np.array([[True, True], [False, False]])
    composite, provenance = mosaic(a, b, first_clear, second_clear)
    np.testing.assert_array_equal(provenance, [[1, 2], [1, 0]])
    np.testing.assert_array_equal(composite[:, provenance == 1], a[:, provenance == 1])
    np.testing.assert_array_equal(composite[:, provenance == 2], b[:, provenance == 2])
    assert np.isnan(composite[:, provenance == 0]).all()
