import numpy as np
from .run_frozen_residual_prototypes import nearest_distance, pooled_residual, fit_centers


def test_nearest_center_matches_exhaustive_distance():
    rng = np.random.default_rng(42)
    values = rng.normal(size=(2, 64, 3)).astype(np.float32)
    centers = rng.normal(size=(3, 8)).astype(np.float32)
    expected = abs(values[..., None] - centers).min(axis=-1)
    np.testing.assert_array_equal(nearest_distance(values, centers), expected)


def test_block_mean_preserves_channel_and_time_alignment():
    values = np.arange(16, dtype=np.float32).reshape(1, 8, 2)
    actual = pooled_residual(values, 2)
    np.testing.assert_array_equal(actual[0, :2], [[1, 2], [1, 2]])
    np.testing.assert_array_equal(actual[0, -2:], [[13, 14], [13, 14]])


def test_constant_residual_centers_remain_finite():
    centers = fit_centers(np.zeros((2, 64, 3), dtype=np.float32), 8)
    assert centers.shape == (3, 8)
    np.testing.assert_array_equal(centers, 0)
