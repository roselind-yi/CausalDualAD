import numpy as np
from .diagnose_bachelor_scoring import aggregate_windows


def test_pointwise_overlap_preserves_time_alignment():
    values = np.array([[1., 2., 3.], [4., 5., 6.]])
    total, count = aggregate_windows(values, [0, 1], 4, 'pointwise')
    np.testing.assert_array_equal(count, [1, 2, 2, 1])
    np.testing.assert_array_equal(total / count, [1, 3, 4, 6])
    total, count = aggregate_windows(values, [0, 1], 4, 'max_full')
    np.testing.assert_array_equal(total / count, [3, 4.5, 4.5, 6])
