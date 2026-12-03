"""最小重构基线的回归测试。"""

import tempfile
import unittest

import numpy as np

from .reconstruction_baseline import MeanReconstructionBaseline


class ReconstructionBaselineTests(unittest.TestCase):
    def test_channel_mean_reconstruction_and_max_score(self):
        train = np.array([[0.0, 10.0], [2.0, 12.0]], dtype=np.float32)
        test = np.array([[1.0, 11.0], [5.0, 20.0]], dtype=np.float32)
        model = MeanReconstructionBaseline().fit(train)
        np.testing.assert_allclose(model.reconstruct(test), [[1.0, 11.0], [1.0, 11.0]])
        np.testing.assert_allclose(model.score(test), [0.0, 9.0])

    def test_save_and_load_preserves_scores(self):
        model = MeanReconstructionBaseline().fit(np.arange(12).reshape(6, 2))
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/model.json"
            model.save(path)
            restored = MeanReconstructionBaseline.load(path)
            data = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32)
            np.testing.assert_allclose(model.score(data), restored.score(data))


if __name__ == "__main__":
    unittest.main()
def test_window_scores_match_max_pool_full_overlap_average():
    from .reconstruction_baseline import window_max_full_scores
    scores = np.asarray([1, 5, 2, 3], dtype=np.float32)
    np.testing.assert_allclose(window_max_full_scores(scores, 2), [5, 5, 4, 3])

