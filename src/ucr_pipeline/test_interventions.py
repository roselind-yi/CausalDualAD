"""Plan D 受控干预的回归测试。"""

import unittest

import numpy as np
import torch

from .interventions import apply_intervention, apply_torch_intervention


class InterventionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(120, dtype=np.float32).reshape(30, 4)

    def test_zero_strength_is_identity_copy(self):
        y = apply_intervention(self.x, "scale", 0.0, seed=1)
        np.testing.assert_array_equal(y, self.x)
        self.assertIsNot(y, self.x)

    def test_seed_is_reproducible(self):
        a = apply_intervention(self.x, "gaussian_noise", 0.2, seed=7)
        b = apply_intervention(self.x, "gaussian_noise", 0.2, seed=7)
        np.testing.assert_array_equal(a, b)

    def test_channel_dropout_sets_whole_channels_to_zero(self):
        y = apply_intervention(self.x, "channel_dropout", 0.5, seed=3)
        dropped = np.where(np.all(y == 0.0, axis=0))[0]
        self.assertEqual(len(dropped), 2)

    def test_input_is_not_modified(self):
        before = self.x.copy()
        apply_intervention(self.x, "offset", 0.4, seed=9)
        np.testing.assert_array_equal(self.x, before)

    def test_rejects_invalid_strength(self):
        with self.assertRaises(ValueError):
            apply_intervention(self.x, "scale", 1.1)

    def test_torch_intervention_preserves_shape_and_input(self):
        x = torch.randn(2, 8, 4)
        before = x.clone()
        y = apply_torch_intervention(x, "channel_dropout", 0.5)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.equal(x, before))
        self.assertEqual(int(torch.all(y == 0, dim=(0, 1)).sum()), 2)


if __name__ == "__main__":
    unittest.main()

