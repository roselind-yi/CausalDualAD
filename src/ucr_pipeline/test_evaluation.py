"""评估协议的轻量回归测试。"""

import unittest

import numpy as np

from .evaluation import UCREvaluator


class EvaluationProtocolTests(unittest.TestCase):
    def setUp(self):
        self.evaluator = UCREvaluator()

    def test_reports_pointwise_auprc_not_fake_vus(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        metrics = self.evaluator.evaluate(scores, labels)
        self.assertAlmostEqual(metrics["auroc"], 1.0)
        self.assertAlmostEqual(metrics["auprc"], 1.0)
        self.assertNotIn("vus_roc", metrics)
        self.assertNotIn("vus_pr", metrics)

    def test_top_k_does_not_bridge_disjoint_anomaly_intervals(self):
        labels = np.zeros(100, dtype=int)
        labels[10:12] = 1
        labels[88:90] = 1
        scores = np.zeros(100)
        scores[50] = 10.0  # 两个异常区间之间的正常点
        top_k = self.evaluator.compute_top_k(scores, labels, k_values=(1,), tolerance=0)
        self.assertEqual(top_k["top_1"], 0.0)

    def test_top_k_hits_either_real_interval(self):
        labels = np.zeros(100, dtype=int)
        labels[10:12] = 1
        labels[88:90] = 1
        scores = np.zeros(100)
        scores[89] = 10.0
        top_k = self.evaluator.compute_top_k(scores, labels, k_values=(1,), tolerance=0)
        self.assertEqual(top_k["top_1"], 1.0)


if __name__ == "__main__":
    unittest.main()
