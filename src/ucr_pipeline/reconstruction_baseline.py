"""多变量时序异常检测的最小重构基线。

基线只从训练集估计每个通道的正常中心，用该中心重构测试序列，
并取通道绝对重构误差的最大值作为点级异常分数。它不使用测试标签，
也不包含原型匹配或自适应融合，适合与 DualPath 做可解释的最低对照。
"""

import json

import numpy as np


class MeanReconstructionBaseline:
    """按通道均值重构的无训练参数基线。"""

    def __init__(self):
        self.channel_mean = None

    def fit(self, train_data):
        data = _as_2d(train_data)
        self.channel_mean = np.mean(data, axis=0).astype(np.float32)
        return self

    def reconstruct(self, data):
        if self.channel_mean is None:
            raise RuntimeError("基线尚未 fit")
        data = _as_2d(data)
        if data.shape[1] != self.channel_mean.shape[0]:
            raise ValueError("输入通道数与训练数据不一致")
        return np.broadcast_to(self.channel_mean, data.shape).copy()

    def score(self, data, aggregate="max"):
        errors = np.abs(_as_2d(data) - self.reconstruct(data))
        if aggregate == "max":
            return errors.max(axis=1).astype(np.float32)
        if aggregate == "mean":
            return errors.mean(axis=1).astype(np.float32)
        raise ValueError("aggregate 必须是 max 或 mean")

    def state_dict(self):
        if self.channel_mean is None:
            raise RuntimeError("基线尚未 fit")
        return {"channel_mean": self.channel_mean.tolist()}

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.state_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        model = cls()
        model.channel_mean = np.asarray(state["channel_mean"], dtype=np.float32)
        return model


def _as_2d(data):
    array = np.asarray(data, dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError("时序数据必须是 (T,) 或 (T,C)")
    return array


def window_max_full_scores(scores, window_size):
    """与主模型一致：窗口内 max，再向窗口全体点回填并取重叠均值。"""
    scores = np.asarray(scores, dtype=np.float32)
    if scores.ndim != 1 or not 1 <= window_size <= len(scores):
        raise ValueError("需要一维分数且窗口长度位于 [1, 序列长度]")
    pooled = np.lib.stride_tricks.sliding_window_view(scores, window_size).max(axis=1)
    total = np.zeros(len(scores), dtype=np.float64)
    count = np.zeros(len(scores), dtype=np.float64)
    for start, value in enumerate(pooled):
        total[start:start + window_size] += value
        count[start:start + window_size] += 1
    return (total / count).astype(np.float32)
