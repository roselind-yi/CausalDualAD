"""Plan D 的语义保持受控干预。

输入预期为按通道标准化后的 (T, C) 或 (B, W, C) NumPy 数组。
所有函数都返回副本，不修改调用方数据。
"""

import math

import numpy as np
import torch


SUPPORTED_INTERVENTIONS = (
    "scale",
    "offset",
    "gaussian_noise",
    "channel_dropout",
)


def _channel_axis(data):
    if data.ndim not in (2, 3):
        raise ValueError(f"干预输入必须是 (T,C) 或 (B,W,C)，当前 shape={data.shape}")
    return data.ndim - 1


def _select_channels(n_features, fraction, rng):
    count = max(1, min(n_features, int(math.ceil(n_features * fraction))))
    return np.sort(rng.choice(n_features, size=count, replace=False))


def apply_intervention(data, kind, strength, seed=42, affected_fraction=0.5):
    """对标准化数据施加确定性受控干预。

    strength=0 时严格返回数值相同的副本。scale/offset 默认影响一半通道；
    noise 影响全部值；dropout 的 strength 同时表示丢失通道比例。
    """
    x = np.asarray(data, dtype=np.float32)
    _channel_axis(x)
    if kind not in SUPPORTED_INTERVENTIONS:
        raise ValueError(f"未知干预 {kind}，可选 {SUPPORTED_INTERVENTIONS}")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength 必须在 [0, 1]")
    if not 0.0 < affected_fraction <= 1.0:
        raise ValueError("affected_fraction 必须在 (0, 1]")

    out = x.copy()
    if strength == 0:
        return out

    rng = np.random.default_rng(seed)
    n_features = x.shape[-1]

    if kind == "gaussian_noise":
        noise = rng.normal(0.0, strength, size=x.shape).astype(np.float32)
        return out + noise

    if kind == "channel_dropout":
        channels = _select_channels(n_features, strength, rng)
        out[..., channels] = 0.0
        return out

    channels = _select_channels(n_features, affected_fraction, rng)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=len(channels))

    if kind == "scale":
        factors = 1.0 + strength * signs
        out[..., channels] *= factors
    elif kind == "offset":
        out[..., channels] += strength * signs
    return out


def apply_torch_intervention(x, kind, strength, affected_fraction=0.5):
    """训练时使用的 Torch 干预，保持设备与 dtype，不修改原张量。"""
    if x.ndim != 3:
        raise ValueError(f"训练干预输入必须是 (B,W,C)，当前 shape={tuple(x.shape)}")
    if kind not in SUPPORTED_INTERVENTIONS:
        raise ValueError(f"未知干预 {kind}")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength 必须在 [0, 1]")
    if strength == 0:
        return x.clone()

    out = x.clone()
    n_features = x.shape[-1]
    if kind == "gaussian_noise":
        return out + torch.randn_like(out) * strength

    if kind == "channel_dropout":
        count = max(1, min(n_features, int(math.ceil(n_features * strength))))
        channels = torch.randperm(n_features, device=x.device)[:count]
        out[..., channels] = 0.0
        return out

    count = max(1, min(n_features, int(math.ceil(n_features * affected_fraction))))
    channels = torch.randperm(n_features, device=x.device)[:count]
    signs = torch.where(
        torch.rand(count, device=x.device) < 0.5,
        torch.full((count,), -1.0, device=x.device, dtype=x.dtype),
        torch.ones(count, device=x.device, dtype=x.dtype),
    )
    if kind == "scale":
        out[..., channels] *= 1.0 + strength * signs
    elif kind == "offset":
        out[..., channels] += strength * signs
    return out

