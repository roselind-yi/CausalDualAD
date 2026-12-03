import numpy as np
from .model import create_dataloader
from .trainer import UCRTrainer


def test_limited_windows_cover_split_without_joining_points():
    data = np.arange(100, dtype=np.float32).reshape(-1, 1)
    loader = create_dataloader(data, window_size=8, batch_size=2, shuffle=False)
    limited = UCRTrainer._limit_windows(loader, 5, False)
    windows = [limited.dataset[i].numpy().reshape(-1) for i in range(5)]
    assert windows[0][0] == 0
    assert windows[-1][-1] == 99
    assert all(np.all(np.diff(window) == 1) for window in windows)
    assert len(set(window[0] for window in windows)) == 5
