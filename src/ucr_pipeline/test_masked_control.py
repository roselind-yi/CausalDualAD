import numpy as np
import torch
from .run_masked_control import hide_center, detect_center, CenterModel
from .config import default_config


def test_mask_hides_all_target_channels_without_mutating_input():
    x = torch.ones(2, 64, 3)
    masked = hide_center(x)
    assert (masked[:, 28:36] == 0).all()
    assert (masked[:, :28] == 1).all() and (masked[:, 36:] == 1).all()
    assert (x == 1).all()


def test_block_scoring_covers_boundaries_and_tail_without_time_shift():
    class ZeroReconstruction(torch.nn.Module):
        def forward(self, x):
            return {'reconstruction': torch.zeros_like(x)}
    for length in (8, 9, 17, 64, 71):
        data = np.arange(length * 2, dtype=np.float32).reshape(length, 2)
        np.testing.assert_array_equal(detect_center(ZeroReconstruction(), data), abs(data).max(axis=1))


def test_hidden_target_cannot_leak_through_fft_or_encoder():
    config = default_config()
    config['model_params'].update(n_features=3, window_size=64, hidden_dim=12,
        num_layers=1, hide_center=True, disable_prototype=True,
        disable_uncertainty_loss=True, decoder_activation='linear')
    model = CenterModel(config).eval()
    x = torch.randn(2, 64, 3)
    changed = x.clone()
    changed[:, 28:36] += 100
    with torch.no_grad():
        first, second = model(x), model(changed)
    torch.testing.assert_close(first['reconstruction'], second['reconstruction'], rtol=0, atol=0)
    assert model.compute_loss(second, changed)['total_loss'] > model.compute_loss(first, x)['total_loss']
