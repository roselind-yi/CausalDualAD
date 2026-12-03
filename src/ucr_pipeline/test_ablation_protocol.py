"""验证消融只移除目标组件，不暗中更改通道评分协议。"""

import torch

from .ablation import AblationDualPathModel
from .config import default_config
from .model import DualPathModel


def test_fixed_fusion_matches_main_with_identical_weights():
    config = default_config()
    config['model_params'].update(n_features=3, window_size=16,
                                  aggregate='max', use_fixed_weights=True,
                                  fixed_recon_weight=0.5, fixed_proto_weight=0.5)
    main = DualPathModel(config).eval()
    ablation = AblationDualPathModel(config).eval()
    ablation.load_state_dict(main.state_dict())
    x = torch.randn(2, 16, 3)
    with torch.no_grad():
        expected = main(x)
        actual = ablation(x)
    torch.testing.assert_close(actual['fused_score'], expected['fused_score'])
    expected_losses = main.compute_loss(expected, x)
    actual_losses = ablation.compute_loss(actual, x)
    for name in expected_losses:
        torch.testing.assert_close(actual_losses[name], expected_losses[name])


def test_no_prototype_is_pure_max_channel_reconstruction_score():
    config = default_config()
    config['model_params'].update(n_features=3, window_size=16,
                                  aggregate='max', disable_prototype=True)
    model = AblationDualPathModel(config).eval()
    x = torch.randn(2, 16, 3)
    output = model(x)
    expected = (x - output['reconstruction']).abs().max(dim=2).values
    torch.testing.assert_close(output['fused_score'], expected)
    losses = model.compute_loss(output, x)
    torch.testing.assert_close(losses['total_loss'], losses['recon_loss'])
