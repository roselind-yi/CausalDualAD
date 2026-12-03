import torch
from .ablation import AblationDualPathModel
from .config import default_config


def test_decoder_config_and_reload():
    config = default_config()
    config['model_params'].update(hidden_dim=16, num_layers=1, n_features=3)
    old = AblationDualPathModel(config)
    assert isinstance(old.reconstruction_path.decoder[-1], torch.nn.Tanh)
    config['model_params']['decoder_activation'] = 'linear'
    model = AblationDualPathModel(config).eval()
    restored = AblationDualPathModel(config).eval()
    restored.load_state_dict(model.state_dict())
    assert isinstance(restored.reconstruction_path.decoder[-1], torch.nn.Identity)
    x = torch.randn(2, 64, 3)
    with torch.no_grad():
        assert torch.equal(model(x)['fused_score'], restored(x)['fused_score'])
