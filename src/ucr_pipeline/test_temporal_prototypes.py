import torch
from .model import MultiScalePrototypeMatchingPath


def test_temporal_scale_changes_representation_and_covers_tail():
    path = MultiScalePrototypeMatchingPath(1, scales=(2,), prototypes_per_scale=1, temporal_scales=True)
    with torch.no_grad():
        path.prototypes['scale_2'].zero_()
    x = torch.tensor([[[0.], [4.], [6.]]], requires_grad=True)
    y = path(x)
    torch.testing.assert_close(y, torch.tensor([[[2.], [2.], [6.]]]))
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_scale_one_matches_legacy_and_multichannel_shape():
    legacy = MultiScalePrototypeMatchingPath(3, scales=(1,))
    temporal = MultiScalePrototypeMatchingPath(3, scales=(1,), temporal_scales=True)
    temporal.load_state_dict(legacy.state_dict())
    x = torch.rand(2, 11, 3)
    torch.testing.assert_close(legacy(x), temporal(x))
