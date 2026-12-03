"""Check actual scalar residual prototype semantics, without benchmark labels."""
import torch
from .model import MultiScalePrototypeMatchingPath


def test_scalar_prototype_does_not_encode_temporal_order():
    model = MultiScalePrototypeMatchingPath(1, scales=(1,), prototypes_per_scale=2,
                                            temporal_scales=True)
    with torch.no_grad():
        model.prototypes['scale_1'].copy_(torch.tensor([[0., 1.]]))
    x = torch.tensor([[[.1], [.9], [.2], [.8]]])
    order = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(model(x[:, order]), model(x)[:, order])


def test_matching_loss_can_push_residual_away_from_zero():
    model = MultiScalePrototypeMatchingPath(1, scales=(1,), prototypes_per_scale=1,
                                            temporal_scales=True)
    with torch.no_grad():
        model.prototypes['scale_1'].fill_(.5)
    residual = torch.tensor([[[.1]]], requires_grad=True)
    model(residual).mean().backward()
    # Gradient descent on this loss increases residual .1 toward prototype .5.
    assert residual.grad.item() == -1.


def test_scalar_distance_is_not_monotonic_in_residual():
    model = MultiScalePrototypeMatchingPath(1, scales=(1,), prototypes_per_scale=2,
                                            temporal_scales=True)
    with torch.no_grad():
        model.prototypes['scale_1'].copy_(torch.tensor([[0., 1.]]))
    scores = model(torch.tensor([[[.5], [1.]]]))
    assert scores[0, 0, 0] > scores[0, 1, 0]
