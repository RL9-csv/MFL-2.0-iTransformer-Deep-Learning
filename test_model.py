import torch

from model import ITransformer


def test_output_has_one_value_per_sensor():
    model = ITransformer().eval()
    x = torch.randn(4, 10, 10)

    assert model(x).shape == (4, 10)


def test_zero_correction_equals_baseline():
    model = ITransformer(out_scale=2.0).eval()
    torch.nn.init.zeros_(model.head.weight)
    torch.nn.init.zeros_(model.head.bias)
    x = torch.randn(4, 10, 10)

    expected = (x.mean(dim=1) - x[:, -1, :]) * 2.0

    assert torch.allclose(model(x), expected)
