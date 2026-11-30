import pytest
import torch
from torch import nn

from emotion.models import EmotionCNN


@pytest.mark.parametrize("size", [112, 48])
def test_output_shape_for_two_input_sizes(size):
    model = EmotionCNN(num_classes=7).eval()
    out = model(torch.randn(2, 3, size, size))
    assert out.shape == (2, 7)


def test_parameter_count_is_small():
    n = sum(p.numel() for p in EmotionCNN().parameters())
    assert 1_000_000 < n < 2_000_000


def test_can_overfit_tiny_batch():
    torch.manual_seed(0)
    model = EmotionCNN(num_classes=7, dropout=0.0)  # tắt dropout để overfit ổn định
    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 7, (8,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    model.train()
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
        if first is None:
            first = loss.item()
    assert loss.item() < 0.2 * first
