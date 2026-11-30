"""CNN nhỏ gọn cho nhận dạng cảm xúc khuôn mặt."""
from __future__ import annotations

import torch
from torch import nn


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """[Conv3x3 - BN - ReLU] x2 + MaxPool2."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class EmotionCNN(nn.Module):
    """4 khối conv (32-64-128-256) + AdaptiveAvgPool + Dropout + Linear.

    Input : [B, 3, S, S] với S >= 16 (adaptive pooling nên S tuỳ ý)
    Output: logits [B, num_classes]
    """

    def __init__(self, num_classes: int = 7, dropout: float = 0.5) -> None:
        super().__init__()
        chans = [3, 32, 64, 128, 256]
        self.features = nn.Sequential(
            *[_conv_block(chans[i], chans[i + 1]) for i in range(4)]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))
