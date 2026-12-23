"""Compact sequence models for one-step regression."""

import torch
from torch import nn
from torch.nn import functional as F


class CausalConv(nn.Conv1d):
    def forward(self, x):
        return super().forward(F.pad(x, (self.dilation[0] * (self.kernel_size[0] - 1), 0)))


class Forecaster(nn.Module):
    def __init__(self, features=1, width=16):
        super().__init__()
        self.encoder = nn.Sequential(
            CausalConv(features, width, 3, dilation=1), nn.ReLU(),
            CausalConv(width, width, 3, dilation=2), nn.ReLU(),
        )
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        return self.head(self.encoder(x.transpose(1, 2))[:, :, -1]).squeeze(-1)


class LSTMForecaster(nn.Module):
    def __init__(self, features=1, width=16):
        super().__init__()
        self.encoder = nn.LSTM(features, width, batch_first=True)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        sequence, _ = self.encoder(x)
        return self.head(sequence[:, -1]).squeeze(-1)
