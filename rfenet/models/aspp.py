"""Atrous Spatial Pyramid Pooling (DeepLabV3, paper reference [24])."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNReLU


class ASPP(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 256, output_stride: int = 8, dropout: float = 0.1):
        super().__init__()
        rates = [1, 6, 12, 18] if output_stride == 8 else [1, 12, 24, 36]
        self.branches = nn.ModuleList()
        self.branches.append(ConvBNReLU(in_channels, out_channels, 1))
        for rate in rates[1:]:
            self.branches.append(
                ConvBNReLU(in_channels, out_channels, 3, dilation=rate, padding=rate)
            )
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBNReLU(in_channels, out_channels, 1),
        )
        self.project = ConvBNReLU(out_channels * (len(rates) + 1), out_channels, 1)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        feats = [branch(x) for branch in self.branches]
        pooled = self.global_pool(x).expand(-1, -1, h, w)
        feats.append(pooled)
        return self.dropout(self.project(torch.cat(feats, dim=1)))
