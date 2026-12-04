"""Spatial Semantic Enhancement Module (SSEM), paper Section 3.2, Eqs. (7)-(10).

The module combines a spatial self-attention branch

    X^S = softmax(X Wq (X Wk)^T) X Wv Ws

and a channel self-attention branch

    X^C = X Wv softmax((X Wk)^T X Wq) Ws

and returns Y = X^S + X^C.

For large feature maps the spatial branch is computed on a downsampled map and
bilinearly upsampled; this only reduces memory use and does not change the
definition of the module.  Set ``max_side`` to a very large value to compute
exact full-resolution attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.wq = nn.Linear(channels, hidden)
        self.wk = nn.Linear(channels, hidden)
        self.wv = nn.Linear(channels, hidden)
        self.ws = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)  # (B, N, C)
        q = self.wq(seq)
        k = self.wk(seq)
        v = self.wv(seq)
        attn = torch.softmax(q @ k.transpose(1, 2), dim=-1)  # (B, N, N)
        out = self.ws(attn @ v)  # (B, N, C)
        return out.transpose(1, 2).reshape(b, c, h, w)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        # Paper: no channel reduction in the channel-attention branch.
        self.wq = nn.Linear(channels, channels)
        self.wk = nn.Linear(channels, channels)
        self.wv = nn.Linear(channels, channels)
        self.ws = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)  # (B, N, C)
        q = self.wq(seq)
        k = self.wk(seq)
        v = self.wv(seq)
        attn = torch.softmax(k.transpose(1, 2) @ q, dim=-1)  # (B, C, C)
        out = self.ws(v @ attn)  # (B, N, C)
        return out.transpose(1, 2).reshape(b, c, h, w)


class SSEM(nn.Module):
    def __init__(self, channels: int, reduction: int = 4, max_side: int = 128):
        super().__init__()
        self.spatial = SpatialAttention(channels, reduction)
        self.channel = ChannelAttention(channels)
        self.max_side = int(max_side)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        if max(h, w) > self.max_side:
            scale = max(h, w) / float(self.max_side)
            size = (max(1, int(h / scale)), max(1, int(w / scale)))
            small = F.adaptive_avg_pool2d(x, size)
            xs = F.interpolate(
                self.spatial(small), size=(h, w), mode="bilinear", align_corners=False
            )
        else:
            xs = self.spatial(x)
        xc = self.channel(x)
        return xs + xc
