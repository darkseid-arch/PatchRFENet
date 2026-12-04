"""Global Correlation Encoder Module (GCEM), paper Section 3.4, Eqs. (15)-(19).

For each spatial node s_i the module builds a bidirectional pairwise relation
r_i = [R(i, :), R(:, i)], concatenates it with pooled local features, and
produces a sigmoid attention map that re-weights the original feature:

    r_ij   = theta(s_i)^T phi(s_j)
    E_i    = [pool_c(psi(s_i)), delta(r_i)]
    a_i    = sigmoid(W2 ReLU(W1 E_i))
    output = a * S

The relation matrix is quadratic in the number of spatial nodes, so the input
is adaptively pooled to ``spatial_size`` (default 32x32) before the relation is
computed; the resulting attention map is upsampled back to the input size.
This makes the module practical for high-resolution aerial images.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNReLU


class GCEM(nn.Module):
    def __init__(self, channels: int, spatial_size=(32, 32), reduction: int = 4, residual: bool = True):
        super().__init__()
        self.channels = channels
        self.h, self.w = spatial_size
        self.reduction = max(1, int(reduction))
        self.residual = residual

        n = self.h * self.w
        hidden = max(1, channels // self.reduction)
        rel_hidden = max(1, n // self.reduction)

        self.theta = ConvBNReLU(channels, hidden, 1)
        self.phi = ConvBNReLU(channels, hidden, 1)
        self.psi = ConvBNReLU(channels, hidden, 1)
        self.delta = nn.Linear(2 * n, rel_hidden)

        attn_in = 1 + rel_hidden
        self.attn = nn.Sequential(
            ConvBNReLU(attn_in, max(1, attn_in // 2), 1),
            ConvBNReLU(max(1, attn_in // 2), 1, 1, relu=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        pooled = F.adaptive_avg_pool2d(x, (self.h, self.w)) if (h, w) != (self.h, self.w) else x
        n = self.h * self.w

        theta = self.theta(pooled).flatten(2).transpose(1, 2)  # (B, N, C/k)
        phi = self.phi(pooled).flatten(2).transpose(1, 2)
        rel = torch.bmm(theta, phi.transpose(1, 2))  # (B, N, N), Eq. (15)
        rel = torch.cat([rel, rel.transpose(1, 2)], dim=-1)  # (B, N, 2N), Eq. (17)
        delta = self.delta(rel)  # (B, N, N/k)
        delta = delta.transpose(1, 2).reshape(b, -1, self.h, self.w)

        psi = self.psi(pooled).mean(dim=1, keepdim=True)  # channel average, Eq. (18)
        e = torch.cat([psi, delta], dim=1)
        attn = self.attn(e)  # (B, 1, h0, w0), Eq. (19)
        if (h, w) != (self.h, self.w):
            attn = F.interpolate(attn, size=(h, w), mode="bilinear", align_corners=False)

        weighted = x * attn
        return x + weighted if self.residual else weighted
