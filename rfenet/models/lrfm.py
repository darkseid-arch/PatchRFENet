"""Limited Receptive Field Module (LRFM), paper Section 3.1, Eqs. (1)-(6).

    B1 = K3x3,r=2(K1x1(I))
    B2 = K1x1(K1xk(Kkx1(I)))
    B3 = K1x1(Kx1(K1xk(I)))
    B4 = K1x1(I)
    out = ReLU(K1x1(cat(B1, B2, B3)) + B4)

The four branches keep the effective receptive field small, which is the key
property of PatchGuard-style defences against localised adversarial patches.
"""

import torch
import torch.nn as nn

from .common import ConvBNReLU, DepthwiseConvBNReLU


class LRFM(nn.Module):
    def __init__(self, channels: int, k: int = 3, dilation: int = 2):
        super().__init__()
        self.channels = channels

        # Branch 1: 1x1 bottleneck followed by dilated 3x3 convolution.
        self.branch1 = nn.Sequential(
            ConvBNReLU(channels, channels, 1),
            ConvBNReLU(channels, channels, 3, dilation=dilation, padding=dilation),
        )

        # Branches 2 and 3: factorised depth-wise convolution (k=3 -> 3x1 + 1x3).
        self.branch2 = nn.Sequential(
            DepthwiseConvBNReLU(channels, (k, 1)),
            DepthwiseConvBNReLU(channels, (1, k)),
            ConvBNReLU(channels, channels, 1, relu=False),
        )
        self.branch3 = nn.Sequential(
            DepthwiseConvBNReLU(channels, (1, k)),
            DepthwiseConvBNReLU(channels, (k, 1)),
            ConvBNReLU(channels, channels, 1, relu=False),
        )

        # Branch 4: identity-like detail preservation.
        self.branch4 = ConvBNReLU(channels, channels, 1, relu=False)

        self.fuse = ConvBNReLU(3 * channels, channels, 1, relu=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        bcat = self.fuse(torch.cat([b1, b2, b3], dim=1))
        return self.act(bcat + b4)
