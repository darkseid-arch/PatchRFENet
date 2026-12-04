"""Boundary Feature Perception Module (BFPM), paper Section 3.3, Eqs. (11)-(14).

    F_hat = GCconv_1x1(Cconv_3x3(Y), Gabor orientation filters)

A bank of learnable Gabor filters (different directions/scales) is applied to
the semantic features produced by SSEM, and the multi-direction responses are
fused with a 1x1 convolution.  Gabor filters are sensitive to local orientation
and scale changes, which yields contour/boundary features that are robust to
localised adversarial patches.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNReLU


class GaborConv2d(nn.Module):
    """Convolution with learnable filters modulated by a learnable Gabor bank.

    Output channels are ``out_channels * U * V``; reshape/fuse them afterwards.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        orientations: int = 4,
        scales: int = 2,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("Gabor kernel size must be odd")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.U = int(orientations)
        self.V = int(scales)

        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.01
        )
        # Learnable Gabor hyper-parameters (initialised to common values).
        self.theta0 = nn.Parameter(torch.tensor(0.0))
        self.sigma0 = nn.Parameter(torch.tensor(2.0))
        self.gamma0 = nn.Parameter(torch.tensor(1.5))
        self.lambda0 = nn.Parameter(torch.tensor(3.0))
        self.d_theta = nn.Parameter(torch.tensor(0.0))
        self.d_sigma = nn.Parameter(torch.tensor(0.3))
        self.d_gamma = nn.Parameter(torch.tensor(0.3))
        self.d_lambda = nn.Parameter(torch.tensor(0.5))

        coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
        xx = coords.view(-1, 1).expand(kernel_size, kernel_size).contiguous()
        yy = coords.view(1, -1).expand(kernel_size, kernel_size).contiguous()
        self.register_buffer("xx", xx)
        self.register_buffer("yy", yy)

    def gabor_bank(self) -> torch.Tensor:
        """Return Gabor filters of shape (U*V, 1, k, k)."""
        kernels = []
        for v in range(self.V):
            sigma = self.sigma0 + v * self.d_sigma
            gamma = self.gamma0 + v * self.d_gamma
            lam = self.lambda0 + v * self.d_lambda
            for u in range(self.U):
                theta = self.theta0 + self.d_theta + (u + 1) * math.pi / self.U
                cos_t, sin_t = torch.cos(theta), torch.sin(theta)
                x_t = self.xx * cos_t + self.yy * sin_t
                y_t = -self.xx * sin_t + self.yy * cos_t
                g = torch.exp(
                    -(x_t.pow(2) + gamma.pow(2) * y_t.pow(2)) / (2.0 * sigma.pow(2))
                ) * torch.cos(2.0 * math.pi * x_t / lam)
                g = g - g.mean()
                kernels.append(g)
        bank = torch.stack(kernels, dim=0)  # (U*V, k, k)
        return bank[:, None, :, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bank = self.gabor_bank().to(dtype=self.weight.dtype, device=self.weight.device)
        # (out, U*V, in, k, k) -> (out*U*V, in, k, k)
        w = self.weight.unsqueeze(1) * bank.unsqueeze(0)
        w = w.reshape(self.out_channels * self.U * self.V, self.in_channels, self.kernel_size, self.kernel_size)
        return F.conv2d(x, w, stride=1, padding=self.kernel_size // 2)


class BFPM(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        orientations: int = 4,
        scales: int = 2,
        hidden_channels: int = None,
    ):
        super().__init__()
        hidden = channels if hidden_channels is None else hidden_channels
        self.pre = ConvBNReLU(channels, hidden, 3)
        self.gabor = GaborConv2d(
            hidden, hidden, kernel_size=kernel_size,
            orientations=orientations, scales=scales,
        )
        self.fuse = ConvBNReLU(hidden * orientations * scales, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pre(x)
        y = self.gabor(y)
        return self.fuse(y)
