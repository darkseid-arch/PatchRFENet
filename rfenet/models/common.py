"""Shared convolution building blocks."""

from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

Kernel = Union[int, Tuple[int, int]]


class SafeBatchNorm2d(nn.BatchNorm2d):
    """Use stored statistics for singleton pooled features in small GPU batches."""
    def forward(self, x):
        if self.training and x.numel() // x.shape[1] == 1:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight,
                                self.bias, False, self.momentum, self.eps)
        return super().forward(x)


def _pair(value: Kernel) -> Tuple[int, int]:
    if isinstance(value, int):
        return value, value
    return value


def conv_bn_relu(
    in_channels: int,
    out_channels: int,
    kernel_size: Kernel,
    stride: int = 1,
    padding: Kernel = None,
    dilation: int = 1,
    groups: int = 1,
    bn: bool = True,
    relu: bool = True,
) -> nn.Sequential:
    """Conv2d -> (BatchNorm2d) -> (ReLU), with automatic 'same' padding."""
    kh, kw = _pair(kernel_size)
    if padding is None:
        padding = ((kh - 1) // 2 * dilation, (kw - 1) // 2 * dilation)
    elif isinstance(padding, int):
        padding = (padding, padding)
    layers = [
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kh, kw),
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=not bn,
        )
    ]
    if bn:
        layers.append(SafeBatchNorm2d(out_channels))
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ConvBNReLU(nn.Sequential):
    """Module wrapper around :func:`conv_bn_relu`."""

    def __init__(self, in_channels, out_channels, kernel_size, **kwargs):
        super().__init__(conv_bn_relu(in_channels, out_channels, kernel_size, **kwargs))


class DepthwiseConvBNReLU(nn.Sequential):
    """A single depth-wise conv followed by BN and ReLU."""

    def __init__(self, channels, kernel_size: Kernel, dilation: int = 1):
        kh, kw = _pair(kernel_size)
        super().__init__(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=(kh, kw),
                padding=(kh // 2 * dilation, kw // 2 * dilation),
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
