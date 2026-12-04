"""Full RFENet architecture (paper Section 3, Figure 2)."""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .aspp import ASPP
from .bfpm import BFPM
from .common import ConvBNReLU
from .gcem import GCEM
from .lrfm import LRFM
from .ssem import SSEM


class RobustStage(nn.Module):
    """LRFM -> concatenate with backbone features -> SSEM (Eq. 7)."""

    def __init__(self, channels: int, ssem_max_side: int = 128):
        super().__init__()
        self.lrfm = LRFM(channels)
        self.reduce = ConvBNReLU(2 * channels, channels, 1)
        self.ssem = SSEM(channels, max_side=ssem_max_side)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.lrfm(x)
        fused = self.reduce(torch.cat([x, local], dim=1))
        return self.ssem(fused)


class RFENet(nn.Module):
    """Robust Feature Extraction Network for aerial semantic segmentation.

    Args:
        num_classes: number of segmentation classes.
        backbone: ``resnet50`` or ``resnet101``.
        pretrained: load ImageNet weights for the ResNet backbone.
        output_stride: 8 or 16 (controls backbone dilation).
        decoder_channels: channel width of the lightweight decoder.
        ssem_max_side: spatial attention is computed at most at this resolution.
        gcem_size: spatial size used for the global relation matrix.
        gabor_orientations / gabor_scales: Gabor bank size in BFPM.
    """

    def __init__(
        self,
        num_classes: int,
        backbone: str = "resnet50",
        pretrained: bool = False,
        output_stride: int = 8,
        decoder_channels: int = 256,
        ssem_max_side: int = 128,
        gcem_size=(32, 32),
        gabor_orientations: int = 4,
        gabor_scales: int = 2,
    ):
        super().__init__()
        if output_stride not in (8, 16):
            raise ValueError("output_stride must be 8 or 16")
        if backbone not in ("resnet50", "resnet101"):
            raise ValueError("backbone must be 'resnet50' or 'resnet101'")

        dilate = output_stride == 8
        factory = models.resnet50 if backbone == "resnet50" else models.resnet101
        self.backbone = factory(
            pretrained=pretrained,
            replace_stride_with_dilation=[False, dilate, dilate],
        )
        del self.backbone.avgpool
        del self.backbone.fc

        ch = [256, 512, 1024, 2048]  # ResNet-50/101 stage channels
        self.robust_stages = nn.ModuleList(
            [RobustStage(c, ssem_max_side) for c in ch]
        )

        self.aspp = ASPP(ch[3], decoder_channels, output_stride=output_stride)
        self.reduces = nn.ModuleList(
            [ConvBNReLU(c, decoder_channels, 1) for c in ch[2::-1]]  # 1024, 512, 256
        )
        self.fuses = nn.ModuleList(
            [ConvBNReLU(2 * decoder_channels, decoder_channels, 3) for _ in range(3)]
        )
        self.bfpm = BFPM(
            decoder_channels,
            orientations=gabor_orientations,
            scales=gabor_scales,
        )
        self.gcem = GCEM(decoder_channels, spatial_size=gcem_size)
        self.final = ConvBNReLU(decoder_channels, decoder_channels, 3)
        self.classifier = nn.Conv2d(decoder_channels, num_classes, kernel_size=1)

    def _extract_backbone(self, x: torch.Tensor) -> List[torch.Tensor]:
        net = self.backbone
        x = net.conv1(x)
        x = net.bn1(x)
        x = net.relu(x)
        x = net.maxpool(x)
        c1 = net.layer1(x)
        c2 = net.layer2(c1)
        c3 = net.layer3(c2)
        c4 = net.layer4(c3)
        return [c1, c2, c3, c4]

    @staticmethod
    def _fuse(decoder_feat, side_feat, reduce, fuse):
        side_feat = reduce(side_feat)
        if decoder_feat.shape[-2:] != side_feat.shape[-2:]:
            decoder_feat = F.interpolate(
                decoder_feat, size=side_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        return fuse(torch.cat([decoder_feat, side_feat], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        stages = self._extract_backbone(x)
        robust = [stage(feat) for stage, feat in zip(self.robust_stages, stages)]

        d = self.aspp(robust[3])
        for i, feat in enumerate(robust[2::-1]):  # stage 3, 2, 1
            d = self._fuse(d, feat, self.reduces[i], self.fuses[i])
            if i == 1:  # boundary features at 1/8 resolution
                d = d + self.bfpm(d)

        d = self.gcem(d)
        d = self.final(d)
        logits = self.classifier(d)
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


def build_rfenet(num_classes: int, backbone: str = "resnet50", **kwargs) -> RFENet:
    """Convenience builder used by the training/evaluation scripts."""
    return RFENet(num_classes=num_classes, backbone=backbone, **kwargs)
