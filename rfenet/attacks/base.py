"""Generic adversarial patch optimiser for semantic segmentation.

The patch is parameterised in [0, 1] image space (``sigmoid(self.raw_patch)``)
and converted to the model's normalised input space before being pasted on an
image.  Optimisation maximises the cross-entropy loss inside the patched area
(untargeted attack) or maximises the cross-entropy towards a target class
(targeted attack).  This implements the common protocol of LaVAN [16], QR-Patch
[17], IAP [18], Patch-Wise [63], DiAP [64] and ImageNet-Patch [65] described in
Section 4.2 of the paper.
"""

import itertools
import math
import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def _to_tuple(v, n):
    if isinstance(v, (tuple, list)):
        return tuple(int(x) for x in v)
    return (int(v),) * n


class AdversarialPatch(nn.Module):
    name = "base"

    def __init__(
        self,
        image_size=(512, 512),
        patch_size=(64, 64),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        mask_type: str = "rectangle",
        position="random",
        targeted: bool = False,
        target_class: Optional[int] = None,
        tv_weight: float = 0.0,
        seed: int = 0,
    ):
        super().__init__()
        self.h, self.w = _to_tuple(image_size, 2)
        self.ph, self.pw = _to_tuple(patch_size, 2)
        if self.ph > self.h or self.pw > self.w:
            raise ValueError("patch larger than image")
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
        self.position = position
        self.targeted = bool(targeted)
        self.target_class = target_class
        self.tv_weight = float(tv_weight)
        self.seed = int(seed)
        self.last_box = None  # (left, top) of the most recent paste

        self.raw_patch = nn.Parameter(torch.zeros(1, 3, self.ph, self.pw))
        self.register_buffer("mask", self._build_mask(mask_type))
        self._active_mask = None

    def _build_mask(self, mask_type: str) -> torch.Tensor:
        if mask_type == "rectangle":
            mask = torch.ones(1, 1, self.ph, self.pw)
        elif mask_type == "circle":
            ys = torch.linspace(-1, 1, self.ph)[:, None]
            xs = torch.linspace(-1, 1, self.pw)[None, :]
            mask = ((xs ** 2 + ys ** 2) <= 1.0).float()[None, None]
        elif mask_type == "qr":
            rng = np.random.RandomState(self.seed)
            blocks = (rng.rand(8, 8) > 0.45).astype(np.float32)
            small = torch.from_numpy(np.kron(blocks, np.ones((max(1, self.ph // 8), max(1, self.pw // 8)), np.float32)))
            mask = F.interpolate(small[None, None], size=(self.ph, self.pw), mode="nearest")
            mask = (mask > 0.5).float()
        else:
            raise ValueError("mask_type must be rectangle/circle/qr")
        return mask

    @property
    def patch_image(self) -> torch.Tensor:
        """Patch pixels in [0, 1] image space."""
        return torch.sigmoid(self.raw_patch).detach()

    def _normalise_patch(self) -> torch.Tensor:
        vis = torch.sigmoid(self.raw_patch)
        return (vis - self.mean.to(vis.device)) / self.std.to(vis.device)

    def apply(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Paste the patch into a normalised image batch.

        Returns the attacked images and a binary mask (B, 1, H, W).
        """
        b, _, h, w = x.shape
        if (h, w) != (self.h, self.w):
            raise ValueError(f"Expected input {self.h}x{self.w}, got {h}x{w}")
        local_mask = self._active_mask if self._active_mask is not None else self.mask
        local_mask = local_mask.to(x.device)

        if self.position == "random":
            top = int(torch.randint(0, h - self.ph + 1, (1,)).item())
            left = int(torch.randint(0, w - self.pw + 1, (1,)).item())
        elif self.position == "center":
            top, left = (h - self.ph) // 2, (w - self.pw) // 2
        else:
            left, top = map(int, self.position)
        self.last_box = (left, top)

        full_mask = torch.zeros(b, 1, h, w, device=x.device, dtype=x.dtype)
        full_mask[:, :, top:top + self.ph, left:left + self.pw] = local_mask
        patch_norm = self._normalise_patch().to(x.device, dtype=x.dtype)
        x_adv = x.clone()
        roi = x_adv[:, :, top:top + self.ph, left:left + self.pw]
        x_adv[:, :, top:top + self.ph, left:left + self.pw] = (
            roi * (1.0 - local_mask) + patch_norm * local_mask
        )
        return x_adv, full_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.apply(x)[0]

    def objective(self, logits, target, mask, x=None) -> torch.Tensor:
        """Loss to be *maximised* during patch optimisation."""
        if self.targeted:
            if self.target_class is None:
                raise ValueError("target_class must be set for a targeted attack")
            labels = torch.full_like(target, int(self.target_class))
        else:
            labels = target
        ce = F.cross_entropy(logits, labels.long(), ignore_index=255, reduction="none")
        active = mask.squeeze(1) > 0.5
        ce = ce.masked_fill(~active, 0.0)
        loss = ce.sum() / (active.sum().clamp(min=1).to(ce.dtype))
        if self.tv_weight > 0:
            vis = torch.sigmoid(self.raw_patch)
            tv = torch.abs(vis[:, :, 1:] - vis[:, :, :-1]).mean() + torch.abs(vis[:, :, :, 1:] - vis[:, :, :, :-1]).mean()
            loss = loss - self.tv_weight * tv  # ascent reduces total variation
        return loss

    @staticmethod
    def _cycle(loader):
        iterator = iter(loader)
        while True:
            try:
                yield next(iterator)
            except StopIteration:
                iterator = iter(loader)

    def fit(self, model, loader, steps: int, lr: float, device=None, log_every: int = 0):
        """Optimise the patch on a few training batches."""
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        was_training = model.training
        model.eval()
        self.to(device)
        optimizer = torch.optim.Adam([self.raw_patch], lr=lr)
        source = self._cycle(loader)
        for step in range(int(steps)):
            images, targets, _ = next(source)
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            adv, mask = self.apply(images)
            logits = model(adv)
            loss = self.objective(logits, targets, mask, images)
            (-loss).backward()  # gradient descent on -loss == ascent on loss
            optimizer.step()
            with torch.no_grad():
                self.raw_patch.clamp_(-10.0, 10.0)
            if log_every and (step + 1) % log_every == 0:
                print(f"[{self.name}] step {step + 1}/{steps} loss={loss.item():.4f}")
        if was_training:
            model.train()
        return self

    @torch.no_grad()
    def attack_dataset(self, model, loader, device=None):
        """Run inference on patched images and return metric-safe outputs."""
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        was_training = model.training
        model.eval()
        logits_list, target_list = [], []
        for images, targets, _ in loader:
            images = images.to(device)
            with torch.no_grad():
                logits = model(self.apply(images)[0])
            logits_list.append(logits.cpu())
            target_list.append(targets.cpu())
        if was_training:
            model.train()
        return torch.cat(logits_list), torch.cat(target_list)

    def set_patch_image(self, image01: torch.Tensor) -> None:
        """Initialise the patch from an image tensor in [0, 1]."""
        image01 = image01.to(self.raw_patch.device).clamp(1e-4, 1 - 1e-4)
        with torch.no_grad():
            self.raw_patch.copy_(torch.log(image01 / (1.0 - image01)))

    def save(self, outdir: str) -> None:
        os.makedirs(outdir, exist_ok=True)
        torch.save(self.raw_patch.detach().cpu(), os.path.join(outdir, f"{self.name}_raw.pt"))
        arr = (self.patch_image[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(arr).save(os.path.join(outdir, f"{self.name}_patch.png"))
