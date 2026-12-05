"""Six adversarial patch generation methods evaluated in the paper.

LaVAN [16], QR-Patch [17], IAP [18], Patch-Wise [63], DiAP [64] and
ImageNet-Patch [65].  These are self-contained implementations of the attack
protocols used by the robustness evaluation pipeline in Section 4.2.
"""

import os
import random

import torch
import torch.nn.functional as F
from PIL import Image

from .base import AdversarialPatch


class LaVANPatch(AdversarialPatch):
    """LaVAN [16]: small rectangular patch, iterative optimisation + smoothness."""

    name = "lavan"

    def __init__(self, tv_weight=1e-4, **kwargs):
        kwargs.setdefault("mask_type", "rectangle")
        super().__init__(tv_weight=tv_weight, **kwargs)


class QRPatch(AdversarialPatch):
    """QR-Patch [17]: optimises a QR-like binary mask pattern."""

    name = "qr_patch"

    def __init__(self, **kwargs):
        kwargs.setdefault("mask_type", "qr")
        super().__init__(**kwargs)


class IAPPatch(AdversarialPatch):
    """Inconspicuous adversarial patch [18] (GAN-free practical variant).

    In addition to the attack loss, the patch is encouraged to stay close to
    the colours of the region it covers.
    """

    name = "iap"

    def __init__(self, inconspicuous_weight=0.01, **kwargs):
        kwargs.setdefault("mask_type", "rectangle")
        super().__init__(**kwargs)
        self.inconspicuous_weight = float(inconspicuous_weight)

    def objective(self, logits, target, mask, x=None) -> torch.Tensor:
        loss = super().objective(logits, target, mask, x)
        if x is not None and self.inconspicuous_weight > 0 and self.last_box is not None:
            left, top = self.last_box
            clean = x[:, :, top:top + self.ph, left:left + self.pw]
            vis = torch.sigmoid(self.raw_patch)
            loss = loss - self.inconspicuous_weight * F.mse_loss(vis, clean)
        return loss


class PatchWisePatch(AdversarialPatch):
    """Patch-Wise [63]: updates one small pixel block at a time."""

    name = "patchwise"

    def __init__(self, block_size=8, **kwargs):
        kwargs.setdefault("mask_type", "rectangle")
        super().__init__(**kwargs)
        self.block_size = int(block_size)

    def fit(self, model, loader, steps, lr, device=None, log_every=0):
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        was_training = model.training
        model.eval()
        self.to(device)
        source = self._cycle(loader)
        bh = min(self.block_size, self.ph)
        bw = min(self.block_size, self.pw)
        for step in range(int(steps)):
            images, targets, _ = next(source)
            images, targets = images.to(device), targets.to(device)
            y0 = random.randint(0, self.ph - bh)
            x0 = random.randint(0, self.pw - bw)
            block = torch.zeros_like(self.mask)
            block[:, :, y0:y0 + bh, x0:x0 + bw] = 1.0
            self._active_mask = self.mask * block
            adv, mask = self.apply(images)
            logits = model(adv)
            loss = self.objective(logits, targets, mask, images)
            grad = torch.autograd.grad(loss, [self.raw_patch])[0]
            with torch.no_grad():
                self.raw_patch.data.add_(lr * torch.sign(grad) * self._active_mask.to(grad.device))
                self.raw_patch.clamp_(-10.0, 10.0)
            self._active_mask = None
            if log_every and (step + 1) % log_every == 0:
                print(f"[{self.name}] step {step + 1}/{steps} loss={loss.item():.4f}")
        if was_training:
            model.train()
        return self


class DiAPPatch(AdversarialPatch):
    """DiAP [64]: momentum sign update using the reverse model gradient."""

    name = "diap"

    def __init__(self, momentum=0.9, **kwargs):
        kwargs.setdefault("mask_type", "rectangle")
        super().__init__(**kwargs)
        self.momentum = float(momentum)

    def fit(self, model, loader, steps, lr, device=None, log_every=0):
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        was_training = model.training
        model.eval()
        self.to(device)
        velocity = torch.zeros_like(self.raw_patch)
        source = self._cycle(loader)
        for step in range(int(steps)):
            images, targets, _ = next(source)
            images, targets = images.to(device), targets.to(device)
            adv, mask = self.apply(images)
            logits = model(adv)
            loss = self.objective(logits, targets, mask, images)
            grad = torch.autograd.grad(loss, [self.raw_patch])[0]
            velocity.mul_(self.momentum).add_(grad)
            with torch.no_grad():
                self.raw_patch.data.add_(lr * torch.sign(velocity))
                self.raw_patch.clamp_(-10.0, 10.0)
            if log_every and (step + 1) % log_every == 0:
                print(f"[{self.name}] step {step + 1}/{steps} loss={loss.item():.4f}")
        if was_training:
            model.train()
        return self


class ImageNetPatch(AdversarialPatch):
    """ImageNet-Patch [65]: natural-image patch with strong transferability.

    Provide ``image_path`` to use a natural photo; otherwise a random colour
    patch is used.  Optimisation is disabled by default (transfer attack).
    """

    name = "imagenet_patch"

    def __init__(self, image_path=None, optimize=False, **kwargs):
        super().__init__(**kwargs)
        if image_path:
            if not os.path.isfile(image_path):
                raise FileNotFoundError(image_path)
            image = Image.open(image_path).convert("RGB").resize((self.pw, self.ph))
            tensor = torch.from_numpy(
                __import__("numpy").array(image).transpose(2, 0, 1)
            ).float().div(255.0)
            self.set_patch_image(tensor)
        self.optimize = bool(optimize)

    def fit(self, model, loader, steps, lr, device=None, log_every=0):
        if self.optimize:
            return super().fit(model, loader, steps, lr, device=device, log_every=log_every)
        return self


ATTACKS = {
    "lavan": LaVANPatch,
    "qr_patch": QRPatch,
    "qr": QRPatch,
    "iap": IAPPatch,
    "patchwise": PatchWisePatch,
    "diap": DiAPPatch,
    "imagenet_patch": ImageNetPatch,
    "imagenet": ImageNetPatch,
}


def build_attack(name: str, **kwargs) -> AdversarialPatch:
    key = name.lower()
    if key not in ATTACKS:
        raise KeyError(f"Unknown attack '{name}'. Available: {sorted(ATTACKS)}")
    return ATTACKS[key](**kwargs)
