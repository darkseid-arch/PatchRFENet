"""Hybrid optimisation function, paper Section 3.5, Eqs. (20)-(22).

    L_hybrid = alpha * L_dice + beta * L_boundary

An optional cross-entropy term can be enabled for more stable training; set
``ce_weight=0`` to use exactly the loss defined in the paper.
"""

from typing import Dict, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _one_hot(target: torch.Tensor, num_classes: int) -> torch.Tensor:
    return F.one_hot(target.clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).float()


def dice_loss(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
    """Multi-class soft Dice loss (Eq. 21)."""
    num_classes = logits.shape[1]
    valid = target != ignore_index
    probs = F.softmax(logits, dim=1)
    gt = _one_hot(target, num_classes) * valid.unsqueeze(1).float()
    probs = probs * valid.unsqueeze(1).float()
    numerator = 2.0 * (probs * gt).sum(dim=(0, 2, 3))
    denominator = (probs.pow(2) + gt.pow(2)).sum(dim=(0, 2, 3))
    return 1.0 - (numerator / (denominator + 1e-6)).mean()


def boundary_target(target: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Binary boundary level set from the ground truth (phi_G in Eq. 22)."""
    gt = _one_hot(target, num_classes)
    dilate = F.max_pool2d(gt, kernel_size=3, stride=1, padding=1)
    erode = 1.0 - F.max_pool2d(1.0 - gt, kernel_size=3, stride=1, padding=1)
    return ((dilate - erode) > 0).any(dim=1).float()


def boundary_loss(
    logits: torch.Tensor, target: torch.Tensor, ignore_index: int = 255
) -> torch.Tensor:
    """Boundary level-set loss (Eq. 22)."""
    num_classes = logits.shape[1]
    valid = (target != ignore_index).float()
    probs = F.softmax(logits, dim=1)
    correct = probs.gather(1, target.clamp(0, num_classes - 1).unsqueeze(1)).squeeze(1)
    phi = boundary_target(target, num_classes) * valid
    numerator = (phi * correct).sum()
    denominator = phi.sum()
    return 1.0 - numerator / (denominator + 1e-6)


class HybridLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        ce_weight: float = 0.0,
        ignore_index: int = 255,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.ce_weight = float(ce_weight)
        self.ignore_index = int(ignore_index)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        return_parts: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        parts = {
            "dice": dice_loss(logits, target, self.ignore_index),
            "boundary": boundary_loss(logits, target, self.ignore_index),
        }
        if self.ce_weight > 0:
            parts["ce"] = F.cross_entropy(
                logits, target.long(), ignore_index=self.ignore_index
            )
        total = self.alpha * parts["dice"] + self.beta * parts["boundary"]
        if "ce" in parts:
            total = total + self.ce_weight * parts["ce"]
        parts["total"] = total
        return parts if return_parts else total
