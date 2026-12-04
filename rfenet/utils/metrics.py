"""Segmentation metrics used in the paper (Section 4.3).

Confusion matrix convention: ``conf[i, j]`` = pixels whose ground truth is i
and whose prediction is j.

    PA   = sum(diag) / sum(conf)
    cPA  = tp / (tp + fp)      (as defined in the paper)
    mPA  = mean_i cPA_i
    F1_i = 2 P_i R_i / (P_i + R_i)
    mIoU = mean_i diag_i / (row_i + col_i - diag_i)
"""

from typing import Dict

import torch


class SegmentationMetric:
    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.conf = torch.zeros((self.num_classes, self.num_classes), dtype=torch.float64)

    def reset(self) -> None:
        self.conf.zero_()

    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        """Accumulate a batch. ``logits`` has shape (B, C, H, W)."""
        pred = logits.detach().argmax(dim=1)
        target = target.detach().to(pred.device)
        valid = target != self.ignore_index
        idx = (target[valid].long() * self.num_classes + pred[valid].long()).cpu()
        cm = torch.bincount(idx, minlength=self.num_classes ** 2)
        self.conf += cm.reshape(self.num_classes, self.num_classes).double()

    def compute(self) -> Dict[str, float]:
        conf = self.conf
        diag = conf.diag()
        row = conf.sum(dim=1)  # ground-truth pixels
        col = conf.sum(dim=0)  # predicted pixels
        union = row + col - diag

        pa = float(diag.sum() / (conf.sum() + 1e-12))
        cpa = diag / (col + 1e-12)  # tp / (tp + fp), paper definition
        precision = cpa
        recall = diag / (row + 1e-12)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        iou = diag / (union + 1e-12)

        return {
            "PA": 100.0 * pa,
            "mPA": 100.0 * float(cpa.mean()),
            "mF1": 100.0 * float(f1.mean()),
            "mIoU": 100.0 * float(iou.mean()),
            "IoU_per_class": [100.0 * float(v) for v in iou],
        }
