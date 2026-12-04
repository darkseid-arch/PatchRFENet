"""Small helpers for reproducible training and evaluation."""

import os
import random
from typing import Dict

import numpy as np
import torch
import yaml


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError("Config file must contain a YAML mapping")
    return cfg


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def poly_lr(epoch: int, total_epochs: int, base_lr: float, power: float = 0.9) -> float:
    """Polynomial learning-rate decay used in the paper (Section 4.3)."""
    return base_lr * (1.0 - epoch / float(total_epochs)) ** power


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(1, self.count)


def save_checkpoint(state: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(state, path)
