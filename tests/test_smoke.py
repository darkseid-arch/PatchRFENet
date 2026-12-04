"""Fast CPU smoke tests: python -m unittest discover -s tests -v"""

import unittest

import torch
import torch.nn as nn

from rfenet.attacks import build_attack
from rfenet.models import BFPM, GCEM, LRFM, SSEM, build_rfenet
from rfenet.utils import HybridLoss, SegmentationMetric


class TestModules(unittest.TestCase):
    def test_lrfm(self):
        m = LRFM(16).eval()
        y = m(torch.randn(2, 16, 32, 32))
        self.assertEqual(tuple(y.shape), (2, 16, 32, 32))

    def test_ssem(self):
        m = SSEM(16, max_side=64).eval()
        y = m(torch.randn(2, 16, 32, 32))
        self.assertEqual(tuple(y.shape), (2, 16, 32, 32))

    def test_bfpm(self):
        m = BFPM(8, orientations=2, scales=1, hidden_channels=4).eval()
        y = m(torch.randn(1, 8, 16, 16))
        self.assertEqual(tuple(y.shape), (1, 8, 16, 16))

    def test_gcem(self):
        m = GCEM(8, spatial_size=(8, 8), reduction=2).eval()
        y = m(torch.randn(1, 8, 16, 16))
        self.assertEqual(tuple(y.shape), (1, 8, 16, 16))

    def test_full_model(self):
        m = build_rfenet(num_classes=4, decoder_channels=32, gcem_size=(8, 8)).eval()
        with torch.no_grad():
            y = m(torch.randn(1, 3, 64, 64))
        self.assertEqual(tuple(y.shape), (1, 4, 64, 64))


class TestLossAndMetric(unittest.TestCase):
    def test_hybrid_loss(self):
        logits = torch.randn(2, 4, 16, 16, requires_grad=True)
        target = torch.randint(0, 4, (2, 16, 16))
        parts = HybridLoss(ce_weight=1.0)(logits, target, return_parts=True)
        self.assertTrue(torch.isfinite(parts["total"]))
        parts["total"].backward()
        self.assertIsNotNone(logits.grad)

    def test_metric_perfect(self):
        target = (torch.arange(64).reshape(1, 8, 8) % 4).long()
        logits = torch.nn.functional.one_hot(target, 4).permute(0, 3, 1, 2).float()
        metric = SegmentationMetric(4)
        metric.update(logits, target)
        res = metric.compute()
        for key in ("PA", "mPA", "mF1", "mIoU"):
            self.assertAlmostEqual(res[key], 100.0, places=4)


class TestAttack(unittest.TestCase):
    def test_patch_apply_and_fit(self):
        model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU()).eval()
        patch = build_attack("lavan", image_size=(32, 32), patch_size=(8, 8))
        images = torch.rand(2, 3, 32, 32)
        adv, mask = patch.apply(images)
        self.assertEqual(adv.shape, images.shape)
        self.assertEqual(mask.sum().item() > 0, True)
        loader = [(images, torch.randint(0, 4, (2, 32, 32)), ["a", "b"])]
        patch.fit(model, loader, steps=2, lr=0.01, device="cpu")
        self.assertTrue(torch.isfinite(patch.patch_image).all())


if __name__ == "__main__":
    unittest.main()
