"""Generate and save adversarial patches (no test-set evaluation).

Example::

    python scripts/generate_patch.py --config configs/uavid.yaml \
        --checkpoint runs/uavid/best.pth --attack lavan --steps 300
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.utils.data as data

from rfenet.attacks import build_attack
from rfenet.data import build_dataset
from rfenet.models import build_rfenet
from rfenet.utils import load_config, set_seed
from evaluate import load_model


def parse_args():
    p = argparse.ArgumentParser(description="Generate adversarial patches")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--attack", default="lavan")
    p.add_argument("--patch-size", type=int, nargs=2, default=[64, 64])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--targeted", action="store_true")
    p.add_argument("--target-class", type=int, default=None)
    p.add_argument("--image-path", default=None, help="Source image for ImageNet-Patch")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="patches")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(args.seed)
    data_cfg = cfg.get("data", {})
    size_cfg = data_cfg.get("crop_size") or data_cfg.get("eval_size")
    image_size = (int(size_cfg), int(size_cfg)) if isinstance(size_cfg, int) else tuple(size_cfg)

    train_set = build_dataset(cfg, "train")
    loader = data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    model = load_model(cfg, args.checkpoint, args.device)

    kwargs = dict(
        image_size=image_size,
        patch_size=(args.patch_size[0], args.patch_size[1]),
        mean=data_cfg.get("mean", (0.485, 0.456, 0.406)),
        std=data_cfg.get("std", (0.229, 0.224, 0.225)),
        targeted=args.targeted,
        target_class=args.target_class,
        seed=args.seed,
    )
    if args.attack.lower() in ("imagenet", "imagenet_patch"):
        kwargs["image_path"] = args.image_path
    patch = build_attack(args.attack, **kwargs)
    patch.fit(model, loader, args.steps, args.lr, device=args.device, log_every=50)
    patch.save(args.out)
    print(f"Saved patch to {args.out}")


if __name__ == "__main__":
    main()
