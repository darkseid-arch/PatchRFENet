"""Evaluate RFENet on clean and adversarial-patch test sets.

Example::

    python scripts/evaluate.py --config configs/uavid.yaml \
        --checkpoint runs/uavid/best.pth --split test \
        --attacks lavan qr_patch
"""

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.utils.data as data
from tqdm import tqdm

from rfenet.attacks import build_attack
from rfenet.data import build_dataset
from rfenet.models import build_rfenet
from rfenet.utils import SegmentationMetric, load_config, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate RFENet under patch attacks")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test", choices=["val", "test", "train"])
    p.add_argument("--attacks", nargs="*", default=[], help="Patch methods; empty means clean only")
    p.add_argument("--patch-size", type=int, nargs=2, default=[64, 64], metavar=("H", "W"))
    p.add_argument("--patch-steps", type=int, default=200)
    p.add_argument("--patch-lr", type=float, default=0.05)
    p.add_argument("--targeted", action="store_true")
    p.add_argument("--target-class", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=None, help="Directory for metrics and generated patches")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_model(cfg, checkpoint, device):
    model_cfg = dict(cfg.get("model", {}))
    num_classes = int(model_cfg.pop("num_classes"))
    model = build_rfenet(num_classes, **model_cfg).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()
    return model


def evaluate_clean(model, loader, metric, device, desc="clean"):
    t0 = time.time()
    for images, targets, _ in tqdm(loader, desc=desc, leave=False):
        with torch.no_grad():
            logits = model(images.to(device))
        metric.update(logits, targets)
    elapsed = time.time() - t0
    return elapsed


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(args.seed)
    data_cfg = cfg.get("data", {})
    num_classes = int(cfg["model"]["num_classes"])
    size_cfg = data_cfg.get("eval_size") or data_cfg.get("crop_size")
    if size_cfg is None:
        raise ValueError("Set data.eval_size in the config for evaluation")
    if isinstance(size_cfg, int):
        image_size = (size_cfg, size_cfg)
    else:
        image_size = tuple(int(v) for v in size_cfg)

    test_set = build_dataset(cfg, args.split)
    test_loader = data.DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
    )
    train_loader = None
    if args.attacks:
        train_set = build_dataset(cfg, "train")
        train_loader = data.DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
        )

    model = load_model(cfg, args.checkpoint, args.device)
    results = {}
    out_dir = args.out or os.path.join("runs", data_cfg.get("name", "custom"), "eval")
    os.makedirs(out_dir, exist_ok=True)

    metric = SegmentationMetric(num_classes, data_cfg.get("ignore_index", 255))
    runtime = evaluate_clean(model, test_loader, metric, args.device)
    results["clean"] = metric.compute()
    results["clean"]["seconds_per_image"] = runtime / max(1, len(test_set))
    print(f"clean      | " + " | ".join(
        f"{k}={results['clean'][k]:.2f}" for k in ("PA", "mPA", "mF1", "mIoU")))

    for name in args.attacks:
        kwargs = dict(
            image_size=image_size,
            patch_size=(args.patch_size[0], args.patch_size[1]),
            mean=data_cfg.get("mean", (0.485, 0.456, 0.406)),
            std=data_cfg.get("std", (0.229, 0.224, 0.225)),
            targeted=args.targeted,
            target_class=args.target_class,
            seed=args.seed,
        )
        patch = build_attack(name, **kwargs)
        patch.fit(model, train_loader, args.patch_steps, args.patch_lr, device=args.device)
        logits, targets = patch.attack_dataset(model, test_loader, device=args.device)
        metric = SegmentationMetric(num_classes, data_cfg.get("ignore_index", 255))
        metric.update(logits, targets)
        t0 = time.time()
        with torch.no_grad():
            for images, _, _ in test_loader:
                model(patch.apply(images.to(args.device))[0])
        runtime = time.time() - t0
        res = metric.compute()
        res["seconds_per_image"] = runtime / max(1, len(test_set))
        results[name] = res
        patch.save(out_dir)
        print(f"{name:10s} | " + " | ".join(
            f"{k}={res[k]:.2f}" for k in ("PA", "mPA", "mF1", "mIoU")))

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["attack", "PA", "mPA", "mF1", "mIoU", "seconds_per_image"])
        for name, res in results.items():
            writer.writerow([name, res["PA"], res["mPA"], res["mF1"], res["mIoU"], res["seconds_per_image"]])
    print(f"Results saved to {out_dir}")


if __name__ == "__main__":
    main()
