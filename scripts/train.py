"""Train RFENet on a UAV aerial semantic segmentation dataset.

Example::

    python scripts/train.py --config configs/uavid.yaml --data-root /data/UAVid
"""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from gpu_runtime import Precision, floats, require_device
import torch.nn as nn
import torch.utils.data as data
from tqdm import tqdm

from rfenet.data import build_dataset
from rfenet.models import build_rfenet
from rfenet.utils import HybridLoss, SegmentationMetric, AverageMeter, load_config, poly_lr, save_checkpoint, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Train RFENet")
    p.add_argument("--config", required=True, help="Path to a YAML config")
    p.add_argument("--data-root", default=None, help="Override data.root in the config")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=None, help="Output directory (default: runs/<dataset>)")
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    p.add_argument("--resume", default=None, help="Checkpoint to resume from")
    p.add_argument("--pretrained", action="store_true", help="Use ImageNet-pretrained ResNet")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.no_grad()
def validate(model, loader, num_classes, device, ignore_index=255):
    metric = SegmentationMetric(num_classes, ignore_index)
    model.eval()
    for images, targets, _ in loader:
        logits = model(images.to(device))
        metric.update(logits, targets)
    return metric.compute()


def main():
    args = parse_args()
    args.device = str(require_device(args.device))
    precision = Precision(args.device, args.precision)
    cfg = load_config(args.config)
    set_seed(args.seed)

    data_cfg = dict(cfg.get("data", {}))
    if args.data_root:
        data_cfg["root"] = args.data_root
    cfg["data"] = data_cfg
    dataset_name = data_cfg.get("name", "custom")
    train_cfg = cfg.get("train", {})
    epochs = args.epochs or train_cfg.get("epochs", 2000)
    batch_size = args.batch_size or train_cfg.get("batch_size", 16)
    base_lr = args.lr or train_cfg.get("lr", 0.001)
    num_classes = cfg.get("model", {}).get("num_classes") or data_cfg.get("num_classes")
    if num_classes is None:
        raise ValueError("Set model.num_classes or data.num_classes in the config")

    train_set = build_dataset(cfg, "train")
    val_set = build_dataset(cfg, "val")
    if set(train_set.images) & set(val_set.images):raise ValueError("Train/validation image paths overlap")
    train_loader = data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(), drop_last=False,
    )
    val_loader = data.DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
    )

    model_cfg = dict(cfg.get("model", {}))
    model_cfg.pop("num_classes", None)
    if args.pretrained:
        model_cfg["pretrained"] = True
    model = build_rfenet(num_classes=int(num_classes), **model_cfg).to(args.device)
    criterion = HybridLoss(**cfg.get("loss", {}))
    optimizer = torch.optim.SGD(
        model.parameters(), lr=base_lr, momentum=train_cfg.get("momentum", 0.9),
        weight_decay=train_cfg.get("weight_decay", 5e-4),
    )

    start_epoch = 1
    best_mpa = -float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        precision.restore(ckpt)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_mpa = ckpt.get("best_mPA", 0.0)

    out_dir = args.out or os.path.join("runs", dataset_name)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "lr", "loss", "dice", "boundary", "PA", "mPA", "mF1", "mIoU", "seconds"])

    print(f"Train on {len(train_set)} images, validate on {len(val_set)} images, epochs={epochs}")
    for epoch in range(start_epoch, epochs + 1):
        lr = poly_lr(epoch - 1, epochs, base_lr, train_cfg.get("power", 0.9))
        for group in optimizer.param_groups:
            group["lr"] = lr
        set_seed(args.seed + epoch)
        model.train()
        losses = AverageMeter()
        parts_sum = {"dice": 0.0, "boundary": 0.0}
        t0 = time.time()
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} lr={lr:.5f}", leave=False)
        for images, targets, _ in loop:
            images, targets = images.to(args.device), targets.to(args.device)
            optimizer.zero_grad()
            with precision.autocast():
                logits = model(images)
            parts = criterion(logits.float(), targets, return_parts=True)
            precision.backward_step(parts["total"], optimizer, model.parameters(), 5.0)
            losses.update(parts["total"].item(), images.size(0))
            parts_sum["dice"] += parts["dice"].item()
            parts_sum["boundary"] += parts["boundary"].item()
            loop.set_postfix(loss=losses.avg)

        metrics = validate(model, val_loader, int(num_classes), args.device,
                           data_cfg.get("ignore_index", 255))
        n_batches = max(1, len(train_loader))
        elapsed = time.time() - t0
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, lr, losses.avg, parts_sum["dice"] / n_batches,
                parts_sum["boundary"] / n_batches, metrics["PA"], metrics["mPA"],
                metrics["mF1"], metrics["mIoU"], elapsed,
            ])
        print(f"epoch {epoch:4d} | loss {losses.avg:.4f} | mPA {metrics['mPA']:.2f} "
              f"| mIoU {metrics['mIoU']:.2f} | {elapsed:.0f}s")

        is_best = metrics["mPA"] > best_mpa
        best_mpa = max(best_mpa, metrics["mPA"])
        state = {
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "best_mPA": best_mpa, "config": cfg, **precision.state(),
        }
        save_checkpoint(state, os.path.join(out_dir, "last.pth"))
        if is_best:
            save_checkpoint(state, os.path.join(out_dir, "best.pth"))
    print(f"Best mPA: {best_mpa:.2f}. Checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
