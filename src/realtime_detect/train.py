"""Train YOLO on a custom dataset.

This is step 3 of the project: take a domain dataset (in YOLO format) and
fine-tune a pretrained model on it. Defaults are tuned for a 3GB GPU.

Quick start
-----------
1. Put your dataset in YOLO format and write a data.yaml, e.g.:

       path: datasets/ppe        # dataset root
       train: images/train
       val: images/val
       names:
         0: helmet
         1: head
         2: person

2. Train:

       python -m realtime_detect.train --data datasets/ppe/data.yaml --epochs 50

3. The best weights land in runs/detect/<name>/weights/best.pt
   Use them with detect.py / app.py via --weights.

Memory tips for 3GB VRAM
------------------------
- Keep --model yolov8n.pt (nano) or yol11n.pt.
- Lower --imgsz (e.g. 512 or 416) and --batch (e.g. 4 or 8) if you hit
  CUDA out-of-memory. --batch -1 lets Ultralytics auto-pick a safe size.
"""

from __future__ import annotations

import argparse

import torch
from ultralytics import YOLO


def pick_device():
    """0 for CUDA, 'mps' for Apple Silicon, else 'cpu'."""
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(args: argparse.Namespace) -> None:
    device = pick_device()
    print(f"[train] device={device}, model={args.model}, data={args.data}")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        patience=args.patience,
        name=args.name,
        # On low-RAM Windows (8GB), many dataloader workers each import torch +
        # CUDA DLLs and can exhaust the page file (WinError 1455). Keep it low.
        workers=args.workers,
        # light augmentation + AMP keep memory low and help small datasets
        amp=True,
        cache=False,
    )

    # Evaluate on the validation split and print the headline metrics
    metrics = model.val()
    print("\n[eval] validation metrics")
    print(f"  mAP50-95 : {metrics.box.map:.4f}")
    print(f"  mAP50    : {metrics.box.map50:.4f}")
    print(f"  precision: {metrics.box.mp:.4f}")
    print(f"  recall   : {metrics.box.mr:.4f}")
    print("\n[done] best weights: runs/detect/%s/weights/best.pt" % args.name)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train YOLO on a custom dataset")
    p.add_argument("--data", required=True, help="path to data.yaml")
    p.add_argument("--model", default="yolov8n.pt", help="base model to fine-tune")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8, help="batch size (use -1 for auto)")
    p.add_argument("--patience", type=int, default=20, help="early-stopping patience")
    p.add_argument("--workers", type=int, default=2, help="dataloader workers (keep low on 8GB RAM / Windows)")
    p.add_argument("--name", default="train", help="run name under runs/detect/")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
