"""Real-time object detection on a webcam, video file, or image.

Examples
--------
# Webcam (device 0), pretrained COCO model:
    python -m realtime_detect.detect --source 0

# A video file:
    python -m realtime_detect.detect --source path/to/clip.mp4 --save

# A single image:
    python -m realtime_detect.detect --source path/to/img.jpg --save

# Your own trained weights:
    python -m realtime_detect.detect --source 0 --weights runs/detect/train/weights/best.pt

Designed to run comfortably on a 3GB GPU: defaults to the YOLO "nano" model,
a 640px input, and FP16 inference when CUDA is available.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


def pick_device() -> str:
    """Pick the best available device: NVIDIA CUDA, then Apple MPS, else CPU."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[device] CUDA GPU detected: {name} ({total:.1f} GB)")
        return "cuda:0"
    if torch.backends.mps.is_available():
        print("[device] Apple Silicon GPU detected -> using MPS")
        return "mps"
    print("[device] No GPU found -> running on CPU (slower)")
    return "cpu"


def is_camera(source: str) -> bool:
    """A bare integer string (e.g. '0') means a webcam index."""
    return source.isdigit()


def is_image(source: str) -> bool:
    return Path(source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run(args: argparse.Namespace) -> None:
    device = args.device or pick_device()
    half = device.startswith("cuda")  # FP16 only helps (and works) on GPU

    print(f"[model] loading weights: {args.weights}")
    model = YOLO(args.weights)

    # --- single image: predict once, optionally save, done ---
    if is_image(args.source):
        results = model.predict(
            source=args.source,
            device=device,
            half=half,
            imgsz=args.imgsz,
            conf=args.conf,
            save=args.save,
            project="outputs",
            name="predict",
            exist_ok=True,
        )
        r = results[0]
        print(f"[image] detected {len(r.boxes)} objects")
        if args.save:
            print(f"[image] annotated image saved under outputs/predict/")
        return

    # --- webcam / video stream ---
    cam_index = int(args.source) if is_camera(args.source) else args.source
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise SystemExit(f"[error] could not open source: {args.source}")

    writer = None
    if args.save:
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        Path("outputs").mkdir(exist_ok=True)
        out_path = "outputs/annotated.mp4"
        writer = cv2.VideoWriter(
            out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h)
        )
        print(f"[save] writing annotated video to {out_path}")

    fps_avg = 0.0
    show = not args.no_show
    print("[run] press 'q' in the window to quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            results = model.predict(
                source=frame,
                device=device,
                half=half,
                imgsz=args.imgsz,
                conf=args.conf,
                verbose=False,
            )
            dt = time.perf_counter() - t0
            fps_avg = 0.9 * fps_avg + 0.1 * (1.0 / max(dt, 1e-6)) if fps_avg else 1.0 / dt

            annotated = results[0].plot()
            cv2.putText(
                annotated,
                f"{fps_avg:5.1f} FPS  |  {len(results[0].boxes)} objs  |  {device}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if writer is not None:
                writer.write(annotated)
            if show:
                cv2.imshow("realtime-object-detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    print(f"[done] average ~{fps_avg:.1f} FPS")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-time YOLO object detection")
    p.add_argument("--source", default="0", help="webcam index (e.g. 0), video path, or image path")
    p.add_argument("--weights", default="yolov8n.pt", help="model weights (.pt)")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    p.add_argument("--device", default="", help="force device, e.g. 'cuda:0' or 'cpu' (auto if empty)")
    p.add_argument("--save", action="store_true", help="save annotated output")
    p.add_argument("--no-show", action="store_true", help="do not open a display window")
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())
