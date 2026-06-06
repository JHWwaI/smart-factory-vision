"""Sanity check: verify Torch, CUDA, and Ultralytics are wired up correctly.

Run:
    python -m realtime_detect.check_env
"""

from __future__ import annotations


def main() -> None:
    import torch

    print("=== environment check ===")
    print(f"torch version      : {torch.__version__}")
    print(f"CUDA available     : {torch.cuda.is_available()}")
    print(f"MPS available      : {torch.backends.mps.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version (torch): {torch.version.cuda}")
        print(f"GPU                : {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"VRAM               : {props.total_memory / 1024**3:.1f} GB")
        print(f"compute capability : {props.major}.{props.minor}")
    elif torch.backends.mps.is_available():
        print("GPU                : Apple Silicon (MPS / Metal)")

    from ultralytics import YOLO
    from ultralytics import __version__ as ultra_version

    print(f"ultralytics version: {ultra_version}")

    # Tiny end-to-end test: load nano weights and run on a bundled sample
    print("\n[test] loading yolov8n and running one inference...")
    if torch.cuda.is_available():
        test_device = 0
    elif torch.backends.mps.is_available():
        test_device = "mps"
    else:
        test_device = "cpu"
    model = YOLO("yolov8n.pt")
    results = model.predict(
        source="https://ultralytics.com/images/bus.jpg",
        device=test_device,
        verbose=False,
    )
    print(f"[test] OK - detected {len(results[0].boxes)} objects on the sample image")
    print("\nEverything works. You're ready to detect / train.")


if __name__ == "__main__":
    main()
