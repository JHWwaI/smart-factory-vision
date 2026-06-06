"""Gradio web demo for the object detector.

Run:
    python -m realtime_detect.app

Then open the printed local URL. Upload an image (or a video) and the model
draws boxes. Swap --weights for your own trained model once you have one.
"""

from __future__ import annotations

import argparse

import gradio as gr
import torch
from ultralytics import YOLO

_MODEL: YOLO | None = None
if torch.cuda.is_available():
    _DEVICE = "cuda:0"
elif torch.backends.mps.is_available():
    _DEVICE = "mps"
else:
    _DEVICE = "cpu"


def get_model(weights: str) -> YOLO:
    global _MODEL
    if _MODEL is None:
        _MODEL = YOLO(weights)
    return _MODEL


def detect_image(image, conf, weights):
    model = get_model(weights)
    results = model.predict(
        source=image,
        device=_DEVICE,
        half=_DEVICE.startswith("cuda"),
        conf=conf,
        verbose=False,
    )
    r = results[0]
    # results[0].plot() returns a BGR numpy array; convert to RGB for Gradio
    annotated = r.plot()[:, :, ::-1]
    summary = {}
    for c in r.boxes.cls.tolist():
        label = model.names[int(c)]
        summary[label] = summary.get(label, 0) + 1
    return annotated, summary


def build_ui(weights: str) -> gr.Blocks:
    with gr.Blocks(title="Real-time Object Detection") as demo:
        gr.Markdown(
            "# 🔍 Real-time Object Detection\n"
            f"Running **{weights}** on **{_DEVICE}**. "
            "Upload an image to detect objects."
        )
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="numpy", label="Input image")
                conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold")
                btn = gr.Button("Detect", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Detections")
                out_json = gr.Label(label="Counts by class")
        btn.click(
            fn=lambda img, c: detect_image(img, c, weights),
            inputs=[inp, conf],
            outputs=[out_img, out_json],
        )
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    cli = parser.parse_args()
    build_ui(cli.weights).launch(share=cli.share)
