"""Offline video regression evaluator for Local Camera Detector."""
from __future__ import annotations

import argparse
import os
import sys

import cv2

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "camera_detector"))

from app.filters import FilterConfig, parse_zones  # noqa: E402
from app.model import YoloxModel, resolve_model_path  # noqa: E402
from app.pipeline import CameraConfig, FrameDetector  # noqa: E402


def evaluate_video(model: YoloxModel, path: str, cfg: CameraConfig, stride: int = 5) -> tuple[list[str], int, int]:
    events: list[str] = []
    now = 0.0

    def on_det(label: str, det, _frame, _first):
        events.append(f"{now:.1f}s {label}({int(round(det.score * 100))}%)")

    detector = FrameDetector(model, cfg, on_det)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    if fps <= 0 or fps > 60:
        fps = 20.0
    n = 0
    while cap.grab():
        n += 1
        now = n / fps
        if n % stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
                detector.step(small, now)
    cap.release()
    return events, detector.checks, detector.average_ms()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Local Camera Detector on MP4 clips")
    parser.add_argument("--model", default="yolox_tiny", help="Model name or path to .onnx")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dog-as-cat", action="store_true")
    parser.add_argument("--exclude-zone", action="append", default=[])
    parser.add_argument("videos", nargs="+")
    args = parser.parse_args()

    model = YoloxModel(resolve_model_path(args.model), threads=args.threads)
    cfg = CameraConfig(
        name="eval",
        url="",
        classes=["person", "cat"],
        thresholds={"person": 0.55, "cat": 0.45},
        class_aliases={"dog": "cat"} if args.dog_as_cat else {},
        filters=FilterConfig(exclude_zones=parse_zones(args.exclude_zone)),
    )
    for video in args.videos:
        events, checks, avg_ms = evaluate_video(model, video, cfg)
        print(f"{os.path.basename(video):28s} checks={checks:3d} avg={avg_ms:3d}ms | {' '.join(events) or '(none)'}")


if __name__ == "__main__":
    main()
