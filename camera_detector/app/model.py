"""YOLOX ONNX Runtime CPU detector with class-aware NMS (Apache-2.0)."""
from __future__ import annotations

import os
import threading
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

MODEL_URLS: dict[str, str] = {
    "yolox_nano": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
    "yolox_tiny": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
    "yolox_s": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
}


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[int, int, int, int]  # (x1, y1, x2, y2) in source frame pixels


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over Union for two (x1, y1, x2, y2) boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def nms(detections: list[Detection], iou_threshold: float = 0.45) -> list[Detection]:
    """Greedy class-aware Non-Maximum Suppression."""
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: d.score, reverse=True):
        if all(iou(det.box, prev.box) <= iou_threshold for prev in kept):
            kept.append(det)
    return kept


def resolve_model_path(model_name: str, search_dirs: list[str] | None = None, cache_dir: str = "/data/models") -> str:
    """Locate an ONNX model file locally or download official Apache-2.0 weights."""
    if os.path.isfile(model_name):
        return model_name

    filename = f"{model_name}.onnx"
    dirs = list(search_dirs or []) + [cache_dir, "/app/models", "/app"]
    for directory in dirs:
        candidate = os.path.join(directory, filename)
        if os.path.isfile(candidate):
            return candidate
        legacy = os.path.join(directory, "model.onnx")
        if model_name == "yolox_tiny" and os.path.isfile(legacy):
            return legacy

    if model_name not in MODEL_URLS:
        raise ValueError(f"Unsupported model {model_name!r}. Choose from {sorted(MODEL_URLS)} or provide a .onnx path.")

    os.makedirs(cache_dir, exist_ok=True)
    target = os.path.join(cache_dir, filename)
    tmp = target + ".tmp"
    url = MODEL_URLS[model_name]
    print(f"Downloading {model_name} weights from {url} ...")
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, target)
    return target


class YoloxModel:
    """Thread-safe YOLOX ONNX Runtime CPU wrapper."""

    def __init__(self, model_path: str, threads: int = 2, nms_iou: float = 0.45) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.height, self.width = int(self.input.shape[2]), int(self.input.shape[3])
        self.nms_iou = nms_iou
        self._lock = threading.Lock()

        grids, strides = [], []
        for step in (8, 16, 32):
            y, x = np.meshgrid(np.arange(self.height // step), np.arange(self.width // step), indexing="ij")
            grids.append(np.stack((x, y), 2).reshape(-1, 2))
            strides.append(np.full((grids[-1].shape[0], 1), step))
        self.grid = np.concatenate(grids).astype(np.float32)
        self.stride = np.concatenate(strides).astype(np.float32)

    def detect(
        self,
        image: np.ndarray,
        class_map: dict[int, str],
        thresholds: dict[str, float],
    ) -> dict[str, list[Detection]]:
        """Run inference and return NMS-filtered detections grouped by logical class name."""
        frame_h, frame_w = image.shape[:2]
        ratio = min(self.height / frame_h, self.width / frame_w)
        resized = cv2.resize(
            image,
            (round(frame_w * ratio), round(frame_h * ratio)),
            interpolation=cv2.INTER_AREA,
        )
        canvas = np.full((self.height, self.width, 3), 114, np.uint8)
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)

        with self._lock:
            out = self.session.run(None, {self.input.name: blob})[0][0]

        centre = (out[:, :2] + self.grid) * self.stride
        size = np.exp(out[:, 2:4]) * self.stride
        obj = out[:, 4]

        raw: dict[str, list[Detection]] = {}
        for coco_idx, label in class_map.items():
            limit = thresholds.get(label, 0.5)
            scores = obj * out[:, 5 + coco_idx]
            for i in np.flatnonzero(scores >= limit):
                x1, y1, x2, y2 = (np.concatenate((centre[i] - size[i] / 2, centre[i] + size[i] / 2)) / ratio)
                box = (
                    max(0, min(frame_w, int(round(x1)))),
                    max(0, min(frame_h, int(round(y1)))),
                    max(0, min(frame_w, int(round(x2)))),
                    max(0, min(frame_h, int(round(y2)))),
                )
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                raw.setdefault(label, []).append(Detection(label=label, score=float(scores[i]), box=box))

        return {label: nms(dets, self.nms_iou) for label, dets in raw.items()}
