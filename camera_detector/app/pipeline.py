"""Core frame-processing pipeline and RTSP stream reader."""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import quote

import cv2
import numpy as np

from .coco import PET_CLASSES, build_class_map
from .filters import FilterConfig, filter_detections
from .model import Detection, YoloxModel
from .motion import MotionGate, box_is_moving

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|timeout;8000000")

DEFAULT_CONFIRMATION: dict[str, tuple[int, int]] = {
    "person": (3, 4),
    "cat": (2, 3),
    "dog": (2, 3),
}


@dataclass
class CameraConfig:
    name: str
    url: str
    username: str = ""
    password: str = ""
    classes: list[str] = field(default_factory=lambda: ["person", "cat"])
    thresholds: dict[str, float] = field(default_factory=lambda: {"person": 0.55, "cat": 0.45})
    class_aliases: dict[str, str] = field(default_factory=dict)
    filters: FilterConfig = field(default_factory=FilterConfig)
    check_interval: float = 0.3
    repeat_interval: float = 5.0
    motion_hold_seconds: float = 2.0
    idle_check_seconds: float = 30.0
    global_settle_seconds: float = 0.8
    min_motion_ratio: float = 0.04


def inject_rtsp_credentials(url: str, username: str = "", password: str = "") -> str:
    if not username or "@" in url.split("://", 1)[-1]:
        return url
    creds = f"{quote(username, safe='')}:{quote(password, safe='')}@"
    return url.replace("rtsp://", "rtsp://" + creds, 1)


class FrameDetector:
    """Stateful per-camera detector suitable for both live RTSP and offline video testing."""

    def __init__(
        self,
        model: YoloxModel,
        config: CameraConfig,
        on_detection: Callable[[str, Detection, np.ndarray, bool], None],
    ) -> None:
        self.model = model
        self.config = config
        self.on_detection = on_detection
        self.class_map = build_class_map(config.classes, config.class_aliases)
        self.labels = sorted(set(self.class_map.values()))
        self.motion = MotionGate()
        self.confirm: dict[str, tuple[int, int]] = {
            label: DEFAULT_CONFIRMATION.get(label, (2, 3)) for label in self.labels
        }
        self.seen: dict[str, deque[bool]] = {
            label: deque(maxlen=self.confirm[label][1]) for label in self.labels
        }
        self.sent: dict[str, float] = {label: -1e9 for label in self.labels}
        self.active_until = -1e9
        self.settle_until = -1e9
        self.last_check = -1e9
        self.last_idle = -1e9
        self.times: deque[float] = deque(maxlen=50)
        self.checks = 0

        # Query thresholds: lower threshold for pets so cross-class disambiguation can catch doubtful pet boxes
        self._query_thresholds = {
            label: (
                min(config.thresholds.get(label, 0.45), config.filters.pet_doubtful_score)
                if (config.filters.pet_person_disambiguation and "person" in self.labels and label in PET_CLASSES)
                else config.thresholds.get(label, 0.50)
            )
            for label in self.labels
        }

    def step(self, frame: np.ndarray, now: float) -> dict[str, list[Detection]]:
        """Process one frame at monotonic timestamp `now`."""
        motion = self.motion.update(frame)
        if motion.is_global_change:
            # Camera panned or full-room lighting flipped — pause briefly while background adapts
            self.settle_until = now + self.config.global_settle_seconds
            for history in self.seen.values():
                history.clear()
            return {}

        if motion.changed_ratio > 0.0008:
            self.active_until = now + self.config.motion_hold_seconds

        idle = (now - self.last_idle) > self.config.idle_check_seconds
        if now < self.settle_until and not idle:
            return {}
        if (now - self.last_check) < self.config.check_interval:
            return {}
        if now > self.active_until and not idle:
            return {}

        self.last_check = now
        if idle:
            self.last_idle = now

        t0 = time.monotonic()
        raw = self.model.detect(frame, self.class_map, self._query_thresholds)
        self.times.append(time.monotonic() - t0)
        self.checks += 1

        filtered = filter_detections(raw, self.config.thresholds, frame.shape, self.config.filters)
        for label, history in self.seen.items():
            hits = [
                det
                for det in filtered.get(label, [])
                if box_is_moving(motion.mask, det.box, frame.shape, self.config.min_motion_ratio)
            ]
            history.append(bool(hits))
            needed, _ = self.confirm[label]
            if hits and sum(history) >= needed and (now - self.sent[label]) >= self.config.repeat_interval:
                is_first = (now - self.sent[label]) > 60.0
                self.sent[label] = now
                best = max(hits, key=lambda d: d.score)
                self.on_detection(label, best, frame, is_first)
        return filtered

    def average_ms(self) -> int:
        return round(1000 * sum(self.times) / len(self.times)) if self.times else 0


class RtspReader(threading.Thread):
    """Background thread that always keeps only the freshest frame and reconnects automatically."""

    def __init__(self, url: str) -> None:
        super().__init__(daemon=True)
        self.url = url
        self.frame: np.ndarray | None = None
        self.number = 0
        self.stamp = 0.0
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            while capture.isOpened() and not self._stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                self.frame = frame
                self.number += 1
                self.stamp = time.monotonic()
            capture.release()
            if not self._stop.is_set():
                time.sleep(5.0)
