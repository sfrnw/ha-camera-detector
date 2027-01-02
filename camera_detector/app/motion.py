"""Adaptive motion gate with immunity to global PTZ pans and room light switches."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MotionResult:
    mask: np.ndarray
    changed_ratio: float
    is_global_change: bool


class MotionGate:
    """Computes a low-res pixel-change mask against a running background model."""

    def __init__(
        self,
        width: int = 320,
        height: int = 180,
        diff_threshold: int = 12,
        alpha: float = 0.08,
        global_change_threshold: float = 0.45,
    ) -> None:
        self.width = width
        self.height = height
        self.diff_threshold = diff_threshold
        self.alpha = alpha
        self.global_change_threshold = global_change_threshold
        self.background: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> MotionResult:
        grey = cv2.GaussianBlur(
            cv2.cvtColor(cv2.resize(frame, (self.width, self.height)), cv2.COLOR_BGR2GRAY),
            (7, 7),
            0,
        )
        if self.background is None:
            self.background = grey.astype(np.float32)
            empty = np.zeros((self.height, self.width), dtype=bool)
            return MotionResult(mask=empty, changed_ratio=0.0, is_global_change=False)

        mask = cv2.absdiff(grey, cv2.convertScaleAbs(self.background)) > self.diff_threshold
        changed_ratio = float(mask.mean())
        is_global = changed_ratio >= self.global_change_threshold
        blend = 0.5 if is_global else self.alpha
        cv2.accumulateWeighted(grey, self.background, blend)
        return MotionResult(mask=mask, changed_ratio=changed_ratio, is_global_change=is_global)


def box_is_moving(
    mask: np.ndarray,
    box: tuple[int, int, int, int],
    frame_shape: tuple[int, ...],
    min_motion_ratio: float = 0.04,
) -> bool:
    """Return True when at least `min_motion_ratio` of the box's pixels changed."""
    frame_h, frame_w = frame_shape[:2]
    sx = mask.shape[1] / max(1, frame_w)
    sy = mask.shape[0] / max(1, frame_h)
    x1 = max(0, int(box[0] * sx))
    y1 = max(0, int(box[1] * sy))
    x2 = min(mask.shape[1], int(box[2] * sx) + 1)
    y2 = min(mask.shape[0], int(box[3] * sy) + 1)
    part = mask[y1:y2, x1:x2]
    return part.size > 0 and float(part.mean()) > min_motion_ratio
