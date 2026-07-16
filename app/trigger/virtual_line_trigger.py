from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np


@dataclass
class TriggerResult:
    triggered: bool
    motion_score: float
    band_bbox: tuple[int, int, int, int]
    line: tuple[int, int, int, int]
    vehicle_present: bool = False


class VirtualLineTrigger:
    def __init__(self, config: dict):
        self.x1 = int(config["x1"])
        self.y1 = int(config["y1"])
        self.x2 = int(config["x2"])
        self.y2 = int(config["y2"])
        self.trigger_band_height = int(config["trigger_band_height"])
        self.motion_threshold = int(config["motion_threshold"])
        self.min_motion_area = float(config["min_motion_area"])
        self.required_consecutive_frames = int(config.get("required_consecutive_frames", 3))
        self.cooldown_seconds = float(config["cooldown_seconds"])
        self.previous_band = None
        self.last_trigger_time = 0.0
        self.motion_streak = 0

    def update(self, frame) -> TriggerResult:
        h, w = frame.shape[:2]
        band = self.band_bbox(w, h)
        x1, y1, x2, y2 = band
        band_frame = frame[y1:y2, x1:x2]

        motion_score = 0.0
        vehicle_present = False
        if band_frame.size:
            gray = cv2.cvtColor(band_frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            if self.previous_band is not None and self.previous_band.shape == gray.shape:
                diff = cv2.absdiff(self.previous_band, gray)
                _, mask = cv2.threshold(diff, self.motion_threshold, 255, cv2.THRESH_BINARY)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                motion_score = float(sum(cv2.contourArea(c) for c in contours))
                vehicle_present = motion_score >= self.min_motion_area
            self.previous_band = gray

        now = time.monotonic()
        self.motion_streak = self.motion_streak + 1 if vehicle_present else 0
        cooldown_ok = now - self.last_trigger_time >= self.cooldown_seconds
        triggered = self.motion_streak >= self.required_consecutive_frames and cooldown_ok
        if triggered:
            self.last_trigger_time = now
            self.motion_streak = 0

        return TriggerResult(
            triggered=triggered,
            motion_score=motion_score,
            band_bbox=band,
            line=(self.x1, self.y1, self.x2, self.y2),
            vehicle_present=vehicle_present,
        )

    def band_bbox(self, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
        line_y = int((self.y1 + self.y2) / 2)
        half = self.trigger_band_height // 2
        return (
            max(0, min(self.x1, self.x2)),
            max(0, line_y - half),
            min(frame_width, max(self.x1, self.x2)),
            min(frame_height, line_y + half),
        )
