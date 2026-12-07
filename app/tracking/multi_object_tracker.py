from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic

import numpy as np

from app.ocr.plate_ocr_engine import OCRResult
from app.voting.plate_voter import PlateVoter


BBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class Detection:
    bbox: BBox
    confidence: float
    observed: bool = True


@dataclass
class VehicleTrack:
    track_id: int
    bbox: BBox
    first_seen: float
    last_seen: float
    last_frame_id: int
    observed: bool = True
    missed: int = 0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=float))
    voter: PlateVoter = field(default_factory=PlateVoter)
    best_crop: object | None = None
    best_crop_score: float = -1.0
    ocr_calls: int = 0
    ocr_results: list[OCRResult] = field(default_factory=list)
    voted_frame_ids: set[int] = field(default_factory=set)
    crossing_emitted: bool = False
    event_emitted: bool = False
    trigger_source: str = ""
    crossing_direction: str = ""

    def add_ocr(self, result: OCRResult, frame_id: int) -> bool:
        """Count at most one independent vote for a physical source frame."""
        self.ocr_calls += 1
        self.ocr_results.append(result)
        if frame_id in self.voted_frame_ids:
            return False
        self.voted_frame_ids.add(frame_id)
        self.voter.add_result(result)
        return True

    @property
    def reference_point(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, float(y2))


class MultiObjectTracker:
    """Small SORT-like IoU tracker with constant-velocity prediction.

    It deliberately has no discovery ability: callers must provide detections on
    detector frames. Empty updates only predict and age existing tracks.
    """

    def __init__(self, iou_threshold: float = 0.25, max_missed: int = 8):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self.tracks: dict[int, VehicleTrack] = {}
        self.removed_tracks: list[VehicleTrack] = []

    def update(self, detections: list[Detection] | None, frame_id: int, timestamp: float | None = None) -> list[VehicleTrack]:
        timestamp = monotonic() if timestamp is None else timestamp
        detections = detections or []
        unmatched_tracks = set(self.tracks)
        unmatched_detections = set(range(len(detections)))
        pairs = []
        for track_id, track in self.tracks.items():
            predicted = tuple(int(v) for v in (np.asarray(track.bbox) + track.velocity))
            for index, detection in enumerate(detections):
                pairs.append((self._iou(predicted, detection.bbox), track_id, index))

        for score, track_id, index in sorted(pairs, reverse=True):
            if score < self.iou_threshold or track_id not in unmatched_tracks or index not in unmatched_detections:
                continue
            track = self.tracks[track_id]
            new_bbox = np.asarray(detections[index].bbox, dtype=float)
            track.velocity = 0.7 * track.velocity + 0.3 * (new_bbox - np.asarray(track.bbox))
            track.bbox = detections[index].bbox
            track.last_seen = timestamp
            track.last_frame_id = frame_id
            track.observed = detections[index].observed
            track.missed = 0
            unmatched_tracks.remove(track_id)
            unmatched_detections.remove(index)

        for track_id in unmatched_tracks:
            track = self.tracks[track_id]
            track.bbox = tuple(int(v) for v in (np.asarray(track.bbox) + track.velocity))
            track.last_frame_id = frame_id
            track.observed = False
            track.missed += 1

        for index in unmatched_detections:
            detection = detections[index]
            track = VehicleTrack(self._next_id, detection.bbox, timestamp, timestamp, frame_id, detection.observed)
            self.tracks[track.track_id] = track
            self._next_id += 1

        for track_id in [key for key, track in self.tracks.items() if track.missed > self.max_missed]:
            self.removed_tracks.append(self.tracks.pop(track_id))
        return list(self.tracks.values())

    @staticmethod
    def _iou(a: BBox, b: BBox) -> float:
        x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        return intersection / max(1, area_a + area_b - intersection)


def associate_plate_to_track(plate_bbox: BBox, tracks: list[VehicleTrack], ambiguity_ratio: float = 0.85) -> VehicleTrack | None:
    """Assign a plate only when one observed vehicle contains it unambiguously."""
    px, py = (plate_bbox[0] + plate_bbox[2]) / 2, (plate_bbox[1] + plate_bbox[3]) / 2
    scored = []
    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        if track.observed and x1 <= px <= x2 and y1 <= py <= y2:
            scored.append((MultiObjectTracker._iou(plate_bbox, track.bbox), track))
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return None
    if len(scored) > 1 and scored[1][0] >= scored[0][0] * ambiguity_ratio:
        return None
    return scored[0][1]
