from __future__ import annotations

from dataclasses import dataclass, field
import time

from app.detection.motion_vehicle_detector import MotionVehicleDetector
from app.detection.onnx_vehicle_detector import ONNXVehicleDetector
from app.ocr.plate_rectifier import PlateRectifier, RectificationResult
from app.pipeline.event_coordinator import EventCoordinator, EventRequest
from app.tracking.multi_object_tracker import MultiObjectTracker, VehicleTrack
from app.trigger.tracked_line_crossing import TrackedLineCrossing


@dataclass
class ProcessResult:
    frame_id: int
    tracks: list[VehicleTrack]
    triggers: list[EventRequest] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


class StreamProcessor:
    """Shared stateful frame path for RTSP and MP4 sources."""

    def __init__(self, config: dict, vehicle_detector=None, tracker=None):
        performance = config.get("performance", {})
        tracking = config.get("tracking", {})
        line = config.get("virtual_line", {})
        self.detection_interval = max(1, int(performance.get("detection_interval", 3)))
        if vehicle_detector is not None:
            self.vehicle_detector = vehicle_detector
        elif tracking.get("detector") == "onnx_yolo":
            self.vehicle_detector = ONNXVehicleDetector(
                str(tracking.get("model_path", "")),
                input_size=int(performance.get("detector_input_width", 416)),
                confidence=float(tracking.get("confidence", 0.35)),
            )
        else:
            self.vehicle_detector = MotionVehicleDetector(
                min_area=int(tracking.get("min_vehicle_area", 5000)),
                input_width=int(performance.get("detector_input_width", 640)),
            )
        self.tracker = tracker or MultiObjectTracker(
            iou_threshold=float(tracking.get("iou_threshold", 0.2)),
            max_missed=int(tracking.get("max_missed_frames", 10)),
        )
        line_tuple = (int(line["x1"]), int(line["y1"]), int(line["x2"]), int(line["y2"]))
        self.crossing = TrackedLineCrossing(
            line_tuple,
            hysteresis=float(line.get("crossing_hysteresis_px", 6)),
            direction=str(line.get("crossing_direction", "both")),
        )
        self.trigger_mode = str(line.get("mode", "motion_band"))
        self.events = EventCoordinator(float(line.get("cooldown_seconds", 4)))
        rectification = config.get("rectification", {})
        self.rectifier = PlateRectifier(
            enabled=bool(rectification.get("enabled", False)),
            min_area_ratio=float(rectification.get("min_area_ratio", 0.2)),
        )

    def process(self, frame, frame_id: int, timestamp: float, motion_triggered: bool = False) -> ProcessResult:
        start = time.perf_counter()
        detector_ran = frame_id % self.detection_interval == 0 or not self.tracker.tracks
        detections = self.vehicle_detector.detect(frame) if detector_ran else []
        detection_time = time.perf_counter() - start
        tracks = self.tracker.update(detections, frame_id, timestamp)
        triggers = []
        if self.trigger_mode == "motion_band" and motion_triggered:
            request = EventRequest(None, "motion_band", timestamp)
            if self.events.submit(request):
                triggers.append(request)
        elif self.trigger_mode == "tracked_line_crossing":
            for track in tracks:
                direction = self.crossing.update(track.track_id, track.reference_point, observed=track.observed)
                if direction:
                    request = EventRequest(track.track_id, "tracked_line_crossing", timestamp, direction)
                    if self.events.submit(request):
                        track.crossing_emitted = True
                        track.trigger_source = request.source
                        track.crossing_direction = direction
                        triggers.append(request)
        return ProcessResult(
            frame_id,
            tracks,
            triggers,
            {"detection_sec": detection_time, "total_sec": time.perf_counter() - start, "detector_ran": detector_ran},
        )

    def rectify_plate(self, crop) -> RectificationResult:
        return self.rectifier.rectify(crop)
