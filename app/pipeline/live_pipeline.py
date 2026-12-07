from __future__ import annotations

from datetime import datetime
import os
import threading
import time

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp",
)

import cv2

from app.actions.barrier_controller import BarrierController
from app.camera.frame_buffer import FrameBuffer
from app.camera.rtsp_reader import RTSPReader
from app.config_loader import load_config
from app.detection.opencv_plate_detector import OpenCVPlateDetector
from app.ocr.plate_ocr_engine import PlateOCREngine
from app.storage.event_storage import EventStorage
from app.trigger.virtual_line_trigger import TriggerResult, VirtualLineTrigger
from app.ui.overlay import compute_plate_search_roi, draw_overlay
from app.voting.plate_voter import PlateVoter
from app.pipeline.stream_processor import StreamProcessor


class LiveANPRPipeline:
    def __init__(self, config: dict):
        self.config = config
        cv2.setNumThreads(max(1, int(config.get("performance", {}).get("runtime_threads", 2))))
        camera_config = config["camera"]
        rtsp_url = os.getenv(camera_config["rtsp_url_env"], "")
        self.reader = RTSPReader(
            rtsp_url=rtsp_url,
            reconnect_delay_sec=float(camera_config["reconnect_delay_sec"]),
            default_fps=float(camera_config["default_fps"]),
        )
        self.frame_buffer = FrameBuffer(max_seconds=float(config["event"]["pre_seconds"]) + 2.0)
        self.trigger = VirtualLineTrigger(config["virtual_line"])
        self.detector = OpenCVPlateDetector(max_candidates=int(config["event"]["max_candidates_per_frame"]))
        self.ocr = PlateOCREngine(config["ocr"])
        self.storage = EventStorage(output_config=config.get("output", {}))
        self.barrier = BarrierController(**config.get("barrier", {}))
        self.stream_processor = StreamProcessor(config)
        self.last_decision = None
        self.last_decision_time = None
        self.event_active = False
        self._active_event_keys: set[tuple[str, int | None]] = set()
        self._event_lock = threading.Lock()
        self._plate_presence_streak = 0
        self._last_plate_presence_trigger_time = 0.0
        self.debug_enabled = bool(config.get("output", {}).get("save_debug_candidates", True))

    @classmethod
    def from_config(cls, path: str):
        return cls(load_config(path))

    def run(self) -> None:
        if not self.reader.open():
            raise RuntimeError("RTSP stream could not be opened. Check RTSP_URL and network access.")

        window_name = self.config["display"]["window_name"]
        preview_width = int(self.config["display"]["preview_width"])
        print(f"RTSP opened: {self.reader.width}x{self.reader.height} @ {self.reader.fps:.1f} fps")
        print("Keys: Q/ESC exit | S manual event | D toggle debug saving")

        try:
            while True:
                packet = self.reader.read_packet()
                if packet is None:
                    continue
                frame, now = packet.frame, packet.timestamp
                self.frame_buffer.add(frame, now, packet.frame_id)
                trigger_result = self.trigger.update(frame)
                processed = self.stream_processor.process(frame, packet.frame_id, now, trigger_result.triggered)
                roi = compute_plate_search_roi(frame.shape, trigger_result.line, self.config["plate_search_roi"])
                plate_candidate_count = self._update_plate_presence_trigger(frame, roi)

                if self._should_trigger_from_plate_presence():
                    self._start_event(trigger_source="plate_presence")
                for request in processed.triggers:
                    self._start_event(track_id=request.track_id, trigger_source=request.source, crossing_direction=request.direction)

                preview = draw_overlay(
                    frame,
                    trigger_result,
                    roi,
                    preview_width,
                    event_active=self.event_active,
                    last_decision=self.last_decision,
                    decision_time_sec=self.last_decision_time,
                    debug_enabled=self.debug_enabled,
                    show_trigger_overlay=bool(self.config["display"].get("show_trigger_overlay", False)),
                    plate_candidate_count=plate_candidate_count,
                )
                try:
                    cv2.imshow(window_name, preview)
                except cv2.error as exc:
                    raise RuntimeError(
                        "OpenCV GUI support is not available. Reinstall opencv-python GUI build "
                        "or use a Python version with compatible opencv-python wheels."
                    ) from exc
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("s"), ord("S")):
                    self._start_event(manual=True, trigger_source="manual")
                if key in (ord("d"), ord("D")):
                    self.debug_enabled = not self.debug_enabled
        finally:
            self.reader.release()
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    def _start_event(self, manual: bool = False, track_id: int | None = None, trigger_source: str = "", crossing_direction: str = "") -> None:
        event_key = ("track", track_id) if track_id is not None else ("global", None)
        with self._event_lock:
            if event_key in self._active_event_keys or (track_id is None and self._active_event_keys):
                return
            self._active_event_keys.add(event_key)
            self.event_active = bool(self._active_event_keys)

        worker = threading.Thread(target=self._event_worker, kwargs={"manual": manual, "track_id": track_id, "trigger_source": trigger_source, "crossing_direction": crossing_direction, "_event_key": event_key}, daemon=True)
        worker.start()

    def _update_plate_presence_trigger(self, frame, roi: tuple[int, int, int, int]) -> int:
        trigger_config = self.config.get("plate_presence_trigger", {})
        if not trigger_config.get("enabled", True) or self.event_active:
            self._plate_presence_streak = 0
            return 0

        x1, y1, x2, y2 = roi
        search_roi = frame[y1:y2, x1:x2]
        candidates = self.detector.detect(search_roi)
        min_score = float(trigger_config.get("min_candidate_score", 0.45))
        strong_candidates = [candidate for candidate in candidates if candidate.score >= min_score]
        if strong_candidates:
            self._plate_presence_streak += 1
        else:
            self._plate_presence_streak = 0
        return len(strong_candidates)

    def _should_trigger_from_plate_presence(self) -> bool:
        trigger_config = self.config.get("plate_presence_trigger", {})
        if not trigger_config.get("enabled", True):
            return False

        required = int(trigger_config.get("required_consecutive_frames", 2))
        cooldown = float(trigger_config.get("cooldown_seconds", 4.0))
        now = time.monotonic()
        if self._plate_presence_streak < required:
            return False
        if now - self._last_plate_presence_trigger_time < cooldown:
            return False

        self._last_plate_presence_trigger_time = now
        self._plate_presence_streak = 0
        return True

    def _event_worker(self, manual: bool = False, _event_key=None, **metadata) -> None:
        try:
            self._process_event(manual=manual, **metadata)
        except Exception as exc:
            print(f"EVENT ERROR: {exc}")
        finally:
            with self._event_lock:
                self._active_event_keys.discard(_event_key)
                self.event_active = bool(self._active_event_keys)

    def _process_event(self, manual: bool = False, track_id: int | None = None, trigger_source: str = "", crossing_direction: str = "") -> None:
        event_start = time.perf_counter()
        event_id = "EVT_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if track_id is not None:
            event_id += f"_T{track_id}"
        event_config = self.config["event"]
        ocr_config = self.config["ocr"]
        voter = PlateVoter(
            early_stop_min_votes=int(ocr_config["early_stop_min_votes"]),
            early_stop_min_confidence=float(ocr_config["early_stop_min_confidence"]),
            approve_min_votes=int(ocr_config["approve_min_votes"]),
            approve_min_vote_ratio=float(ocr_config["approve_min_vote_ratio"]),
            approve_min_confidence=float(ocr_config["approve_min_confidence"]),
        )
        max_frames = int(event_config["max_frames_per_event"])
        max_ocr_calls = int(event_config["max_total_ocr_calls"])
        process_seconds = float(event_config["process_seconds"])
        pre_seconds = float(event_config["pre_seconds"])

        # Let the live loop keep reading frames while this worker processes the event window.
        time.sleep(process_seconds)
        recent = self.frame_buffer.get_recent(pre_seconds + process_seconds + 0.2)
        selected_frames = [(frame_id, frame) for _, frame_id, frame in recent]
        if len(selected_frames) > max_frames:
            step = max(1, len(selected_frames) // max_frames)
            selected_frames = selected_frames[::step][:max_frames]
        frame_selection_time = time.perf_counter() - event_start

        detection_time = 0.0
        ocr_time = 0.0
        voting_time = 0.0
        ocr_calls = 0
        best_crop = None
        best_score = -1.0
        debug_candidates = []
        debug_rois = []
        ocr_debug_results = []
        vehicle_track = self.stream_processor.tracker.tracks.get(track_id) if track_id is not None else None

        rectification_applied = False
        voted_frame_ids = set()
        for frame_id, frame in selected_frames:
            trigger_result = TriggerResult(False, 0.0, self.trigger.band_bbox(frame.shape[1], frame.shape[0]), (self.trigger.x1, self.trigger.y1, self.trigger.x2, self.trigger.y2))
            roi_bbox = compute_plate_search_roi(frame.shape, trigger_result.line, self.config["plate_search_roi"])
            x1, y1, x2, y2 = roi_bbox
            if vehicle_track is not None:
                tx1, ty1, tx2, ty2 = vehicle_track.bbox
                x1, y1, x2, y2 = max(x1, tx1), max(y1, ty1), min(x2, tx2), min(y2, ty2)
                if x2 <= x1 or y2 <= y1:
                    continue
            search_roi = frame[y1:y2, x1:x2]
            if self.debug_enabled and len(debug_rois) < 8:
                debug_rois.append(search_roi.copy())

            t0 = time.perf_counter()
            candidates = self.detector.detect(search_roi)
            detection_time += time.perf_counter() - t0

            for candidate in candidates:
                if ocr_calls >= max_ocr_calls:
                    break
                if self.debug_enabled and len(debug_candidates) < 40:
                    debug_candidates.append(candidate.crop.copy())
                if candidate.score > best_score:
                    best_score = candidate.score
                    best_crop = candidate.crop.copy()
                    if vehicle_track is not None:
                        vehicle_track.best_crop_score = candidate.score
                        vehicle_track.best_crop = candidate.crop.copy()

                t0 = time.perf_counter()
                rectified = self.stream_processor.rectify_plate(candidate.crop)
                rectification_applied = rectification_applied or rectified.applied
                result = self.ocr.recognize(rectified.image)
                ocr_time += time.perf_counter() - t0
                ocr_calls += 1
                ocr_debug_results.append(
                    {
                        "raw_text": result.raw_text,
                        "raw_output_type": result.raw_output_type,
                        "raw_output_repr": result.raw_output_repr,
                        "plate": result.plate,
                        "confidence": round(result.confidence, 4),
                        "valid": result.valid,
                        "frame_id": frame_id,
                        "character_confidence": result.character_confidence,
                        "region_confidence": result.region_confidence,
                        "model_name": result.model_name,
                        "rectification_applied": rectified.applied,
                    }
                )

                t0 = time.perf_counter()
                if frame_id not in voted_frame_ids:
                    voter.add_result(result)
                    voted_frame_ids.add(frame_id)
                    if vehicle_track is not None:
                        vehicle_track.add_ocr(result, frame_id)
                stop = voter.should_stop_early()
                voting_time += time.perf_counter() - t0
                if stop:
                    break
            if voter.should_stop_early() or ocr_calls >= max_ocr_calls:
                break

        t0 = time.perf_counter()
        decision = voter.final_decision()
        voting_time += time.perf_counter() - t0
        decision_time = time.perf_counter() - event_start
        access_authorized = self.barrier.is_authorized(decision.plate)
        timings = {
            "frame_selection_time": round(frame_selection_time, 4),
            "detection_time": round(detection_time, 4),
            "ocr_time": round(ocr_time, 4),
            "voting_time": round(voting_time, 4),
            "decision_time": round(decision_time, 4),
            "manual": manual,
            "track_id": track_id,
            "trigger_source": trigger_source,
            "crossing_direction": crossing_direction,
            "rectification_applied": rectification_applied,
        }

        event_dir = self.storage.save_event(
            event_id=event_id,
            decision=decision,
            decision_time_sec=decision_time,
            frames_used=len(selected_frames),
            ocr_calls=ocr_calls,
            best_crop=best_crop,
            candidates=debug_candidates if self.debug_enabled else [],
            roi_samples=debug_rois if self.debug_enabled else [],
            timings=timings,
            ocr_results=ocr_debug_results,
            metadata={"track_id": track_id, "trigger_source": trigger_source, "crossing_direction": crossing_direction, "ocr_model": self.ocr.model_name, "rectification_applied": rectification_applied, "access_authorized": access_authorized},
        )

        if decision.status == "ONAYLANDI" and access_authorized:
            self.barrier.open(decision.plate, event_id)

        self.last_decision = decision
        self.last_decision_time = decision_time
        self._print_result(decision, len(selected_frames), ocr_calls, decision_time, event_dir)
    @staticmethod
    def _print_result(decision, frames_used: int, ocr_calls: int, decision_time: float, event_dir) -> None:
        print()
        print("ANPR RESULT")
        print(f"Plate: {decision.plate or '-'}")
        print(f"Status: {decision.status}")
        print(f"Votes: {decision.votes}/{decision.total_valid_votes}")
        print(f"Confidence: {decision.confidence:.2f}")
        print(f"Frames used: {frames_used}")
        print(f"OCR calls: {ocr_calls}")
        print(f"Decision time: {decision_time:.2f} sec")
        print(f"Event folder: {event_dir}")
