from __future__ import annotations

import argparse
from collections import Counter
from collections import deque
from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from pathlib import Path
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[1]))

import cv2

from app.config_loader import load_config
from app.detection.opencv_plate_detector import OpenCVPlateDetector
from app.ocr.plate_ocr_engine import PlateOCREngine
from app.storage.event_storage import EventStorage
from app.voting.plate_voter import PlateDecision
from app.voting.plate_voter import PlateVoter
from app.pipeline.stream_processor import StreamProcessor


PREVIEW_WINDOW_NAME = "Video ANPR"
PLATE_PANEL_X = 14
PLATE_PANEL_Y = 18
PLATE_PANEL_W = 390
PLATE_PANEL_HEADER_H = 42
PLATE_PANEL_ROW_H = 28
PLATE_PANEL_VISIBLE_ROWS = 5
PLATE_PANEL_SCROLL_W = 10


@dataclass
class VehicleSession:
    session_id: int
    start_frame: int
    start_time_sec: float
    end_frame: int | None = None
    end_time_sec: float | None = None
    frames_used: int = 0
    ocr_calls: int = 0
    best_crop: object | None = None
    best_score: float = -1.0
    valid_counts: Counter = field(default_factory=Counter)
    rolling_votes: deque = field(default_factory=deque)
    debug_candidates: list = field(default_factory=list)
    debug_rois: list = field(default_factory=list)
    ocr_results: list = field(default_factory=list)
    panel_entry_index: int | None = None


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    cv2.setNumThreads(max(1, int(config.get("performance", {}).get("runtime_threads", 2))))
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video could not be opened: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    print(f"Video opened: {width}x{height} @ {fps:.1f} fps | frames: {frame_count}")

    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        raise RuntimeError("Video opened but no frame was read.")

    rois = choose_rois(first_frame, args)
    for idx, roi in enumerate(rois, start=1):
        print(f"ROI {idx}: x1={roi[0]} y1={roi[1]} x2={roi[2]} y2={roi[3]}")

    detector = OpenCVPlateDetector(max_candidates=int(config["event"]["max_candidates_per_frame"]))
    ocr = PlateOCREngine(config["ocr"])
    stream_processor = StreamProcessor(config)
    voter = PlateVoter(
        early_stop_min_votes=int(config["ocr"]["early_stop_min_votes"]),
        early_stop_min_confidence=float(config["ocr"]["early_stop_min_confidence"]),
        approve_min_votes=int(config["ocr"]["approve_min_votes"]),
        approve_min_vote_ratio=float(config["ocr"]["approve_min_vote_ratio"]),
        approve_min_confidence=float(config["ocr"]["approve_min_confidence"]),
    )
    storage = EventStorage(output_config=config.get("output", {}))

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    start = time.perf_counter()
    frame_index = -1
    frames_used = 0
    ocr_calls = 0
    best_crop = None
    best_score = -1.0
    debug_candidates = []
    debug_rois = []
    ocr_debug_results = []
    first_candidate_frame = None
    min_score = float(args.min_candidate_score)
    exact_valid_counts = Counter()
    panel_valid_counts = Counter()
    rolling_votes = deque()
    vehicle_sessions: list[tuple[VehicleSession, Path, PlateDecision]] = []
    plate_panel_entries: list[PlateDecision] = []
    plate_panel_recent_frames: dict[str, int] = {}
    pending_panel_decision: PlateDecision | None = None
    active_panel_entry_index: int | None = None
    active_panel_confirmed = False
    active_panel_plate = ""
    panel_dirty = False
    panel_switch_counts = Counter()
    active_session: VehicleSession | None = None
    next_session_id = 1
    present_streak = 0
    absent_streak = 0
    locked_plate = ""
    locked_votes = 0
    locked_frame_index = None
    soft_lock_plate = ""
    soft_lock_frame_index = None
    plate_track = None
    event_open_frame = None
    plate_panel_state = {"scroll": 0, "entry_count": 0, "visible_rows": PLATE_PANEL_VISIBLE_ROWS, "panel_h": 0}

    if args.preview:
        cv2.namedWindow(PREVIEW_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(PREVIEW_WINDOW_NAME, on_preview_mouse, plate_panel_state)

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frame_index += 1
        if frame_index % args.frame_step != 0:
            continue

        frames_used += 1
        stream_result = stream_processor.process(frame, frame_index, frame_index / max(fps, 1))
        frame_valid_boxes = []
        all_candidates = []
        for roi_index, roi in enumerate(rois):
            x1, y1, x2, y2 = clamp_roi(roi, frame)
            search_roi = frame[y1:y2, x1:x2]
            if len(debug_rois) < args.max_debug_rois:
                debug_rois.append(search_roi.copy())
            if active_session is not None and len(active_session.debug_rois) < args.max_debug_rois:
                active_session.debug_rois.append(search_roi.copy())

            roi_candidates = [candidate for candidate in detector.detect(search_roi) if candidate.score >= min_score]
            if roi_candidates and first_candidate_frame is None:
                first_candidate_frame = frame_index
                event_open_frame = frame_index
            all_candidates.extend((roi_index, roi, candidate) for candidate in roi_candidates)

        quality_candidates = [
            item for item in all_candidates
            if is_quality_candidate(item[2], args)
            and (
                args.vehicle_sessions
                or
                args.event_seconds <= 0
                or event_open_frame is None
                or (frame_index - event_open_frame) / max(fps, 1) <= args.event_seconds
            )
        ]
        quality_candidates.sort(key=lambda item: quality_rank(item[2]), reverse=True)

        if quality_candidates:
            present_streak += 1
            absent_streak = 0
        else:
            absent_streak += 1
            present_streak = 0

        if args.vehicle_sessions:
            if active_session is None and present_streak >= args.enter_frames:
                active_session = VehicleSession(
                    session_id=next_session_id,
                    start_frame=frame_index,
                    start_time_sec=round(frame_index / max(fps, 1), 3),
                )
                next_session_id += 1
                print(f"Vehicle session {active_session.session_id} started @ frame {frame_index}")

            if active_session is not None:
                active_session.frames_used += 1

        for roi_index, roi, candidate in quality_candidates[: args.max_candidates_per_frame]:
            if args.vehicle_sessions and active_session is None:
                continue
            if locked_plate and not args.keep_ocr_after_lock:
                break
            if args.max_ocr_calls > 0 and ocr_calls >= args.max_ocr_calls:
                break
            if len(debug_candidates) < args.max_debug_candidates:
                debug_candidates.append(candidate.crop.copy())
            if active_session is not None and len(active_session.debug_candidates) < args.max_debug_candidates:
                active_session.debug_candidates.append(candidate.crop.copy())
            if candidate.score > best_score:
                best_score = candidate.score
                best_crop = candidate.crop.copy()
            if active_session is not None and candidate.score > active_session.best_score:
                active_session.best_score = candidate.score
                active_session.best_crop = candidate.crop.copy()

            if args.ocr_variants:
                rectified = stream_processor.rectify_plate(candidate.crop)
                result, variant_results = ocr.recognize_variants(rectified.image)
            else:
                rectified = stream_processor.rectify_plate(candidate.crop)
                result = ocr.recognize(rectified.image)
                variant_results = [result]
            ocr_calls += len(variant_results)
            if active_session is not None:
                active_session.ocr_calls += len(variant_results)
            if not args.vehicle_sessions:
                voter.add_result(result)
            if result.valid:
                if active_session is not None:
                    active_session.valid_counts[result.plate] += 1
                    active_session.rolling_votes.append((frame_index, result.plate))
                    update_live_plate_panel(active_session, plate_panel_entries, args)
                else:
                    exact_valid_counts[result.plate] += 1
                    if active_panel_confirmed and active_panel_plate and result.plate != active_panel_plate:
                        if pending_panel_decision is not None:
                            plate_panel_recent_frames[pending_panel_decision.plate] = frame_index
                        pending_panel_decision = None
                        panel_valid_counts.clear()
                        active_panel_entry_index = None
                        active_panel_confirmed = False
                        active_panel_plate = result.plate
                    elif not active_panel_plate:
                        active_panel_plate = result.plate
                    elif not active_panel_confirmed and result.plate != active_panel_plate:
                        panel_switch_counts[result.plate] += 1
                        if panel_switch_counts[result.plate] >= args.panel_switch_votes:
                            if active_panel_entry_index is not None:
                                remove_panel_entry(plate_panel_entries, active_panel_entry_index)
                            pending_panel_decision = None
                            panel_valid_counts.clear()
                            active_panel_entry_index = None
                            active_panel_plate = result.plate
                            panel_switch_counts.clear()
                    elif result.plate == active_panel_plate:
                        panel_switch_counts.clear()
                    panel_valid_counts[result.plate] += 1
                    panel_dirty = True
                abs_bbox = absolute_bbox(roi, candidate.bbox_in_roi, frame)
                frame_valid_boxes.append((abs_bbox, result.plate, "ocr"))
                plate_track = make_plate_track(frame, abs_bbox, result.plate)
                if not args.vehicle_sessions:
                    rolling_votes.append((frame_index, result.plate))
                if not args.vehicle_sessions and args.use_soft_lock and not soft_lock_plate and exact_valid_counts[result.plate] >= args.soft_lock_votes:
                    soft_lock_plate = result.plate
                    soft_lock_frame_index = frame_index
            debug_result = make_ocr_debug_result(frame_index, fps, roi_index, result, variant_results, candidate)
            if active_session is not None:
                active_session.ocr_results.append(debug_result)
            else:
                ocr_debug_results.append(debug_result)

            if not args.vehicle_sessions and args.stop_on_early and voter.should_stop_early():
                break

        if not frame_valid_boxes and args.track_last_plate and plate_track is not None:
            plate_track = update_plate_track(frame, plate_track, args.track_search_margin, args.track_min_score)
            if plate_track is not None:
                frame_valid_boxes.append((plate_track["bbox"], plate_track["plate"], "track"))

        prune_rolling_votes(rolling_votes, frame_index, fps, args.voting_window_seconds)
        if active_session is not None:
            prune_rolling_votes(active_session.rolling_votes, frame_index, fps, max(args.voting_window_seconds, args.session_identity_window_seconds))

        if not args.vehicle_sessions and (panel_dirty or (panel_valid_counts and absent_streak >= args.exit_frames)):
            live_panel_decision = make_count_decision(panel_valid_counts, "AKTIF")
            if (
                active_panel_plate
                and live_panel_decision.plate
                and live_panel_decision.plate != active_panel_plate
                and not active_panel_confirmed
                and live_panel_decision.votes >= args.panel_switch_votes
                and live_panel_decision.confidence >= args.panel_switch_ratio
            ):
                active_panel_plate = live_panel_decision.plate
                if active_panel_entry_index is not None:
                    plate_panel_entries[active_panel_entry_index] = live_panel_decision

            if (
                live_panel_decision.plate
                and live_panel_decision.votes >= args.panel_min_votes
                and live_panel_decision.confidence >= args.panel_min_ratio
            ):
                if active_panel_entry_index is None and not is_recent_panel_duplicate(
                    live_panel_decision, plate_panel_recent_frames, frame_index, fps, args
                ) and not is_plate_already_listed(live_panel_decision.plate, plate_panel_entries):
                    active_panel_entry_index = len(plate_panel_entries)
                    plate_panel_entries.append(live_panel_decision)
                elif active_panel_entry_index is not None and not active_panel_confirmed:
                    plate_panel_entries[active_panel_entry_index] = live_panel_decision
                if not active_panel_plate:
                    active_panel_plate = live_panel_decision.plate

            approved_decision = make_approved_count_decision(panel_valid_counts, args)
            if approved_decision.status == "ONAYLANDI" and not is_recent_panel_duplicate(
                approved_decision, plate_panel_recent_frames, frame_index, fps, args
            ):
                pending_panel_decision = approved_decision
                active_panel_confirmed = True
                if active_panel_entry_index is None:
                    if not is_plate_already_listed(approved_decision.plate, plate_panel_entries):
                        active_panel_entry_index = len(plate_panel_entries)
                        plate_panel_entries.append(approved_decision)
                else:
                    plate_panel_entries[active_panel_entry_index] = approved_decision

            if panel_valid_counts and absent_streak >= args.exit_frames:
                if active_panel_confirmed and pending_panel_decision is not None:
                    plate_panel_recent_frames[pending_panel_decision.plate] = frame_index
                    print(
                        f"Plate confirmed in panel @ frame {frame_index}: "
                        f"{pending_panel_decision.plate} ({pending_panel_decision.votes}/{pending_panel_decision.total_valid_votes})"
                    )
                elif active_panel_entry_index is not None:
                    remove_panel_entry(plate_panel_entries, active_panel_entry_index)

                pending_panel_decision = None
                panel_valid_counts.clear()
                active_panel_entry_index = None
                active_panel_confirmed = False
                active_panel_plate = ""
                panel_switch_counts.clear()
            panel_dirty = False

        if args.vehicle_sessions and active_session is not None:
            switch_plate = should_switch_vehicle_session(active_session, frame_index, fps, args)
            if switch_plate:
                event_dir, decision = close_vehicle_session(active_session, storage, video_path, args, fps, rois, start, frame_index)
                finalize_plate_panel_entry(active_session, decision, plate_panel_entries)
                vehicle_sessions.append((active_session, event_dir, decision))
                print(
                    f"Vehicle session {active_session.session_id} closed @ frame {frame_index}: "
                    f"{decision.plate or '-'} ({decision.votes}/{decision.total_valid_votes}) | next={switch_plate}"
                )
                active_session = VehicleSession(
                    session_id=next_session_id,
                    start_frame=frame_index,
                    start_time_sec=round(frame_index / max(fps, 1), 3),
                )
                next_session_id += 1
                present_streak = max(present_streak, args.enter_frames)
                absent_streak = 0
                plate_track = None
                print(f"Vehicle session {active_session.session_id} started @ frame {frame_index} after plate switch")

        if not args.vehicle_sessions and args.use_soft_lock and soft_lock_plate and not locked_plate and should_finalize_soft_lock(
            exact_valid_counts, soft_lock_plate, frame_index, soft_lock_frame_index, fps, args
        ):
            locked_plate = choose_soft_lock_plate(exact_valid_counts, soft_lock_plate, args)
            locked_votes = exact_valid_counts[locked_plate]
            locked_frame_index = frame_index

        if args.preview:
            if locked_plate:
                preview_decision = make_locked_decision(locked_plate, locked_votes, exact_valid_counts)
            elif args.vehicle_sessions and active_session is not None:
                preview_decision = make_count_decision(Counter(plate for _, plate in active_session.rolling_votes), f"S{active_session.session_id:03d}")
            elif args.use_soft_lock and soft_lock_plate:
                preview_decision = make_soft_decision(exact_valid_counts, soft_lock_plate, voter)
            else:
                preview_decision = make_count_decision(Counter(plate for _, plate in rolling_votes), "ROLLING")
            preview = draw_preview(
                frame,
                rois,
                frame_valid_boxes,
                preview_decision,
                quality_candidates if args.show_candidates else [],
                plate_panel_entries,
                plate_panel_state,
            )
            cv2.imshow(PREVIEW_WINDOW_NAME, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

        if not args.vehicle_sessions and args.stop_on_early and locked_plate:
            break
        if not args.vehicle_sessions and args.stop_on_early and (voter.should_stop_early() or (args.max_ocr_calls > 0 and ocr_calls >= args.max_ocr_calls)):
            break

        if args.vehicle_sessions and active_session is not None and absent_streak >= args.exit_frames:
            event_dir, decision = close_vehicle_session(active_session, storage, video_path, args, fps, rois, start, frame_index)
            finalize_plate_panel_entry(active_session, decision, plate_panel_entries)
            vehicle_sessions.append((active_session, event_dir, decision))
            print(f"Vehicle session {active_session.session_id} closed @ frame {frame_index}: {decision.plate or '-'} ({decision.votes}/{decision.total_valid_votes})")
            active_session = None
            plate_track = None

    cap.release()
    if args.preview:
        cv2.destroyAllWindows()

    if args.vehicle_sessions:
        if active_session is not None:
            event_dir, decision = close_vehicle_session(active_session, storage, video_path, args, fps, rois, start, frame_index)
            finalize_plate_panel_entry(active_session, decision, plate_panel_entries)
            vehicle_sessions.append((active_session, event_dir, decision))
            print(f"Vehicle session {active_session.session_id} closed @ video end: {decision.plate or '-'} ({decision.votes}/{decision.total_valid_votes})")

        print()
        print("VIDEO ANPR SESSION RESULTS")
        if not vehicle_sessions:
            print("No vehicle sessions were detected.")
        for session, event_dir, decision in vehicle_sessions:
            print(f"S{session.session_id:03d} | Plate: {decision.plate or '-'} | Status: {decision.status} | Votes: {decision.votes}/{decision.total_valid_votes} | Event: {event_dir}")
        return

    if args.use_soft_lock and soft_lock_plate and not locked_plate:
        locked_plate = choose_soft_lock_plate(exact_valid_counts, soft_lock_plate, args)
        locked_votes = exact_valid_counts[locked_plate]
    decision = make_locked_decision(locked_plate, locked_votes, exact_valid_counts) if locked_plate else make_approved_count_decision(exact_valid_counts, args)
    decision_time = time.perf_counter() - start
    event_id = "VID_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    timings = {
        "decision_time": round(decision_time, 4),
        "first_candidate_frame": first_candidate_frame,
        "first_candidate_time_sec": round(first_candidate_frame / max(fps, 1), 3) if first_candidate_frame is not None else None,
        "video_path": str(video_path),
        "frame_step": args.frame_step,
        "rois": rois,
        "locked_plate": locked_plate,
        "locked_frame_index": locked_frame_index,
        "locked_time_sec": round(locked_frame_index / max(fps, 1), 3) if locked_frame_index is not None else None,
        "soft_lock_plate": soft_lock_plate,
        "soft_lock_frame_index": soft_lock_frame_index,
        "soft_lock_time_sec": round(soft_lock_frame_index / max(fps, 1), 3) if soft_lock_frame_index is not None else None,
    }
    event_dir = storage.save_event(
        event_id=event_id,
        decision=decision,
        decision_time_sec=decision_time,
        frames_used=frames_used,
        ocr_calls=ocr_calls,
        best_crop=best_crop,
        candidates=debug_candidates,
        roi_samples=debug_rois,
        timings=timings,
        ocr_results=ocr_debug_results,
    )

    print()
    print("VIDEO ANPR RESULT")
    print(f"Plate: {decision.plate or '-'}")
    print(f"Status: {decision.status}")
    print(f"Votes: {decision.votes}/{decision.total_valid_votes}")
    print(f"Confidence: {decision.confidence:.2f}")
    print(f"Frames used: {frames_used}")
    print(f"OCR calls: {ocr_calls}")
    print(f"Decision time: {decision_time:.2f} sec")
    print(f"Event folder: {event_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process an MP4 file with ROI-based ANPR.")
    parser.add_argument("--video", default="video_kopya_plaka.mp4", help="Video path.")
    parser.add_argument("--config", default="config/settings.yaml", help="Settings YAML path.")
    parser.add_argument("--roi", nargs=4, action="append", type=int, metavar=("X1", "Y1", "X2", "Y2"), help="Fixed ROI in video pixels. Can be used multiple times.")
    parser.add_argument("--select-roi", action="store_true", help="Select ROI on the first video frame.")
    parser.add_argument("--frame-step", type=int, default=2, help="Process every Nth frame.")
    parser.add_argument("--min-candidate-score", type=float, default=0.35, help="Minimum plate candidate score.")
    parser.add_argument("--max-candidates-per-frame", type=int, default=4, help="Maximum candidates OCR checks per processed frame.")
    parser.add_argument("--max-ocr-calls", type=int, default=0, help="Maximum OCR calls. Use 0 for unlimited.")
    parser.add_argument("--ocr-variants", action=argparse.BooleanOptionalAction, default=True, help="Try enhanced, sharpened, and thresholded OCR inputs per candidate.")
    parser.add_argument("--max-debug-candidates", type=int, default=60)
    parser.add_argument("--max-debug-rois", type=int, default=12)
    parser.add_argument("--early-stop-exact-votes", type=int, default=4, help="Deprecated alias kept for compatibility.")
    parser.add_argument("--soft-lock-votes", type=int, default=4, help="Create a temporary lock when the same exact plate reaches this vote count.")
    parser.add_argument("--soft-lock-extra-seconds", type=float, default=1.5, help="Keep checking after soft lock for this many seconds.")
    parser.add_argument("--soft-lock-min-ratio", type=float, default=0.62, help="Minimum top plate vote ratio after soft-lock review.")
    parser.add_argument("--soft-lock-min-lead", type=int, default=2, help="Minimum vote lead over the runner-up.")
    parser.add_argument("--keep-ocr-after-lock", action="store_true", help="Keep running OCR after a stable exact plate has been locked.")
    parser.add_argument("--stop-on-early", action="store_true", help="Stop video processing as soon as early decision rules pass.")
    parser.add_argument("--preview", action="store_true", help="Show annotated video preview.")
    parser.add_argument("--show-candidates", action="store_true", help="Draw all detector candidates in blue for debugging.")
    parser.add_argument("--event-seconds", type=float, default=0.0, help="OCR window after first candidate is seen. Use 0 for whole video.")
    parser.add_argument("--voting-window-seconds", type=float, default=2.0, help="Rolling vote window shown in preview.")
    parser.add_argument("--use-soft-lock", action="store_true", help="Use temporary soft-lock logic instead of pure rolling/overall voting.")
    parser.add_argument("--vehicle-sessions", action="store_true", help="Split video into separate ROI entry/exit vehicle sessions.")
    parser.add_argument("--enter-frames", type=int, default=2, help="Consecutive processed frames with candidates required to start a vehicle session.")
    parser.add_argument("--exit-frames", type=int, default=10, help="Consecutive processed frames without candidates required to close a vehicle session.")
    parser.add_argument("--min-session-valid-votes", type=int, default=1, help="Minimum valid OCR votes required for a readable session result.")
    parser.add_argument("--approve-session-min-votes", type=int, default=20, help="Minimum top-plate votes required to approve a vehicle session.")
    parser.add_argument("--approve-session-min-ratio", type=float, default=0.75, help="Minimum top-plate vote ratio required to approve a vehicle session.")
    parser.add_argument("--panel-min-votes", type=int, default=3, help="Minimum top-plate votes required before showing an active plate in the preview panel.")
    parser.add_argument("--panel-min-ratio", type=float, default=0.60, help="Minimum top-plate vote ratio required before showing an active plate in the preview panel.")
    parser.add_argument("--panel-dedup-seconds", type=float, default=5.0, help="Suppress repeated final panel entries for the same plate within this many seconds.")
    parser.add_argument("--panel-switch-votes", type=int, default=6, help="Recent segment votes required before an unconfirmed panel row switches to a different plate.")
    parser.add_argument("--panel-switch-ratio", type=float, default=0.55, help="Recent segment vote ratio required before an unconfirmed panel row switches to a different plate.")
    parser.add_argument("--session-lock-votes", type=int, default=8, help="Votes required before a session has a stable plate identity.")
    parser.add_argument("--session-switch-votes", type=int, default=6, help="Recent votes for a different plate required to split a vehicle session.")
    parser.add_argument("--session-switch-ratio", type=float, default=0.65, help="Recent vote ratio for a different plate required to split a vehicle session.")
    parser.add_argument("--session-identity-window-seconds", type=float, default=2.0, help="Recent OCR window used for vehicle identity switching.")
    parser.add_argument("--min-crop-width", type=int, default=55)
    parser.add_argument("--min-crop-height", type=int, default=12)
    parser.add_argument("--min-sharpness", type=float, default=45.0)
    parser.add_argument("--min-edge-density", type=float, default=0.015)
    parser.add_argument("--max-red-ratio", type=float, default=0.22)
    parser.add_argument("--max-green-ratio", type=float, default=0.18, help="Reject candidates with too much green overlay/background.")
    parser.add_argument("--min-aspect-ratio", type=float, default=2.2)
    parser.add_argument("--max-aspect-ratio", type=float, default=8.5)
    parser.add_argument("--track-last-plate", action=argparse.BooleanOptionalAction, default=True, help="Track the last OCR-confirmed plate between OCR hits.")
    parser.add_argument("--track-search-margin", type=int, default=80, help="Pixel margin around last plate box for template tracking.")
    parser.add_argument("--track-min-score", type=float, default=0.45, help="Minimum template match score for tracking.")
    return parser.parse_args()


def choose_rois(frame, args: argparse.Namespace) -> list[tuple[int, int, int, int]]:
    if args.roi:
        return [normalize_roi(*roi) for roi in args.roi]

    if args.select_roi:
        return select_multiple_rois(frame)

    h, w = frame.shape[:2]
    return [normalize_roi(int(w * 0.05), int(h * 0.55), int(w * 0.95), int(h * 0.95))]


def select_multiple_rois(frame) -> list[tuple[int, int, int, int]]:
    window_name = "Select ROIs | drag=add | u=undo | c=clear | ENTER=done | ESC=cancel"
    rois: list[tuple[int, int, int, int]] = []
    drawing = False
    start_point = (0, 0)
    current_point = (0, 0)

    def on_mouse(event, x, y, flags, param):
        nonlocal drawing, start_point, current_point, rois
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            start_point = (x, y)
            current_point = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            current_point = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drawing:
            drawing = False
            current_point = (x, y)
            x1, y1, x2, y2 = normalize_roi(start_point[0], start_point[1], current_point[0], current_point[1])
            if abs(x2 - x1) >= 10 and abs(y2 - y1) >= 10:
                rois.append((x1, y1, x2, y2))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    while True:
        preview = frame.copy()
        for idx, roi in enumerate(rois, start=1):
            x1, y1, x2, y2 = roi
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(preview, str(idx), (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        if drawing:
            x1, y1, x2, y2 = normalize_roi(start_point[0], start_point[1], current_point[0], current_point[1])
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(preview, "drag add ROI | u undo | c clear | ENTER done | ESC cancel", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(preview, "drag add ROI | u undo | c clear | ENTER done | ESC cancel", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(window_name, preview)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10):
            break
        if key in (27, ord("q"), ord("Q")):
            rois = []
            break
        if key in (ord("u"), ord("U")) and rois:
            rois.pop()
        if key in (ord("c"), ord("C")):
            rois.clear()

    cv2.destroyWindow(window_name)
    if not rois:
        raise RuntimeError("No ROI selected.")
    return rois


def normalize_roi(x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def clamp_roi(roi: tuple[int, int, int, int], frame) -> tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def make_locked_decision(locked_plate: str, locked_votes: int, exact_valid_counts: Counter) -> PlateDecision:
    return PlateDecision(
        plate=locked_plate,
        status="MANUEL_KONTROL",
        confidence=0.0,
        votes=locked_votes,
        total_valid_votes=sum(exact_valid_counts.values()),
        vote_distribution=dict(exact_valid_counts),
    )


def make_count_decision(counts: Counter, status: str) -> PlateDecision:
    if not counts:
        return PlateDecision("", status, 0.0, 0, 0, {})
    plate, votes = counts.most_common(1)[0]
    total = sum(counts.values())
    return PlateDecision(
        plate=plate,
        status=status,
        confidence=votes / max(1, total),
        votes=votes,
        total_valid_votes=total,
        vote_distribution=dict(counts),
    )


def make_approved_count_decision(counts: Counter, args: argparse.Namespace) -> PlateDecision:
    if sum(counts.values()) < args.min_session_valid_votes:
        return PlateDecision("", "OKUNAMADI", 0.0, 0, sum(counts.values()), dict(counts))

    decision = make_count_decision(counts, "MANUEL_KONTROL")
    if (
        decision.votes >= args.approve_session_min_votes
        and decision.confidence >= args.approve_session_min_ratio
    ):
        decision.status = "ONAYLANDI"
    return decision


def make_session_decision(counts: Counter, args: argparse.Namespace) -> PlateDecision:
    if sum(counts.values()) < args.min_session_valid_votes:
        return PlateDecision("", "OKUNAMADI", 0.0, 0, sum(counts.values()), dict(counts))

    decision = make_count_decision(counts, "MANUEL_KONTROL")
    if (
        decision.votes >= args.approve_session_min_votes
        and decision.confidence >= args.approve_session_min_ratio
    ):
        decision.status = "ONAYLANDI"
    return decision


def update_live_plate_panel(session: VehicleSession, entries: list[PlateDecision], args: argparse.Namespace) -> None:
    decision = make_count_decision(session.valid_counts, "AKTIF")
    if not decision.plate:
        return
    if decision.votes < args.panel_min_votes or decision.confidence < args.panel_min_ratio:
        return

    if session.panel_entry_index is None:
        session.panel_entry_index = len(entries)
        entries.append(decision)
        return

    if 0 <= session.panel_entry_index < len(entries):
        entries[session.panel_entry_index] = decision


def finalize_plate_panel_entry(session: VehicleSession, decision: PlateDecision, entries: list[PlateDecision]) -> None:
    if not decision.plate:
        return

    if session.panel_entry_index is None:
        session.panel_entry_index = len(entries)
        entries.append(decision)
        return

    if 0 <= session.panel_entry_index < len(entries):
        entries[session.panel_entry_index] = decision


def is_recent_panel_duplicate(
    decision: PlateDecision,
    recent_frames: dict[str, int],
    frame_index: int,
    fps: float,
    args: argparse.Namespace,
) -> bool:
    if not decision.plate:
        return False

    cooldown_frames = int(args.panel_dedup_seconds * max(fps, 1))
    last_frame = recent_frames.get(decision.plate)
    return last_frame is not None and frame_index - last_frame <= cooldown_frames


def is_plate_already_listed(plate: str, entries: list[PlateDecision]) -> bool:
    return bool(plate) and any(entry.plate == plate for entry in entries)


def remove_panel_entry(entries: list[PlateDecision], index: int) -> None:
    if 0 <= index < len(entries):
        del entries[index]


def should_switch_vehicle_session(session: VehicleSession, frame_index: int, fps: float, args: argparse.Namespace) -> str:
    if sum(session.valid_counts.values()) < args.session_lock_votes:
        return ""

    current_plate, current_votes = session.valid_counts.most_common(1)[0]
    if current_votes < args.session_lock_votes:
        return ""

    min_frame = frame_index - int(args.session_identity_window_seconds * max(fps, 1))
    recent_counts = Counter(plate for vote_frame, plate in session.rolling_votes if vote_frame >= min_frame)
    if not recent_counts:
        return ""

    recent_plate, recent_votes = recent_counts.most_common(1)[0]
    recent_total = sum(recent_counts.values())
    if recent_plate == current_plate:
        return ""
    if recent_votes < args.session_switch_votes:
        return ""
    if recent_votes / max(1, recent_total) < args.session_switch_ratio:
        return ""
    return recent_plate


def make_ocr_debug_result(frame_index: int, fps: float, roi_index: int, result, variant_results: list, candidate) -> dict:
    return {
        "frame_index": frame_index,
        "time_sec": round(frame_index / max(fps, 1), 3),
        "roi_index": roi_index,
        "raw_text": result.raw_text,
        "raw_output_type": result.raw_output_type,
        "raw_output_repr": result.raw_output_repr,
        "plate": result.plate,
        "confidence": round(result.confidence, 4),
        "character_confidence": result.character_confidence,
        "region_confidence": result.region_confidence,
        "model_name": result.model_name,
        "valid": result.valid,
        "candidate_score": round(candidate.score, 4),
        "candidate_quality": round(quality_rank(candidate), 4),
        "sharpness": round(candidate.sharpness, 2),
        "edge_density": round(candidate.edge_density, 4),
        "red_ratio": round(candidate.red_ratio, 4),
        "green_ratio": round(getattr(candidate, "green_ratio", 0.0), 4),
        "aspect_ratio": round(candidate.aspect_ratio, 3),
        "candidate_size": [candidate.width, candidate.height],
        "bbox_in_roi": candidate.bbox_in_roi,
        "variant_results": [
            {
                "raw_text": variant.raw_text,
                "raw_output_type": variant.raw_output_type,
                "raw_output_repr": variant.raw_output_repr,
                "plate": variant.plate,
                "confidence": round(variant.confidence, 4),
                "valid": variant.valid,
            }
            for variant in variant_results
        ],
    }


def close_vehicle_session(
    session: VehicleSession,
    storage: EventStorage,
    video_path: Path,
    args: argparse.Namespace,
    fps: float,
    rois: list[tuple[int, int, int, int]],
    process_start: float,
    frame_index: int,
) -> tuple[Path, PlateDecision]:
    session.end_frame = frame_index
    session.end_time_sec = round(frame_index / max(fps, 1), 3)
    decision = make_session_decision(session.valid_counts, args)

    event_id = "VID_" + datetime.now().strftime("%Y%m%d_%H%M%S") + f"_S{session.session_id:03d}"
    session_duration = max(0.0, (session.end_frame - session.start_frame) / max(fps, 1))
    timings = {
        "video_path": str(video_path),
        "frame_step": args.frame_step,
        "rois": rois,
        "session_id": session.session_id,
        "session_start_frame": session.start_frame,
        "session_start_time_sec": session.start_time_sec,
        "session_end_frame": session.end_frame,
        "session_end_time_sec": session.end_time_sec,
        "session_duration_sec": round(session_duration, 3),
        "vehicle_sessions": True,
        "enter_frames": args.enter_frames,
        "exit_frames": args.exit_frames,
        "min_session_valid_votes": args.min_session_valid_votes,
        "approve_session_min_votes": args.approve_session_min_votes,
        "approve_session_min_ratio": args.approve_session_min_ratio,
        "session_lock_votes": args.session_lock_votes,
        "session_switch_votes": args.session_switch_votes,
        "session_switch_ratio": args.session_switch_ratio,
        "session_identity_window_seconds": args.session_identity_window_seconds,
        "process_elapsed_sec": round(time.perf_counter() - process_start, 4),
    }
    event_dir = storage.save_event(
        event_id=event_id,
        decision=decision,
        decision_time_sec=session_duration,
        frames_used=session.frames_used,
        ocr_calls=session.ocr_calls,
        best_crop=session.best_crop,
        candidates=session.debug_candidates,
        roi_samples=session.debug_rois,
        timings=timings,
        ocr_results=session.ocr_results,
    )
    return event_dir, decision


def prune_rolling_votes(rolling_votes: deque, frame_index: int, fps: float, window_seconds: float) -> None:
    if window_seconds <= 0:
        return
    min_frame = frame_index - int(window_seconds * max(fps, 1))
    while rolling_votes and rolling_votes[0][0] < min_frame:
        rolling_votes.popleft()


def make_soft_decision(exact_valid_counts: Counter, soft_lock_plate: str, voter: PlateVoter) -> PlateDecision:
    if soft_lock_plate:
        return PlateDecision(
            plate=soft_lock_plate,
            status="MANUEL_KONTROL",
            confidence=0.0,
            votes=exact_valid_counts[soft_lock_plate],
            total_valid_votes=sum(exact_valid_counts.values()),
            vote_distribution=dict(exact_valid_counts),
        )
    return voter.final_decision()


def should_finalize_soft_lock(
    exact_valid_counts: Counter,
    soft_lock_plate: str,
    frame_index: int,
    soft_lock_frame_index: int | None,
    fps: float,
    args: argparse.Namespace,
) -> bool:
    if not soft_lock_plate or soft_lock_frame_index is None:
        return False
    elapsed = (frame_index - soft_lock_frame_index) / max(fps, 1)
    if elapsed < args.soft_lock_extra_seconds:
        return False
    return bool(exact_valid_counts)


def choose_soft_lock_plate(exact_valid_counts: Counter, soft_lock_plate: str, args: argparse.Namespace) -> str:
    if not exact_valid_counts:
        return soft_lock_plate
    ranked = exact_valid_counts.most_common()
    top_plate, top_votes = ranked[0]
    runner_votes = ranked[1][1] if len(ranked) > 1 else 0
    total = sum(exact_valid_counts.values())
    top_ratio = top_votes / max(1, total)
    if top_ratio >= args.soft_lock_min_ratio and top_votes - runner_votes >= args.soft_lock_min_lead:
        return top_plate
    return soft_lock_plate


def is_quality_candidate(candidate, args: argparse.Namespace) -> bool:
    if candidate.width < args.min_crop_width or candidate.height < args.min_crop_height:
        return False
    if candidate.sharpness < args.min_sharpness:
        return False
    if candidate.edge_density < args.min_edge_density:
        return False
    if candidate.red_ratio > args.max_red_ratio:
        return False
    if getattr(candidate, "green_ratio", 0.0) > args.max_green_ratio:
        return False
    if candidate.aspect_ratio < args.min_aspect_ratio or candidate.aspect_ratio > args.max_aspect_ratio:
        return False
    return True


def quality_rank(candidate) -> float:
    size_score = min(candidate.width / 140.0, 1.0) * 0.15 + min(candidate.height / 32.0, 1.0) * 0.10
    sharpness_score = min(candidate.sharpness / 500.0, 1.0) * 0.25
    edge_score = min(candidate.edge_density / 0.12, 1.0) * 0.20
    detector_score = candidate.score * 0.20
    red_score = (1.0 - min(candidate.red_ratio / 0.22, 1.0)) * 0.10
    green_score = (1.0 - min(getattr(candidate, "green_ratio", 0.0) / 0.18, 1.0)) * 0.08
    return detector_score + sharpness_score + edge_score + size_score + red_score + green_score


def absolute_bbox(roi, bbox_in_roi, frame) -> tuple[int, int, int, int]:
    x1, y1, _, _ = clamp_roi(roi, frame)
    bx1, by1, bx2, by2 = bbox_in_roi
    return x1 + bx1, y1 + by1, x1 + bx2, y1 + by2


def make_plate_track(frame, bbox: tuple[int, int, int, int], plate: str):
    x1, y1, x2, y2 = clamp_bbox(bbox, frame)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    template = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return {"bbox": (x1, y1, x2, y2), "template": template, "plate": plate}


def update_plate_track(frame, track, margin: int, min_score: float):
    x1, y1, x2, y2 = clamp_bbox(track["bbox"], frame)
    template = track["template"]
    th, tw = template.shape[:2]
    if tw < 8 or th < 6:
        return None

    sx1 = max(0, x1 - margin)
    sy1 = max(0, y1 - margin)
    sx2 = min(frame.shape[1], x2 + margin)
    sy2 = min(frame.shape[0], y2 + margin)
    search = frame[sy1:sy2, sx1:sx2]
    if search.shape[0] < th or search.shape[1] < tw:
        return None

    search_gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
    result = cv2.matchTemplate(search_gray, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    if max_val < min_score:
        return None

    nx1 = sx1 + max_loc[0]
    ny1 = sy1 + max_loc[1]
    nx2 = nx1 + tw
    ny2 = ny1 + th
    return {"bbox": (nx1, ny1, nx2, ny2), "template": template, "plate": track["plate"]}


def clamp_bbox(bbox: tuple[int, int, int, int], frame) -> tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def draw_preview(frame, rois, valid_boxes, decision, detector_candidates=None, panel_entries=None, panel_state=None):
    output = frame.copy()
    for roi in rois:
        x1, y1, x2, y2 = clamp_roi(roi, frame)
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 255), 2)
    for _, roi, candidate in detector_candidates or []:
        x1, y1, _, _ = clamp_roi(roi, frame)
        bx1, by1, bx2, by2 = candidate.bbox_in_roi
        cv2.rectangle(output, (x1 + bx1, y1 + by1), (x1 + bx2, y1 + by2), (255, 0, 0), 1)
    for bbox, plate, source in valid_boxes:
        x1, y1, x2, y2 = clamp_bbox(bbox, frame)
        color = (0, 255, 0) if source == "ocr" else (0, 180, 255)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output, plate, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    draw_plate_panel(output, decision, panel_entries, panel_state)
    return output


def on_preview_mouse(event, x, y, flags, param) -> None:
    wheel_event = getattr(cv2, "EVENT_MOUSEWHEEL", -1)
    if event != wheel_event or not isinstance(param, dict):
        return

    panel_h = int(param.get("panel_h", PLATE_PANEL_HEADER_H + PLATE_PANEL_VISIBLE_ROWS * PLATE_PANEL_ROW_H))
    inside_panel = PLATE_PANEL_X <= x <= PLATE_PANEL_X + PLATE_PANEL_W and PLATE_PANEL_Y <= y <= PLATE_PANEL_Y + panel_h
    if not inside_panel:
        return

    try:
        delta = cv2.getMouseWheelDelta(flags)
    except AttributeError:
        delta = flags
    direction = 1 if delta > 0 else -1
    max_scroll = max(0, int(param.get("entry_count", 0)) - int(param.get("visible_rows", PLATE_PANEL_VISIBLE_ROWS)))
    param["scroll"] = max(0, min(max_scroll, int(param.get("scroll", 0)) + direction))


def draw_plate_panel(output, current_decision, panel_entries=None, panel_state=None) -> None:
    entries = list(panel_entries or [])
    if panel_entries is None and current_decision.plate and (
        not entries
        or entries[-1].plate != current_decision.plate
        or entries[-1].status != current_decision.status
    ):
        entries.append(current_decision)

    panel_x = PLATE_PANEL_X
    panel_y = PLATE_PANEL_Y
    panel_w = PLATE_PANEL_W
    row_h = PLATE_PANEL_ROW_H
    visible_rows = PLATE_PANEL_VISIBLE_ROWS
    max_scroll = max(0, len(entries) - visible_rows)
    scroll = 0
    if panel_state is not None:
        scroll = max(0, min(max_scroll, int(panel_state.get("scroll", 0))))
        panel_state["scroll"] = scroll
        panel_state["entry_count"] = len(entries)
        panel_state["visible_rows"] = visible_rows

    start_index = max(0, len(entries) - visible_rows - scroll)
    visible_entries = entries[start_index:start_index + visible_rows]
    panel_h = PLATE_PANEL_HEADER_H + max(1, visible_rows) * row_h
    if panel_state is not None:
        panel_state["panel_h"] = panel_h

    overlay = output.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.58, output, 0.42, 0, output)
    cv2.rectangle(output, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (230, 230, 230), 1)

    cv2.putText(output, "Okunan Plakalar", (panel_x + 12, panel_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    if not visible_entries:
        cv2.putText(output, "Plaka bekleniyor", (panel_x + 12, panel_y + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1, cv2.LINE_AA)
        return

    for offset, decision in enumerate(visible_entries):
        number = start_index + offset + 1
        y = panel_y + 54 + offset * row_h
        status = short_status(decision.status)
        ratio = int(round(decision.confidence * 100))
        text = f"{number}. plaka  {decision.plate}  %{ratio}  {status}  {decision.votes}/{decision.total_valid_votes}"
        color = status_color(decision.status)
        cv2.putText(output, text, (panel_x + 12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)

    draw_panel_scrollbar(output, len(entries), visible_rows, scroll, panel_h)


def draw_panel_scrollbar(output, entry_count: int, visible_rows: int, scroll: int, panel_h: int) -> None:
    if entry_count <= visible_rows:
        return

    track_x1 = PLATE_PANEL_X + PLATE_PANEL_W - PLATE_PANEL_SCROLL_W - 7
    track_x2 = track_x1 + PLATE_PANEL_SCROLL_W
    track_y1 = PLATE_PANEL_Y + PLATE_PANEL_HEADER_H
    track_y2 = PLATE_PANEL_Y + panel_h - 8
    cv2.rectangle(output, (track_x1, track_y1), (track_x2, track_y2), (70, 70, 70), -1)

    track_h = max(1, track_y2 - track_y1)
    thumb_h = max(18, int(track_h * visible_rows / max(entry_count, 1)))
    max_scroll = max(1, entry_count - visible_rows)
    # scroll=0 means newest rows at the bottom, so the thumb starts at the bottom.
    thumb_y2 = track_y2 - int((track_h - thumb_h) * scroll / max_scroll)
    thumb_y1 = thumb_y2 - thumb_h
    cv2.rectangle(output, (track_x1, thumb_y1), (track_x2, thumb_y2), (220, 220, 220), -1)


def short_status(status: str) -> str:
    if status.startswith("S") and status[1:].isdigit():
        return "AKTIF"
    if status == "ONAYLANDI":
        return "ONAY"
    if status == "MANUEL_KONTROL":
        return "MANUEL"
    if status == "OKUNAMADI":
        return "YOK"
    return status


def status_color(status: str) -> tuple[int, int, int]:
    if status.startswith("S") and status[1:].isdigit():
        return (255, 255, 255)
    if status == "ONAYLANDI":
        return (80, 255, 80)
    if status == "MANUEL_KONTROL":
        return (0, 220, 255)
    if status == "OKUNAMADI":
        return (170, 170, 170)
    return (235, 235, 235)


if __name__ == "__main__":
    main()
