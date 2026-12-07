import numpy as np

from app.ocr.plate_ocr_engine import OCRResult
from app.tracking.multi_object_tracker import Detection, MultiObjectTracker, associate_plate_to_track


def test_two_vehicle_votes_stay_isolated():
    tracker = MultiObjectTracker(iou_threshold=0.1, max_missed=2)
    tracks = tracker.update(
        [Detection((0, 0, 100, 100), 0.9), Detection((200, 0, 300, 100), 0.9)],
        frame_id=1,
        timestamp=1.0,
    )
    left, right = sorted(tracks, key=lambda track: track.bbox[0])

    left.add_ocr(OCRResult("34ABC123", "34ABC123", 0.91, True), frame_id=1)
    right.add_ocr(OCRResult("06XYZ06", "06XYZ06", 0.88, True), frame_id=1)

    assert left.voter.final_decision().plate == "34ABC123"
    assert right.voter.final_decision().plate == "06XYZ06"
    assert left.track_id != right.track_id


def test_ambiguous_plate_is_not_forced_to_a_vehicle():
    tracker = MultiObjectTracker(iou_threshold=0.1)
    tracks = tracker.update([Detection((0, 0, 120, 100), 1), Detection((80, 0, 200, 100), 1)], 1, 1)
    assert associate_plate_to_track((90, 70, 110, 90), tracks) is None
