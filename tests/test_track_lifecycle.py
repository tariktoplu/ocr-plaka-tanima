from app.tracking.multi_object_tracker import Detection, MultiObjectTracker


def test_track_disappears_after_missed_limit_and_keeps_event_state():
    tracker = MultiObjectTracker(max_missed=1)
    track = tracker.update([Detection((0, 0, 10, 10), 1)], 1, 1)[0]
    track.event_emitted = True
    tracker.update([], 2, 2)
    assert tracker.update([], 3, 3) == []
    assert tracker.removed_tracks[-1].track_id == track.track_id
    assert tracker.removed_tracks[-1].event_emitted
