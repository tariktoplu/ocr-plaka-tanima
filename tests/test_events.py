from app.pipeline.event_coordinator import EventCoordinator, EventRequest


def test_simultaneous_trigger_sources_create_one_event_per_track():
    events = EventCoordinator(cooldown_seconds=2)
    assert events.submit(EventRequest(7, "tracked_line", 10.0, "positive"))
    assert not events.submit(EventRequest(7, "plate_presence", 10.0))
    assert events.submit(EventRequest(8, "tracked_line", 10.0, "positive"))
