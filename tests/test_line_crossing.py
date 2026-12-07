from app.trigger.tracked_line_crossing import TrackedLineCrossing


def test_crossing_in_both_directions_and_no_jitter_duplicates():
    crossing = TrackedLineCrossing((0, 50, 100, 50), hysteresis=3, direction="both")
    assert crossing.update(1, (50, 40), observed=True) is None
    assert crossing.update(1, (50, 55), observed=True) == "positive"
    assert crossing.update(1, (50, 48), observed=True) is None
    assert crossing.update(1, (50, 55), observed=True) is None

    assert crossing.update(2, (50, 60), observed=True) is None
    assert crossing.update(2, (50, 45), observed=True) == "negative"


def test_prediction_and_outside_segment_do_not_trigger():
    crossing = TrackedLineCrossing((0, 50, 100, 50), hysteresis=2)
    assert crossing.update(1, (50, 40), observed=True) is None
    assert crossing.update(1, (50, 60), observed=False) is None
    assert crossing.update(2, (150, 40), observed=True) is None
    assert crossing.update(2, (150, 60), observed=True) is None
