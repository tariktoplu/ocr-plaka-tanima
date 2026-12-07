from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class _LineState:
    stable_side: int | None = None
    emitted: bool = False


class TrackedLineCrossing:
    def __init__(self, line: tuple[int, int, int, int], hysteresis: float = 5.0, direction: str = "both"):
        self.line = line
        self.hysteresis = max(0.0, float(hysteresis))
        self.direction = direction
        self._states: dict[int, _LineState] = {}

    def update(self, track_id: int, point: tuple[float, float], observed: bool) -> str | None:
        state = self._states.setdefault(track_id, _LineState())
        if state.emitted or not observed or not self._within_segment(point):
            return None
        distance = self._signed_distance(point)
        side = 1 if distance > self.hysteresis else -1 if distance < -self.hysteresis else 0
        if side == 0:
            return None
        if state.stable_side is None:
            state.stable_side = side
            return None
        if side == state.stable_side:
            return None
        result = "positive" if state.stable_side < side else "negative"
        state.stable_side = side
        if self.direction not in ("both", result):
            return None
        state.emitted = True
        return result

    def forget(self, track_id: int) -> None:
        self._states.pop(track_id, None)

    def _signed_distance(self, point: tuple[float, float]) -> float:
        x1, y1, x2, y2 = self.line
        length = math.hypot(x2 - x1, y2 - y1)
        return ((x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1)) / max(length, 1e-9)

    def _within_segment(self, point: tuple[float, float]) -> bool:
        x1, y1, x2, y2 = self.line
        dx, dy = x2 - x1, y2 - y1
        t = ((point[0] - x1) * dx + (point[1] - y1) * dy) / max(dx * dx + dy * dy, 1e-9)
        margin = self.hysteresis / max(math.hypot(dx, dy), 1.0)
        return -margin <= t <= 1.0 + margin
