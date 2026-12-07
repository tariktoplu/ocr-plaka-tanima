from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EventRequest:
    track_id: int | None
    source: str
    timestamp: float
    direction: str = ""


class EventCoordinator:
    """Deduplicates trigger sources without coupling vehicle tracks together."""

    def __init__(self, cooldown_seconds: float = 4.0):
        self.cooldown_seconds = cooldown_seconds
        self._last_by_key: dict[tuple[str, int | None], float] = {}
        self._emitted_tracks: set[int] = set()

    def submit(self, request: EventRequest) -> bool:
        if request.track_id is not None and request.track_id in self._emitted_tracks:
            return False
        key = ("track" if request.track_id is not None else "global", request.track_id)
        previous = self._last_by_key.get(key, float("-inf"))
        if request.timestamp - previous < self.cooldown_seconds:
            return False
        self._last_by_key[key] = request.timestamp
        if request.track_id is not None:
            self._emitted_tracks.add(request.track_id)
        return True

    def close_track(self, track_id: int) -> None:
        self._last_by_key.pop(("track", track_id), None)

