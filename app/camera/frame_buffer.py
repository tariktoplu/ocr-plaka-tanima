from __future__ import annotations

from collections import deque
from threading import Lock


class FrameBuffer:
    def __init__(self, max_seconds: float = 3.0):
        self.max_seconds = max_seconds
        self._frames = deque()
        self._lock = Lock()

    def add(self, frame, timestamp: float) -> None:
        with self._lock:
            self._frames.append((timestamp, frame.copy()))
            cutoff = timestamp - self.max_seconds
            while self._frames and self._frames[0][0] < cutoff:
                self._frames.popleft()

    def get_recent(self, seconds: float):
        with self._lock:
            if not self._frames:
                return []
            cutoff = self._frames[-1][0] - seconds
            return [(ts, frame.copy()) for ts, frame in self._frames if ts >= cutoff]

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
