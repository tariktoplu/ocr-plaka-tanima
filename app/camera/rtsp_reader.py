from __future__ import annotations

import os
import threading
import time

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp",
)

import cv2
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraFrame:
    frame_id: int
    timestamp: float
    frame: object


class RTSPReader:
    def __init__(self, rtsp_url: str, reconnect_delay_sec: float = 2.0, default_fps: float = 15.0):
        if not rtsp_url:
            raise ValueError("RTSP URL is empty. Set RTSP_URL in .env or environment.")
        self.rtsp_url = rtsp_url
        self.reconnect_delay_sec = reconnect_delay_sec
        self.default_fps = default_fps
        self.cap: cv2.VideoCapture | None = None
        self._fps = default_fps
        self._width = 0
        self._height = 0
        self._lock = threading.Lock()
        self._latest_frame = None
        self._latest_timestamp = 0.0
        self._latest_frame_id = 0
        self._last_delivered_frame_id = 0
        self._running = False
        self._thread: threading.Thread | None = None

    def open(self) -> bool:
        self.release()
        ok = self._open_capture()
        if ok:
            self._running = True
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()
        return ok

    def _open_capture(self) -> bool:
        self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            return False

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self._fps = fps if fps and fps > 1 else self.default_fps
        self._width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return True

    def read(self):
        packet = self.read_packet()
        return (True, packet.frame) if packet is not None else (False, None)

    def read_packet(self, timeout_sec: float = 2.0) -> CameraFrame | None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest_frame is not None and self._latest_frame_id > self._last_delivered_frame_id:
                    self._last_delivered_frame_id = self._latest_frame_id
                    return CameraFrame(self._latest_frame_id, self._latest_timestamp, self._latest_frame.copy())
            time.sleep(0.005)
        return None

    def reconnect(self) -> bool:
        if self.cap is not None:
            self.cap.release()
        self.cap = None
        time.sleep(self.reconnect_delay_sec)
        return self._open_capture()

    def release(self) -> None:
        self._running = False
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._thread = None
        if self.cap is not None:
            self.cap.release()
        self.cap = None
        with self._lock:
            self._latest_frame = None
            self._latest_timestamp = 0.0
            self._latest_frame_id = 0
            self._last_delivered_frame_id = 0

    def _reader_loop(self) -> None:
        while self._running:
            if self.cap is None or not self.cap.isOpened():
                self.reconnect()
                continue

            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self._lock:
                    self._latest_frame = frame
                    self._latest_timestamp = time.time()
                    self._latest_frame_id += 1
            else:
                self.reconnect()

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height
