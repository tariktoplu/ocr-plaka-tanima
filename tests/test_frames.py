import numpy as np
import threading

from app.camera.frame_buffer import FrameBuffer
from app.camera.rtsp_reader import RTSPReader


def test_duplicate_frame_id_is_not_buffered_twice_and_empty_is_safe():
    buffer = FrameBuffer(3)
    assert buffer.get_recent(1) == []
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    buffer.add(frame, 1.0, frame_id=4)
    buffer.add(frame, 1.1, frame_id=4)
    assert len(buffer.get_recent(2)) == 1


def test_rtsp_packet_is_delivered_once_and_empty_camera_times_out():
    reader = object.__new__(RTSPReader)
    reader._lock = threading.Lock()
    reader._latest_frame = np.zeros((2, 2, 3), dtype=np.uint8)
    reader._latest_frame_id = 3
    reader._last_delivered_frame_id = 2
    reader._latest_timestamp = 12.0
    assert reader.read_packet(0.01).frame_id == 3
    assert reader.read_packet(0.01) is None
    reader._latest_frame = None
    assert reader.read_packet(0.01) is None
