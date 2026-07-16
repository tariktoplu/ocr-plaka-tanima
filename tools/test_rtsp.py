from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp",
)

sys.path.append(str(Path(__file__).resolve().parents[1]))

import cv2
from dotenv import load_dotenv

from app.config_loader import load_config
from app.camera.rtsp_reader import RTSPReader


def main() -> None:
    load_dotenv()
    config = load_config("config/settings.yaml")
    camera_config = config["camera"]
    reader = RTSPReader(
        os.getenv(camera_config["rtsp_url_env"], ""),
        reconnect_delay_sec=float(camera_config["reconnect_delay_sec"]),
        default_fps=float(camera_config["default_fps"]),
    )
    if not reader.open():
        raise RuntimeError("RTSP stream could not be opened.")

    ok, frame = reader.read()
    if not ok or frame is None:
        raise RuntimeError("RTSP opened but no frame was received.")

    print(f"RTSP OK: {reader.width}x{reader.height} @ {reader.fps:.1f} fps")
    preview_width = int(config["display"]["preview_width"])
    if frame.shape[1] > preview_width:
        scale = preview_width / frame.shape[1]
        frame = cv2.resize(frame, (preview_width, int(frame.shape[0] * scale)))
    try:
        cv2.imshow("RTSP test - press any key", frame)
        cv2.waitKey(0)
    except cv2.error as exc:
        output_path = Path("data/debug/rtsp_test_frame.jpg")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), frame)
        print("OpenCV GUI window could not be opened.")
        print(f"Saved test frame instead: {output_path}")
        print(f"OpenCV error: {exc}")
    reader.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
