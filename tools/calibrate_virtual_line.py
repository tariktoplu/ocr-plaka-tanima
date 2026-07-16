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

from app.camera.rtsp_reader import RTSPReader
from app.config_loader import load_config
from app.trigger.virtual_line_trigger import TriggerResult
from app.ui.overlay import compute_plate_search_roi, draw_overlay


def main() -> None:
    load_dotenv()
    config = load_config("config/settings.yaml")
    line = config["virtual_line"].copy()
    roi_config = config["plate_search_roi"].copy()
    camera_config = config["camera"]
    reader = RTSPReader(
        os.getenv(camera_config["rtsp_url_env"], ""),
        reconnect_delay_sec=float(camera_config["reconnect_delay_sec"]),
        default_fps=float(camera_config["default_fps"]),
    )
    if not reader.open():
        raise RuntimeError("RTSP stream could not be opened.")

    print("Keys: W/S move line | A/D narrow/widen x range | I/K top offset | U/O bottom offset | J/L side margin | ENTER print | Q exit")
    while True:
        ok, frame = reader.read()
        if not ok or frame is None:
            continue

        result = TriggerResult(
            triggered=False,
            motion_score=0.0,
            band_bbox=_band_bbox(frame.shape, line),
            line=(line["x1"], line["y1"], line["x2"], line["y2"]),
        )
        roi = compute_plate_search_roi(frame.shape, result.line, roi_config)
        preview = draw_overlay(frame, result, roi, int(config["display"]["preview_width"]))
        try:
            cv2.imshow("Virtual line calibration", preview)
        except cv2.error as exc:
            raise RuntimeError(
                "OpenCV GUI support is not available. Reinstall opencv-python GUI build "
                "or use a Python version with compatible opencv-python wheels."
            ) from exc
        key = cv2.waitKey(20) & 0xFF

        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("w"), ord("W")):
            line["y1"] -= 10
            line["y2"] -= 10
        elif key in (ord("s"), ord("S")):
            line["y1"] += 10
            line["y2"] += 10
        elif key in (ord("a"), ord("A")):
            line["x1"] += 10
            line["x2"] -= 10
        elif key in (ord("d"), ord("D")):
            line["x1"] -= 10
            line["x2"] += 10
        elif key in (ord("i"), ord("I")):
            roi_config["top_offset_from_line"] += 10
        elif key in (ord("k"), ord("K")):
            roi_config["top_offset_from_line"] = max(10, roi_config["top_offset_from_line"] - 10)
        elif key in (ord("u"), ord("U")):
            roi_config["bottom_offset_from_line"] += 10
        elif key in (ord("o"), ord("O")):
            roi_config["bottom_offset_from_line"] -= 10
        elif key in (ord("j"), ord("J")):
            roi_config["side_margin"] = max(0, roi_config["side_margin"] - 10)
        elif key in (ord("l"), ord("L")):
            roi_config["side_margin"] += 10
        elif key == 13:
            print_settings(line, roi_config)

    print_settings(line, roi_config)
    reader.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


def _band_bbox(frame_shape, line: dict) -> tuple[int, int, int, int]:
    h, w = frame_shape[:2]
    half = int(line["trigger_band_height"]) // 2
    y = int((line["y1"] + line["y2"]) / 2)
    return (
        max(0, min(line["x1"], line["x2"])),
        max(0, y - half),
        min(w, max(line["x1"], line["x2"])),
        min(h, y + half),
    )


def print_settings(line: dict, roi_config: dict) -> None:
    print()
    print("virtual_line:")
    print(f"  x1: {line['x1']}")
    print(f"  y1: {line['y1']}")
    print(f"  x2: {line['x2']}")
    print(f"  y2: {line['y2']}")
    print(f"  trigger_band_height: {line['trigger_band_height']}")
    print(f"  motion_threshold: {line['motion_threshold']}")
    print(f"  min_motion_area: {line['min_motion_area']}")
    print(f"  cooldown_seconds: {line['cooldown_seconds']}")
    print("plate_search_roi:")
    print(f"  top_offset_from_line: {roi_config['top_offset_from_line']}")
    print(f"  bottom_offset_from_line: {roi_config['bottom_offset_from_line']}")
    print(f"  side_margin: {roi_config['side_margin']}")


if __name__ == "__main__":
    main()
