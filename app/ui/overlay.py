from __future__ import annotations

import cv2


def compute_plate_search_roi(frame_shape, line: tuple[int, int, int, int], roi_config: dict) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = line
    line_y = int((y1 + y2) / 2)
    search_y1 = line_y - int(roi_config["top_offset_from_line"])
    search_y2 = line_y - int(roi_config["bottom_offset_from_line"])
    search_x1 = min(x1, x2) - int(roi_config["side_margin"])
    search_x2 = max(x1, x2) + int(roi_config["side_margin"])
    return (
        max(0, search_x1),
        max(0, search_y1),
        min(width, search_x2),
        min(height, search_y2),
    )


def draw_overlay(
    frame,
    trigger_result,
    plate_roi: tuple[int, int, int, int],
    preview_width: int,
    event_active: bool = False,
    last_decision=None,
    decision_time_sec: float | None = None,
    debug_enabled: bool = True,
    show_trigger_overlay: bool = True,
    plate_candidate_count: int = 0,
):
    output = frame.copy()
    line = trigger_result.line
    band = trigger_result.band_bbox

    if show_trigger_overlay:
        cv2.rectangle(output, (band[0], band[1]), (band[2], band[3]), (255, 128, 0), 3)
        cv2.line(output, (line[0], line[1]), (line[2], line[3]), (0, 255, 0), 4)
    cv2.rectangle(output, (plate_roi[0], plate_roi[1]), (plate_roi[2], plate_roi[3]), (0, 255, 255), 3)

    status_text = "EVENT ACTIVE" if event_active else "READY"
    plate_text = "-"
    if last_decision:
        plate_text = f"{last_decision.status} {last_decision.plate or '-'}"

    lines = [
        f"Plate candidates: {plate_candidate_count}",
        f"State: {status_text}",
        f"Last: {plate_text}",
        f"Decision: {decision_time_sec:.2f}s" if decision_time_sec is not None else "Decision: -",
        f"Debug: {'ON' if debug_enabled else 'OFF'}",
    ]

    y = 36
    for text in lines:
        cv2.putText(output, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(output, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        y += 38

    if preview_width and output.shape[1] > preview_width:
        scale = preview_width / output.shape[1]
        output = cv2.resize(output, (preview_width, int(output.shape[0] * scale)), interpolation=cv2.INTER_AREA)

    return output
