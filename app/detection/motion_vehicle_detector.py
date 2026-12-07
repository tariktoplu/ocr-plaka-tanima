from __future__ import annotations

import cv2

from app.tracking.multi_object_tracker import Detection


class MotionVehicleDetector:
    """Low-cost fixed-camera foreground detector used as the CPU baseline.

    It detects moving blobs rather than semantic vehicle classes. A deployer can
    replace it with an ONNX vehicle detector without changing the tracker API.
    """

    def __init__(self, min_area: int = 5000, history: int = 250, input_width: int = 640):
        self.min_area = min_area
        self.input_width = input_width
        self.subtractor = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=24, detectShadows=False)

    def detect(self, frame, roi: tuple[int, int, int, int] | None = None) -> list[Detection]:
        x0, y0, x2, y2 = roi or (0, 0, frame.shape[1], frame.shape[0])
        image = frame[y0:y2, x0:x2]
        if image.size == 0:
            return []
        scale = min(1.0, self.input_width / max(image.shape[1], 1))
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
        mask = self.subtractor.apply(small)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for contour in contours:
            if cv2.contourArea(contour) < self.min_area * scale * scale:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            bbox = (int(x / scale) + x0, int(y / scale) + y0, int((x + w) / scale) + x0, int((y + h) / scale) + y0)
            detections.append(Detection(bbox, min(1.0, cv2.contourArea(contour) / max(small.size / 3, 1))))
        return detections
