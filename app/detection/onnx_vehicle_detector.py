from __future__ import annotations

import cv2
import numpy as np

from app.tracking.multi_object_tracker import Detection


class ONNXVehicleDetector:
    """OpenCV-DNN adapter for common COCO YOLOv8-style ONNX vehicle detectors."""

    VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck

    def __init__(self, model_path: str, input_size: int = 416, confidence: float = 0.35, nms: float = 0.45):
        if not model_path:
            raise ValueError("tracking.model_path is required for onnx_yolo")
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.input_size, self.confidence, self.nms = input_size, confidence, nms

    def detect(self, frame, roi=None) -> list[Detection]:
        x0, y0, x2, y2 = roi or (0, 0, frame.shape[1], frame.shape[0])
        image = frame[y0:y2, x0:x2]
        h, w = image.shape[:2]
        scale = min(self.input_size / max(w, 1), self.input_size / max(h, 1))
        resized = cv2.resize(image, (int(w * scale), int(h * scale)))
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.input_size, self.input_size), swapRB=True)
        self.net.setInput(blob)
        output = np.squeeze(self.net.forward())
        if output.ndim != 2:
            return []
        if output.shape[0] < output.shape[1] and output.shape[0] <= 128:
            output = output.T
        boxes, scores = [], []
        for row in output:
            if len(row) < 8:
                continue
            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])
            if class_id not in self.VEHICLE_CLASSES or confidence < self.confidence:
                continue
            cx, cy, bw, bh = row[:4]
            boxes.append([int((cx - bw / 2) / scale), int((cy - bh / 2) / scale), int(bw / scale), int(bh / scale)])
            scores.append(confidence)
        kept = cv2.dnn.NMSBoxes(boxes, scores, self.confidence, self.nms)
        results = []
        for index in np.asarray(kept).reshape(-1):
            x, y, bw, bh = boxes[int(index)]
            results.append(Detection((max(x0, x + x0), max(y0, y + y0), min(x2, x + bw + x0), min(y2, y + bh + y0)), scores[int(index)]))
        return results
