from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PlateCandidate:
    crop: np.ndarray
    bbox_in_roi: tuple[int, int, int, int]
    score: float
    sharpness: float
    width: int = 0
    height: int = 0
    aspect_ratio: float = 0.0
    edge_density: float = 0.0
    red_ratio: float = 0.0
    green_ratio: float = 0.0


class OpenCVPlateDetector:
    def __init__(self, max_candidates: int = 3):
        self.max_candidates = max_candidates

    def detect(self, search_roi) -> list[PlateCandidate]:
        if search_roi is None or search_roi.size == 0:
            return []

        h, w = search_roi.shape[:2]
        gray = cv2.cvtColor(search_roi, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        filtered = cv2.bilateralFilter(clahe, 9, 75, 75)

        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
        blackhat = cv2.morphologyEx(filtered, cv2.MORPH_BLACKHAT, rect_kernel)
        grad_x = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=-1)
        grad_x = np.absolute(grad_x)
        if grad_x.max() > grad_x.min():
            grad_x = ((grad_x - grad_x.min()) / (grad_x.max() - grad_x.min()) * 255).astype("uint8")
        else:
            grad_x = np.zeros_like(gray)

        grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
        grad_x = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, rect_kernel)
        _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        thresh = cv2.erode(thresh, None, iterations=1)
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = self._candidates_from_contours(search_roi, contours, w, h)

        if not candidates:
            candidates = self._fallback_horizontal_bands(search_roi)

        return self._nms(candidates)[: self.max_candidates]

    def _candidates_from_contours(self, roi, contours, width: int, height: int) -> list[PlateCandidate]:
        candidates: list[PlateCandidate] = []
        roi_area = width * height
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            ratio = w / max(1, h)
            if ratio < 2.0 or ratio > 7.0:
                continue
            if area < 800 or area > roi_area * 0.35:
                continue

            candidate = self._make_candidate(roi, x, y, w, h)
            if candidate:
                candidates.append(candidate)

        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates

    def _fallback_horizontal_bands(self, roi) -> list[PlateCandidate]:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 180)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return self._candidates_from_contours(roi, contours, roi.shape[1], roi.shape[0])

    def _make_candidate(self, roi, x: int, y: int, w: int, h: int) -> PlateCandidate | None:
        pad_x = max(6, int(w * 0.08))
        pad_y = max(4, int(h * 0.18))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(roi.shape[1], x + w + pad_x)
        y2 = min(roi.shape[0], y + h + pad_y)
        crop = roi[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(crop_gray, cv2.CV_64F).var())
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mean_saturation = float(hsv[:, :, 1].mean())
        red_mask_1 = cv2.inRange(hsv, (0, 80, 80), (12, 255, 255))
        red_mask_2 = cv2.inRange(hsv, (165, 80, 80), (179, 255, 255))
        red_ratio = float((cv2.bitwise_or(red_mask_1, red_mask_2) > 0).mean())
        green_mask = cv2.inRange(hsv, (35, 70, 70), (90, 255, 255))
        green_ratio = float((green_mask > 0).mean())
        edge_density = float((cv2.Canny(crop_gray, 80, 180) > 0).mean())
        aspect_ratio = (x2 - x1) / max(1, y2 - y1)
        ratio_score = 1.0 - min(abs((w / max(1, h)) - 4.2) / 4.2, 1.0)
        sharpness_score = min(sharpness / 500.0, 1.0)
        saturation_score = 1.0 - min(mean_saturation / 140.0, 1.0)
        vertical_score = min((y + h / 2) / max(1, roi.shape[0]), 1.0)
        score = (
            ratio_score * 0.45
            + sharpness_score * 0.25
            + saturation_score * 0.20
            + vertical_score * 0.10
        )
        return PlateCandidate(
            crop=crop,
            bbox_in_roi=(x1, y1, x2, y2),
            score=float(score),
            sharpness=sharpness,
            width=x2 - x1,
            height=y2 - y1,
            aspect_ratio=float(aspect_ratio),
            edge_density=edge_density,
            red_ratio=red_ratio,
            green_ratio=green_ratio,
        )

    def _nms(self, candidates: list[PlateCandidate], iou_threshold: float = 0.35) -> list[PlateCandidate]:
        kept: list[PlateCandidate] = []
        for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
            if all(self._iou(candidate.bbox_in_roi, other.bbox_in_roi) < iou_threshold for other in kept):
                kept.append(candidate)
        return kept

    @staticmethod
    def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        return inter / max(1, area_a + area_b - inter)
