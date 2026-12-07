from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RectificationResult:
    image: np.ndarray
    applied: bool
    corners: list[list[float]] | None = None
    reason: str = ""


class PlateRectifier:
    def __init__(self, enabled: bool = False, min_area_ratio: float = 0.2, max_angle_cosine: float = 0.45):
        self.enabled = enabled
        self.min_area_ratio = min_area_ratio
        self.max_angle_cosine = max_angle_cosine

    def rectify(self, crop: np.ndarray) -> RectificationResult:
        if not self.enabled or crop is None or crop.size == 0:
            return RectificationResult(crop, False, reason="disabled_or_empty")
        corners = self._find_quad(crop)
        if corners is None:
            return RectificationResult(crop.copy(), False, reason="no_reliable_quad")
        ordered = self._order(corners)
        tl, tr, br, bl = ordered
        width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        if width < 24 or height < 8 or not 1.5 <= width / max(height, 1) <= 8.5:
            return RectificationResult(crop.copy(), False, reason="implausible_geometry")
        target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(ordered, target)
        warped = cv2.warpPerspective(crop, matrix, (width, height), flags=cv2.INTER_CUBIC)
        return RectificationResult(warped, True, ordered.tolist(), "quad_warp")

    def _find_quad(self, crop: np.ndarray) -> np.ndarray | None:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 140)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        image_area = crop.shape[0] * crop.shape[1]
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            perimeter = cv2.arcLength(contour, True)
            quad = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            points = quad.reshape(4, 2).astype(np.float32)
            if cv2.contourArea(points) < image_area * self.min_area_ratio or not self._angles_ok(points):
                continue
            if np.any(points[:, 0] < 0) or np.any(points[:, 0] >= crop.shape[1]) or np.any(points[:, 1] < 0) or np.any(points[:, 1] >= crop.shape[0]):
                continue
            return points
        return None

    def _angles_ok(self, points: np.ndarray) -> bool:
        ordered = self._order(points)
        for index in range(4):
            a = ordered[index - 1] - ordered[index]
            b = ordered[(index + 1) % 4] - ordered[index]
            cosine = abs(float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)))
            if cosine > self.max_angle_cosine:
                return False
        return True

    @staticmethod
    def _order(points: np.ndarray) -> np.ndarray:
        result = np.zeros((4, 2), dtype=np.float32)
        sums, diffs = points.sum(axis=1), np.diff(points, axis=1).ravel()
        result[0], result[2] = points[np.argmin(sums)], points[np.argmax(sums)]
        result[1], result[3] = points[np.argmin(diffs)], points[np.argmax(diffs)]
        return result
