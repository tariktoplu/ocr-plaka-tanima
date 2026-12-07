import cv2
import numpy as np

from app.ocr.plate_rectifier import PlateRectifier


def test_invalid_corners_fall_back_to_original_crop():
    image = np.full((40, 120, 3), 255, dtype=np.uint8)
    rectifier = PlateRectifier(enabled=True, min_area_ratio=0.9)
    result = rectifier.rectify(image)
    assert not result.applied
    assert np.array_equal(result.image, image)


def test_perspective_plate_is_rectified_when_quad_is_reliable():
    image = np.zeros((100, 180, 3), dtype=np.uint8)
    points = np.array([[20, 30], [160, 20], [150, 75], [30, 85]], dtype=np.int32)
    cv2.fillConvexPoly(image, points, (255, 255, 255))
    result = PlateRectifier(enabled=True, min_area_ratio=0.15).rectify(image)
    assert result.applied
    assert result.image.shape[1] > result.image.shape[0]
