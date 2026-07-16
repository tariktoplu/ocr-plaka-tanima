from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from statistics import mean
from typing import Any

import cv2


@dataclass
class OCRResult:
    raw_text: str
    plate: str
    confidence: float
    valid: bool
    raw_output_type: str = ""
    raw_output_repr: str = ""


class PlateOCREngine:
    def __init__(self, model_name: str):
        from fast_plate_ocr import LicensePlateRecognizer

        self.recognizer = LicensePlateRecognizer(model_name)

    def recognize(self, crop) -> OCRResult:
        prepared = self._prepare_crop(crop)
        return self._recognize_prepared(prepared)

    def recognize_variants(self, crop) -> tuple[OCRResult, list[OCRResult]]:
        results = [self._recognize_prepared(prepared) for prepared in self._prepare_crop_variants(crop)]
        if not results:
            empty = OCRResult(raw_text="", plate="", confidence=0.0, valid=False)
            return empty, [empty]

        valid_results = [result for result in results if result.valid]
        if valid_results:
            plate_counts = Counter(result.plate for result in valid_results)
            max_votes = plate_counts.most_common(1)[0][1]
            tied_plates = {plate for plate, votes in plate_counts.items() if votes == max_votes}
            best_group = [result for result in valid_results if result.plate in tied_plates]
            best = max(best_group, key=lambda result: (plate_counts[result.plate], result.confidence, len(result.plate)))
            raw_text = " | ".join(result.raw_text for result in results if result.raw_text)
            return OCRResult(
                raw_text=raw_text,
                plate=best.plate,
                confidence=best.confidence,
                valid=True,
                raw_output_type="variant_vote",
                raw_output_repr=" | ".join(result.raw_output_repr for result in results if result.raw_output_repr),
            ), results

        best = max(results, key=lambda result: (result.confidence, len(result.plate)))
        return best, results

    def _recognize_prepared(self, prepared) -> OCRResult:
        if prepared is None or getattr(prepared, "size", 0) == 0:
            return OCRResult(raw_text="", plate="", confidence=0.0, valid=False)
        try:
            if hasattr(self.recognizer, "run"):
                raw = self.recognizer.run(prepared, return_confidence=True)
            else:
                raw = self.recognizer(prepared)
        except TypeError:
            if hasattr(self.recognizer, "run"):
                raw = self.recognizer.run(prepared)
            else:
                raw = self.recognizer(prepared)
        except Exception as exc:
            return OCRResult(
                raw_text=f"OCR_ERROR: {exc}",
                plate="",
                confidence=0.0,
                valid=False,
                raw_output_type=type(exc).__name__,
                raw_output_repr=str(exc)[:500],
            )
        raw_text, confidence = self._parse_raw_result(raw)
        plate = normalize_turkish_plate(raw_text)
        return OCRResult(
            raw_text=str(raw_text or ""),
            plate=plate,
            confidence=float(confidence),
            valid=is_valid_turkish_plate(plate),
            raw_output_type=type(raw).__name__,
            raw_output_repr=repr(raw)[:500],
        )

    @staticmethod
    def _prepare_crop(crop):
        if crop is None or crop.size == 0:
            return crop
        return enhance_plate_crop(upscale_plate_crop(crop))

    @staticmethod
    def _prepare_crop_variants(crop):
        if crop is None or crop.size == 0:
            return []

        base = upscale_plate_crop(crop)
        enhanced_color = enhance_plate_crop(base)
        sharpened_color = sharpen_plate_crop(base)
        grayscale_threshold_bgr = threshold_plate_crop(enhanced_color)

        return [enhanced_color, sharpened_color, grayscale_threshold_bgr]

    def _parse_raw_result(self, raw: Any) -> tuple[str, float]:
        if raw is None:
            return "", 0.0

        if isinstance(raw, (list, tuple)):
            if not raw:
                return "", 0.0
            return self._parse_raw_result(raw[0])

        if isinstance(raw, dict):
            text = raw.get("plate") or raw.get("text") or raw.get("prediction") or raw.get("label") or ""
            conf = raw.get("confidence") or raw.get("score") or raw.get("prob") or raw.get("region_prob")
            return str(text), self._confidence_from_any(conf, raw.get("char_probs"))

        if hasattr(raw, "plate"):
            text = getattr(raw, "plate") or ""
        elif hasattr(raw, "text"):
            text = getattr(raw, "text") or ""
        else:
            text = str(raw)
        char_probs = getattr(raw, "char_probs", None)
        region_prob = getattr(raw, "region_prob", None)
        confidence = self._confidence_from_any(region_prob, char_probs)
        return str(text), confidence

    @staticmethod
    def _confidence_from_any(confidence: Any, char_probs: Any = None) -> float:
        values = []
        if isinstance(confidence, (int, float)):
            values.append(float(confidence))
        if char_probs is not None:
            try:
                values.extend(float(item) for item in char_probs)
            except TypeError:
                pass
        if not values:
            return 0.0
        value = mean(values)
        return max(0.0, min(1.0, value))


def normalize_turkish_plate(text: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9]", "", str(text).upper())
    cleaned = cleaned.replace("İ", "I")
    return cleaned


def upscale_plate_crop(crop, min_width: int = 320):
    h, w = crop.shape[:2]
    if w >= min_width:
        return crop.copy()
    scale = min_width / max(1, w)
    return cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)


def enhance_plate_crop(crop):
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced_l = clahe.apply(l_channel)
    enhanced = cv2.merge((enhanced_l, a_channel, b_channel))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    return cv2.addWeighted(enhanced, 1.6, blurred, -0.6, 0)


def sharpen_plate_crop(crop):
    blurred = cv2.GaussianBlur(crop, (0, 0), 1.2)
    sharpened = cv2.addWeighted(crop, 1.9, blurred, -0.9, 0)
    return cv2.convertScaleAbs(sharpened, alpha=1.08, beta=6)


def threshold_plate_crop(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    threshold = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )
    return cv2.cvtColor(threshold, cv2.COLOR_GRAY2BGR)


def is_valid_turkish_plate(plate: str) -> bool:
    match = re.fullmatch(r"(\d{2})([A-Z]{1,3})(\d{2,4})", plate or "")
    if not match:
        return False
    city_code = int(match.group(1))
    return 1 <= city_code <= 81
