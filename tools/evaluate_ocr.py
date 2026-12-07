from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[1]))
import cv2

from app.config_loader import load_config
from app.ocr.plate_ocr_engine import PlateOCREngine, normalize_turkish_plate
from app.ocr.plate_rectifier import PlateRectifier


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare OCR profiles on identical, leakage-safe plate crops")
    parser.add_argument("--manifest", required=True, help="CSV: image,plate,vehicle_id,split")
    parser.add_argument("--config", action="append", required=True, help="YAML profile; repeat for comparisons")
    parser.add_argument("--rectification", choices=("on", "off", "both"), default="both")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", default="evaluation.json")
    args = parser.parse_args()
    rows = list(csv.DictReader(Path(args.manifest).open(encoding="utf-8")))
    rows = [row for row in rows if row.get("split", "test") == args.split]
    modes = [False, True] if args.rectification == "both" else [args.rectification == "on"]
    reports = []
    for config_path in args.config:
        config = load_config(config_path)
        engine = PlateOCREngine(config["ocr"])
        for enabled in modes:
            rectifier = PlateRectifier(enabled=enabled, **{k: v for k, v in config.get("rectification", {}).items() if k in {"min_area_ratio", "max_angle_cosine"}})
            correct = chars = errors = elapsed = peak_rss = 0
            predictions = []
            for row in rows:
                image = cv2.imread(row["image"])
                if image is None:
                    continue
                prepared = rectifier.rectify(image)
                start = time.perf_counter()
                result = engine.recognize(prepared.image)
                elapsed += time.perf_counter() - start
                truth = normalize_turkish_plate(row["plate"])
                correct += result.plate == truth
                chars += len(truth)
                errors += edit_distance(result.plate, truth)
                predictions.append({"vehicle_id": row.get("vehicle_id"), "truth": truth, "prediction": result.plate})
            count = len(predictions)
            reports.append({"config": config_path, "model": engine.model_name, "rectification": enabled, "samples": count, "full_plate_accuracy": correct / count if count else None, "character_error_rate": errors / chars if chars else None, "ocr_fps": count / elapsed if elapsed else None, "ocr_seconds": elapsed, "predictions": predictions})
    Path(args.output).write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps([{k: v for k, v in report.items() if k != "predictions"} for report in reports], indent=2))


if __name__ == "__main__":
    main()
