from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
import re

import cv2


class EventStorage:
    def __init__(self, base_dir: str = "data/events", logs_dir: str = "data/logs", output_config: dict | None = None):
        self.base_dir = Path(base_dir)
        self.logs_dir = Path(logs_dir)
        self.output_config = output_config or {}
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def save_event(
        self,
        event_id: str,
        decision,
        decision_time_sec: float,
        frames_used: int,
        ocr_calls: int,
        best_crop=None,
        candidates: list | None = None,
        roi_samples: list | None = None,
        timings: dict | None = None,
        ocr_results: list | None = None,
        metadata: dict | None = None,
    ) -> Path:
        timestamp = datetime.now().isoformat(timespec="seconds")
        plate_part = decision.plate or "NO_PLATE"
        folder_name = f"{event_id}_{self._safe(plate_part)}_{decision.status}"
        event_dir = self.base_dir / folder_name
        event_dir.mkdir(parents=True, exist_ok=True)

        best_crop_path = ""
        if self.output_config.get("save_best_crop", True) and best_crop is not None and best_crop.size:
            best_crop_path = str(event_dir / "best_plate.png")
            cv2.imwrite(best_crop_path, best_crop)

        debug_paths: dict[str, list[str]] = {"candidates": [], "roi_samples": []}
        if self.output_config.get("save_debug_candidates", True):
            debug_paths = self._save_debug_images(event_dir, candidates or [], roi_samples or [])

        payload = {
            "event_id": event_id,
            "timestamp": timestamp,
            "plate": decision.plate,
            "status": decision.status,
            "confidence": round(decision.confidence, 4),
            "character_confidence": round(getattr(decision, "character_confidence", decision.confidence), 4),
            "vote_ratio": round(getattr(decision, "vote_ratio", 0.0), 4),
            "votes": decision.votes,
            "total_valid_votes": decision.total_valid_votes,
            "vote_distribution": decision.vote_distribution,
            "decision_time_sec": round(decision_time_sec, 4),
            "frames_used": frames_used,
            "ocr_calls": ocr_calls,
            "best_crop_path": best_crop_path,
            "debug_paths": debug_paths,
            "timings": timings or {},
            "ocr_results": ocr_results or [],
            **(metadata or {}),
        }

        if self.output_config.get("save_event_json", True):
            (event_dir / "event.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        if self.output_config.get("save_event_csv", True):
            self._append_csv(payload, event_dir)

        return event_dir

    def _save_debug_images(self, event_dir: Path, candidates: list, roi_samples: list) -> dict[str, list[str]]:
        paths = {"candidates": [], "roi_samples": []}
        cand_dir = event_dir / "candidates"
        roi_dir = event_dir / "roi_samples"
        cand_dir.mkdir(exist_ok=True)
        roi_dir.mkdir(exist_ok=True)

        for idx, image in enumerate(candidates):
            if image is not None and image.size:
                path = cand_dir / f"candidate_{idx:03d}.png"
                cv2.imwrite(str(path), image)
                paths["candidates"].append(str(path))
        for idx, image in enumerate(roi_samples):
            if image is not None and image.size:
                path = roi_dir / f"roi_{idx:03d}.png"
                cv2.imwrite(str(path), image)
                paths["roi_samples"].append(str(path))
        return paths

    def _append_csv(self, payload: dict, event_dir: Path) -> None:
        csv_path = self.logs_dir / "plate_events.csv"
        exists = csv_path.exists()
        fields = [
            "timestamp",
            "event_id",
            "plate",
            "status",
            "confidence",
            "votes",
            "total_valid_votes",
            "decision_time_sec",
            "frames_used",
            "ocr_calls",
            "track_id",
            "trigger_source",
            "crossing_direction",
            "ocr_model",
            "rectification_applied",
            "access_authorized",
            "event_folder",
        ]
        row = {key: payload.get(key, "") for key in fields}
        row["event_folder"] = str(event_dir)
        with csv_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    @staticmethod
    def _safe(value: str) -> str:
        return re.sub(r"[^A-Z0-9_-]+", "_", value.upper())
