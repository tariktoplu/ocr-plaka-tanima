from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher

from app.ocr.plate_ocr_engine import OCRResult


@dataclass
class PlateDecision:
    plate: str
    status: str
    confidence: float
    votes: int
    total_valid_votes: int
    vote_distribution: dict[str, int]
    vote_ratio: float = 0.0
    character_confidence: float = 0.0


class PlateVoter:
    def __init__(
        self,
        early_stop_min_votes: int = 3,
        early_stop_min_confidence: float = 0.80,
        approve_min_votes: int = 3,
        approve_min_vote_ratio: float = 0.60,
        approve_min_confidence: float = 0.75,
    ):
        self.early_stop_min_votes = early_stop_min_votes
        self.early_stop_min_confidence = early_stop_min_confidence
        self.approve_min_votes = approve_min_votes
        self.approve_min_vote_ratio = approve_min_vote_ratio
        self.approve_min_confidence = approve_min_confidence
        self.results: list[OCRResult] = []

    def add_result(self, result: OCRResult) -> None:
        if result and result.plate:
            self.results.append(result)

    def should_stop_early(self) -> bool:
        decision = self.final_decision()
        return (
            decision.status == "ONAYLANDI"
            and decision.votes >= self.early_stop_min_votes
            and decision.confidence >= self.early_stop_min_confidence
        )

    def final_decision(self) -> PlateDecision:
        valid = [item for item in self.results if item.valid]
        if not valid:
            status = "MANUEL_KONTROL" if self.results else "OKUNAMADI"
            return PlateDecision("", status, 0.0, 0, 0, {}, 0.0, 0.0)

        clusters = self._cluster(valid)
        best_key = max(clusters, key=lambda key: (len(clusters[key]), self._avg_conf(clusters[key])))
        best_results = clusters[best_key]
        plate_counts = Counter(item.plate for item in best_results)
        best_plate = plate_counts.most_common(1)[0][0]
        votes = len(best_results)
        total = len(valid)
        confidence = self._avg_conf(best_results)
        ratio = votes / max(1, total)
        status = "ONAYLANDI" if (
            votes >= self.approve_min_votes
            and ratio >= self.approve_min_vote_ratio
            and confidence >= self.approve_min_confidence
        ) else "MANUEL_KONTROL"

        return PlateDecision(
            plate=best_plate,
            status=status,
            confidence=confidence,
            votes=votes,
            total_valid_votes=total,
            vote_distribution=dict(Counter(item.plate for item in valid)),
            vote_ratio=ratio,
            character_confidence=confidence,
        )

    def _cluster(self, results: list[OCRResult]) -> dict[str, list[OCRResult]]:
        clusters: dict[str, list[OCRResult]] = defaultdict(list)
        for result in results:
            target_key = None
            for key in clusters:
                if self._same_family(key, result.plate):
                    target_key = key
                    break
            clusters[target_key or result.plate].append(result)
        return clusters

    @staticmethod
    def _same_family(a: str, b: str) -> bool:
        if not a or not b or a[:2] != b[:2]:
            return False
        return SequenceMatcher(None, a, b).ratio() >= 0.82

    @staticmethod
    def _avg_conf(results: list[OCRResult]) -> float:
        if not results:
            return 0.0
        return sum(item.confidence for item in results) / len(results)
