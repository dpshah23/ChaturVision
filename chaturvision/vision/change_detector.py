from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chaturvision.config.constants import DEFAULT_THRESHOLD
from chaturvision.utils.image_ops import SquareFeature
from chaturvision.utils.geometry import clamp
from chaturvision.vision.square_features import SquareFeatureExtractor


@dataclass(slots=True)
class ChangeMap:
    scores: np.ndarray
    changed_indices: list[int]
    source_candidates: list[int]
    destination_candidates: list[int]
    confidence: float


class ChangeDetector:
    def __init__(self, threshold: float = DEFAULT_THRESHOLD) -> None:
        self.threshold = threshold
        self.extractor = SquareFeatureExtractor()

    def compare_feature_sets(self, previous: list[SquareFeature], current: list[SquareFeature]) -> ChangeMap:
        scores = np.array([self.extractor.compare(prev, curr) for prev, curr in zip(previous, current)], dtype=np.float32)
        adaptive = float(np.mean(scores) + 0.5 * np.std(scores))
        threshold = max(self.threshold, adaptive)
        changed = [index for index, score in enumerate(scores.tolist()) if score >= threshold]

        ranked = sorted(changed, key=lambda idx: scores[idx], reverse=True)
        source_candidates = ranked[:3]
        destination_candidates = ranked[3:6] if len(ranked) > 3 else ranked[1:4]
        confidence = clamp(float(scores.max()) if scores.size else 0.0, 0.0, 1.0)

        return ChangeMap(
            scores=scores,
            changed_indices=changed,
            source_candidates=source_candidates,
            destination_candidates=destination_candidates,
            confidence=confidence,
        )
