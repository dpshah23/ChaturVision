from __future__ import annotations

from dataclasses import dataclass

from chaturvision.engine.evaluation import classify_centipawn_loss


@dataclass(slots=True)
class BlunderAssessment:
    label: str
    centipawn_loss: int


class BlunderClassifier:
    def classify(self, centipawn_loss: int) -> BlunderAssessment:
        quality = classify_centipawn_loss(centipawn_loss)
        return BlunderAssessment(quality.label, quality.centipawn_loss)
