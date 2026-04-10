from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class MoveQuality:
    label: str
    centipawn_loss: int


def classify_centipawn_loss(cp_loss: int) -> MoveQuality:
    if cp_loss <= 20:
        return MoveQuality("best", cp_loss)
    if cp_loss <= 50:
        return MoveQuality("inaccuracy", cp_loss)
    if cp_loss <= 150:
        return MoveQuality("mistake", cp_loss)
    return MoveQuality("blunder", cp_loss)
