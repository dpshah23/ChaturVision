from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class AcplReport:
    total_loss: int
    move_count: int
    acpl: float


def compute_acpl(centipawn_losses: list[int]) -> AcplReport:
    total = sum(centipawn_losses)
    count = len(centipawn_losses)
    acpl = total / count if count else 0.0
    return AcplReport(total, count, acpl)
