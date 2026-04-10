from __future__ import annotations

from dataclasses import dataclass, field

from chaturvision.analysis.acpl import compute_acpl
from chaturvision.analysis.critical_positions import find_critical_positions


@dataclass
class TrainingSessionSummary:
    centipawn_losses: list[int] = field(default_factory=list)
    evaluations: list[int] = field(default_factory=list)

    def report(self) -> dict:
        acpl = compute_acpl(self.centipawn_losses)
        return {
            "acpl": acpl.acpl,
            "move_count": acpl.move_count,
            "total_loss": acpl.total_loss,
            "critical_positions": find_critical_positions(self.evaluations),
        }
