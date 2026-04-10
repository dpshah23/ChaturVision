from __future__ import annotations

from dataclasses import dataclass, field

import chess
import chess.pgn

from chaturvision.engine.blunder_classifier import BlunderClassifier
from chaturvision.engine.stockfish_engine import StockfishEngine


@dataclass(slots=True)
class MoveAnalysis:
    move: str
    eval_before: int
    eval_after: int
    centipawn_loss: int
    quality: str


@dataclass(slots=True)
class GameAnalysisReport:
    moves: list[MoveAnalysis] = field(default_factory=list)
    acpl: float = 0.0
    critical_positions: list[int] = field(default_factory=list)


class GameAnalyzer:
    def __init__(self, engine: StockfishEngine) -> None:
        self.engine = engine
        self.classifier = BlunderClassifier()

    def analyze(self, game: chess.pgn.Game) -> GameAnalysisReport:
        board = game.board()
        report = GameAnalysisReport()
        losses: list[int] = []
        eval_history: list[int] = []

        for move in game.mainline_moves():
            before = self.engine.evaluate(board)
            eval_before = before.value if before.type == "cp" else 0

            board.push(move)
            after = self.engine.evaluate(board)
            eval_after = after.value if after.type == "cp" else 0

            mover_perspective_after = -eval_after
            centipawn_loss = max(0, eval_before - mover_perspective_after)
            quality = self.classifier.classify(centipawn_loss).label

            report.moves.append(
                MoveAnalysis(
                    move=move.uci(),
                    eval_before=eval_before,
                    eval_after=mover_perspective_after,
                    centipawn_loss=centipawn_loss,
                    quality=quality,
                )
            )
            losses.append(centipawn_loss)
            eval_history.append(eval_before)

        report.acpl = sum(losses) / len(losses) if losses else 0.0
        report.critical_positions = [
            index
            for index in range(1, len(eval_history))
            if abs(eval_history[index] - eval_history[index - 1]) >= 120
        ]
        return report
