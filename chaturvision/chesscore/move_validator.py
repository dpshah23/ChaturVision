from __future__ import annotations

from dataclasses import dataclass

import chess


@dataclass(slots=True)
class MoveValidationResult:
    valid: bool
    move: chess.Move | None
    reason: str


class MoveValidator:
    def __init__(self, auto_promote_to_queen: bool = True) -> None:
        self.auto_promote_to_queen = auto_promote_to_queen

    def generate_candidates(self, board: chess.Board, from_square: int | None = None, to_square: int | None = None) -> list[chess.Move]:
        candidates = []
        for move in board.legal_moves:
            if from_square is not None and move.from_square != from_square:
                continue
            if to_square is not None and move.to_square != to_square:
                continue
            candidates.append(move)
        return candidates

    def validate(self, board: chess.Board, move: chess.Move) -> MoveValidationResult:
        if move in board.legal_moves:
            return MoveValidationResult(True, move, "legal")

        if self.auto_promote_to_queen and move.promotion is None:
            promotion_moves = [
                chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN),
                chess.Move(move.from_square, move.to_square, promotion=chess.ROOK),
                chess.Move(move.from_square, move.to_square, promotion=chess.BISHOP),
                chess.Move(move.from_square, move.to_square, promotion=chess.KNIGHT),
            ]
            for candidate in promotion_moves:
                if candidate in board.legal_moves:
                    return MoveValidationResult(True, candidate, "promotion_resolved")

        return MoveValidationResult(False, None, "illegal_move")
