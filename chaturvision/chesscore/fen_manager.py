from __future__ import annotations

import chess


class FenManager:
    def __init__(self) -> None:
        self.history: list[str] = []

    def push(self, board: chess.Board) -> str:
        fen = board.fen()
        self.history.append(fen)
        return fen
