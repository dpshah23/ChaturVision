from __future__ import annotations

from dataclasses import dataclass, field

import chess
import chess.pgn

from chaturvision.chesscore.fen_manager import FenManager


@dataclass
class GameStateManager:
    board: chess.Board = field(default_factory=chess.Board)
    fen_manager: FenManager = field(default_factory=FenManager)
    move_history: list[chess.Move] = field(default_factory=list)

    def apply(self, move: chess.Move) -> None:
        self.board.push(move)
        self.move_history.append(move)
        self.fen_manager.push(self.board)

    def fen(self) -> str:
        return self.board.fen()

    def pgn(self) -> str:
        game = chess.pgn.Game()
        node = game
        for move in self.move_history:
            node = node.add_variation(move)
        return str(game)
