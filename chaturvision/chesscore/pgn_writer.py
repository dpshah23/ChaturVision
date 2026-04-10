from __future__ import annotations

import datetime as dt
from pathlib import Path

import chess
import chess.pgn


class PgnWriter:
    def __init__(self, export_dir: Path) -> None:
        self.export_dir = export_dir
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.game = chess.pgn.Game()
        self.game.headers["Event"] = "ChaturVision Analysis"
        self.game.headers["Date"] = dt.date.today().isoformat()
        self.node = self.game

    def set_players(self, white: str, black: str) -> None:
        self.game.headers["White"] = white
        self.game.headers["Black"] = black

    def add_move(self, board: chess.Board, move: chess.Move) -> None:
        self.node = self.node.add_variation(move)
        self.game.headers["FEN"] = board.fen()

    def save(self, filename: str) -> Path:
        path = self.export_dir / filename
        with path.open("w", encoding="utf-8") as handle:
            print(self.game, file=handle)
        return path
