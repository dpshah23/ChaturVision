from __future__ import annotations

import unittest

import chess
import numpy as np

from chaturvision.chesscore.move_validator import MoveValidator
from chaturvision.vision.grid_mapper import GridMapper


class CoreTests(unittest.TestCase):
    def test_grid_mapper_returns_64_cells(self) -> None:
        mapper = GridMapper(800)
        self.assertEqual(len(mapper.all_cells()), 64)
        self.assertEqual(mapper.cell(0).x1, 0)
        self.assertEqual(mapper.cell(63).x2, 800)

    def test_move_validator_accepts_legal_move(self) -> None:
        board = chess.Board()
        validator = MoveValidator()
        result = validator.validate(board, chess.Move.from_uci("e2e4"))
        self.assertTrue(result.valid)
        self.assertEqual(result.reason, "legal")


if __name__ == "__main__":
    unittest.main()
