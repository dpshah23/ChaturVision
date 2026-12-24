from __future__ import annotations

import unittest
from pathlib import Path

import chess
import cv2
import numpy as np

from chaturvision.chesscore.move_validator import MoveValidator
from chaturvision.config.settings import PipelineSettings
from chaturvision.pipeline import ChaturVisionPipeline
from chaturvision.vision.grid_mapper import GridMapper


def render_board(board: chess.Board) -> np.ndarray:
    board_image = np.full((800, 800, 3), 225, dtype=np.uint8)
    square_size = 100
    for row in range(8):
        for col in range(8):
            shade = 55 if (row + col) % 2 else 205
            x, y = col * square_size, row * square_size
            cv2.rectangle(board_image, (x, y), (x + square_size, y + square_size), (shade,) * 3, -1)
    cv2.rectangle(board_image, (8, 8), (791, 791), (15, 15, 15), 12)

    for square, piece in board.piece_map().items():
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)
        center = (file_index * square_size + 50, (7 - rank_index) * square_size + 50)
        color = (245, 245, 245) if piece.color else (15, 15, 15)
        cv2.circle(board_image, center, 28, color, -1)
        cv2.circle(board_image, center, 28, (80, 80, 80), 3)

    source = np.float32([[0, 0], [799, 0], [799, 799], [0, 799]])
    destination = np.float32([[130, 100], [850, 160], [800, 850], [80, 780]])
    transform = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(board_image, transform, (1000, 1000), borderValue=(225, 225, 225))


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

    def test_pipeline_detects_move_after_board_is_stable(self) -> None:
        settings = PipelineSettings(
            history_length=3,
            stockfish_path=Path("missing-stockfish-for-test.exe"),
        )
        pipeline = ChaturVisionPipeline(settings)
        board = chess.Board()

        for _ in range(settings.history_length + 1):
            result = pipeline.process_frame(render_board(board))
        self.assertIsNone(result.move)

        expected_moves = ["e2e4", "e7e5", "g1f3"]
        detected_moves = []
        for uci in expected_moves:
            board.push_uci(uci)
            results = [
                pipeline.process_frame(render_board(board))
                for _ in range(settings.history_length + 2)
            ]
            detected_moves.extend(result.move for result in results if result.move)

        self.assertEqual(detected_moves, expected_moves)
        self.assertEqual(pipeline.state.board.peek(), chess.Move.from_uci("g1f3"))

    def test_move_reconstruction_requires_full_changed_square_pattern(self) -> None:
        pipeline = ChaturVisionPipeline(
            PipelineSettings(stockfish_path=Path("missing-stockfish-for-test.exe"))
        )

        move = pipeline._reconstruct_move([52, 36])
        self.assertEqual(move, chess.Move.from_uci("e2e4"))
        self.assertIsNone(pipeline._reconstruct_move([52, 36, 44]))

    def test_move_reconstruction_handles_castling_square_changes(self) -> None:
        pipeline = ChaturVisionPipeline(
            PipelineSettings(stockfish_path=Path("missing-stockfish-for-test.exe"))
        )
        pipeline.state.board.set_fen(
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
        )

        move = pipeline._reconstruct_move([60, 61, 62, 63])
        self.assertEqual(move, chess.Move.from_uci("e1g1"))

    def test_move_reconstruction_handles_en_passant(self) -> None:
        pipeline = ChaturVisionPipeline(
            PipelineSettings(stockfish_path=Path("missing-stockfish-for-test.exe"))
        )
        pipeline.state.board.set_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")

        move = pipeline._reconstruct_move([28, 27, 19])
        self.assertEqual(move, chess.Move.from_uci("e5d6"))

    def test_move_reconstruction_defaults_promotion_to_queen(self) -> None:
        pipeline = ChaturVisionPipeline(
            PipelineSettings(stockfish_path=Path("missing-stockfish-for-test.exe"))
        )
        pipeline.state.board.set_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")

        move = pipeline._reconstruct_move([8, 0])
        self.assertEqual(move, chess.Move.from_uci("a7a8q"))

    def test_move_reconstruction_rejects_ambiguous_promotion_when_disabled(self) -> None:
        pipeline = ChaturVisionPipeline(
            PipelineSettings(
                stockfish_path=Path("missing-stockfish-for-test.exe"),
                auto_promote_to_queen=False,
            )
        )
        pipeline.state.board.set_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")

        self.assertIsNone(pipeline._reconstruct_move([8, 0]))


if __name__ == "__main__":
    unittest.main()
