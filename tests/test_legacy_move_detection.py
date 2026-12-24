from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
import chess.pgn
import numpy as np


MAIN_PATH = Path(__file__).resolve().parents[1] / "Vision Board Anlaysis" / "main.py"
SPEC = importlib.util.spec_from_file_location("legacy_chess_main", MAIN_PATH)
assert SPEC is not None and SPEC.loader is not None
legacy_main = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(legacy_main)


class LegacyMoveDetectionTests(unittest.TestCase):
    def test_resource_path_resolves_piece_assets_from_app_directory(self) -> None:
        self.assertTrue(
            legacy_main.resource_path("pieces", "white-king.png").is_file()
        )

    def test_move_analysis_waits_for_two_new_frames(self) -> None:
        self.assertFalse(legacy_main.should_analyze_frame(101, 100))
        self.assertTrue(legacy_main.should_analyze_frame(102, 100))
        self.assertFalse(legacy_main.should_analyze_frame(102, 102))
        self.assertTrue(legacy_main.should_analyze_frame(105, 102))

    def test_frame_stability_rejects_transient_square_changes(self) -> None:
        reference = np.zeros((100, 100, 3), dtype=np.uint8)
        transient = reference.copy()
        transient[:20, :20] = 255

        self.assertTrue(legacy_main.frames_are_stable(reference, reference.copy()))
        self.assertFalse(legacy_main.frames_are_stable(reference, transient))

    def test_camera_preview_mapping_preserves_aspect_ratio(self) -> None:
        self.assertEqual(
            legacy_main.map_camera_view_to_frame(300, 300, (480, 640, 3)),
            (320.0, 240.0),
        )
        self.assertIsNone(
            legacy_main.map_camera_view_to_frame(300, 50, (480, 640, 3))
        )

    def test_camera_stabilization_tracks_a_shifted_board(self) -> None:
        rng = np.random.default_rng(42)
        anchor = np.full((480, 640), 128, dtype=np.uint8)
        anchor[50:430, 70:570] = rng.integers(
            0,
            256,
            (380, 500),
            dtype=np.uint8,
        )
        board_points = np.asarray(
            [[70, 50], [569, 50], [569, 429], [70, 429]],
            dtype=np.float32,
        )
        camera_shift = np.asarray(
            [[1, 0, 9], [0, 1, -6], [0, 0, 1]],
            dtype=np.float32,
        )
        current = legacy_main.cv2.warpPerspective(
            anchor,
            camera_shift,
            (640, 480),
        )

        stabilization = legacy_main.estimate_frame_stabilization(
            anchor,
            current,
            board_points,
        )

        if stabilization is None:
            self.fail("Expected feature matches to recover the camera shift")
        aligned_point = legacy_main.cv2.perspectiveTransform(
            np.asarray([[[259, 244]]], dtype=np.float32),
            stabilization,
        )
        np.testing.assert_allclose(aligned_point[0, 0], [250, 250], atol=1.0)

    def test_square_comparison_finds_only_changed_cells(self) -> None:
        reference = np.zeros((600, 600, 3), dtype=np.uint8)
        current = reference.copy()
        for row, col in ((4, 4), (6, 4)):
            current[row * 75 : (row + 1) * 75, col * 75 : (col + 1) * 75] = 255

        self.assertEqual(legacy_main.find_changed_squares(reference, current), [36, 52])

    def test_changed_square_diagnostic_uses_algebraic_names(self) -> None:
        self.assertEqual(
            legacy_main.format_changed_squares([36, 52]),
            "e4, e2",
        )

    def test_checkmate_winner_uses_the_named_player(self) -> None:
        position = chess.Board()
        for move in ("e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "h7h6", "h5f7"):
            position.push_uci(move)

        self.assertTrue(position.is_checkmate())
        self.assertEqual(
            legacy_main.checkmate_winner_name(position, "Deep", "Raghav"),
            "Deep",
        )

    def test_checkmate_result_is_written_to_pgn(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_main.board = chess.Board()
            legacy_main.filename = str(Path(temp_dir) / "game.pgn")
            moves = ("e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "h7h6", "h5f7")

            for uci in moves:
                legacy_main.board.push_uci(uci)
                legacy_main.update_pgn(uci, legacy_main.board.result())

            with open(legacy_main.filename, encoding="utf-8") as pgn_file:
                game = chess.pgn.read_game(pgn_file)

            self.assertEqual(game.headers["Result"], "1-0")
            self.assertTrue(game.end().board().is_checkmate())

    def test_legal_move_is_written_once_and_duplicate_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_main.board = chess.Board()
            legacy_main.filename = str(Path(temp_dir) / "game.pgn")

            self.assertEqual(legacy_main.process_move([36, 52]), "e2e4")
            self.assertIsNone(legacy_main.process_move([36, 52]))

            with open(legacy_main.filename, encoding="utf-8") as pgn_file:
                game = chess.pgn.read_game(pgn_file)

            self.assertEqual(
                list(game.mainline_moves()),
                [chess.Move.from_uci("e2e4")],
            )

    def test_legal_move_matches_with_two_extra_stable_squares(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_main.board = chess.Board()
            legacy_main.board.push_uci("e2e4")
            legacy_main.board.push_uci("e7e5")
            legacy_main.filename = str(Path(temp_dir) / "game.pgn")

            self.assertEqual(
                legacy_main.process_move([57, 42, 49, 34]),
                "b1c3",
            )

    def test_stronger_changed_squares_resolve_extra_square_tie(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_main.board = chess.Board("4k3/8/8/8/8/5Q2/8/4K3 w - - 0 1")
            legacy_main.filename = str(Path(temp_dir) / "game.pgn")
            changed_squares = ("f3", "g4", "f2")
            changed_indices = [
                legacy_main.square_to_changed_index(chess.parse_square(square))
                for square in changed_squares
            ]
            square_scores = {
                legacy_main.square_to_changed_index(chess.parse_square("f3")): 35.0,
                legacy_main.square_to_changed_index(chess.parse_square("g4")): 33.0,
                legacy_main.square_to_changed_index(chess.parse_square("f2")): 14.0,
            }

            with patch.object(legacy_main, "update_pgn"):
                self.assertEqual(
                    legacy_main.process_move(changed_indices, square_scores),
                    "f3g4",
                )

    def test_ambiguous_square_strengths_do_not_record_a_move(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_main.board = chess.Board("4k3/8/8/8/8/5Q2/8/4K3 w - - 0 1")
            legacy_main.filename = str(Path(temp_dir) / "game.pgn")
            changed_squares = ("f3", "g4", "f2")
            changed_indices = [
                legacy_main.square_to_changed_index(chess.parse_square(square))
                for square in changed_squares
            ]
            square_scores = {
                legacy_main.square_to_changed_index(chess.parse_square(square)): 25.0
                for square in changed_squares
            }

            self.assertIsNone(
                legacy_main.process_move(changed_indices, square_scores)
            )
            self.assertEqual(
                legacy_main.board.piece_at(chess.parse_square("f3")),
                chess.Piece(chess.QUEEN, chess.WHITE),
            )

    def test_near_tied_square_strengths_do_not_record_a_move(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_main.board = chess.Board("4k3/8/8/8/8/5Q2/8/4K3 w - - 0 1")
            legacy_main.filename = str(Path(temp_dir) / "game.pgn")
            changed_squares = ("f3", "g4", "f2")
            changed_indices = [
                legacy_main.square_to_changed_index(chess.parse_square(square))
                for square in changed_squares
            ]
            square_scores = {
                legacy_main.square_to_changed_index(chess.parse_square("f3")): 25.0,
                legacy_main.square_to_changed_index(chess.parse_square("g4")): 24.0,
                legacy_main.square_to_changed_index(chess.parse_square("f2")): 23.0,
            }

            self.assertIsNone(
                legacy_main.process_move(changed_indices, square_scores)
            )

    def test_edge_destination_wins_when_its_change_is_stronger(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_main.board = chess.Board("4k3/8/8/8/8/5Q2/8/4K3 w - - 0 1")
            legacy_main.filename = str(Path(temp_dir) / "game.pgn")
            changed_squares = ("f3", "g4", "h5")
            changed_indices = [
                legacy_main.square_to_changed_index(chess.parse_square(square))
                for square in changed_squares
            ]
            square_scores = {
                legacy_main.square_to_changed_index(chess.parse_square("f3")): 35.0,
                legacy_main.square_to_changed_index(chess.parse_square("g4")): 14.0,
                legacy_main.square_to_changed_index(chess.parse_square("h5")): 33.0,
            }

            with patch.object(legacy_main, "update_pgn"):
                self.assertEqual(
                    legacy_main.process_move(changed_indices, square_scores),
                    "f3h5",
                )


if __name__ == "__main__":
    unittest.main()
