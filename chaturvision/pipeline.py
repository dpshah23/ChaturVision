from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

from chaturvision.chesscore.move_validator import MoveValidator
from chaturvision.chesscore.special_moves import infer_promotion
from chaturvision.chesscore.state_manager import GameStateManager
from chaturvision.config.settings import PipelineSettings
from chaturvision.engine.stockfish_engine import StockfishEngine
from chaturvision.utils.image_ops import preprocess_frame
from chaturvision.vision.board_detector import BoardDetector
from chaturvision.vision.change_detector import ChangeDetector
from chaturvision.vision.homography import HomographyTransformer
from chaturvision.vision.occlusion_filter import OcclusionFilter
from chaturvision.vision.square_features import SquareFeatureExtractor


@dataclass
class PipelineResult:
    move: str | None = None
    confidence: float = 0.0
    evaluation: dict | None = None
    pgn_text: str | None = None


class ChaturVisionPipeline:
    def __init__(self, settings: PipelineSettings) -> None:
        self.settings = settings
        self.board_detector = BoardDetector()
        self.homography = HomographyTransformer(settings.board_size)
        self.extractor = SquareFeatureExtractor(settings.board_size)
        self.change_detector = ChangeDetector(settings.move_threshold)
        self.occlusion_filter = OcclusionFilter()
        self.validator = MoveValidator(settings.auto_promote_to_queen)
        self.state = GameStateManager()
        self.engine = StockfishEngine(settings.stockfish_path, settings.stockfish_depth)
        self._baseline_features = None
        self._previous_warped = None
        self._locked_corners = None
        self._stable_frame_count = 0

    def process_frame(self, frame) -> PipelineResult:
        frame = preprocess_frame(frame)
        detection = self.board_detector.detect(frame)

        if self._locked_corners is None:
            if detection.corners is None or detection.confidence < self.settings.board_lock_confidence:
                return PipelineResult()
            self._locked_corners = detection.corners
            self.homography.fit(self._locked_corners)
        elif detection.corners is not None and detection.confidence >= self.settings.board_lock_confidence:
            # Keep homography stable by only accepting small geometric drift.
            drift = float(np.linalg.norm(detection.corners - self._locked_corners) / 4.0)
            if drift < 18.0:
                self._locked_corners = detection.corners
                self.homography.fit(self._locked_corners)

        if self._locked_corners is None:
            return PipelineResult()

        warped = self.homography.warp(frame)

        if self._previous_warped is not None:
            motion_ratio = self.occlusion_filter.motion_ratio(self._previous_warped, warped)
            self._previous_warped = warped
            if motion_ratio > self.settings.max_motion_ratio:
                self._stable_frame_count = 0
                return PipelineResult(confidence=0.0)
            if motion_ratio > self.settings.stable_motion_threshold:
                self._stable_frame_count = 0
                return PipelineResult(confidence=detection.confidence)
        else:
            self._previous_warped = warped
            self._stable_frame_count = 0

        self._stable_frame_count += 1
        if self._stable_frame_count < self.settings.history_length:
            return PipelineResult(confidence=detection.confidence)

        features = self.extractor.extract(warped)
        if self._baseline_features is None:
            self._baseline_features = features
            return PipelineResult(confidence=detection.confidence)

        change_map = self.change_detector.compare_feature_sets(self._baseline_features, features)

        if (
            not change_map.changed_indices
            or len(change_map.changed_indices) > self.settings.max_changed_squares
            or change_map.confidence < self.settings.move_threshold
        ):
            return PipelineResult(confidence=change_map.confidence)

        candidate_move = self._reconstruct_move(change_map.changed_indices)
        if candidate_move is None:
            return PipelineResult(confidence=change_map.confidence)

        candidate_move = infer_promotion(candidate_move, self.state.board)
        validation = self.validator.validate(self.state.board, candidate_move)
        if not validation.valid or validation.move is None:
            return PipelineResult(confidence=change_map.confidence)

        self.state.apply(validation.move)
        self._baseline_features = features
        evaluation = self.engine.evaluate(self.state.board)
        result = {
            "type": evaluation.type,
            "value": evaluation.value,
            "best_move": evaluation.best_move,
        }
        return PipelineResult(
            move=validation.move.uci(),
            confidence=change_map.confidence,
            evaluation=result,
            pgn_text=self.state.pgn(),
        )

    def _reconstruct_move(self, changed_indices: list[int]) -> chess.Move | None:
        board = self.state.board
        changed_set = {self._grid_index_to_square(index) for index in changed_indices}

        matching_moves = []
        for move in board.legal_moves:
            next_board = board.copy(stack=False)
            next_board.push(move)
            expected_changes = {
                square
                for square in chess.SQUARES
                if board.piece_at(square) != next_board.piece_at(square)
            }
            if expected_changes == changed_set:
                matching_moves.append(move)

        if len(matching_moves) == 1:
            return matching_moves[0]
        if matching_moves and all(
            move.from_square == matching_moves[0].from_square
            and move.to_square == matching_moves[0].to_square
            for move in matching_moves
        ):
            candidate = infer_promotion(matching_moves[0], board)
            if candidate.promotion is None or self.settings.auto_promote_to_queen:
                return candidate
        return None

    @staticmethod
    def _grid_index_to_square(index: int) -> int:
        # Grid is scanned top-to-bottom, left-to-right, while python-chess squares start at a1.
        row = index // 8
        col = index % 8
        file_index = col
        rank_index = 7 - row
        return chess.square(file_index, rank_index)
