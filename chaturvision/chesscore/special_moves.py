from __future__ import annotations

import chess


def is_castling_like_move(move: chess.Move) -> bool:
    return abs(chess.square_file(move.from_square) - chess.square_file(move.to_square)) == 2


def infer_promotion(move: chess.Move, board: chess.Board) -> chess.Move:
    if move.promotion is not None:
        return move
    piece = board.piece_at(move.from_square)
    if piece and piece.piece_type == chess.PAWN:
        rank = chess.square_rank(move.to_square)
        if rank in {0, 7}:
            return chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)
    return move
