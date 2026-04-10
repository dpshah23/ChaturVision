from dataclasses import dataclass
from pathlib import Path

from .constants import DEFAULT_BOARD_SIZE, DEFAULT_HISTORY_LENGTH, DEFAULT_STOCKFISH_PATH


@dataclass(slots=True)
class PipelineSettings:
    board_size: int = DEFAULT_BOARD_SIZE
    history_length: int = DEFAULT_HISTORY_LENGTH
    move_threshold: float = 0.45
    board_lock_confidence: float = 0.20
    max_motion_ratio: float = 0.22
    max_changed_squares: int = 6
    camera_index: int = 0
    stockfish_path: Path = DEFAULT_STOCKFISH_PATH
    stockfish_depth: int = 14
    auto_promote_to_queen: bool = True
    use_manual_calibration: bool = False
