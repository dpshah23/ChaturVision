from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOARD_SIZE = 800
DEFAULT_SQUARES = 8
DEFAULT_HISTORY_LENGTH = 5
DEFAULT_THRESHOLD = 0.10
DEFAULT_STOCKFISH_PATH = PROJECT_ROOT / "Vision Board Anlaysis" / "stockfish" / "stockfish-windows-x86-64-avx2.exe"
DEFAULT_EXPORT_DIR = PROJECT_ROOT / "exports"
