from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import chess


@dataclass(slots=True)
class EvaluationResult:
    type: str
    value: int
    best_move: str | None


class StockfishEngine:
    def __init__(self, executable: str | os.PathLike[str], depth: int = 14) -> None:
        self.executable = str(Path(executable))
        self.depth = depth

    def evaluate(self, board: chess.Board) -> EvaluationResult:
        if not Path(self.executable).exists():
            return EvaluationResult(type="cp", value=0, best_move=None)

        commands = ["uci", f"position fen {board.fen()}", f"go depth {self.depth}"]
        try:
            process = subprocess.Popen(
                [self.executable],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except OSError:
            return EvaluationResult(type="cp", value=0, best_move=None)

        assert process.stdin is not None
        assert process.stdout is not None

        try:
            for command in commands:
                process.stdin.write(command + "\n")
            process.stdin.flush()

            best_move = None
            eval_type = "cp"
            eval_value = 0
            deadline = time.time() + 20
            while time.time() < deadline:
                line = process.stdout.readline().strip()
                if not line:
                    continue
                if line.startswith("info") and " score " in line:
                    parts = line.split()
                    if "cp" in parts:
                        eval_type = "cp"
                        eval_value = int(parts[parts.index("cp") + 1])
                    elif "mate" in parts:
                        eval_type = "mate"
                        eval_value = int(parts[parts.index("mate") + 1])
                if line.startswith("bestmove"):
                    tokens = line.split()
                    if len(tokens) > 1:
                        best_move = tokens[1]
                    return EvaluationResult(type=eval_type, value=eval_value, best_move=best_move)
        finally:
            try:
                process.stdin.write("quit\n")
                process.stdin.flush()
            except Exception:
                pass
            process.terminate()

        return EvaluationResult(type="cp", value=0, best_move=None)
