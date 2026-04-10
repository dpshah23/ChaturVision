from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class GridCell:
    index: int
    row: int
    col: int
    x1: int
    y1: int
    x2: int
    y2: int


class GridMapper:
    def __init__(self, board_size: int = 800) -> None:
        self.board_size = board_size
        self.square_size = board_size // 8

    def cell(self, index: int) -> GridCell:
        row = index // 8
        col = index % 8
        x1 = col * self.square_size
        y1 = row * self.square_size
        return GridCell(index, row, col, x1, y1, x1 + self.square_size, y1 + self.square_size)

    def all_cells(self) -> list[GridCell]:
        return [self.cell(index) for index in range(64)]
