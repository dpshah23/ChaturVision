from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class RollingBuffer:
    maxlen: int
    values: deque = field(init=False)

    def __post_init__(self) -> None:
        self.values = deque(maxlen=self.maxlen)

    def append(self, item) -> None:
        self.values.append(item)

    def __len__(self) -> int:
        return len(self.values)

    def items(self):
        return list(self.values)
