from __future__ import annotations


def find_critical_positions(evaluations: list[int], swing_threshold: int = 120) -> list[int]:
    critical = []
    for index in range(1, len(evaluations)):
        if abs(evaluations[index] - evaluations[index - 1]) >= swing_threshold:
            critical.append(index)
    return critical
