from __future__ import annotations

import cv2
import numpy as np


class OcclusionFilter:
    def __init__(self, minimum_area: int = 800) -> None:
        self.minimum_area = minimum_area

    def detect(self, previous: np.ndarray, current: np.ndarray) -> np.ndarray:
        diff = cv2.absdiff(previous, current)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 28, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return mask

    def motion_ratio(self, previous: np.ndarray, current: np.ndarray) -> float:
        mask = self.detect(previous, current)
        changed = float(np.count_nonzero(mask))
        total = float(mask.size) if mask.size else 1.0
        return changed / total
