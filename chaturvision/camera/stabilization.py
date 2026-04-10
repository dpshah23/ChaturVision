from __future__ import annotations

import cv2
import numpy as np


class FrameStabilizer:
    def __init__(self, alpha: float = 0.2) -> None:
        self.alpha = alpha
        self.accumulator = None

    def update(self, frame: np.ndarray) -> np.ndarray:
        if self.accumulator is None:
            self.accumulator = frame.astype(np.float32)
        else:
            cv2.accumulateWeighted(frame, self.accumulator, self.alpha)
        return cv2.convertScaleAbs(self.accumulator)
