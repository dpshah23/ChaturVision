from __future__ import annotations

import cv2
import numpy as np

from chaturvision.utils.geometry import order_points


class HomographyTransformer:
    def __init__(self, board_size: int = 800) -> None:
        self.board_size = board_size
        self.matrix = None

    def fit(self, corners: np.ndarray) -> np.ndarray:
        src = order_points(corners).astype(np.float32)
        dst = np.array(
            [[0, 0], [self.board_size - 1, 0], [self.board_size - 1, self.board_size - 1], [0, self.board_size - 1]],
            dtype=np.float32,
        )
        self.matrix = cv2.getPerspectiveTransform(src, dst)
        return self.matrix

    def warp(self, frame: np.ndarray) -> np.ndarray:
        if self.matrix is None:
            raise RuntimeError("Homography matrix is not initialized")
        return cv2.warpPerspective(frame, self.matrix, (self.board_size, self.board_size))
