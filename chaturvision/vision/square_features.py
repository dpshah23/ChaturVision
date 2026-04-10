from __future__ import annotations

import cv2
import numpy as np

from chaturvision.utils.image_ops import SquareFeature, safe_ssim
from chaturvision.vision.grid_mapper import GridMapper


class SquareFeatureExtractor:
    def __init__(self, board_size: int = 800) -> None:
        self.grid = GridMapper(board_size)

    def extract(self, warped_board: np.ndarray) -> list[SquareFeature]:
        features: list[SquareFeature] = []
        for cell in self.grid.all_cells():
            square = warped_board[cell.y1:cell.y2, cell.x1:cell.x2]
            gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(square, cv2.COLOR_BGR2HSV)
            mean_bgr = np.array(cv2.mean(square)[:3], dtype=np.float32)
            mean_hsv = np.array(cv2.mean(hsv)[:3], dtype=np.float32)

            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            hist = cv2.normalize(hist, hist).flatten().astype(np.float32)

            edges = cv2.Canny(gray, 50, 150)
            edge_density = float(np.count_nonzero(edges)) / float(edges.size)
            laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            features.append(
                SquareFeature(
                    mean_bgr=mean_bgr,
                    mean_hsv=mean_hsv,
                    color_hist=hist,
                    edge_density=edge_density,
                    laplacian_var=laplacian_var,
                    gray=gray,
                )
            )
        return features

    @staticmethod
    def compare(previous: SquareFeature, current: SquareFeature) -> float:
        color_delta = float(np.linalg.norm(previous.mean_bgr - current.mean_bgr)) / 255.0
        hist_delta = float(
            cv2.compareHist(previous.color_hist.reshape(-1, 1), current.color_hist.reshape(-1, 1), cv2.HISTCMP_BHATTACHARYYA)
        )
        ssim_delta = 1.0 - safe_ssim(previous.gray, current.gray)
        edge_delta = abs(previous.edge_density - current.edge_density)
        texture_delta = abs(previous.laplacian_var - current.laplacian_var) / 1000.0

        return (
            0.25 * color_delta
            + 0.35 * hist_delta
            + 0.25 * ssim_delta
            + 0.10 * edge_delta
            + 0.05 * texture_delta
        )
