from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from chaturvision.utils.geometry import order_points


@dataclass(slots=True)
class BoardDetectionResult:
    corners: np.ndarray | None
    confidence: float


class BoardDetector:
    def detect(self, frame: np.ndarray) -> BoardDetectionResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_area = 0.0

        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            area = cv2.contourArea(approx)
            if len(approx) == 4 and area > best_area:
                best = approx.reshape(4, 2)
                best_area = float(area)

        if best is None:
            return BoardDetectionResult(None, 0.0)

        ordered = order_points(best)
        confidence = min(1.0, best_area / float(frame.shape[0] * frame.shape[1]))
        return BoardDetectionResult(ordered, confidence)
