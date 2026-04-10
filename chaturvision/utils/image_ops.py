from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    normalized = cv2.merge((l, a, b))
    return cv2.cvtColor(normalized, cv2.COLOR_LAB2BGR)


def safe_ssim(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity  # type: ignore

        return float(structural_similarity(gray_a, gray_b))
    except Exception:
        a = gray_a.astype(np.float32)
        b = gray_b.astype(np.float32)
        mu_a = a.mean()
        mu_b = b.mean()
        sigma_a = a.var()
        sigma_b = b.var()
        covariance = ((a - mu_a) * (b - mu_b)).mean()
        c1 = 6.5025
        c2 = 58.5225
        numerator = (2 * mu_a * mu_b + c1) * (2 * covariance + c2)
        denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a + sigma_b + c2)
        return float(numerator / denominator) if denominator else 1.0


@dataclass(slots=True)
class SquareFeature:
    mean_bgr: np.ndarray
    mean_hsv: np.ndarray
    color_hist: np.ndarray
    edge_density: float
    laplacian_var: float
    gray: np.ndarray
