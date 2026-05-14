"""
Parking space occupancy detection.

Determines whether each parking space is occupied by a vehicle using
two complementary features computed from the ROI region:

1. Edge Density Ratio — empty spaces have uniform ground (few edges),
   vehicles introduce significant edge structure.
2. Intensity Variance — empty spaces have consistent gray values,
   vehicles add texture, shadows, and varied intensities.

These are combined into a weighted occupancy score and thresholded.
"""

import numpy as np
import cv2
from typing import Dict, List, Tuple


class ParkingDetector:
    """
    Occupancy classifier using combined edge density and variance features.

    The method is parameter-free in the sense that it requires no training
    data — only a threshold on the combined score, which can be tuned
    with the --occupancy-threshold CLI argument.
    """

    def __init__(
        self,
        method: str = "combined",
        edge_weight: float = 0.5,
        variance_weight: float = 0.5,
        threshold: float = 0.5,
    ):
        """
        Args:
            method: "edge_density", "intensity_variance", or "combined".
            edge_weight: Weight for edge density score (combined mode).
            variance_weight: Weight for variance score (combined mode).
            threshold: Classification threshold on [0, 1].
        """
        self.method = method
        self.edge_weight = edge_weight
        self.variance_weight = variance_weight
        self.threshold = threshold

    def detect(
        self,
        image: np.ndarray,
        rois: List[Dict],
        edge_map: np.ndarray = None,
        gray: np.ndarray = None,
    ) -> List[Dict]:
        """
        Detect occupancy for each parking space ROI.

        Args:
            image: Original BGR image (for ROI extraction only).
            rois: List of ROI dicts with "vertices", "label", "id".
            edge_map: Pre-computed edge map (e.g., Canny output). If None,
                      computed from gray.
            gray: Pre-computed grayscale image. If None, computed from image.

        Returns:
            List of result dicts:
            [{id, label, vertices, occupied, score, edge_density, variance}, ...]
        """
        if gray is None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if edge_map is None:
            edge_map = cv2.Canny(gray, 50, 150)

        results = []
        for roi in rois:
            # Extract ROI region
            mask = self._roi_mask(gray.shape, roi["vertices"])
            roi_gray = cv2.bitwise_and(gray, gray, mask=mask)
            roi_edges = cv2.bitwise_and(edge_map, edge_map, mask=mask)

            # Compute features on the valid ROI region
            region_mask = mask > 0
            if np.count_nonzero(region_mask) == 0:
                results.append({**roi, "occupied": False, "score": 0,
                                "edge_density": 0, "variance": 0})
                continue

            gray_values = roi_gray[region_mask]
            edge_values = roi_edges[region_mask]

            # Feature 1: Edge density
            edge_density = np.count_nonzero(edge_values) / len(edge_values)

            # Feature 2: Intensity variance (normalized to [0, ~1])
            variance = np.var(gray_values.astype(np.float64)) / (255.0 ** 2)

            # Normalized edge density: typical range 0.02 (empty) to 0.30 (full)
            edge_score = np.clip(edge_density / 0.25, 0, 1)

            # Normalized variance: typical range 0.002 (empty) to 0.08 (full)
            var_score = np.clip(variance / 0.06, 0, 1)

            if self.method == "edge_density":
                score = edge_score
            elif self.method == "intensity_variance":
                score = var_score
            else:  # combined
                score = self.edge_weight * edge_score + self.variance_weight * var_score

            occupied = score >= self.threshold

            results.append({
                **roi,
                "occupied": occupied,
                "score": float(score),
                "confidence": float(score),
                "edge_density": float(edge_density),
                "variance": float(variance),
            })

        return results

    @staticmethod
    def _roi_mask(shape: Tuple[int, int], vertices: List[List[int]]) -> np.ndarray:
        """Create a binary mask for an ROI polygon."""
        mask = np.zeros(shape, dtype=np.uint8)
        pts = np.array(vertices, np.int32)
        cv2.fillPoly(mask, [pts], 255)
        return mask

    def auto_threshold(
        self,
        results: List[Dict],
    ) -> float:
        """
        Suggest an optimal threshold from the score distribution using
        Otsu-like between-class variance maximization on the scores.

        This is useful for determining a good default threshold when
        working with a new set of images.
        """
        scores = np.array([r["score"] for r in results])
        if len(scores) < 2:
            return 0.5

        best_t = 0.5
        best_var = 0
        for t in np.linspace(0.1, 0.9, 81):
            w0 = np.mean(scores < t)
            w1 = 1 - w0
            if w0 == 0 or w1 == 0:
                continue
            mu0 = np.mean(scores[scores < t]) if np.any(scores < t) else 0
            mu1 = np.mean(scores[scores >= t]) if np.any(scores >= t) else 0
            var = w0 * w1 * (mu0 - mu1) ** 2
            if var > best_var:
                best_var = var
                best_t = t
        return best_t
