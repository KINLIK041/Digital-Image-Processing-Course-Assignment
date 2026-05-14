"""
License plate region extraction and enhancement.

For occupied parking spaces, this module:
1. Extracts candidate license plate regions using morphological gradients,
   connected component analysis, and aspect ratio filtering.
2. Enhances each candidate via CLAHE, bilateral filtering, unsharp masking,
   top-hat transform, and adaptive thresholding to make plate characters
   more readable.

Chinese license plates typically have an aspect ratio of ~2:1 to ~5:1.
"""

import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional
from src.morphological import morphological_gradient, top_hat, create_structuring_element
from src.segmentation import connected_component_analysis


class LicensePlateEnhancer:
    """Extracts and enhances license plate regions from vehicle ROIs."""

    def __init__(
        self,
        plate_aspect_min: float = 2.0,
        plate_aspect_max: float = 5.5,
        min_plate_area: int = 200,
        max_plate_area: int = 8000,
    ):
        self.plate_aspect_min = plate_aspect_min
        self.plate_aspect_max = plate_aspect_max
        self.min_plate_area = min_plate_area
        self.max_plate_area = max_plate_area

    def extract_candidates(
        self,
        image: np.ndarray,
        roi: Dict,
    ) -> List[Dict]:
        """
        Extract candidate license plate regions from a vehicle ROI.

        Strategy:
        1. Extract vehicle region from the image
        2. Apply morphological gradient to highlight rectangular edges
        3. Binary threshold + closing to merge fragmented regions
        4. Find connected components matching plate aspect ratio
        5. Score and return top candidates

        Args:
            image: Full BGR image.
            roi: Parking space ROI dict with "vertices".

        Returns:
            List of candidate dicts:
            [{bbox, crop, score, vertices}, ...]
        """
        vertices = np.array(roi["vertices"], np.int32)
        x_min = max(0, vertices[:, 0].min())
        x_max = min(image.shape[1], vertices[:, 0].max())
        y_min = max(0, vertices[:, 1].min())
        y_max = min(image.shape[0], vertices[:, 1].max())

        vehicle_roi = image[y_min:y_max, x_min:x_max]
        if vehicle_roi.size == 0:
            return []

        gray = cv2.cvtColor(vehicle_roi, cv2.COLOR_BGR2GRAY)

        # Step 1: Morphological gradient to highlight edges
        se = create_structuring_element("rect", 3)
        grad = morphological_gradient(gray, se)

        # Step 2: Binary threshold (Otsu) on gradient
        _, binary = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Step 3: Close small gaps in plate rectangle edges
        se_close = create_structuring_element("rect", 5)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                                  se_close.astype(np.uint8) * 255)

        # Step 4: Find connected components
        _, num_components, stats = connected_component_analysis(binary)

        # Step 5: Filter by plate-like geometry
        candidates = []
        for comp in stats:
            y0, x0, y1, x1 = comp["bbox"]
            h = y1 - y0
            w = x1 - x0
            area = comp["area"]

            if area < self.min_plate_area or area > self.max_plate_area:
                continue
            if w == 0:
                continue

            aspect_ratio = w / h if w > h else h / w

            if aspect_ratio < self.plate_aspect_min or aspect_ratio > self.plate_aspect_max:
                continue

            # Score: higher for components with more rectangular shape
            rectangularity = area / (w * h) if w * h > 0 else 0
            ideal_ar = 3.5  # Typical plate aspect ratio
            ar_score = 1.0 - min(abs(aspect_ratio - ideal_ar) / ideal_ar, 1.0)
            score = 0.5 * rectangularity + 0.5 * ar_score

            crop = vehicle_roi[y0:y1, x0:x1].copy()

            candidates.append({
                "bbox": (x_min + x0, y_min + y0, x_min + x1, y_min + y1),
                "roi_bbox": (x0, y0, x1, y1),
                "crop": crop,
                "score": score,
                "area": area,
                "aspect_ratio": aspect_ratio,
            })

        # Sort by score descending
        candidates.sort(key=lambda c: c["score"], reverse=True)
        return candidates[:3]  # Top 3 candidates

    def enhance_plate(self, plate_crop: np.ndarray) -> np.ndarray:
        """
        Enhance a license plate crop for better readability.

        Pipeline:
        1. Convert to grayscale
        2. Apply CLAHE — improves local contrast of characters
        3. Bilateral filter — denoises while preserving character edges
        4. Unsharp masking — sharpens character boundaries
        5. Top-hat transform — enhances small bright features
        6. Adaptive threshold — binarizes for clear character display

        Args:
            plate_crop: BGR or grayscale plate region.

        Returns:
            Enhanced grayscale or binary image.
        """
        if plate_crop.size == 0:
            return plate_crop

        if plate_crop.ndim == 3:
            gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_crop.copy()

        # Step 1: CLAHE for local contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)

        # Step 2: Bilateral filter — edge-preserving denoising
        enhanced = cv2.bilateralFilter(enhanced, 5, 50, 50)

        # Step 3: Unsharp masking
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 1.0)
        enhanced = cv2.addWeighted(enhanced, 1.8, blurred, -0.8, 0)

        # Step 4: Top-hat for character emphasis
        se = create_structuring_element("rect", 7)
        tophat = top_hat(enhanced, se)
        enhanced = cv2.addWeighted(enhanced, 1.0, tophat, 0.3, 0)

        # Clip to valid range
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)

        return enhanced

    def enhance_binary(self, plate_crop: np.ndarray) -> np.ndarray:
        """
        Produce a binarized plate image with clear characters.

        Uses adaptive thresholding after the enhancement pipeline.
        """
        enhanced = self.enhance_plate(plate_crop)
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 3
        )
        return binary

    def process_vehicle(
        self,
        image: np.ndarray,
        roi: Dict,
    ) -> List[Dict]:
        """
        Full processing for one occupied vehicle:
        extract plate candidates and enhance each.

        Returns:
            List of result dicts with 'candidate', 'crop', 'enhanced',
            'binary', 'score', 'label'.
        """
        candidates = self.extract_candidates(image, roi)

        results = []
        for i, cand in enumerate(candidates):
            enhanced = self.enhance_plate(cand["crop"])
            binary = self.enhance_binary(cand["crop"])
            results.append({
                **cand,
                "enhanced": enhanced,
                "binary": binary,
                "label": f"Plate_{roi.get('label', '?')}_{i}",
            })

        return results
