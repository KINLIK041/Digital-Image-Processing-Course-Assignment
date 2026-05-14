"""
Full processing pipeline orchestrator.

Wires together all modules: preprocessing → edge detection → segmentation
→ morphological processing → frequency domain → parking occupancy detection
→ license plate enhancement → visualization.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

from src.preprocessing import apply_preprocessing, to_grayscale
from src.edge_detection import apply_edge_detection
from src.segmentation import apply_segmentation
from src.morphological import apply_morphology
from src.frequency_domain import apply_frequency_method, compute_spectrum
from src.parking_detector import ParkingDetector
from src.license_plate import LicensePlateEnhancer
from src.visualization import ResultVisualizer


class ProcessingPipeline:
    """
    Orchestrates the complete image processing pipeline.

    Each stage produces intermediate results that are both saved to disk
    and made available to downstream stages. The pipeline is configurable
    — you can choose which methods to use at each stage.
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: Dictionary with the following keys:
                - preprocessing: List of method names
                - edge_methods: List of edge detection methods
                - segmentation: List of segmentation methods
                - morphology: List of morphological operations
                - frequency: List of frequency domain methods
                - occupancy_method: "edge_density", "intensity_variance", or "combined"
                - occupancy_threshold: Classification threshold [0, 1]
                - output_dir: Output directory path
        """
        self.config = config
        self.output_dir = config.get("output_dir", "data/outputs")

        self.detector = ParkingDetector(
            method=config.get("occupancy_method", "combined"),
            threshold=config.get("occupancy_threshold", 0.35),
        )
        self.auto_threshold = config.get("auto_threshold", False)
        self.plate_enhancer = LicensePlateEnhancer()
        self.visualizer = ResultVisualizer(self.output_dir)

    def run(
        self,
        image_path: str,
        rois: Optional[List[Dict]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Execute the full processing pipeline.

        Args:
            image_path: Path to input image.
            rois: Parking space ROI definitions (optional).

        Returns:
            Dictionary mapping stage names to result images.
        """
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        image_name = Path(image_path).stem
        results = {"original": img.copy()}

        # Stage 1: Preprocessing
        results.update(self._stage_preprocessing(img, image_name))

        # Get the primary grayscale image for downstream stages
        gray = to_grayscale(img)

        # Stage 2: Edge Detection
        results.update(self._stage_edge_detection(gray, image_name))

        # Stage 3: Segmentation
        results.update(self._stage_segmentation(gray, image_name))

        # Stage 4: Morphological Processing
        # Use a binary image as base (prefer Otsu result)
        binary_base = results.get("segment_otsu", self._otsu_fallback(gray))
        results.update(self._stage_morphology(binary_base, image_name))

        # Stage 5: Frequency Domain Processing
        if self.config.get("frequency", []):
            # Use edge-enhanced or grayscale image as frequency input
            freq_input = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            results.update(self._stage_frequency(freq_input, image_name))

        # Stage 6: Parking Occupancy Detection
        if rois:
            # Use Canny edges for occupancy detection
            edge_map = results.get(
                "edge_canny",
                apply_edge_detection(gray, "canny")
            )
            detection_results = self.detector.detect(img, rois, edge_map, gray)

            # Auto-threshold: find optimal threshold from score distribution
            if self.auto_threshold:
                optimal = self.detector.auto_threshold(detection_results)
                print(f"  Auto-threshold: suggested {optimal:.2f} "
                      f"(was {self.detector.threshold:.2f})")
                self.detector.threshold = optimal
                detection_results = self.detector.detect(img, rois, edge_map, gray)

            # Print detection summary
            occupied_count = sum(1 for r in detection_results if r.get("occupied"))
            print(f"  Parking detection: {occupied_count}/{len(detection_results)} "
                  f"spaces occupied (threshold={self.detector.threshold:.2f})")

            # Create annotated image
            annotated = self.visualizer.annotate_parking_spaces(img, detection_results)
            results["parking_detection"] = annotated
            self.visualizer.save_intermediate(annotated, "parking_detection", image_name)

            # Stage 7: License Plate Enhancement
            plate_results = self._stage_plate_enhancement(
                img, detection_results, image_name
            )
            if plate_results:
                results["license_plate"] = plate_results[0].get("enhanced")
        else:
            detection_results = []

        # Stage 8: Comprehensive report figure
        self._create_report_figures(results, detection_results, image_name, image_path)

        return results

    def _stage_preprocessing(self, img: np.ndarray, image_name: str) -> Dict:
        """Run all configured preprocessing methods."""
        results = {}
        for method in self.config.get("preprocessing", []):
            try:
                processed = apply_preprocessing(img, method)
                results[f"preprocess_{method}"] = processed
                self.visualizer.save_intermediate(
                    processed, f"preprocess_{method}", image_name
                )
            except Exception as e:
                print(f"  [WARN] Preprocessing '{method}' failed: {e}")
        return results

    def _stage_edge_detection(self, gray: np.ndarray, image_name: str) -> Dict:
        """Run all configured edge detection methods."""
        results = {}
        for method in self.config.get("edge_methods", []):
            try:
                edges = apply_edge_detection(gray, method)
                results[f"edge_{method}"] = edges
                self.visualizer.save_intermediate(edges, f"edge_{method}", image_name)
            except Exception as e:
                print(f"  [WARN] Edge detection '{method}' failed: {e}")
        return results

    def _stage_segmentation(self, gray: np.ndarray, image_name: str) -> Dict:
        """Run all configured segmentation methods."""
        results = {}
        for method in self.config.get("segmentation", []):
            try:
                seg = apply_segmentation(gray, method)
                results[f"segment_{method}"] = seg
                self.visualizer.save_intermediate(seg, f"segment_{method}", image_name)
            except Exception as e:
                print(f"  [WARN] Segmentation '{method}' failed: {e}")
        return results

    def _stage_morphology(self, binary: np.ndarray, image_name: str) -> Dict:
        """Run all configured morphological operations."""
        results = {}
        current = binary.copy()
        for op_name in self.config.get("morphology", []):
            try:
                current = apply_morphology(current, op_name)
                results[f"morph_{op_name}"] = current
                self.visualizer.save_intermediate(current, f"morph_{op_name}", image_name)
            except Exception as e:
                print(f"  [WARN] Morphology '{op_name}' failed: {e}")
        return results

    def _stage_frequency(self, gray: np.ndarray, image_name: str) -> Dict:
        """Run all configured frequency domain methods."""
        results = {}
        for method in self.config.get("frequency", []):
            try:
                filtered = apply_frequency_method(gray, method)
                results[f"freq_{method}"] = filtered
                self.visualizer.save_intermediate(filtered, f"freq_{method}", image_name)
            except Exception as e:
                print(f"  [WARN] Frequency '{method}' failed: {e}")

        # Also save spectrum
        spectrum = compute_spectrum(gray)
        # Normalize spectrum for display
        spectrum_disp = (spectrum / spectrum.max() * 255).astype(np.uint8)
        results["freq_spectrum"] = spectrum_disp
        self.visualizer.save_intermediate(spectrum_disp, "freq_spectrum", image_name)

        return results

    def _stage_plate_enhancement(
        self,
        img: np.ndarray,
        detection_results: List[Dict],
        image_name: str,
    ) -> List[Dict]:
        """Extract and enhance license plates for occupied spaces."""
        all_plate_results = []
        occupied = [r for r in detection_results if r.get("occupied")]

        for vehicle in occupied:
            plate_results = self.plate_enhancer.process_vehicle(img, vehicle)
            for i, pr in enumerate(plate_results):
                if pr.get("enhanced") is not None:
                    self.visualizer.save_intermediate(
                        pr["enhanced"],
                        f"plate_{vehicle['label']}_{i}",
                        image_name,
                    )
                if pr.get("binary") is not None:
                    self.visualizer.save_intermediate(
                        pr["binary"],
                        f"plate_{vehicle['label']}_{i}_binary",
                        image_name,
                    )
            all_plate_results.extend(plate_results)

        return all_plate_results

    def _create_report_figures(
        self,
        results: Dict,
        detection_results: List[Dict],
        image_name: str,
        image_path: str,
    ):
        """Create comprehensive figures for the report."""
        out_dir = f"{self.output_dir}/{image_name}"

        # Full stage plot
        self.visualizer.create_stage_plot(
            results,
            f"{out_dir}/all_stages.png",
            title=f"Pipeline Stages — {image_name}",
        )

        # Final report figure
        self.visualizer.create_final_report_figure(
            results,
            detection_results,
            None,  # plate results are in results
            f"{out_dir}/final_report.png",
            image_path,
        )

        # Edge comparison if multiple edge methods used
        edge_results = {k: v for k, v in results.items() if k.startswith("edge_")}
        if len(edge_results) > 1:
            original_gray = results.get("preprocess_grayscale")
            if original_gray is None:
                original_gray = results.get("original")
                if original_gray is not None and original_gray.ndim == 3:
                    original_gray = cv2.cvtColor(original_gray, cv2.COLOR_BGR2GRAY)

            if original_gray is not None:
                self.visualizer.create_edge_comparison_figure(
                    original_gray, edge_results,
                    f"{out_dir}/edge_comparison.png",
                )

        # Frequency comparison if multiple freq methods used
        freq_results = {k: v for k, v in results.items()
                       if k.startswith("freq_") and k != "freq_spectrum"}
        if len(freq_results) > 1:
            spectrums = {}
            for k in freq_results:
                spectrums[k] = results.get("freq_spectrum",
                               compute_spectrum(freq_results[k]))
            self.visualizer.create_frequency_comparison_figure(
                freq_results, freq_results,
                spectrums,
                f"{out_dir}/frequency_comparison.png",
            )

    @staticmethod
    def _otsu_fallback(gray: np.ndarray) -> np.ndarray:
        """Fallback Otsu binarization."""
        from src.segmentation import otsu_threshold
        binary, _ = otsu_threshold(gray)
        return binary
