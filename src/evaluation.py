"""
Evaluation module — parameter sweeps, method comparison, failure case analysis.

Generates comparison figures and metrics needed for the project report:
- Edge detection method comparison (Sobel vs Prewitt vs Roberts vs Canny)
- Segmentation method comparison (Otsu vs fixed vs adaptive threshold)
- Frequency domain filter comparison (ideal vs Butterworth vs Gaussian)
- Parameter sweeps (Canny thresholds, cutoff frequencies, SE sizes)
- Failure case identification and documentation
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Callable

from src.edge_detection import apply_edge_detection, sobel_edge
from src.segmentation import apply_segmentation, otsu_threshold
from src.frequency_domain import apply_frequency_method, compute_spectrum
from src.visualization import ResultVisualizer
from src.preprocessing import to_grayscale


class Evaluator:
    """Systematic evaluation and comparison of image processing methods."""

    def __init__(self):
        self.visualizer = ResultVisualizer()

    # ------------------------------------------------------------------
    # Edge Detection Comparison
    # ------------------------------------------------------------------

    def compare_edge_methods(self, gray: np.ndarray, output_dir: str):
        """Compare all four edge detection methods side-by-side."""
        methods = ["sobel", "prewitt", "roberts", "canny"]
        results = {}
        for method in methods:
            results[method] = apply_edge_detection(gray, method)

        self.visualizer.create_edge_comparison_figure(
            gray, results,
            f"{output_dir}/edge_comparison.png",
        )

        # Quantitative metrics
        metrics = {}
        for name, edge_img in results.items():
            edge_pixels = np.count_nonzero(edge_img > 30)
            total = edge_img.size
            metrics[name] = {
                "edge_density": edge_pixels / total,
                "mean_intensity": float(np.mean(edge_img)),
                "max_intensity": float(np.max(edge_img)),
            }

        # Connectivity analysis
        for name, edge_img in results.items():
            binary = (edge_img > 30).astype(np.uint8) * 255
            num_labels, _ = cv2.connectedComponents(binary, connectivity=8)
            # Find connected components with > 20px (significant edges vs noise)
            significant = 0
            noise_pixels = 0
            for label in range(1, num_labels):
                component = (cv2.connectedComponents(
                    binary, connectivity=8)[1] == label)
                if np.count_nonzero(component) > 20:
                    significant += 1
                else:
                    noise_pixels += np.count_nonzero(component)
            metrics[name]["significant_edges"] = significant
            metrics[name]["noise_ratio"] = noise_pixels / max(1, total)

        # Save metrics as text
        metrics_path = f"{output_dir}/edge_metrics.txt"
        Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, 'w') as f:
            f.write("Edge Detection Method Comparison Metrics\n")
            f.write("=" * 50 + "\n")
            for name, m in metrics.items():
                f.write(f"\n{name.upper()}:\n")
                for k, v in m.items():
                    f.write(f"  {k}: {v:.4f}\n")

        print(f"  Edge comparison saved to {output_dir}/")
        return metrics

    # ------------------------------------------------------------------
    # Segmentation Comparison
    # ------------------------------------------------------------------

    def compare_segmentation_methods(self, gray: np.ndarray, output_dir: str):
        """Compare thresholding methods."""
        methods = {
            "fixed_80": lambda: apply_segmentation(gray, "fixed", thresh=80),
            "fixed_127": lambda: apply_segmentation(gray, "fixed", thresh=127),
            "otsu": lambda: otsu_threshold(gray)[0],
            "adaptive": lambda: apply_segmentation(gray, "adaptive"),
        }

        results = {}
        for name, fn in methods.items():
            results[name] = fn()

        self.visualizer.create_comparison_figure(
            results,
            f"{output_dir}/segmentation_comparison.png",
            title="Segmentation Method Comparison",
            cols=4,
        )
        print(f"  Segmentation comparison saved to {output_dir}/")

    # ------------------------------------------------------------------
    # Frequency Domain Comparison
    # ------------------------------------------------------------------

    def compare_frequency_methods(self, gray: np.ndarray, output_dir: str):
        """Compare different frequency domain filters."""
        # Low-pass filter comparison
        lp_methods = {
            "ideal_lp_c50": lambda: apply_frequency_method(gray, "ideal_lp", cutoff=50),
            "butterworth_lp_c50": lambda: apply_frequency_method(gray, "butterworth_lp", cutoff=50),
            "gaussian_lp_c50": lambda: apply_frequency_method(gray, "gaussian_lp", cutoff=50),
        }

        results = {}
        spectrums = {}
        for name, fn in lp_methods.items():
            results[name] = fn()
            spectrums[name] = compute_spectrum(results[name])

        # Add original spectrum
        spectrums["original"] = compute_spectrum(gray)
        results["original"] = gray

        self.visualizer.create_frequency_comparison_figure(
            results, results, spectrums,
            f"{output_dir}/lowpass_comparison.png",
        )

        # High-frequency emphasis comparison
        hfe_methods = {
            f"hfe_a{a}_b{b}": lambda a=a, b=b: apply_frequency_method(
                gray, "high_freq_emphasis", cutoff=50, alpha=a, beta=b
            )
            for a, b in [(0.3, 1.5), (0.5, 2.0), (0.7, 3.0)]
        }

        hfe_results = {"original": gray}
        for name, fn in hfe_methods.items():
            hfe_results[name] = fn()

        self.visualizer.create_comparison_figure(
            hfe_results,
            f"{output_dir}/high_freq_emphasis_comparison.png",
            title="High-Frequency Emphasis: alpha, beta variation",
            cols=4,
        )

        print(f"  Frequency comparison saved to {output_dir}/")

    # ------------------------------------------------------------------
    # Parameter Sweep
    # ------------------------------------------------------------------

    def parameter_sweep(self, gray: np.ndarray, output_dir: str):
        """Run parameter sweeps for key methods."""

        # Canny low threshold sweep
        canny_thresholds = [10, 30, 50, 80, 120, 180]
        canny_results = []
        for t in canny_thresholds:
            edges = apply_edge_detection(gray, "canny", low_thresh=t, high_thresh=t*3)
            canny_results.append(edges)

        self.visualizer.create_parameter_sweep_figure(
            "Canny Low Threshold", canny_thresholds, canny_results,
            f"{output_dir}/canny_threshold_sweep.png",
            "Canny Edge Detector — Low Threshold Sweep",
        )

        # Gaussian filter sigma sweep
        from src.preprocessing import gaussian_filter
        sigmas = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
        gauss_results = []
        for s in sigmas:
            filtered = gaussian_filter(gray, kernel_size=0, sigma=s)
            gauss_results.append(filtered)

        self.visualizer.create_parameter_sweep_figure(
            "Gaussian Sigma", sigmas, gauss_results,
            f"{output_dir}/gaussian_sigma_sweep.png",
            "Gaussian Filter — Sigma Parameter Sweep",
        )

        # Frequency domain cutoff sweep
        cutoffs = [10, 30, 50, 80, 120]
        freq_results = []
        for c in cutoffs:
            filtered = apply_frequency_method(gray, "butterworth_lp", cutoff=c)
            freq_results.append(filtered)

        self.visualizer.create_parameter_sweep_figure(
            "LP Cutoff", cutoffs, freq_results,
            f"{output_dir}/lowpass_cutoff_sweep.png",
            "Butterworth Low-Pass — Cutoff Frequency Sweep",
        )

        # Occupancy threshold sweep (on edge density)
        edges = apply_edge_detection(gray, "canny")

        # Divide image into grid regions and compute edge density
        h, w = gray.shape
        grid_h, grid_w = 4, 6
        cell_h, cell_w = h // grid_h, w // grid_w
        densities = []
        for i in range(grid_h):
            for j in range(grid_w):
                y0, y1 = i * cell_h, (i + 1) * cell_h
                x0, x1 = j * cell_w, (j + 1) * cell_w
                cell_edges = edges[y0:y1, x0:x1]
                density = np.count_nonzero(cell_edges > 30) / cell_edges.size
                densities.append(density)

        print(f"  Edge density range across image grid: "
              f"min={min(densities):.4f}, max={max(densities):.4f}, "
              f"mean={np.mean(densities):.4f}")
        print(f"  Parameter sweep saved to {output_dir}/")

    # ------------------------------------------------------------------
    # Failure Case Identification
    # ------------------------------------------------------------------

    def identify_failure_cases(
        self,
        image: np.ndarray,
        gray: np.ndarray,
        detection_results: List[Dict],
        plate_results: List[Dict],
        output_dir: str,
    ) -> List[Dict]:
        """
        Identify and document failure cases.

        Failure types:
        1. False positive: Empty space classified as occupied
        2. False negative: Occupied space classified as empty
        3. Plate extraction failure: Wrong region extracted
        4. Enhancement failure: Good extraction, poor enhancement

        For synthetic data with known ground truth, this compares against
        the generation parameters. For real data, this requires manual
        ground truth labels.
        """
        failures = []

        for dr in detection_results:
            score = dr.get("score", 0)

            # Type 1: Borderline scores (0.4-0.6) — uncertain classification
            if 0.4 < score < 0.6:
                failures.append({
                    "type": "borderline",
                    "roi": dr["label"],
                    "score": score,
                    "reason": (f"Score near decision boundary: {score:.3f}. "
                              f"Edge density={dr.get('edge_density', 0):.4f}, "
                              f"Variance={dr.get('variance', 0):.4f}"),
                })

            # Type 2: Very high edge density but low variance (or vice versa)
            # — conflicting signals suggest potential misclassification
            edge_d = dr.get("edge_density", 0)
            var = dr.get("variance", 0)
            if abs(edge_d - var * 4) > 0.2:
                failures.append({
                    "type": "conflicting_features",
                    "roi": dr["label"],
                    "score": score,
                    "edge_density": edge_d,
                    "variance": var,
                    "reason": ("Conflicting features: edge_density and variance "
                              "disagree significantly."),
                })

        # Check plate extraction failures
        for pr in plate_results:
            if pr.get("score", 0) < 0.3:
                failures.append({
                    "type": "plate_extraction",
                    "roi": pr.get("label", "?"),
                    "score": pr.get("score", 0),
                    "reason": f"Low plate candidate score: {pr.get('score', 0):.3f}",
                })

            # Check if plate crop is too small or blank
            crop = pr.get("crop")
            if crop is not None and crop.size > 0:
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                crop_var = np.var(crop_gray.astype(np.float64))
                if crop_var < 50:  # Nearly uniform region — probably not a plate
                    failures.append({
                        "type": "plate_enhancement",
                        "roi": pr.get("label", "?"),
                        "variance": float(crop_var),
                        "reason": f"Plate region has very low variance ({crop_var:.1f}), "
                                 f"likely not a real plate or underexposed.",
                    })

        # Save failure analysis
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        with open(f"{output_dir}/failure_cases.txt", 'w', encoding='utf-8') as f:
            f.write("Failure Case Analysis\n")
            f.write("=" * 50 + "\n")
            f.write(f"Total failures identified: {len(failures)}\n\n")
            for i, fail in enumerate(failures, 1):
                f.write(f"Failure #{i}:\n")
                f.write(f"  Type: {fail['type']}\n")
                f.write(f"  ROI: {fail['roi']}\n")
                f.write(f"  Reason: {fail['reason']}\n")
                f.write("\n")

        print(f"  {len(failures)} failure cases identified → {output_dir}/failure_cases.txt")
        return failures
