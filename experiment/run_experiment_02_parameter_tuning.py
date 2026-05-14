"""
Experiment 2: Parameter Tuning.

Systematically sweeps key parameters and generates parameter-vs-metric
plots. Helps determine optimal parameter values for the pipeline.

Parameters tuned:
  - Canny low/high thresholds
  - Gaussian filter sigma
  - Butterworth filter cutoff and order
  - Morphological SE size
  - Occupancy score threshold
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from src.preprocessing import to_grayscale, gaussian_filter
from src.edge_detection import apply_edge_detection
from src.frequency_domain import apply_frequency_method
from src.visualization import ResultVisualizer


def sweep_canny(gray: np.ndarray, output_dir: str):
    """Sweep Canny thresholds and measure edge statistics."""
    visualizer = ResultVisualizer()
    low_thresholds = [10, 20, 30, 40, 50, 60, 80, 100, 120, 150, 180]
    results = []
    metrics = []

    for t in low_thresholds:
        edges = apply_edge_detection(gray, "canny", low_thresh=t, high_thresh=t*3)
        results.append(edges)

        edge_count = np.count_nonzero(edges)
        density = edge_count / edges.size
        metrics.append({"threshold": t, "density": density, "edge_pixels": edge_count})

    visualizer.create_parameter_sweep_figure(
        "Canny Low Threshold", low_thresholds, results,
        f"{output_dir}/tuning_canny.png",
        "Canny Edge Detector — Low Threshold Tuning"
    )

    print("  Optimal Canny thresholds:")
    for m in metrics:
        print(f"    T={m['threshold']:3d} → density={m['density']:.4f} "
              f"({m['edge_pixels']} pixels)")


def sweep_gaussian(gray: np.ndarray, output_dir: str):
    """Sweep Gaussian sigma and compare smoothing effects."""
    visualizer = ResultVisualizer()
    sigmas = [0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    results = []

    for s in sigmas:
        filtered = gaussian_filter(gray, kernel_size=0, sigma=s)
        results.append(filtered)

    visualizer.create_parameter_sweep_figure(
        "Gaussian Sigma", sigmas, results,
        f"{output_dir}/tuning_gaussian.png",
        "Gaussian Filter — Sigma Tuning"
    )


def sweep_butterworth(gray: np.ndarray, output_dir: str):
    """Sweep Butterworth cutoff and order."""
    visualizer = ResultVisualizer()

    # Cutoff sweep
    cutoffs = [10, 20, 30, 40, 50, 60, 80, 100, 150]
    results_c = []
    for c in cutoffs:
        filtered = apply_frequency_method(gray, "butterworth_lp", cutoff=c, order=2)
        results_c.append(filtered)

    visualizer.create_parameter_sweep_figure(
        "Butterworth Cutoff", cutoffs, results_c,
        f"{output_dir}/tuning_butterworth_cutoff.png",
        "Butterworth Low-Pass — Cutoff Frequency Tuning"
    )

    # Order sweep
    orders = [1, 2, 3, 5, 8]
    results_n = []
    for n in orders:
        filtered = apply_frequency_method(gray, "butterworth_lp", cutoff=40, order=n)
        results_n.append(filtered)

    visualizer.create_parameter_sweep_figure(
        "Butterworth Order", orders, results_n,
        f"{output_dir}/tuning_butterworth_order.png",
        "Butterworth Low-Pass — Order Tuning (cutoff=40)"
    )


def main():
    synthetic_dir = Path("data/synthetic")
    if not synthetic_dir.exists():
        print("ERROR: No synthetic data. Run 'python src/main.py --generate-synthetic' first.")
        return

    images = sorted(synthetic_dir.glob("*.png"))
    if not images:
        print("ERROR: No images found.")
        return

    img_path = images[0]
    print(f"Parameter tuning on: {img_path.name}")

    img = cv2.imread(str(img_path))
    gray = to_grayscale(img)
    output_dir = f"data/outputs/{img_path.stem}/tuning"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("\n=== Canny Threshold Sweep ===")
    sweep_canny(gray, output_dir)

    print("\n=== Gaussian Sigma Sweep ===")
    sweep_gaussian(gray, output_dir)

    print("\n=== Butterworth Filter Sweep ===")
    sweep_butterworth(gray, output_dir)

    print(f"\nAll tuning results saved to {output_dir}")


if __name__ == "__main__":
    main()
