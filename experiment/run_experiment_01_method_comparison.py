"""
Experiment 1: Method Comparison.

Compares edge detection, segmentation, and frequency domain methods
on synthetic and real images. Generates side-by-side comparison
figures and quantitative metrics tables.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from src.evaluation import Evaluator
from src.preprocessing import to_grayscale


def main():
    # Use synthetic images for comparison
    synthetic_dir = Path("data/synthetic")
    if not synthetic_dir.exists():
        print("ERROR: No synthetic data found. Run 'python src/main.py --generate-synthetic' first.")
        return

    images = sorted(synthetic_dir.glob("*.png"))
    if not images:
        print("ERROR: No images in data/synthetic/")
        return

    evaluator = Evaluator()

    for img_path in images[:3]:  # Use first 3 images
        print(f"\n{'='*60}")
        print(f"Processing: {img_path.name}")
        print(f"{'='*60}")

        img = cv2.imread(str(img_path))
        gray = to_grayscale(img)

        output_dir = f"data/outputs/{img_path.stem}"

        # Edge detection comparison
        print("\n--- Edge Detection Comparison ---")
        evaluator.compare_edge_methods(gray, output_dir)

        # Segmentation comparison
        print("\n--- Segmentation Comparison ---")
        evaluator.compare_segmentation_methods(gray, output_dir)

        # Frequency domain comparison
        print("\n--- Frequency Domain Comparison ---")
        evaluator.compare_frequency_methods(gray, output_dir)

        # Parameter sweep
        print("\n--- Parameter Sweep ---")
        evaluator.parameter_sweep(gray, output_dir)

    print(f"\nAll comparisons complete. Results in data/outputs/")


if __name__ == "__main__":
    main()
