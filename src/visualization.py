"""
Result visualization module.

Saves intermediate results, creates multi-panel stage plots, comparison
figures, and annotated parking detection overlays for the final report.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class ResultVisualizer:
    """Handles all result visualization and saving."""

    def __init__(self, output_dir: str = "data/outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_intermediate(self, image: np.ndarray, stage_name: str,
                          image_name: str):
        """Save a single intermediate result image to disk."""
        out_dir = self.output_dir / image_name
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{stage_name}.png"

        if image.ndim == 2:
            cv2.imwrite(str(path), image)
        else:
            cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    def _prepare_for_display(self, image: np.ndarray) -> np.ndarray:
        """Ensure image is in RGB format suitable for matplotlib."""
        if image.ndim == 2:
            return image
        bgr = image.copy()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def create_stage_plot(
        self,
        results: Dict[str, np.ndarray],
        output_path: str,
        cols: int = 3,
        figsize: Tuple[int, int] = (18, 14),
        title: str = "Processing Pipeline — Stage Results",
    ):
        """Create a grid showing all processing stage results."""
        import matplotlib.pyplot as plt

        valid_results = {k: v for k, v in results.items() if v is not None}
        n = len(valid_results)
        rows = (n + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = np.atleast_1d(axes).flatten()

        for idx, (name, img) in enumerate(valid_results.items()):
            ax = axes[idx]
            if img.ndim == 2:
                ax.imshow(img, cmap='gray')
            else:
                ax.imshow(self._prepare_for_display(img))
            ax.set_title(name.replace('_', ' ').title(), fontsize=8)
            ax.axis('off')

        for idx in range(n, len(axes)):
            axes[idx].axis('off')

        fig.suptitle(title, fontsize=12, fontweight='bold')
        fig.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def create_comparison_figure(
        self,
        method_results: Dict[str, np.ndarray],
        output_path: str,
        title: str = "Method Comparison",
        cols: int = 4,
    ):
        """Create a side-by-side comparison figure for different methods."""
        import matplotlib.pyplot as plt

        n = len(method_results)
        cols = min(cols, n)
        rows = (n + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes = np.atleast_1d(axes).flatten()

        for idx, (name, img) in enumerate(method_results.items()):
            ax = axes[idx]
            if img.ndim == 2:
                ax.imshow(img, cmap='gray')
            else:
                ax.imshow(self._prepare_for_display(img))
            ax.set_title(name.replace('_', ' ').title(), fontsize=10)
            ax.axis('off')

        for idx in range(n, len(axes)):
            axes[idx].axis('off')

        fig.suptitle(title, fontsize=12, fontweight='bold')
        fig.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def annotate_parking_spaces(
        self,
        image: np.ndarray,
        detection_results: List[Dict],
    ) -> np.ndarray:
        """
        Draw colored overlays on the image for parking detection results.

        Green overlay = empty space, Red overlay = occupied space.
        """
        overlay = image.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX

        for result in detection_results:
            color = (0, 255, 0) if not result.get("occupied", False) else (0, 0, 255)
            pts = np.array(result["vertices"], np.int32)

            # Fill polygon with semi-transparent color
            cv2.fillPoly(overlay, [pts], color)

            # Draw border
            cv2.polylines(overlay, [pts], True, color, 2)

            # Label
            status = "Occupied" if result.get("occupied") else "Empty"
            confidence = result.get("confidence", 0)
            label = f"{result['label']}: {status} ({confidence:.2f})"
            text_pos = (pts[0][0], pts[0][1] - 8)
            cv2.putText(overlay, label, text_pos, font, 0.5, color, 2)

        alpha = 0.35
        annotated = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)

        # Redraw labels on top for readability
        for result in detection_results:
            color = (0, 255, 0) if not result.get("occupied", False) else (0, 0, 255)
            pts = np.array(result["vertices"], np.int32)
            cv2.polylines(annotated, [pts], True, color, 2)
            status = "Occupied" if result.get("occupied") else "Empty"
            confidence = result.get("confidence", 0)
            label = f"{result['label']}: {status} ({confidence:.2f})"
            cv2.putText(annotated, label, (pts[0][0], pts[0][1] - 8),
                       font, 0.5, color, 2)

        return annotated

    def create_final_report_figure(
        self,
        pipeline_results: Dict[str, np.ndarray],
        detection_results: List[Dict],
        plate_results: Optional[List[Dict]],
        output_path: str,
        original_path: str,
    ):
        """Create the comprehensive final report figure."""
        import matplotlib.pyplot as plt

        # Define which stages to show (in order)
        stage_order = [
            "original",
            "preprocess_grayscale",
            "preprocess_hist_eq",
            "preprocess_gaussian_filter",
            "edge_sobel",
            "edge_canny",
            "segment_otsu",
            "segment_fixed",
            "morph_closing",
            "morph_opening",
            "freq_butterworth_lp",
            "freq_gaussian_lp",
            "freq_high_freq_emphasis",
            "parking_detection",
            "license_plate",
        ]

        available = {k: v for k, v in pipeline_results.items()
                     if v is not None and k in stage_order}

        n = len(available) + 1  # +1 for parking annotated
        cols = 4
        rows = (n + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(20, 5 * rows))
        axes = np.atleast_1d(axes).flatten()

        plot_idx = 0

        for stage_name in stage_order:
            if stage_name not in available and stage_name != "license_plate":
                continue
            ax = axes[plot_idx]
            img = available.get(stage_name)
            if img is not None:
                if img.ndim == 2:
                    ax.imshow(img, cmap='gray')
                else:
                    ax.imshow(self._prepare_for_display(img))
            ax.set_title(stage_name.replace('_', ' ').title(), fontsize=7)
            ax.axis('off')
            plot_idx += 1

        # Add parking detection overlay as the last panel
        if plot_idx < len(axes) and detection_results:
            ax = axes[plot_idx]
            original = pipeline_results.get("original")
            if original is not None:
                annotated = self.annotate_parking_spaces(original, detection_results)
                ax.imshow(self._prepare_for_display(annotated))
                ax.set_title("Parking Detection Result", fontsize=7)
                ax.axis('off')
                plot_idx += 1

        # Add license plate enhancement results if available
        if plate_results and plot_idx < len(axes):
            for plate in plate_results[:2]:  # Show up to 2 plates
                ax = axes[plot_idx]
                enhanced = plate.get("enhanced")
                if enhanced is not None:
                    if enhanced.ndim == 2:
                        ax.imshow(enhanced, cmap='gray')
                    else:
                        ax.imshow(self._prepare_for_display(enhanced))
                    ax.set_title(f"Plate: {plate.get('label', '?')}", fontsize=7)
                    ax.axis('off')
                    plot_idx += 1

        for idx in range(plot_idx, len(axes)):
            axes[idx].axis('off')

        fig.suptitle("Parking Space Detection & License Plate Enhancement",
                     fontsize=12, fontweight='bold')
        fig.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def create_edge_comparison_figure(
        self,
        original: np.ndarray,
        edge_results: Dict[str, np.ndarray],
        output_path: str,
    ):
        """Specialized comparison for edge detection methods."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(edge_results) + 1, figsize=(18, 4))

        axes[0].imshow(original, cmap='gray')
        axes[0].set_title("Original (Grayscale)", fontsize=9)
        axes[0].axis('off')

        for idx, (name, edge_img) in enumerate(edge_results.items()):
            axes[idx + 1].imshow(edge_img, cmap='gray')
            axes[idx + 1].set_title(name.upper(), fontsize=9)
            axes[idx + 1].axis('off')

        fig.suptitle("Edge Detection Method Comparison", fontsize=11, fontweight='bold')
        fig.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def create_frequency_comparison_figure(
        self,
        original: np.ndarray,
        freq_results: Dict[str, np.ndarray],
        spectrums: Dict[str, np.ndarray],
        output_path: str,
    ):
        """Comparison figure for frequency domain methods with spectrums."""
        import matplotlib.pyplot as plt

        n = len(freq_results)
        fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))

        if n == 1:
            axes = axes.reshape(2, 1)

        for idx, (name, img) in enumerate(freq_results.items()):
            axes[0, idx].imshow(img, cmap='gray')
            axes[0, idx].set_title(f"{name} — Filtered", fontsize=9)
            axes[0, idx].axis('off')

        for idx, (name, spec) in enumerate(spectrums.items()):
            axes[1, idx].imshow(spec, cmap='hot')
            axes[1, idx].set_title(f"{name} — Spectrum", fontsize=9)
            axes[1, idx].axis('off')

        fig.suptitle("Frequency Domain Filter Comparison", fontsize=11, fontweight='bold')
        fig.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def create_parameter_sweep_figure(
        self,
        param_name: str,
        param_values: List[float],
        result_images: List[np.ndarray],
        output_path: str,
        title: str = "Parameter Sweep",
    ):
        """Create a parameter sweep comparison figure."""
        import matplotlib.pyplot as plt

        n = len(param_values)
        cols = min(5, n)
        rows = (n + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
        axes = np.atleast_1d(axes).flatten()

        for idx, (val, img) in enumerate(zip(param_values, result_images)):
            ax = axes[idx]
            if img.ndim == 2:
                ax.imshow(img, cmap='gray')
            else:
                ax.imshow(self._prepare_for_display(img))
            ax.set_title(f"{param_name}={val}", fontsize=9)
            ax.axis('off')

        for idx in range(n, len(axes)):
            axes[idx].axis('off')

        fig.suptitle(title, fontsize=11, fontweight='bold')
        fig.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
