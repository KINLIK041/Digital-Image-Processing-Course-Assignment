"""
Interactive parameter tuning UI using OpenCV trackbars.

Provides real-time visual feedback for adjusting:
- Occupancy detection threshold
- Preprocessing methods
- Edge detection methods
- Morphological operations

Usage:
    python src/main.py --image data/raw/photo01.jpg --tune
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

from src.config_loader import ParkingROIConfig
from src.parking_detector import ParkingDetector
from src.preprocessing import apply_preprocessing, to_grayscale
from src.edge_detection import apply_edge_detection
from src.auto_params import ImageAnalyzer, AutoParameterSelector


class InteractiveTuner:
    """
    Real-time parameter tuning with OpenCV trackbar controls.

    Displays the original image with parking space annotations
    overlaid, updating in real-time as parameters change.
    """

    PREPROCESS_OPTIONS = [
        "grayscale", "hist_eq", "clahe", "contrast_stretch",
        "mean_filter", "median_filter", "gaussian_filter",
    ]
    EDGE_OPTIONS = ["sobel", "prewitt", "roberts", "canny"]

    def __init__(self, image_path: str, config_path: str = "config/parking_rois.yaml"):
        self.image_path = image_path
        self.image_name = Path(image_path).name

        self.original = cv2.imread(image_path)
        if self.original is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        roi_config = ParkingROIConfig(config_path)
        self.rois = roi_config.get_rois(self.image_name)

        if not self.rois:
            print(f"WARNING: No ROIs defined for {self.image_name}.")
            print("Use --interactive first to annotate parking spaces.")

        analyzer = ImageAnalyzer(self.original)
        selector = AutoParameterSelector(analyzer)
        auto_config = selector.select_all()
        self.auto_threshold = auto_config["occupancy_threshold"]

        self._state = {
            "preprocess_idx": self.PREPROCESS_OPTIONS.index(
                auto_config["preprocessing"][1]
                if len(auto_config["preprocessing"]) > 1
                else "clahe"
            ),
            "edge_idx": self.EDGE_OPTIONS.index(auto_config["edge_method"]),
            "threshold": int(self.auto_threshold * 100),
            "use_auto_threshold": 0,
            "show_edges": 1,
            "show_scores": 1,
        }

        self.detector = ParkingDetector(method="combined", threshold=0.35)
        self.display_img = self.original.copy()
        self._last_state_hash = None

    def run(self):
        """Launch the interactive tuning window."""
        window = "Parameter Tuning — Press 's' to save, 'q' to quit"

        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1000, 700)

        cv2.createTrackbar("Threshold x100", window,
                          self._state["threshold"], 100, self._on_threshold)
        cv2.createTrackbar("Preprocess", window,
                          self._state["preprocess_idx"],
                          len(self.PREPROCESS_OPTIONS) - 1,
                          self._on_preprocess)
        cv2.createTrackbar("Edge Method", window,
                          self._state["edge_idx"],
                          len(self.EDGE_OPTIONS) - 1,
                          self._on_edge)
        cv2.createTrackbar("Auto-Threshold", window,
                          self._state["use_auto_threshold"], 1,
                          self._on_auto_threshold)
        cv2.createTrackbar("Show Edges", window,
                          self._state["show_edges"], 1,
                          self._on_show_edges)
        cv2.createTrackbar("Show Scores", window,
                          self._state["show_scores"], 1,
                          self._on_show_scores)

        self._redraw()
        cv2.imshow(window, self.display_img)

        # Print diagnosis
        analyzer = ImageAnalyzer(self.original)
        print("\n图像诊断:")
        for issue in analyzer.diagnose():
            print(f"  • {issue}")
        print(f"\n自动推荐阈值: {self.auto_threshold}")
        print("\n操作提示:")
        print("  拖动滑块调整参数，实时查看效果")
        print("  按 's' 保存当前参数截图")
        print("  按 'q' 退出")

        while True:
            key = cv2.waitKey(100) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('s'):
                out_path = f"data/outputs/{Path(self.image_path).stem}_tuned.png"
                cv2.imwrite(out_path, self.display_img)
                print(f"  已保存: {out_path}")
            elif key == ord('a'):
                self._use_auto_params()

        cv2.destroyAllWindows()
        self._print_final_params()

    def _on_threshold(self, val):
        self._state["threshold"] = val
        self._redraw()

    def _on_preprocess(self, val):
        self._state["preprocess_idx"] = val
        self._redraw()

    def _on_edge(self, val):
        self._state["edge_idx"] = val
        self._redraw()

    def _on_auto_threshold(self, val):
        self._state["use_auto_threshold"] = val
        self._redraw()

    def _on_show_edges(self, val):
        self._state["show_edges"] = val
        self._redraw()

    def _on_show_scores(self, val):
        self._state["show_scores"] = val
        self._redraw()

    def _use_auto_params(self):
        """Apply fully automatic parameters."""
        analyzer = ImageAnalyzer(self.original)
        selector = AutoParameterSelector(analyzer)
        config = selector.select_all()

        preproc_name = config["preprocessing"][1] if len(config["preprocessing"]) > 1 else "clahe"
        self._state["preprocess_idx"] = self.PREPROCESS_OPTIONS.index(preproc_name)
        self._state["edge_idx"] = self.EDGE_OPTIONS.index(config["edge_method"])
        self._state["threshold"] = int(config["occupancy_threshold"] * 100)
        self._state["use_auto_threshold"] = 1

        cv2.setTrackbarPos("Threshold x100", "Parameter Tuning — Press 's' to save, 'q' to quit",
                          self._state["threshold"])
        cv2.setTrackbarPos("Preprocess", "Parameter Tuning — Press 's' to save, 'q' to quit",
                          self._state["preprocess_idx"])
        cv2.setTrackbarPos("Edge Method", "Parameter Tuning — Press 's' to save, 'q' to quit",
                          self._state["edge_idx"])
        cv2.setTrackbarPos("Auto-Threshold", "Parameter Tuning — Press 's' to save, 'q' to quit",
                          self._state["use_auto_threshold"])

        self._redraw()
        print(f"  已应用自动参数: 阈值={config['occupancy_threshold']}")

    def _redraw(self):
        """Recompute detection and redraw display."""
        if not self.rois:
            return

        gray = to_grayscale(self.original)

        preprocess_name = self.PREPROCESS_OPTIONS[self._state["preprocess_idx"]]
        processed = apply_preprocessing(self.original, preprocess_name)
        if processed.ndim == 3:
            processed_gray = to_grayscale(processed)
        else:
            processed_gray = processed

        edge_name = self.EDGE_OPTIONS[self._state["edge_idx"]]
        edge_map = apply_edge_detection(processed_gray, edge_name)

        threshold = self._state["threshold"] / 100.0

        detection_results = self.detector.detect(
            self.original, self.rois, edge_map, processed_gray
        )

        if self._state["use_auto_threshold"]:
            optimal = self.detector.auto_threshold(detection_results)
            self.detector.threshold = optimal
            detection_results = self.detector.detect(
                self.original, self.rois, edge_map, processed_gray
            )

        if self._state["show_edges"]:
            display = cv2.cvtColor(edge_map, cv2.COLOR_GRAY2BGR)
        else:
            display = self.original.copy()

        for r in detection_results:
            pts = np.array(r["vertices"], np.int32)
            occupied = r.get("occupied", False)
            score = r.get("score", 0)

            if occupied:
                color = (0, 0, 255)
                overlay = display.copy()
                cv2.fillPoly(overlay, [pts], color)
                cv2.addWeighted(overlay, 0.25, display, 0.75, 0, display)
            else:
                color = (0, 255, 0)
                overlay = display.copy()
                cv2.fillPoly(overlay, [pts], color)
                cv2.addWeighted(overlay, 0.15, display, 0.85, 0, display)

            cv2.polylines(display, [pts], True, color, 2)

            cx = int(np.mean(pts[:, 0]))
            cy = int(np.mean(pts[:, 1]))

            status = "占" if occupied else "空"
            cv2.putText(display, f"{r['label']}:{status}",
                       (cx - 25, cy), cv2.FONT_HERSHEY_SIMPLEX,
                       0.5, color, 2)

            if self._state["show_scores"]:
                cv2.putText(display, f"{score:.2f}",
                           (cx - 20, cy + 20), cv2.FONT_HERSHEY_SIMPLEX,
                           0.4, (255, 255, 255), 1)

        h, w = display.shape[:2]
        cv2.rectangle(display, (5, h - 55), (min(600, w - 10), h - 5),
                     (0, 0, 0), -1)
        info_lines = [
            f"Preprocess: {preprocess_name} | Edge: {edge_name} | "
            f"Thresh: {threshold:.2f}"
            f"{' (Auto)' if self._state['use_auto_threshold'] else ''}",
            f"Occupied: {sum(1 for r in detection_results if r.get('occupied'))}"
            f"/{len(detection_results)}",
        ]
        for i, line in enumerate(info_lines):
            cv2.putText(display, line, (10, h - 40 + i * 18),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        self.display_img = display
        cv2.imshow("Parameter Tuning — Press 's' to save, 'q' to quit", display)

    def _print_final_params(self):
        """Print the final parameter settings."""
        preprocess_name = self.PREPROCESS_OPTIONS[self._state["preprocess_idx"]]
        edge_name = self.EDGE_OPTIONS[self._state["edge_idx"]]
        threshold = self._state["threshold"] / 100.0

        print(f"\n最终参数: --preprocess grayscale {preprocess_name} gaussian_filter "
              f"--edge-methods {edge_name} --occupancy-threshold {threshold}")
