"""
Parking space ROI configuration loader.

Supports:
- YAML-based ROI definitions per image
- Interactive mouse-based ROI selection (4-corner polygon per space)
- Save/load between sessions
"""

import yaml
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional


class ParkingROIConfig:
    """Manages parking space ROI definitions for multiple images."""

    def __init__(self, yaml_path: str = "config/parking_rois.yaml"):
        self.yaml_path = Path(yaml_path)
        self.config: Dict = {}
        if self.yaml_path.exists():
            self.load()

    def load(self):
        """Load ROI definitions from YAML file."""
        with open(self.yaml_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f) or {}

    def save(self):
        """Write current ROI definitions back to YAML."""
        self.yaml_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, allow_unicode=True, default_flow_style=False,
                      sort_keys=False)

    def get_rois(self, image_name: str) -> List[Dict]:
        """
        Get parking space ROI definitions for a specific image.

        Args:
            image_name: Image filename (e.g., "synthetic_00.png").

        Returns:
            List of ROI dicts: [{id, vertices, label}, ...]
            Returns empty list if no ROIs defined for this image.
        """
        entry = self.config.get(image_name, {})
        return entry.get("spaces", [])

    def set_rois(self, image_name: str, rois: List[Dict]):
        """Set ROI definitions for an image."""
        # Try to detect image dimensions
        image_path = Path("data/raw") / image_name
        if not image_path.exists():
            image_path = Path("data/synthetic") / image_name

        height, width = 800, 1200  # defaults
        if image_path.exists():
            img = cv2.imread(str(image_path))
            if img is not None:
                height, width = img.shape[:2]

        self.config[image_name] = {
            "width": width,
            "height": height,
            "spaces": [
                {
                    "id": roi.get("id", i),
                    "vertices": roi["vertices"],
                    "label": roi.get("label", f"P{i+1}"),
                }
                for i, roi in enumerate(rois)
            ]
        }

    @staticmethod
    def interactive_select(image_path: str) -> List[Dict]:
        """
        Interactive parking space ROI selection using mouse clicks.

        Instructions:
          - Click 4 corners of a parking space quadrilateral (in order).
          - Press 'n' to finalize the current space and start the next.
          - Press 'd' to delete the last space.
          - Press 'q' or ESC when done selecting all spaces.
          - Press 'r' to reset and start over.

        Returns:
            List of ROI dicts: [{vertices: [[x,y],...], label: "P1"}, ...]
        """
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        display_img = img.copy()
        rois: List[Dict] = []
        current_points: List[List[int]] = []
        window_name = "Select Parking Spaces — click 4 corners, n=next, d=delete, q=done"

        def redraw():
            nonlocal display_img
            display_img = img.copy()
            # Draw completed ROIs
            for ri, roi in enumerate(rois):
                pts = np.array(roi["vertices"], np.int32)
                # Semi-transparent fill
                overlay = display_img.copy()
                cv2.fillPoly(overlay, [pts], (0, 255, 0))
                cv2.addWeighted(overlay, 0.2, display_img, 0.8, 0, display_img)
                cv2.polylines(display_img, [pts], True, (0, 255, 0), 2)
                # Label
                cx = int(np.mean(pts[:, 0]))
                cy = int(np.mean(pts[:, 1]))
                cv2.putText(display_img, roi["label"], (cx - 15, cy),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            # Draw current in-progress points
            for i, pt in enumerate(current_points):
                cv2.circle(display_img, tuple(pt), 4, (0, 0, 255), -1)
                if i > 0:
                    cv2.line(display_img, tuple(current_points[i-1]),
                            tuple(pt), (0, 0, 255), 2)
            if len(current_points) == 4:
                cv2.line(display_img, tuple(current_points[3]),
                        tuple(current_points[0]), (0, 0, 255), 2)
            # Show instruction text
            cv2.putText(display_img,
                       "Click 4 corners | n=next | d=delete | q=done | r=reset",
                       (10, display_img.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        def mouse_callback(event, x, y, flags, param):
            nonlocal current_points, rois
            if event == cv2.EVENT_LBUTTONDOWN:
                current_points.append([x, y])
                if len(current_points) == 4:
                    # Auto-finalize: add to ROIs
                    label = f"P{len(rois) + 1}"
                    rois.append({
                        "id": len(rois),
                        "vertices": current_points.copy(),
                        "label": label,
                    })
                    current_points = []
                redraw()
                cv2.imshow(window_name, display_img)

        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)
        redraw()
        cv2.imshow(window_name, display_img)

        while True:
            key = cv2.waitKey(20) & 0xFF
            if key == ord('q') or key == 27:  # q or ESC
                break
            elif key == ord('n'):
                # Force-finish current in-progress selection (if partial)
                if current_points:
                    current_points = []
                    redraw()
                    cv2.imshow(window_name, display_img)
            elif key == ord('d'):
                if current_points:
                    current_points.pop()
                elif rois:
                    rois.pop()
                redraw()
                cv2.imshow(window_name, display_img)
            elif key == ord('r'):
                rois = []
                current_points = []
                redraw()
                cv2.imshow(window_name, display_img)

        cv2.destroyWindow(window_name)
        return rois
