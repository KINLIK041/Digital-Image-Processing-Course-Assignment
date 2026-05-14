"""
Automatic parameter adjustment for complex real-world conditions.

Analyzes image characteristics (brightness, contrast, shadow ratio,
highlight ratio, noise level) and automatically selects optimal:
- Preprocessing methods
- Edge detection method
- Occupancy detection threshold
- CLAHE clip limit and grid size

Handles shadows, reflections, occlusions, and uneven illumination.
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple


class ImageAnalyzer:
    """Analyze image statistics to guide parameter selection."""

    def __init__(self, image: np.ndarray):
        if image.ndim == 3:
            self.bgr = image
            self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            self.bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            self.gray = image
        self.h, self.w = self.gray.shape
        self._compute_stats()

    def _compute_stats(self):
        """Compute all image statistics."""
        self.mean_brightness = float(np.mean(self.gray))
        self.std_brightness = float(np.std(self.gray))
        self.min_val = int(np.min(self.gray))
        self.max_val = int(np.max(self.gray))
        self.contrast = (self.max_val - self.min_val) / 255.0

        self.shadow_ratio = float(np.mean(self.gray < 60))
        self.highlight_ratio = float(np.mean(self.gray > 220))

        grad_x = cv2.Sobel(self.gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(self.gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
        self.edge_energy = float(np.mean(edge_mag))

        laplacian = cv2.Laplacian(self.gray, cv2.CV_64F)
        self.noise_level = float(np.std(laplacian)) / 10.0

        hist = cv2.calcHist([self.gray], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()
        self.entropy = float(-np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))

    def summary(self) -> Dict:
        """Return all statistics as a dict."""
        return {
            "mean_brightness": round(self.mean_brightness, 1),
            "std_brightness": round(self.std_brightness, 1),
            "contrast": round(self.contrast, 3),
            "shadow_ratio": round(self.shadow_ratio, 3),
            "highlight_ratio": round(self.highlight_ratio, 3),
            "edge_energy": round(self.edge_energy, 2),
            "noise_level": round(self.noise_level, 2),
            "entropy": round(self.entropy, 2),
        }

    def diagnose(self) -> List[str]:
        """Return human-readable diagnosis of image issues."""
        issues = []

        if self.mean_brightness < 80:
            issues.append(f"整体偏暗 (均值={self.mean_brightness:.0f}) → 建议用 CLAHE 或直方图均衡")
        elif self.mean_brightness > 180:
            issues.append(f"整体偏亮 (均值={self.mean_brightness:.0f}) → 建议降低曝光或用对比度拉伸")

        if self.contrast < 0.3:
            issues.append(f"对比度低 ({self.contrast:.2f}) → 建议用 CLAHE + 对比度拉伸")
        elif self.contrast > 0.85:
            issues.append(f"对比度过高 ({self.contrast:.2f}) → 建议用双边滤波保护边缘")

        if self.shadow_ratio > 0.15:
            issues.append(f"大面积阴影 ({self.shadow_ratio:.1%}) → 建议用 CLAHE + 降低检测阈值")
        elif self.shadow_ratio > 0.05:
            issues.append(f"局部阴影 ({self.shadow_ratio:.1%}) → 建议用 CLAHE 局部增强")

        if self.highlight_ratio > 0.10:
            issues.append(f"存在反光/过曝区域 ({self.highlight_ratio:.1%}) → 建议用同态滤波抑制高光")

        if self.noise_level > 3.0:
            issues.append(f"噪声偏高 ({self.noise_level:.1f}) → 建议用中值滤波或双边滤波")

        if not issues:
            issues.append("图像质量良好，使用默认参数即可")

        return issues


class AutoParameterSelector:
    """
    Automatically select optimal parameters based on image analysis.
    """

    def __init__(self, analyzer: ImageAnalyzer):
        self.a = analyzer

    def select_preprocessing(self) -> List[str]:
        """Select optimal preprocessing pipeline."""
        methods = ["grayscale"]

        if self.a.shadow_ratio > 0.05 or self.a.contrast < 0.4:
            methods.append("clahe")
        elif self.a.mean_brightness < 80:
            methods.append("hist_eq")
        else:
            methods.append("clahe")

        if self.a.noise_level > 3.0:
            methods.append("median_filter")
        elif self.a.shadow_ratio > 0.10:
            methods.append("gaussian_filter")
        else:
            methods.append("gaussian_filter")

        return methods

    def select_edge_method(self) -> str:
        """Select best edge detection method."""
        if self.a.noise_level > 4.0:
            return "canny"
        elif self.a.contrast < 0.35:
            return "canny"
        return "canny"

    def select_occupancy_threshold(self) -> float:
        """
        Compute optimal occupancy threshold from image characteristics.

        Lower threshold → more sensitive (good for dark cars, shadows)
        Higher threshold → more specific (good for bright, high-contrast scenes)
        """
        base = 0.35

        base -= self.a.shadow_ratio * 0.4
        base -= max(0, (80 - self.a.mean_brightness)) / 200
        base += self.a.highlight_ratio * 0.3
        base += max(0, (self.a.contrast - 0.7)) * 0.3

        return round(max(0.15, min(0.60, base)), 2)

    def select_clahe_params(self) -> Tuple[float, int]:
        """Select CLAHE clip limit and tile size based on image."""
        if self.a.shadow_ratio > 0.15:
            clip = 3.0
            tile = 4
        elif self.a.shadow_ratio > 0.05:
            clip = 2.5
            tile = 6
        elif self.a.contrast < 0.35:
            clip = 3.5
            tile = 4
        else:
            clip = 2.0
            tile = 8
        return clip, tile

    def select_all(self) -> Dict:
        """Return full recommended configuration."""
        return {
            "preprocessing": self.select_preprocessing(),
            "edge_method": self.select_edge_method(),
            "occupancy_threshold": self.select_occupancy_threshold(),
            "clahe_clip_limit": self.select_clahe_params()[0],
            "clahe_tile_size": self.select_clahe_params()[1],
        }


def analyze_and_recommend(image_path: str) -> Dict:
    """
    Analyze an image and print recommendations.

    Args:
        image_path: Path to the image.

    Returns:
        Dict with diagnosis and recommendations.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    analyzer = ImageAnalyzer(img)
    selector = AutoParameterSelector(analyzer)

    print(f"\n{'='*60}")
    print(f"  图像分析: {image_path}")
    print(f"{'='*60}")

    stats = analyzer.summary()
    print(f"\n  图像统计:")
    print(f"    亮度均值: {stats['mean_brightness']}  |  标准差: {stats['std_brightness']}")
    print(f"    对比度:   {stats['contrast']}  |  熵值: {stats['entropy']}")
    print(f"    阴影比例: {stats['shadow_ratio']:.1%}  |  高光比例: {stats['highlight_ratio']:.1%}")
    print(f"    边缘能量: {stats['edge_energy']}  |  噪声水平: {stats['noise_level']}")

    print(f"\n  问题诊断:")
    for issue in analyzer.diagnose():
        print(f"    • {issue}")

    config = selector.select_all()
    print(f"\n  推荐参数:")
    print(f"    预处理:      {' → '.join(config['preprocessing'])}")
    print(f"    边缘检测:    {config['edge_method']}")
    print(f"    占用阈值:    {config['occupancy_threshold']}")
    print(f"    CLAHE参数:   clip={config['clahe_clip_limit']}, tile={config['clahe_tile_size']}")
    print(f"{'='*60}\n")

    return {
        "stats": stats,
        "diagnosis": analyzer.diagnose(),
        "config": config,
    }
