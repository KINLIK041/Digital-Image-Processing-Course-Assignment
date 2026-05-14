"""
Experiment 3: Failure Case Analysis.

Identifies and documents at least 3 failure cases or suboptimal
results. For each failure case, explains:
  - What went wrong
  - Why it happened (root cause analysis)
  - Potential remedies

Required by the project report: "至少给出3个失败样例或效果不理想样例"
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from src.preprocessing import to_grayscale
from src.edge_detection import apply_edge_detection
from src.segmentation import fixed_threshold, otsu_threshold, adaptive_threshold
from src.parking_detector import ParkingDetector
from src.license_plate import LicensePlateEnhancer
from src.evaluation import Evaluator
from src.visualization import ResultVisualizer


def analyze_failure_cases():
    """
    Analyze failure cases systematically.

    Creates a comprehensive failure case document with images showing
    exactly where and why each failure occurred.
    """
    synthetic_dir = Path("data/synthetic")
    if not synthetic_dir.exists():
        print("ERROR: No synthetic data. Run 'python src/main.py --generate-synthetic' first.")
        return

    images = sorted(synthetic_dir.glob("*.png"))
    if len(images) < 3:
        print("ERROR: Need at least 3 images for failure analysis.")
        return

    visualizer = ResultVisualizer()
    evaluator = Evaluator()

    all_failures = []

    for img_path in images:
        print(f"\nAnalyzing failure cases in: {img_path.name}")
        img = cv2.imread(str(img_path))
        gray = to_grayscale(img)

        output_dir = f"data/outputs/{img_path.stem}/failures"
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------------
        # Failure Case 1: Fixed threshold failure under uneven illumination
        # ------------------------------------------------------------------
        # Simulate uneven illumination by adding a gradient
        h, w = gray.shape
        y_gradient = np.linspace(0.3, 1.0, h).reshape(-1, 1)
        x_gradient = np.linspace(0.5, 1.0, w).reshape(1, -1)
        gradient = (y_gradient @ x_gradient)
        uneven_gray = np.clip(gray.astype(np.float64) * gradient, 0, 255).astype(np.uint8)

        fixed_bin = fixed_threshold(uneven_gray, thresh=127)
        otsu_bin, otsu_t = otsu_threshold(uneven_gray)
        adaptive_bin = adaptive_threshold(uneven_gray)

        # Comparison figure
        comparison = {
            "uneven_input": uneven_gray,
            f"fixed_thresh=127": fixed_bin,
            f"otsu_T={otsu_t}": otsu_bin,
            "adaptive": adaptive_bin,
        }

        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for ax, (name, im) in zip(axes, comparison.items()):
            ax.imshow(im, cmap='gray')
            ax.set_title(name, fontsize=9)
            ax.axis('off')
        fig.suptitle("Failure Case 1: Fixed Threshold Under Uneven Illumination",
                     fontsize=11, fontweight='bold')
        fig.tight_layout()
        fig.savefig(f"{output_dir}/failure_01_uneven_threshold.png", dpi=150)
        plt.close(fig)

        all_failures.append({
            "id": 1,
            "title": "固定阈值在不均匀光照下的失效",
            "cause": ("固定阈值假设图像具有均匀的光照条件。当停车场图像存在"
                     "阴影或光照不均时，单一全局阈值无法正确处理整个图像："
                     "暗区的物体可能被错误分类为背景，亮区的地面可能被当作前景。"),
            "remedy": ("使用自适应阈值（局部阈值）或 Otsu 自动阈值可以部分"
                      "缓解光照不均问题。更彻底的解决方案包括同态滤波预处理"
                      "（压缩光照动态范围）或在频域中去除低频光照分量。"),
            "image": f"{output_dir}/failure_01_uneven_threshold.png",
        })

        # ------------------------------------------------------------------
        # Failure Case 2: Canny edge detection on low-contrast vehicles
        # ------------------------------------------------------------------
        # Reduce contrast to simulate dark vehicle on dark ground
        low_contrast = np.clip(gray.astype(np.float64) * 0.5 + 20, 0, 255).astype(np.uint8)

        canny_default = apply_edge_detection(low_contrast, "canny", low_thresh=50, high_thresh=150)
        canny_low = apply_edge_detection(low_contrast, "canny", low_thresh=15, high_thresh=45)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(low_contrast, cmap='gray')
        axes[0].set_title("Low-Contrast Input", fontsize=9)
        axes[0].axis('off')
        axes[1].imshow(canny_default, cmap='gray')
        axes[1].set_title("Canny (T=50/150) — Misses edges", fontsize=9)
        axes[1].axis('off')
        axes[2].imshow(canny_low, cmap='gray')
        axes[2].set_title("Canny (T=15/45) — Better detection", fontsize=9)
        axes[2].axis('off')
        fig.suptitle("Failure Case 2: Edge Detection on Low-Contrast Vehicles",
                     fontsize=11, fontweight='bold')
        fig.tight_layout()
        fig.savefig(f"{output_dir}/failure_02_low_contrast_edges.png", dpi=150)
        plt.close(fig)

        all_failures.append({
            "id": 2,
            "title": "低对比度场景下 Canny 边缘检测失效",
            "cause": ("Canny 的默认双阈值（低=50, 高=150）在低对比度图像中"
                     "可能无法检测到车辆边缘，因为弱边缘强度低于低阈值。"
                     "这导致边缘密度特征失效，停车位被错误判断为空位。"),
            "remedy": ("降低 Canny 阈值（如低=15, 高=45）可检测更多弱边缘，"
                      "但会增加噪声。更好的方案是先进行对比度拉伸或 CLAHE 增强，"
                      "然后再执行边缘检测。"),
            "image": f"{output_dir}/failure_02_low_contrast_edges.png",
        })

        # ------------------------------------------------------------------
        # Failure Case 3: License plate extraction on rotated/angled plate
        # ------------------------------------------------------------------
        enhancer = LicensePlateEnhancer()

        # Simulate a rotated plate scenario
        # Create a test plate region rotated by 30 degrees
        plate_img = np.zeros((60, 180, 3), dtype=np.uint8)
        plate_img[:] = (200, 200, 200)
        cv2.putText(plate_img, "AB12345", (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.rectangle(plate_img, (0, 0), (179, 59), (0, 0, 0), 2)

        # Rotate
        center = (90, 30)
        M_rot = cv2.getRotationMatrix2D(center, 25, 1.0)
        rotated_plate = cv2.warpAffine(plate_img, M_rot, (180, 60),
                                       borderValue=(128, 128, 128))

        # Enhanced (rotation not corrected)
        enhanced_no_rotate = enhancer.enhance_plate(rotated_plate)
        binary_no_rotate = enhancer.enhance_binary(rotated_plate)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(cv2.cvtColor(rotated_plate, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Rotated Plate (25°)", fontsize=9)
        axes[0].axis('off')
        axes[1].imshow(enhanced_no_rotate, cmap='gray')
        axes[1].set_title("Enhanced (no rotation correction)", fontsize=9)
        axes[1].axis('off')
        axes[2].imshow(binary_no_rotate, cmap='gray')
        axes[2].set_title("Binary — characters still slanted", fontsize=9)
        axes[2].axis('off')
        fig.suptitle("Failure Case 3: License Plate Enhancement with Rotation",
                     fontsize=11, fontweight='bold')
        fig.tight_layout()
        fig.savefig(f"{output_dir}/failure_03_rotated_plate.png", dpi=150)
        plt.close(fig)

        all_failures.append({
            "id": 3,
            "title": "倾斜车牌的区域提取与增强失败",
            "cause": ("当车辆停车角度不正或摄像头视角倾斜时，车牌在图像中呈现"
                     "旋转状态。基于水平矩形框的连通域分析无法准确定位旋转车牌，"
                     "宽高比特征也会严重偏离预期。增强后的车牌字符仍保持倾斜，"
                     "不便于观察。"),
            "remedy": ("可添加基于 Hough 线检测的倾斜校正：在车牌候选区中检测"
                      "直线，估计旋转角度，通过仿射变换将车牌旋转到水平方向"
                      "后再进行增强处理。也可以使用最小面积外接矩形代替轴对齐"
                      "矩形来更好地拟合旋转车牌区域。"),
            "image": f"{output_dir}/failure_03_rotated_plate.png",
        })

        # ------------------------------------------------------------------
        # Failure Case 4: Shadow misclassification (if applicable)
        # ------------------------------------------------------------------
        # Create a scenario with strong diagonal shadow across parking spaces
        shadow_mask = np.zeros_like(gray, dtype=np.float64)
        for y in range(h):
            shadow_x = int(w * 0.3 * y / h)
            shadow_mask[y, shadow_x:shadow_x + int(w * 0.25)] = 0.4

        shadowed_gray = np.clip(gray.astype(np.float64) * (1.0 - shadow_mask * 0.6),
                                0, 255).astype(np.uint8)

        # Edge detection on shadowed image
        shadow_edges = apply_edge_detection(shadowed_gray, "canny")

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].imshow(shadowed_gray, cmap='gray')
        axes[0].set_title("Image with Shadow", fontsize=9)
        axes[0].axis('off')
        axes[1].imshow(shadow_edges, cmap='gray')
        axes[1].set_title("Canny Edges — Shadow boundary detected", fontsize=9)
        axes[1].axis('off')
        fig.suptitle("Failure Case 4: Shadow-Induced Edge Artifacts",
                     fontsize=11, fontweight='bold')
        fig.tight_layout()
        fig.savefig(f"{output_dir}/failure_04_shadow_edges.png", dpi=150)
        plt.close(fig)

        all_failures.append({
            "id": 4,
            "title": "阴影导致的边缘密度误判",
            "cause": ("强阴影的边缘被 Canny 检测为高梯度区域，"
                     "导致阴影边界被误识别为车辆边缘。如果阴影恰好落在"
                     "空车位上，该车位的边缘密度会异常升高，被错误判断为占用。"),
            "remedy": ("使用同态滤波在频域中削弱低频光照变化（阴影属于低频成分），"
                      "在一定程度上减少阴影影响。同时可结合颜色信息或纹理特征"
                      "以更好地区分真实车辆边缘和阴影边界。"),
            "image": f"{output_dir}/failure_04_shadow_edges.png",
        })

    # ------------------------------------------------------------------
    # Write comprehensive failure case report
    # ------------------------------------------------------------------
    output_dir = "data/outputs/failure_analysis"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    report_path = f"{output_dir}/failure_case_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("  停车位占用检测与车牌增强 — 失败样例分析报告\n")
        f.write("=" * 60 + "\n\n")

        for case in all_failures:
            f.write(f"\n{'─' * 50}\n")
            f.write(f"失败样例 {case['id']}：{case['title']}\n")
            f.write(f"{'─' * 50}\n\n")
            f.write(f"原因分析：\n{case['cause']}\n\n")
            f.write(f"改进方案：\n{case['remedy']}\n\n")
            f.write(f"结果图：{case['image']}\n\n")

    print(f"\n{'='*60}")
    print(f"Failure case analysis complete.")
    print(f"  {len(all_failures)} failure cases documented.")
    print(f"  Report: {report_path}")
    print(f"  Images: data/outputs/*/failures/")

    return all_failures


def main():
    analyze_failure_cases()


if __name__ == "__main__":
    main()
