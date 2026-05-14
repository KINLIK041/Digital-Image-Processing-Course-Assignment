"""
Edge detection module.

Implements Sobel, Prewitt, Roberts, and Canny edge detectors.
Each method includes a manual convolution-based implementation to
demonstrate understanding of the underlying algorithms.
"""

import numpy as np
import cv2
from scipy.signal import convolve2d
from typing import Tuple


def _conv2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D convolution with 'same' output shape."""
    return convolve2d(image.astype(np.float64), kernel, mode='same', boundary='symm')


def sobel_edge(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sobel edge detector.

    Gx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    Gy = [[-1,-2,-1], [ 0, 0, 0], [ 1, 2, 1]]

    Magnitude = sqrt(Gx^2 + Gy^2), Direction = atan2(Gy, Gx)
    The 3x3 Sobel operator provides both smoothing (center-weighted) and
    gradient estimation.
    """
    Gx_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    Gy_kernel = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

    Gx = _conv2d(gray, Gx_kernel)
    Gy = _conv2d(gray, Gy_kernel)

    magnitude = np.sqrt(Gx**2 + Gy**2)
    magnitude = np.clip(magnitude, 0, 255).astype(np.uint8)
    direction = np.arctan2(Gy, Gx)

    return magnitude, Gx, Gy


def prewitt_edge(gray: np.ndarray) -> np.ndarray:
    """
    Prewitt edge detector.

    Gx = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]
    Gy = [[-1,-1,-1], [ 0, 0, 0], [ 1, 1, 1]]

    Simpler than Sobel (no center-weighting). More sensitive to noise
    but computationally lighter.
    """
    Gx_kernel = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    Gy_kernel = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)

    Gx = _conv2d(gray, Gx_kernel)
    Gy = _conv2d(gray, Gy_kernel)

    magnitude = np.sqrt(Gx**2 + Gy**2)
    return np.clip(magnitude, 0, 255).astype(np.uint8)


def roberts_edge(gray: np.ndarray) -> np.ndarray:
    """
    Roberts cross edge detector.

    Uses 2x2 diagonal kernels:
    Gx = [[1, 0], [0, -1]], Gy = [[0, 1], [-1, 0]]

    The smallest possible gradient operator — very fast but extremely
    sensitive to noise since there is no smoothing.
    """
    Gx_kernel = np.array([[1, 0], [0, -1]], dtype=np.float64)
    Gy_kernel = np.array([[0, 1], [-1, 0]], dtype=np.float64)

    Gx = _conv2d(gray, Gx_kernel)
    Gy = _conv2d(gray, Gy_kernel)

    magnitude = np.sqrt(Gx**2 + Gy**2)
    return np.clip(magnitude, 0, 255).astype(np.uint8)


def canny_edge(
    gray: np.ndarray,
    low_thresh: float = 50,
    high_thresh: float = 150,
    sigma: float = 1.4,
) -> np.ndarray:
    """
    Canny edge detector — manual implementation.

    Steps:
    1. Gaussian smoothing to reduce noise
    2. Compute gradient magnitude and direction (Sobel)
    3. Non-maximum suppression — thin edges to 1px width
    4. Double thresholding — classify strong/weak edges
    5. Edge tracking by hysteresis — weak edges adjacent to strong edges survive

    Canny produces the cleanest, thinnest edges among the four methods
    at the cost of more computation and two parameters to tune.
    """
    # Step 1: Gaussian blur
    ksize = int(6 * sigma + 1)
    if ksize % 2 == 0:
        ksize += 1
    smoothed = cv2.GaussianBlur(gray, (ksize, ksize), sigma)

    # Step 2: Gradients via Sobel
    Gx_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    Gy_kernel = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

    Gx = _conv2d(smoothed, Gx_kernel)
    Gy = _conv2d(smoothed, Gy_kernel)

    magnitude = np.sqrt(Gx**2 + Gy**2)
    direction = np.arctan2(Gy, Gx)

    # Step 3: Non-maximum suppression
    M, N = magnitude.shape
    nms = np.zeros((M, N), dtype=np.float64)

    # Quantize gradient direction to 4 sectors: 0°, 45°, 90°, 135°
    angle = direction * 180.0 / np.pi
    angle[angle < 0] += 180

    for i in range(1, M - 1):
        for j in range(1, N - 1):
            # Sector 0: 0° (horizontal edge, compare left-right)
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q = magnitude[i, j+1]
                r = magnitude[i, j-1]
            # Sector 1: 45° (diagonal, compare opposite corners)
            elif 22.5 <= angle[i, j] < 67.5:
                q = magnitude[i+1, j-1]
                r = magnitude[i-1, j+1]
            # Sector 2: 90° (vertical edge, compare top-bottom)
            elif 67.5 <= angle[i, j] < 112.5:
                q = magnitude[i+1, j]
                r = magnitude[i-1, j]
            # Sector 3: 135° (diagonal, compare opposite corners)
            else:
                q = magnitude[i-1, j-1]
                r = magnitude[i+1, j+1]

            if magnitude[i, j] >= q and magnitude[i, j] >= r:
                nms[i, j] = magnitude[i, j]

    # Step 4: Double thresholding
    strong = nms >= high_thresh
    weak = (nms >= low_thresh) & (nms < high_thresh)

    # Step 5: Edge tracking by hysteresis
    edges = np.zeros((M, N), dtype=np.uint8)
    edges[strong] = 255

    # Iterate through weak edges — promote to strong if 8-connected to strong
    for i in range(1, M - 1):
        for j in range(1, N - 1):
            if weak[i, j]:
                # Check 8-neighborhood for a strong edge
                if np.any(strong[i-1:i+2, j-1:j+2]):
                    edges[i, j] = 255

    return edges


def canny_edge_cv2(
    gray: np.ndarray,
    low_thresh: float = 50,
    high_thresh: float = 150,
) -> np.ndarray:
    """OpenCV Canny wrapper for comparison with manual implementation."""
    return cv2.Canny(gray, low_thresh, high_thresh)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

METHODS = {
    "sobel": lambda gray: sobel_edge(gray)[0],
    "prewitt": lambda gray: prewitt_edge(gray),
    "roberts": lambda gray: roberts_edge(gray),
    "canny": lambda gray: canny_edge(gray),
}


def apply_edge_detection(gray: np.ndarray, method_name: str, **kwargs) -> np.ndarray:
    """
    Apply a named edge detection method.

    Args:
        gray: Grayscale uint8 image.
        method_name: "sobel", "prewitt", "roberts", or "canny".
        **kwargs: Passed to the method (e.g., low_thresh, high_thresh for canny).

    Returns:
        Edge magnitude/intensity image (uint8).
    """
    if method_name not in METHODS:
        raise ValueError(f"Unknown edge method: {method_name}. "
                         f"Available: {list(METHODS.keys())}")
    return METHODS[method_name](gray)
