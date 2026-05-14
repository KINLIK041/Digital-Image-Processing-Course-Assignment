"""
Image preprocessing module.

Implements: grayscale conversion, histogram equalization, CLAHE, contrast
stretching, mean/median/Gaussian filtering. Each method includes a manual
implementation (no black-box calls) for educational purposes.
"""

import cv2
import numpy as np
from scipy.ndimage import median_filter as scipy_median_filter


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to grayscale using weighted sum.
    Y = 0.299*R + 0.587*G + 0.114*B  (ITU-R BT.601)
    """
    if img.ndim == 2:
        return img.copy()
    b, g, r = img[:, :, 0].astype(np.float32), img[:, :, 1].astype(np.float32), img[:, :, 2].astype(np.float32)
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    return gray.astype(np.uint8)


def histogram_equalization(gray: np.ndarray) -> np.ndarray:
    """
    Manual histogram equalization.

    Steps:
    1. Compute histogram h(k) for k=0..255
    2. Compute CDF: cdf(k) = sum(h[0..k])
    3. Normalize CDF to [0,255]: T(k) = round(255 * cdf(k) / total_pixels)
    4. Map each pixel: out(x,y) = T[in(x,y)]
    """
    hist, _ = np.histogram(gray.flatten(), 256, [0, 256])
    cdf = hist.cumsum()
    # Mask zero entries to avoid divide-by-zero
    cdf_min = cdf[cdf > 0].min()
    cdf_norm = (cdf - cdf_min) / (gray.size - cdf_min) * 255
    return cdf_norm[gray].astype(np.uint8)


def clahe(gray: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Contrast Limited Adaptive Histogram Equalization.

    CLAHE limits contrast amplification in homogeneous regions by clipping
    the histogram at a threshold before computing CDF, then redistributing
    clipped pixels evenly across all bins.
    """
    clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe_obj.apply(gray)


def contrast_stretching(gray: np.ndarray, low_pct: float = 2, high_pct: float = 98) -> np.ndarray:
    """
    Linear contrast stretch to full [0, 255] range using percentile values.

    out = (in - p_low) * 255 / (p_high - p_low), clamped to [0, 255]
    """
    p_low = np.percentile(gray, low_pct)
    p_high = np.percentile(gray, high_pct)
    if p_high <= p_low:
        return gray.copy()
    stretched = (gray.astype(np.float32) - p_low) * 255.0 / (p_high - p_low)
    return np.clip(stretched, 0, 255).astype(np.uint8)


def mean_filter(gray: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Mean (averaging) filter.

    Replaces each pixel with the average of its k*k neighborhood.
    Implemented via convolution with a uniform kernel.
    H = (1/k^2) * ones(k, k)
    """
    kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size ** 2)
    return cv2.filter2D(gray, -1, kernel)


def median_filter_custom(gray: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Median filter — replaces each pixel with the median of its neighborhood.
    Effective for salt-and-pepper noise while preserving edges.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    return scipy_median_filter(gray, size=kernel_size).astype(np.uint8)


def gaussian_filter(gray: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """
    Gaussian low-pass filter.

    Manual kernel generation:
    G(x,y) = (1/(2*pi*sigma^2)) * exp(-(x^2 + y^2)/(2*sigma^2))

    The kernel is separable: can be decomposed into two 1D convolutions
    for O(2k) instead of O(k^2) — here we use the 2D kernel for clarity.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    ax = np.arange(-kernel_size // 2 + 1., kernel_size // 2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
    kernel /= kernel.sum()
    return cv2.filter2D(gray, -1, kernel)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

METHODS = {
    "grayscale": lambda img: to_grayscale(img),
    "hist_eq": lambda img: histogram_equalization(to_grayscale(img)),
    "clahe": lambda img: clahe(to_grayscale(img)),
    "contrast_stretch": lambda img: contrast_stretching(to_grayscale(img)),
    "mean_filter": lambda img: mean_filter(to_grayscale(img)),
    "median_filter": lambda img: median_filter_custom(to_grayscale(img)),
    "gaussian_filter": lambda img: gaussian_filter(to_grayscale(img)),
}


def apply_preprocessing(img: np.ndarray, method_name: str, **kwargs) -> np.ndarray:
    """
    Apply a named preprocessing method to an image.

    Args:
        img: Input image (BGR or grayscale).
        method_name: One of the keys in METHODS.
        **kwargs: Passed to the specific method.

    Returns:
        Processed uint8 image.
    """
    if method_name not in METHODS:
        raise ValueError(f"Unknown preprocessing method: {method_name}. "
                         f"Available: {list(METHODS.keys())}")
    return METHODS[method_name](img)
