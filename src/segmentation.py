"""
Image segmentation and object extraction module.

Implements: fixed threshold, Otsu's method (manual between-class variance),
adaptive threshold, region growing, and connected component analysis.
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque


def fixed_threshold(gray: np.ndarray, thresh: int = 127) -> np.ndarray:
    """
    Global fixed threshold binarization.

    out(x,y) = 255 if in(x,y) > thresh else 0
    Simple and fast, but fails under uneven illumination.
    """
    binary = (gray > thresh).astype(np.uint8) * 255
    return binary


def otsu_threshold(gray: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Otsu's automatic thresholding — manual implementation.

    Finds the threshold t that maximizes between-class variance:
      sigma_b^2(t) = w0(t) * w1(t) * (mu0(t) - mu1(t))^2

    where:
      w0(t) = sum of probabilities for [0..t]
      w1(t) = 1 - w0(t)
      mu0(t) = conditional mean for class 0
      mu1(t) = conditional mean for class 1

    Otsu works well when the histogram is bimodal (distinct foreground/background).
    """
    hist, _ = np.histogram(gray.flatten(), 256, [0, 256])
    total = gray.size

    prob = hist / total
    cum_prob = np.cumsum(prob)
    cum_mean = np.cumsum(np.arange(256) * prob)

    global_mean = np.sum(np.arange(256) * prob)

    best_t = 0
    max_variance = 0

    for t in range(1, 255):
        w0 = cum_prob[t]
        w1 = 1.0 - w0
        if w0 == 0 or w1 == 0:
            continue
        mu0 = cum_mean[t] / w0
        mu1 = (global_mean - cum_mean[t]) / w1
        variance = w0 * w1 * (mu0 - mu1) ** 2
        if variance > max_variance:
            max_variance = variance
            best_t = t

    binary = (gray > best_t).astype(np.uint8) * 255
    return binary, best_t


def adaptive_threshold(
    gray: np.ndarray, block_size: int = 11, C: int = 2
) -> np.ndarray:
    """
    Adaptive (local) mean thresholding.

    For each pixel: threshold = mean(block) - C
    Each region gets its own threshold, handling uneven illumination.

    Uses integral images for O(1) per-pixel block mean computation.
    """
    if block_size % 2 == 0:
        block_size += 1

    # Compute integral image
    integral = cv2.integral(gray.astype(np.float64))
    half = block_size // 2
    h, w = gray.shape
    result = np.zeros_like(gray)

    for y in range(h):
        y0 = max(0, y - half)
        y1 = min(h, y + half + 1)
        for x in range(w):
            x0 = max(0, x - half)
            x1 = min(w, x + half + 1)
            area = (y1 - y0) * (x1 - x0)
            block_sum = (integral[y1, x1] - integral[y0, x1]
                         - integral[y1, x0] + integral[y0, x0])
            block_mean = block_sum / area
            result[y, x] = 255 if gray[y, x] > (block_mean - C) else 0

    return result.astype(np.uint8)


def region_growing(
    gray: np.ndarray,
    seeds: List[Tuple[int, int]],
    threshold: float = 10.0,
) -> np.ndarray:
    """
    Region growing segmentation.

    Starting from seed points, iteratively adds 4-connected neighbors
    whose intensity differs from the current region mean by less than
    the threshold.

    Args:
        gray: Grayscale image.
        seeds: List of (row, col) seed coordinates.
        threshold: Maximum intensity difference to join region.

    Returns:
        Binary mask of the grown region.
    """
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    visited = np.zeros((h, w), dtype=bool)

    if not seeds:
        return mask

    queue = deque(seeds)
    region_sum = 0.0
    region_count = 0

    # Initialize region mean from seeds
    for r, c in seeds:
        if 0 <= r < h and 0 <= c < w:
            mask[r, c] = 255
            visited[r, c] = True
            region_sum += float(gray[r, c])
            region_count += 1

    if region_count == 0:
        return mask

    region_mean = region_sum / region_count

    while queue:
        r, c = queue.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc]:
                visited[nr, nc] = True
                if abs(float(gray[nr, nc]) - region_mean) <= threshold:
                    mask[nr, nc] = 255
                    queue.append((nr, nc))
                    region_sum += float(gray[nr, nc])
                    region_count += 1
                    region_mean = region_sum / region_count

    return mask


def connected_component_analysis(
    binary: np.ndarray, connectivity: int = 8
) -> Tuple[np.ndarray, int, List[Dict]]:
    """
    Two-pass connected component labeling.

    Pass 1: Scan top-left to bottom-right, assign provisional labels.
            Record equivalences when adjacent labels differ.
    Pass 2: Resolve equivalences with union-find, assign final labels.

    Args:
        binary: Binary image (0/255).
        connectivity: 4 or 8.

    Returns:
        (label_map, num_components, component_stats)
        stats: [{label, area, centroid, bbox}, ...]
    """
    h, w = binary.shape
    labels = np.zeros((h, w), dtype=np.int32)
    next_label = 1
    equivalences = {}

    def find_root(lbl):
        while equivalences.get(lbl, lbl) != lbl:
            lbl = equivalences[lbl]
        return lbl

    # Pass 1
    for r in range(h):
        for c in range(w):
            if binary[r, c] == 0:
                continue

            neighbors = []
            if c > 0 and labels[r, c - 1] > 0:
                neighbors.append(labels[r, c - 1])
            if r > 0 and labels[r - 1, c] > 0:
                neighbors.append(labels[r - 1, c])

            if connectivity == 8:
                if r > 0 and c > 0 and labels[r - 1, c - 1] > 0:
                    neighbors.append(labels[r - 1, c - 1])
                if r > 0 and c < w - 1 and labels[r - 1, c + 1] > 0:
                    neighbors.append(labels[r - 1, c + 1])

            if not neighbors:
                labels[r, c] = next_label
                equivalences[next_label] = next_label
                next_label += 1
            else:
                min_label = min(neighbors)
                labels[r, c] = min_label
                for nb in neighbors:
                    root_nb = find_root(nb)
                    if root_nb != min_label:
                        equivalences[root_nb] = find_root(min_label)

    # Pass 2: Resolve equivalences
    label_remap = {}
    for r in range(h):
        for c in range(w):
            lbl = labels[r, c]
            if lbl > 0:
                root = find_root(lbl)
                if root not in label_remap:
                    label_remap[root] = len(label_remap) + 1
                labels[r, c] = label_remap[root]

    num_components = len(label_remap)

    # Compute stats
    stats = []
    for comp_id in range(1, num_components + 1):
        mask = labels == comp_id
        ys, xs = np.where(mask)
        if len(ys) == 0:
            continue
        area = len(ys)
        cy, cx = ys.mean(), xs.mean()
        y0, y1 = ys.min(), ys.max()
        x0, x1 = xs.min(), xs.max()
        stats.append({
            "label": comp_id,
            "area": area,
            "centroid": (cy, cx),
            "bbox": (y0, x0, y1, x1),
        })

    return labels, num_components, stats


def connected_component_filter(
    binary: np.ndarray,
    min_area: int = 100,
    max_area: Optional[int] = None,
    min_aspect_ratio: float = 0.0,
    max_aspect_ratio: float = float('inf'),
) -> np.ndarray:
    """
    Filter connected components by area and aspect ratio.
    Returns a binary mask with only the qualifying components.
    """
    _, num, stats = connected_component_analysis(binary)

    mask = np.zeros_like(binary)
    for comp in stats:
        area = comp["area"]
        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue

        y0, x0, y1, x1 = comp["bbox"]
        h = y1 - y0
        w = x1 - x0
        if w == 0:
            continue
        ar = h / w

        if ar < min_aspect_ratio or ar > max_aspect_ratio:
            continue

        cy, cx = comp["centroid"]
        mask[int(cy), int(cx)] = 255  # Mark centroid for reference

    return mask


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

METHODS = {
    "fixed": lambda img: fixed_threshold(img),
    "otsu": lambda img: otsu_threshold(img)[0],
    "adaptive": lambda img: adaptive_threshold(img),
    "cca": lambda img: connected_component_analysis(img)[0],
}


def apply_segmentation(
    img: np.ndarray, method_name: str, **kwargs
) -> np.ndarray:
    """
    Apply a named segmentation method.

    Args:
        img: Input image (uint8, typically grayscale or edge map).
        method_name: "fixed", "otsu", "adaptive", "cca", "region_growing".
        **kwargs: Method-specific parameters.

    Returns:
        Binary image or labeled image (uint8).
    """
    if method_name not in METHODS:
        raise ValueError(f"Unknown segmentation method: {method_name}. "
                         f"Available: {list(METHODS.keys())}")
    return METHODS[method_name](img)
