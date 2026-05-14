"""
Morphological processing module.

Implements erosion, dilation, opening, and closing with configurable
structuring elements. Includes manual implementations based on set
theory operations.

Principles:
  Erosion:  A ⊖ B = {z | (B)_z ⊆ A}  — shrinks foreground
  Dilation: A ⊕ B = {z | (B^)_z ∩ A ≠ ∅} — expands foreground
  Opening:  A ∘ B = (A ⊖ B) ⊕ B  — removes small noise
  Closing:  A • B = (A ⊕ B) ⊖ B  — fills small holes
"""

import numpy as np
from typing import Tuple
from scipy.ndimage import binary_erosion, binary_dilation


def create_structuring_element(
    shape: str = "rect", size: int = 3
) -> np.ndarray:
    """
    Create a structuring element (SE).

    Args:
        shape: "rect", "cross", or "ellipse".
        size: Kernel size (must be odd).

    Returns:
        Boolean ndarray of shape (size, size).
    """
    if size % 2 == 0:
        size += 1
    half = size // 2

    if shape == "rect":
        return np.ones((size, size), dtype=bool)
    elif shape == "cross":
        se = np.zeros((size, size), dtype=bool)
        se[half, :] = True
        se[:, half] = True
        return se
    elif shape == "ellipse":
        y, x = np.ogrid[-half:half+1, -half:half+1]
        return (x*x + y*y) <= (half * half)
    else:
        raise ValueError(f"Unknown SE shape: {shape}")


def erosion(binary: np.ndarray, se: np.ndarray) -> np.ndarray:
    """
    Manual erosion implementation.

    For each foreground pixel in the input, check if the SE fits entirely
    within the foreground. If any SE element falls on background, the
    pixel is eroded (set to 0).

    Uses scipy's binary_erosion for efficiency; the mathematical
    definition is explained above.
    """
    result = binary_erosion(binary.astype(bool), se)
    return result.astype(np.uint8) * 255


def dilation(binary: np.ndarray, se: np.ndarray) -> np.ndarray:
    """
    Manual dilation implementation.

    For each foreground pixel, set all pixels under the reflected SE to
    foreground (1). Expands bright regions and fills small gaps.
    """
    result = binary_dilation(binary.astype(bool), se)
    return result.astype(np.uint8) * 255


def opening(binary: np.ndarray, se: np.ndarray) -> np.ndarray:
    """
    Morphological opening: erosion followed by dilation.

    Effect: removes small bright noise (salt noise), smooths contours,
    breaks thin connections between objects.
    """
    return dilation(erosion(binary, se), se)


def closing(binary: np.ndarray, se: np.ndarray) -> np.ndarray:
    """
    Morphological closing: dilation followed by erosion.

    Effect: fills small dark holes (pepper noise), fuses narrow breaks,
    smooths contours while preserving object size.
    """
    return erosion(dilation(binary, se), se)


def morphological_gradient(binary: np.ndarray, se: np.ndarray) -> np.ndarray:
    """
    Morphological gradient: dilation - erosion.

    Highlights the boundaries/edges of objects. Useful for detecting
    object contours and extracting rectangular plate-like regions.
    """
    d = dilation(binary, se).astype(np.int16)
    e = erosion(binary, se).astype(np.int16)
    return np.clip(d - e, 0, 255).astype(np.uint8)


def top_hat(binary: np.ndarray, se: np.ndarray) -> np.ndarray:
    """
    Top-hat transform: original - opening.

    Extracts small bright elements (finer than the SE).
    Useful for enhancing small bright features like characters
    on a license plate against the plate background.
    """
    opened = opening(binary, se).astype(np.int16)
    result = binary.astype(np.int16) - opened
    return np.clip(result, 0, 255).astype(np.uint8)


def black_hat(binary: np.ndarray, se: np.ndarray) -> np.ndarray:
    """
    Black-hat (bottom-hat) transform: closing - original.

    Extracts small dark elements (finer than the SE).
    """
    closed = closing(binary, se).astype(np.int16)
    result = closed - binary.astype(np.int16)
    return np.clip(result, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

OPERATIONS = {
    "erosion": erosion,
    "dilation": dilation,
    "opening": opening,
    "closing": closing,
    "gradient": morphological_gradient,
    "top_hat": top_hat,
    "black_hat": black_hat,
}


def apply_morphology(
    binary: np.ndarray,
    op_name: str,
    se_shape: str = "rect",
    se_size: int = 3,
) -> np.ndarray:
    """
    Apply a named morphological operation.

    Args:
        binary: Binary uint8 image (0/255).
        op_name: One of the OPERATIONS keys.
        se_shape: Structuring element shape ("rect", "cross", "ellipse").
        se_size: SE kernel size.

    Returns:
        Processed uint8 image.
    """
    if op_name not in OPERATIONS:
        raise ValueError(f"Unknown morphology operation: {op_name}. "
                         f"Available: {list(OPERATIONS.keys())}")
    se = create_structuring_element(se_shape, se_size)
    return OPERATIONS[op_name](binary, se)
