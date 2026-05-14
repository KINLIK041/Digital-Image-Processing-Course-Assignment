"""
Frequency domain processing module.

Implements FFT-based filters with manually constructed masks:
- Ideal low-pass filter
- Butterworth low-pass filter
- Gaussian low-pass filter
- High-frequency emphasis filter
- Homomorphic filter

All filters operate in the frequency domain via:
  G(u,v) = F(u,v) * H(u,v)
  g(x,y) = IFFT[G(u,v)]

Key concept: Low frequencies = smooth regions (background),
             High frequencies = edges, noise, fine details.
"""

import numpy as np
from numpy.fft import fft2, fftshift, ifft2, ifftshift
from typing import Tuple


def _meshgrid(shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Create frequency coordinate meshgrid centered at (0, 0)."""
    M, N = shape
    u = np.arange(M) - M // 2
    v = np.arange(N) - N // 2
    U, V = np.meshgrid(v, u)  # Note: swapped for (row, col) convention
    D = np.sqrt(U**2 + V**2)
    return U, V, D


def compute_spectrum(gray: np.ndarray) -> np.ndarray:
    """Compute centered magnitude spectrum for display."""
    F = fft2(gray.astype(np.float64))
    F_shifted = fftshift(F)
    magnitude = np.abs(F_shifted)
    return np.log(1 + magnitude)


def _apply_filter(gray: np.ndarray, H: np.ndarray) -> np.ndarray:
    """
    Apply frequency domain filter H to grayscale image.

    Steps:
      1. F(x,y) → FFT → F(u,v)
      2. G(u,v) = F(u,v) * H(u,v)
      3. G(u,v) → IFFT → g(x,y)
      4. Take real part, clip to [0, 255]
    """
    F = fft2(gray.astype(np.float64))
    F_shifted = fftshift(F)
    G_shifted = F_shifted * H
    G = ifftshift(G_shifted)
    g = np.real(ifft2(G))
    return np.clip(g, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Low-pass filters — retain smooth regions, suppress noise/texture
# ---------------------------------------------------------------------------

def ideal_lowpass_filter(shape: Tuple[int, int], cutoff: float) -> np.ndarray:
    """
    Ideal low-pass filter.

    H(u,v) = 1  if D(u,v) <= cutoff
    H(u,v) = 0  if D(u,v) >  cutoff

    Sharp cutoff causes ringing artifacts (Gibbs phenomenon) in the
    spatial domain due to the sinc-shaped impulse response.
    """
    _, _, D = _meshgrid(shape)
    H = np.zeros(shape, dtype=np.float64)
    H[D <= cutoff] = 1.0
    return H


def butterworth_lowpass_filter(
    shape: Tuple[int, int], cutoff: float, order: int = 2
) -> np.ndarray:
    """
    Butterworth low-pass filter.

    H(u,v) = 1 / [1 + (D(u,v)/cutoff)^(2n)]

    Smooth transition band. No ringing at n=1; mild ringing at n=2;
    approaches ideal as n→∞. The order n controls the roll-off steepness.
    """
    _, _, D = _meshgrid(shape)
    D = np.maximum(D, 1e-10)  # Avoid div by zero
    return 1.0 / (1.0 + (D / cutoff) ** (2 * order))


def gaussian_lowpass_filter(shape: Tuple[int, int], cutoff: float) -> np.ndarray:
    """
    Gaussian low-pass filter.

    H(u,v) = exp(-D(u,v)^2 / (2 * cutoff^2))

    Smooth, monotonic decay. The Gaussian's spatial counterpart is also
    Gaussian, so there are zero ringing artifacts. The cutoff parameter
    controls where the response drops to exp(-0.5) ≈ 0.607.
    """
    _, _, D = _meshgrid(shape)
    return np.exp(-(D**2) / (2.0 * cutoff**2))


# ---------------------------------------------------------------------------
# High-frequency emphasis — sharpen edges and enhance detail
# ---------------------------------------------------------------------------

def high_frequency_emphasis_filter(
    shape: Tuple[int, int],
    cutoff: float,
    alpha: float = 0.5,
    beta: float = 2.0,
) -> np.ndarray:
    """
    High-frequency emphasis filter.

    H_emph(u,v) = alpha + beta * H_hp(u,v)

    where H_hp = 1 - H_glp(u,v) (Gaussian high-pass).

    alpha: controls how much DC (low freq) is preserved (prevents total
           darkening of smooth regions).
    beta:  controls how much high frequencies are boosted.

    Typical values: alpha=0.5, beta=2.0 for moderate sharpening.
    """
    H_glp = gaussian_lowpass_filter(shape, cutoff)
    H_ghp = 1.0 - H_glp
    return alpha + beta * H_ghp


def homomorphic_filter(
    shape: Tuple[int, int],
    cutoff: float,
    gamma_H: float = 2.0,
    gamma_L: float = 0.5,
    c: float = 1.0,
) -> np.ndarray:
    """
    Homomorphic filter for simultaneous dynamic range compression
    and contrast enhancement.

    H(u,v) = (gamma_H - gamma_L) * [1 - exp(-c * D^2/cutoff^2)] + gamma_L

    gamma_H > 1: boost high frequencies (enhance detail)
    gamma_L < 1: attenuate low frequencies (compress dynamic range)

    Applied in log-space:
      ln(f) → FFT → H * FFT[ln(f)] → IFFT → exp()

    This separates illumination (low-freq) from reflectance (high-freq)
    components, compressing the former and enhancing the latter.
    """
    _, _, D = _meshgrid(shape)
    D2 = D**2
    return (gamma_H - gamma_L) * (1.0 - np.exp(-c * D2 / (cutoff**2))) + gamma_L


# ---------------------------------------------------------------------------
# Full processing functions
# ---------------------------------------------------------------------------

def apply_lowpass(gray: np.ndarray, method: str, cutoff: float, **kwargs) -> np.ndarray:
    """
    Apply a low-pass filter to a grayscale image.

    Args:
        gray: Grayscale uint8 image.
        method: "ideal", "butterworth", or "gaussian".
        cutoff: Cutoff frequency radius (pixels from center).
        **kwargs: e.g., order for Butterworth.

    Returns:
        Filtered uint8 image.
    """
    if method == "ideal":
        H = ideal_lowpass_filter(gray.shape, cutoff)
    elif method == "butterworth":
        order = kwargs.get("order", 2)
        H = butterworth_lowpass_filter(gray.shape, cutoff, order)
    elif method == "gaussian":
        H = gaussian_lowpass_filter(gray.shape, cutoff)
    else:
        raise ValueError(f"Unknown LP method: {method}")
    return _apply_filter(gray, H)


def apply_high_freq_emphasis(
    gray: np.ndarray, cutoff: float, alpha: float = 0.5, beta: float = 2.0
) -> np.ndarray:
    """Apply high-frequency emphasis filter."""
    H = high_frequency_emphasis_filter(gray.shape, cutoff, alpha, beta)
    return _apply_filter(gray, H)


def apply_homomorphic(
    gray: np.ndarray,
    cutoff: float,
    gamma_H: float = 2.0,
    gamma_L: float = 0.5,
    c: float = 1.0,
) -> np.ndarray:
    """
    Apply homomorphic filtering in the log-spectral domain.

    Process:
      1. s(x,y) = ln(1 + f(x,y))
      2. S(u,v) = FFT[s(x,y)]
      3. T(u,v) = H(u,v) * S(u,v)
      4. t(x,y) = IFFT[T(u,v)]
      5. g(x,y) = exp(t(x,y)) - 1
    """
    f = gray.astype(np.float64)
    s = np.log1p(f)

    F = fft2(s)
    F_shifted = fftshift(F)

    H = homomorphic_filter(gray.shape, cutoff, gamma_H, gamma_L, c)
    G_shifted = F_shifted * H
    G = ifftshift(G_shifted)

    t = np.real(ifft2(G))
    g = np.expm1(t)
    return np.clip(g, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def apply_frequency_method(
    gray: np.ndarray,
    method_name: str,
    cutoff: float = 50,
    **kwargs,
) -> np.ndarray:
    """
    Apply a named frequency domain method.

    Args:
        gray: Grayscale uint8 image.
        method_name: One of:
            "ideal_lp", "butterworth_lp", "gaussian_lp",
            "high_freq_emphasis", "homomorphic".
        cutoff: Cutoff frequency (for all methods).

    Returns:
        Processed uint8 image.
    """
    method_map = {
        "ideal_lp": lambda: apply_lowpass(gray, "ideal", cutoff),
        "butterworth_lp": lambda: apply_lowpass(gray, "butterworth", cutoff, **kwargs),
        "gaussian_lp": lambda: apply_lowpass(gray, "gaussian", cutoff),
        "high_freq_emphasis": lambda: apply_high_freq_emphasis(gray, cutoff, **kwargs),
        "homomorphic": lambda: apply_homomorphic(gray, cutoff, **kwargs),
    }
    if method_name not in method_map:
        raise ValueError(f"Unknown frequency method: {method_name}. "
                         f"Available: {list(method_map.keys())}")
    return method_map[method_name]()
