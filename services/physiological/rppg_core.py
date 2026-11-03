"""rPPG signal extraction from facial video (POS / CHROM / Green algorithms).

Implements the classic Plane-Orthogonal-to-Skin (POS) method and the CHROM
method directly with NumPy so the platform works without any external rPPG
package, while the rPPG-Toolbox / NFI adapters can replace it with the
upstream implementations when weights are available.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from services.core.logging import get_logger

logger = get_logger(__name__)


def to_gray(video: np.ndarray) -> np.ndarray:
    """(T, H, W, 3) -> (T, H, W) float32."""
    arr = np.asarray(video, dtype=np.float32)
    if arr.ndim == 4:
        return arr.mean(axis=3)
    if arr.ndim == 2:
        return arr
    return arr


def crop_forehead_and_cheeks(gray: np.ndarray) -> np.ndarray:
    """Return a rough forehead/cheek ROI per frame (T, H, W)."""
    t, h, w = gray.shape
    y0, y1 = int(0.15 * h), int(0.75 * h)
    x0, x1 = int(0.20 * w), int(0.80 * w)
    return gray[:, y0:y1, x0:x1]


def pos_rppg(video: np.ndarray, fps: float) -> np.ndarray:
    """Plane-Orthogonal-to-Skin (POS) rPPG.

    Reference: Wang et al., "Physiological Representation of Face Video
    using Plane Orthogonal to Skin Axis", IEEE TMM 2016.

    Algorithm
    ---------
    1. Build the spatio-temporal RGB tensor ``Y`` (T, N, 3) of the ROI and
       remove the per-pixel temporal mean (kills static colour / lighting).
    2. Spatially project every frame onto the polynomial basis {1, x, y} and
       accumulate the covariance of the projected coefficients.
    3. The dominant eigenvector of that covariance is the temporal projection
       axis ``h`` over the RGB channels.
    4. Project the mean-removed RGB tensor onto ``h`` to obtain the pulse.
    """
    arr = np.asarray(video, dtype=np.float32)
    if arr.ndim != 4:
        return np.zeros(0, dtype=np.float32)
    t = arr.shape[0]
    if t < 3:
        return np.zeros(0, dtype=np.float32)

    roi = _crop_rgb_roi(arr)
    roi = _downsample_rgb(roi, max_side=48)
    t, h, w = roi.shape[:3]
    n = h * w
    if n < 10:
        return np.zeros(0, dtype=np.float32)

    # (1) spatio-temporal tensor (T, N, 3) with temporal mean removed
    y = roi.reshape(t, n, 3)
    y = y - y.mean(axis=0, keepdims=True)

    # (2) spatial projection coefficients per frame
    yy, xx = np.mgrid[0:h, 0:w]
    x_flat = (xx / max(1, w - 1)).reshape(-1).astype(np.float64)
    y_flat = (yy / max(1, h - 1)).reshape(-1).astype(np.float64)
    basis = np.stack([np.ones(n), x_flat, y_flat], axis=1)  # (N, 3)
    try:
        basis_pinv = np.linalg.pinv(basis)  # (3, N)
    except np.linalg.LinAlgError:
        return np.zeros(0, dtype=np.float32)

    covariance = np.zeros((3, 3), dtype=np.float64)
    projections = []
    for frame_index in range(t):
        # (3 x 3): coefficients of the RGB channels on the spatial basis
        coeff = basis_pinv @ y[frame_index]  # (3, 3)
        coeff = coeff - coeff.mean()
        projections.append(coeff)
        covariance += coeff @ coeff.T
    covariance /= t

    # (3) dominant eigenvector = temporal projection axis over RGB
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        h_axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    except np.linalg.LinAlgError:
        return np.zeros(0, dtype=np.float32)

    # (4) project the mean-removed RGB tensor onto the temporal axis
    signal = np.einsum("tnc,c->t", y, h_axis)
    signal = signal - signal.mean()
    signal = _bandpass(signal.astype(np.float32), max(1.0, fps), 0.7, 4.0)
    return signal.astype(np.float32)


def _crop_rgb_roi(video: np.ndarray) -> np.ndarray:
    """Crop a forehead/cheek ROI from an RGB video stack."""
    t, h, w = video.shape[:3]
    y0, y1 = int(0.15 * h), int(0.75 * h)
    x0, x1 = int(0.20 * w), int(0.80 * w)
    return video[:, y0:y1, x0:x1, :]


def _downsample_rgb(video: np.ndarray, max_side: int = 48) -> np.ndarray:
    """Spatially downsample a (T, H, W, 3) stack."""
    t, h, w = video.shape[:3]
    if h <= max_side and w <= max_side:
        return video
    scale = max_side / float(max(h, w))
    new_h = max(8, int(h * scale))
    new_w = max(8, int(w * scale))
    out = np.empty((t, new_h, new_w, 3), dtype=np.float32)
    for i in range(t):
        out[i] = _resize_rgb(video[i], new_h, new_w)
    return out


def _resize_rgb(image: np.ndarray, height: int, width: int) -> np.ndarray:
    try:
        import cv2

        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    except Exception:
        ys = np.linspace(0, image.shape[0] - 1, height).astype(int)
        xs = np.linspace(0, image.shape[1] - 1, width).astype(int)
        return image[np.ix_(ys, xs)]


def chrom_rppg(video: np.ndarray, fps: float) -> np.ndarray:
    """CHROM rPPG algorithm (de Haan & Jeanne, 2013)."""
    arr = np.asarray(video, dtype=np.float32)
    if arr.ndim != 4:
        return np.zeros(0, dtype=np.float32)
    t = arr.shape[0]
    if t < 3:
        return np.zeros(0, dtype=np.float32)

    roi = crop_forehead_and_cheeks(to_gray(arr))
    mean_rgb = arr.reshape(t, -1, 3).mean(axis=1)
    mean_ycbcr = _rgb_to_ycbcr(mean_rgb)
    rgb = mean_rgb - mean_rgb.mean(axis=0, keepdims=True)
    ycbcr = mean_ycbcr - mean_ycbcr.mean(axis=0, keepdims=True)

    fs = max(1.0, fps)
    y = _bandpass(ycbcr[:, 0], fs, 0.7, 4.0)
    cb = _bandpass(ycbcr[:, 1], fs, 0.7, 4.0)
    cr = _bandpass(ycbcr[:, 2], fs, 0.7, 4.0)

    alpha = _norm(y)
    beta = _norm(np.divide(cr, cb, out=np.ones_like(cr), where=np.abs(cb) > 1e-6))
    signal = alpha - (0.5 * beta)
    signal = signal - signal.mean()
    return signal.astype(np.float32)


def green_rppg(video: np.ndarray, fps: float) -> np.ndarray:
    """Classic green-channel rPPG."""
    arr = np.asarray(video, dtype=np.float32)
    if arr.ndim != 4:
        return np.zeros(0, dtype=np.float32)
    green = arr[:, :, :, 1].reshape(arr.shape[0], -1).mean(axis=1)
    green = green - green.mean()
    return _bandpass(green, max(1.0, fps), 0.7, 4.0).astype(np.float32)


def skin_mask(video: np.ndarray) -> np.ndarray:
    """A crude YCbCr skin-chrominance mask, used to build an ROI when no face
    detector is available."""
    arr = np.asarray(video, dtype=np.float32)
    if arr.ndim != 4:
        return np.zeros((0, 0, 0), dtype=bool)
    t, h, w = arr.shape[:3]
    mean_rgb = arr.reshape(t, -1, 3).mean(axis=1).reshape(t, h, w, 3)
    ycbcr = _rgb_to_ycbcr(mean_rgb.reshape(t, -1, 3)).reshape(t, h, w, 3)
    cb, cr = ycbcr[..., 1], ycbcr[..., 2]
    mask = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)
    return mask


def _rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float32)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 0.564 * (b - y) + 128.0
    cr = 0.713 * (r - y) + 128.0
    return np.stack([y, cb, cr], axis=1)


def _norm(arr: np.ndarray) -> np.ndarray:
    std = float(arr.std())
    return arr / std if std > 1e-9 else arr


def _bandpass(signal: np.ndarray, fs: float, low: float, high: float) -> np.ndarray:
    """Zero-phase band-pass filter using FFT."""
    n = len(signal)
    if n < 4:
        return np.zeros_like(signal)
    spectrum = np.fft.fft(signal)
    freqs = np.fft.fftfreq(n, d=1.0 / fs)
    mask = (freqs >= low) & (freqs <= high)
    filtered = np.fft.ifft(spectrum * mask).real
    return filtered - filtered.mean()


def detrend(signal: np.ndarray, order: int = 2) -> np.ndarray:
    """Remove a low-order polynomial trend."""
    n = len(signal)
    if n < order + 1:
        return signal
    x = np.linspace(-1, 1, n)
    coeffs = np.polyfit(x, signal, order)
    trend = np.polyval(coeffs, x)
    return (signal - trend).astype(np.float32)
