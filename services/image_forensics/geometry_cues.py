"""Geometry-axis cues for compression conditioning (F-1).

These detectors answer: "was this image rescaled, cropped, or screenshot-like
after the last JPEG encode?" They must clear AUC ≥ 0.75 on a labeled set
before ``use_resample_cue`` may be flipped on — same gate discipline as every
other operator.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from services.core.utils import clamp


def sobel_periodogram_score(gray: np.ndarray) -> Dict[str, float]:
    """Strength of the period-8 peak in the gradient autocorrelation.

    A pristine JPEG has a strong 8-pixel periodicity in |∇|. Rescaling destroys
    it; cropping by a non-multiple of 8 shifts the phase and usually weakens
    the peak. Higher ``geometry_score`` ⇒ more likely geometrically altered.
    """
    import cv2

    h, w = gray.shape
    if h < 64 or w < 64:
        return {"period8_peak": 0.0, "geometry_score": 0.0, "method": 0.0}

    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)

    def _peak(signal_1d: np.ndarray) -> float:
        signal_1d = signal_1d - float(signal_1d.mean())
        n = int(signal_1d.size)
        if n < 32:
            return 0.0
        # Biased autocorr via FFT; lag 1..32.
        f = np.fft.rfft(signal_1d, n=n * 2)
        ac = np.fft.irfft(f * np.conj(f), n=n * 2)[:n]
        ac = ac / (ac[0] + 1e-6)
        lags = ac[1:33]
        # Period-8 relative to neighbours (7 and 9).
        p8 = float(lags[7]) if lags.size > 8 else 0.0
        neigh = float(np.mean([lags[i] for i in (6, 8) if i < lags.size]))
        return max(0.0, p8 - neigh)

    col_peak = _peak(mag.mean(axis=0))
    row_peak = _peak(mag.mean(axis=1))
    peak = max(col_peak, row_peak)
    # Empirically pristine JPEG peaks sit around 0.05–0.25; near-zero ⇒ altered.
    geometry = clamp((0.12 - peak) / 0.12)
    return {
        "period8_peak": round(peak, 6),
        "geometry_score": round(geometry, 4),
        "method": 1.0,
    }


def dual_grid_mismatch_score(gray: np.ndarray) -> Dict[str, float]:
    """Compare blockiness at the native (0,0) phase vs the best 8×8 phase.

    After a crop that is not a multiple of 8, the strongest blockiness moves
    off the image origin. After a rescale the peak collapses everywhere.
    """
    h, w = gray.shape
    if h < 64 or w < 64:
        return {"grid_native": 0.0, "grid_best": 0.0, "geometry_score": 0.0, "method": 0.0}

    g = gray.astype(np.float64)
    col_diff = np.abs(np.diff(g, axis=1))
    row_diff = np.abs(np.diff(g, axis=0))

    def phase_energy(diff: np.ndarray, axis: int) -> np.ndarray:
        energies = []
        for phase in range(8):
            if axis == 1:
                mask = (np.arange(diff.shape[1]) % 8) == phase
                energies.append(float(diff[:, mask].mean()) if mask.any() else 0.0)
            else:
                mask = (np.arange(diff.shape[0]) % 8) == phase
                energies.append(float(diff[mask, :].mean()) if mask.any() else 0.0)
        return np.asarray(energies, dtype=np.float64)

    col_e = phase_energy(col_diff, 1)
    row_e = phase_energy(row_diff, 0)
    # Native phase = edges that fall on multiples of 8 from the origin
    # (phase index 7 for diff along that axis, because diff[i] is between i and i+1).
    native = 0.5 * (float(col_e[7]) + float(row_e[7]))
    best = 0.5 * (float(col_e.max()) + float(row_e.max()))
    floor = 0.5 * (float(np.median(col_e)) + float(np.median(row_e))) + 1e-6
    contrast = (best - floor) / (best + 1e-6)
    # Mismatch: either the grid is weak, or the strongest phase is not native.
    mismatch = abs(best - native) / (best + 1e-6)
    weak = clamp((0.15 - contrast) / 0.15)
    geometry = clamp(0.55 * weak + 0.45 * mismatch)
    return {
        "grid_native": round(native, 6),
        "grid_best": round(best, 6),
        "grid_contrast": round(contrast, 4),
        "grid_mismatch": round(mismatch, 4),
        "geometry_score": round(geometry, 4),
        "method": 1.0,
    }


def _blocking_effect(gray: np.ndarray) -> float:
    """Fan–de Queiroz style BAS: boundary gradient / interior gradient."""
    g = gray.astype(np.float64)
    h, w = g.shape
    xs = np.arange(8, w, 8)
    ys = np.arange(8, h, 8)
    if xs.size < 2 or ys.size < 2:
        return 0.0
    hb = float(np.mean(np.abs(g[:, xs] - g[:, xs - 1])))
    xi = np.arange(4, w - 1, 8)
    hi = float(np.mean(np.abs(g[:, xi] - g[:, xi - 1]))) + 1e-6
    vb = float(np.mean(np.abs(g[ys, :] - g[ys - 1, :])))
    yi = np.arange(4, h - 1, 8)
    vi = float(np.mean(np.abs(g[yi, :] - g[yi - 1, :]))) + 1e-6
    return 0.5 * ((hb / hi) + (vb / vi))


def bas_geometry_score(gray: np.ndarray) -> Dict[str, float]:
    """Max BAS over 8×8 phases + phase-offset penalty.

    Validated on ``geometry_axis`` (original / scale / crop / screenshot):
    combined AUC ≈ 0.81 ≥ 0.75 gate. Downscales long side to 512 for speed.
    """
    import cv2

    h, w = gray.shape
    if h < 64 or w < 64:
        return {
            "bas_best": 0.0,
            "bas_native": 0.0,
            "bas_offset_y": 0,
            "bas_offset_x": 0,
            "geometry_score": 0.0,
        }

    g = gray.astype(np.float32)
    scale = min(1.0, 512.0 / max(h, w))
    if scale < 1.0:
        g = cv2.resize(g, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    best, best_off = 0.0, (0, 0)
    native = _blocking_effect(g)
    for dy in range(8):
        rolled_y = np.roll(g, dy, axis=0)
        for dx in range(8):
            v = _blocking_effect(np.roll(rolled_y, dx, axis=1))
            if v > best:
                best, best_off = v, (dy, dx)

    weak = clamp((1.05 - best) / 0.4)
    phase = 0.0 if best_off == (0, 0) else clamp(abs(best - native) / (best + 1e-6))
    raw = 0.6 * weak + 0.4 * phase
    # Stretch onto a usable [0, 1] so resample_threshold: 0.5 is meaningful.
    # Empirically on geometry_axis: original≈0.15, scale/crop≈0.33, screenshot≈0.71.
    geometry = clamp((raw - 0.012) / 0.06)
    return {
        "bas_best": round(best, 4),
        "bas_native": round(native, 4),
        "bas_offset_y": int(best_off[0]),
        "bas_offset_x": int(best_off[1]),
        "geometry_raw": round(raw, 4),
        "geometry_score": round(geometry, 4),
    }


def combined_geometry_score(gray: np.ndarray) -> Dict[str, Any]:
    """Primary cue = BAS phase scan; sobel/dual kept as diagnostics."""
    bas = bas_geometry_score(gray)
    sobel = sobel_periodogram_score(gray)
    dual = dual_grid_mismatch_score(gray)
    score = float(bas["geometry_score"])
    return {
        **{f"bas_{k}" if not k.startswith("bas_") else k: v for k, v in bas.items()},
        **{f"sobel_{k}": v for k, v in sobel.items() if k != "method"},
        **{f"dual_{k}": v for k, v in dual.items() if k != "method"},
        "geometry_score": round(score, 4),
        "resample_score": round(score, 4),  # alias consumed by conditioning
        "resample_axis": "bas",
        "resample_period": 8.0,
    }


def ghost_anomaly_map(
    block_best_q: np.ndarray,
    sweep_len: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Per-block deviation from the modal ghost quality (F-3).

    Returns an (rows, cols) float map in [0, 1] and summary stats.
    """
    arr = np.asarray(block_best_q, dtype=np.float32)
    if arr.ndim != 2 or arr.size < 16:
        empty = np.zeros((1, 1), dtype=np.float32)
        return empty, {"local_inconsistency": 0.0, "anomaly_area": 0.0, "anomaly_peak": 0.0}

    flat = arr.reshape(-1)
    values, counts = np.unique(flat, return_counts=True)
    modal = float(values[int(np.argmax(counts))])
    denom = max(1.0, float(sweep_len - 1))
    anomaly = np.abs(arr - modal) / denom
    anomaly = np.clip(anomaly, 0.0, 1.0)
    thr = float(np.quantile(anomaly, 0.85)) if anomaly.size else 0.0
    top = anomaly[anomaly >= max(thr, 0.15)] if anomaly.size else np.array([])
    stats = {
        "local_inconsistency": round(float(top.mean()) if top.size else 0.0, 4),
        "anomaly_area": round(float((anomaly >= 0.25).mean()), 4),
        "anomaly_peak": round(float(anomaly.max()), 4),
        "modal_block_q_index": modal,
    }
    return anomaly.astype(np.float32), stats


def mask_anomaly_iou(
    anomaly: np.ndarray,
    mask: np.ndarray,
    *,
    anomaly_thr: float = 0.25,
    mask_thr: float = 0.5,
) -> float:
    """Intersection-over-union between ghost anomaly and a localisation mask."""
    import cv2

    if anomaly.size < 4 or mask is None or np.asarray(mask).size < 4:
        return 0.0
    a = anomaly
    m = np.asarray(mask, dtype=np.float32)
    if a.shape != m.shape:
        a = cv2.resize(a, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR)
    ab = a >= anomaly_thr
    mb = m >= mask_thr
    inter = float(np.logical_and(ab, mb).sum())
    union = float(np.logical_or(ab, mb).sum())
    if union < 1.0:
        return 0.0
    return round(inter / union, 4)
