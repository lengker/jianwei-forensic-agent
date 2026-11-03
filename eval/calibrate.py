"""Score calibration helpers (Platt / isotonic) backed by configs/calibration.yaml."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from services.core.config import CONFIG_DIR, get_settings
from services.core.utils import clamp

_ISO_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}


def _logit(p: float, eps: float = 1e-6) -> float:
    p = min(max(float(p), eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def calibration_table() -> Dict[str, Any]:
    settings = get_settings()
    return dict(getattr(settings, "calibration", {}) or {})


def tool_entry(tool: str) -> Optional[Dict[str, Any]]:
    tools = calibration_table().get("tools") or {}
    entry = tools.get(tool)
    return dict(entry) if isinstance(entry, dict) else None


def _load_isotonic(file_rel: str) -> Tuple[np.ndarray, np.ndarray]:
    if file_rel in _ISO_CACHE:
        return _ISO_CACHE[file_rel]
    path = Path(file_rel)
    if not path.is_absolute():
        # Resolve relative to project root (configs/..)
        path = CONFIG_DIR.parent / file_rel
    data = json.loads(path.read_text(encoding="utf-8"))
    xs = np.asarray(data["x"], dtype=float)
    ys = np.asarray(data["y"], dtype=float)
    _ISO_CACHE[file_rel] = (xs, ys)
    return xs, ys


def apply_calibration(tool: str, score: float) -> Tuple[float, Optional[str]]:
    """Map a raw fake_score through the calibration table.

    Returns ``(calibrated, warning)``. Missing entries keep identity and emit
    a warning so callers never silently treat uncalibrated scores as probabilities.
    Tools with ``calibrated: false`` or ``eer_at_fit > 0.35`` stay raw.
    """
    raw = clamp(float(score))
    entry = tool_entry(tool)
    if not entry:
        return raw, f"算子 {tool} 尚未校准（identity）"

    if entry.get("calibrated") is False:
        eer = entry.get("eer_at_fit")
        tip = f"，EER@fit={float(eer):.3f}" if eer is not None else ""
        return raw, f"算子 {tool} 未校准（raw{tip}）"

    eer_at = entry.get("eer_at_fit")
    if eer_at is not None and float(eer_at) > 0.35:
        return raw, f"算子 {tool} 校准被拒绝（EER@fit={float(eer_at):.3f}>0.35，使用 raw）"

    method = str(entry.get("method", "identity")).lower()
    if method in ("identity", "none", ""):
        return raw, None

    if method == "platt":
        a = float(entry["a"])
        b = float(entry["b"])
        space = str(entry.get("space", "raw")).lower()
        x = _logit(raw) if space == "logit" else raw
        return clamp(_sigmoid(a * x + b)), None

    if method == "isotonic":
        file_rel = entry.get("file")
        if not file_rel:
            return raw, f"算子 {tool} isotonic 缺少 file 字段（identity）"
        try:
            xs, ys = _load_isotonic(str(file_rel))
        except Exception as exc:
            return raw, f"算子 {tool} isotonic 加载失败（identity）: {exc}"
        return clamp(float(np.interp(raw, xs, ys))), None

    return raw, f"算子 {tool} 未知校准方法 {method!r}（identity）"


def fit_platt(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    space: str = "raw",
) -> Dict[str, Any]:
    """Fit Platt (logistic) calibration; requires scikit-learn."""
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if space == "logit":
        x = np.array([_logit(v) for v in s]).reshape(-1, 1)
    else:
        x = s.reshape(-1, 1)
    if len(np.unique(y)) < 2:
        raise ValueError("need both positive and negative labels to fit Platt")
    lr = LogisticRegression(solver="lbfgs", max_iter=1000)
    lr.fit(x, y)
    a = float(lr.coef_[0][0])
    b = float(lr.intercept_[0])
    if abs(a) < 1e-8 and abs(b) < 1e-8:
        raise ValueError("degenerate Platt fit (a=b=0); refusing to flatten scores")
    calibrated = [_sigmoid(a * float(xi[0]) + b) for xi in x]
    return {
        "method": "platt",
        "space": space,
        "a": a,
        "b": b,
        "n": int(len(y)),
        "calibrated_scores": calibrated,
    }


def fit_isotonic(
    scores: Sequence[float],
    labels: Sequence[int],
) -> Dict[str, Any]:
    from sklearn.isotonic import IsotonicRegression

    y = np.asarray(labels, dtype=float)
    s = np.asarray(scores, dtype=float)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(s, y)
    xs = np.asarray(iso.X_thresholds_, dtype=float)
    ys = np.asarray(iso.y_thresholds_, dtype=float)
    if len(xs) >= 2 and np.any(np.diff(ys) < -1e-9):
        raise ValueError("isotonic curve not monotonically non-decreasing")
    calibrated = iso.predict(s).tolist()
    return {
        "method": "isotonic",
        "x": xs.tolist(),
        "y": ys.tolist(),
        "n": int(len(y)),
        "calibrated_scores": calibrated,
    }


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    return float(np.mean((p - y) ** 2))


def reliability_curve(
    probs: Sequence[float],
    labels: Sequence[int],
    *,
    n_bins: int = 10,
) -> Dict[str, Any]:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    centers, accs, confs, counts = [], [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if not np.any(mask):
            continue
        centers.append(float((lo + hi) / 2))
        accs.append(float(y[mask].mean()))
        confs.append(float(p[mask].mean()))
        counts.append(int(mask.sum()))
    return {"bin_centers": centers, "accuracy": accs, "confidence": confs, "counts": counts}


def clear_caches() -> None:
    """Drop isotonic curve cache. Call ``reload_settings()`` after editing YAML."""
    _ISO_CACHE.clear()
