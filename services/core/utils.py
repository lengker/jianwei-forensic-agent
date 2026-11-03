"""Small shared helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, List, Sequence


def artifact_uri(path) -> str:
    """Public URI of an artefact, preserving the job-id directory segment.

    Artefacts live in ``data/artifacts/<job_id>/<file>`` and the API serves
    them from ``/artifacts/<job_id>/<file>``.
    """
    path = Path(path)
    return f"/artifacts/{path.parent.name}/{path.name}"


def imwrite(path, image, params: Sequence[int] | None = None) -> bool:
    """Write an image with OpenCV, tolerating non-ASCII paths.

    ``cv2.imwrite`` silently fails on Windows when the path contains characters
    outside the active code page — which is exactly what happens when a user
    uploads ``身份证.jpg``. Encoding in memory and writing the bytes avoids it.
    """
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        ok = cv2.imwrite(str(path), image, list(params) if params else [])
        if ok and path.exists() and path.stat().st_size > 0:
            return True
    except Exception:
        pass

    # Fallback: encode in memory (keeping the caller's params) and write bytes.
    try:
        suffix = path.suffix or ".png"
        success, buffer = cv2.imencode(suffix, image, list(params) if params else [])
        if not success:
            return False
        path.write_bytes(buffer.tobytes())
        return True
    except Exception:
        return False


def imread(path, flags: int | None = None):
    """Read an image with OpenCV, tolerating non-ASCII paths.

    The counterpart of :func:`imwrite`: ``cv2.imread`` returns ``None`` (no
    exception) for a path it cannot pass to the OS, which would surface as a
    confusing "cannot decode image" on perfectly valid uploads.
    """
    import cv2
    import numpy as np

    path = Path(path)
    if not path.exists():
        return None
    read_flag = cv2.IMREAD_COLOR if flags is None else int(flags)
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except Exception:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, read_flag)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp a value into ``[low, high]``."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return low
    if math.isnan(v):
        return low
    return max(low, min(high, v))


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (0..100) of a numeric sequence."""
    data = sorted(float(v) for v in values)
    if not data:
        return 0.0
    if len(data) == 1:
        return data[0]
    q = max(0.0, min(100.0, q))
    position = (len(data) - 1) * (q / 100.0)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return data[int(position)]
    return data[lower] * (upper - position) + data[upper] * (position - lower)


def dumps(payload: Any, indent: int = 2) -> str:
    """JSON serialisation that keeps non-ASCII characters readable."""
    return json.dumps(payload, ensure_ascii=False, indent=indent, default=str)


def chunked(items: Iterable[Any], size: int) -> List[List[Any]]:
    """Split an iterable into chunks of at most ``size`` elements."""
    size = max(1, size)
    out: List[List[Any]] = []
    current: List[Any] = []
    for item in items:
        current.append(item)
        if len(current) >= size:
            out.append(current)
            current = []
    if current:
        out.append(current)
    return out


def sha256_file(path, chunk_size: int = 1 << 20) -> str:
    """Compute the SHA-256 digest of a file."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def human_bytes(size: float) -> str:
    """Format a byte count for display."""
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} {unit}"
        value /= 1024
    return f"{value:.1f} TB"
