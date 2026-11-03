"""Channel round-trip simulation: what does "an image someone sent me" look like?

The real-channel probe (200 images pulled from chat apps / social platforms) is
the only measurement that can decide whether compression-robust work is required,
but it needs data we do not have yet. This script produces the *prior*: it pushes
images through commonly reported platform chains and reports what the compression
operator (and therefore the sensitivity policy) would say about them.

Chains are documented approximations, not measurements:

* ``wechat``      long side 1600, JPEG q78, metadata stripped
* ``wechat_double`` the same chain twice (typical of "forwarded several times")
* ``weibo``       long side 2048, JPEG q85
* ``whatsapp``    long side 1600, JPEG q80
* ``telegram``    long side 2560, JPEG q87
* ``screenshot``  decode -> lossless PNG (history survives in the pixels only)

Usage::

    python scripts/simulate_channel_transform.py --source eval/data/casia2/Au --limit 40
    python scripts/simulate_channel_transform.py --source <dir> --limit 100 --json-out out.json

For every chain it prints the quality / generation distribution and the expected
detection sensitivity that ``configs/thresholds.yaml: sensitivity`` would assign.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CHAIN_LABEL = {
    "wechat": "微信",
    "wechat_double": "微信（转发两次）",
    "weibo": "微博",
    "whatsapp": "WhatsApp",
    "telegram": "Telegram",
    "screenshot": "截图（PNG）",
}

# name -> (long_side | None, jpeg quality | None, repeat)
CHAINS: Dict[str, Tuple[Optional[int], Optional[int], int]] = {
    "wechat": (1600, 78, 1),
    "wechat_double": (1600, 78, 2),
    "weibo": (2048, 85, 1),
    "whatsapp": (1600, 80, 1),
    "telegram": (2560, 87, 1),
    "screenshot": (None, None, 1),
}


def _read(path: Path) -> Optional[np.ndarray]:
    import cv2

    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _resize_long_side(image: np.ndarray, long_side: Optional[int]) -> np.ndarray:
    import cv2

    if not long_side:
        return image
    h, w = image.shape[:2]
    if max(h, w) <= long_side:
        return image
    scale = long_side / float(max(h, w))
    return cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def apply_chain(image: np.ndarray, name: str) -> Tuple[np.ndarray, bytes, str]:
    """Return (decoded BGR array, encoded file bytes, suffix) for one chain.

    The encoded bytes are returned so the caller can write the *exact* chain
    output — re-encoding on write (as the first version did) would silently
    replace the chain's quality with OpenCV's default 95 and void the test.
    """
    import cv2

    long_side, quality, repeat = CHAINS[name]
    current = _resize_long_side(image, long_side)
    if name == "screenshot":
        ok, buffer = cv2.imencode(".png", current)
        if not ok:
            raise RuntimeError("png encode failed")
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR), buffer.tobytes(), ".png"
    for _ in range(repeat):
        ok, buffer = cv2.imencode(
            ".jpg", current, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
        if not ok:
            raise RuntimeError("jpeg encode failed")
        current = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    ok, buffer = cv2.imencode(".jpg", current, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return current, buffer.tobytes(), ".jpg"


def _expected_tpr(quality: float, thresholds: Dict[str, Any]) -> Optional[float]:
    """Mirror ``evidence_fusion.estimate_sensitivity`` for the image bucket."""
    cfg = thresholds.get("sensitivity") or {}
    if quality <= 0:
        value = cfg.get("unknown_quality_tpr")
        return float(value) if value else None
    for band in cfg.get("bands") or []:
        try:
            upper = float(band.get("max_quality", 101))
        except (TypeError, ValueError):
            continue
        if quality <= upper:
            return float(band.get("hard_tpr", 0.0)) or None
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="directory of source images")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--workdir", type=Path, default=ROOT / ".cache" / "channel-sim")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    files = sorted(
        p for p in args.source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    )[: args.limit]
    if not files:
        raise SystemExit(f"no images in {args.source}")

    from services.core.config import get_settings
    from services.core.operator_catalog import register_all
    from services.core.registry import get_adapter

    register_all()
    compression = get_adapter("compression")
    if compression is None:
        raise SystemExit("compression adapter missing")
    thresholds = get_settings().thresholds or {}

    args.workdir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"source": str(args.source), "n_sources": len(files), "chains": {}}
    print(f"sources: {len(files)} images from {args.source}")
    print(f"{'chain':<26}{'q_est(median)':>14}{'q<=80':>7}{'gen>=2':>7}{'expected_tpr':>13}")

    for chain in CHAINS:
        qualities: List[float] = []
        generations: List[Optional[int]] = []
        low = 0
        for index, source in enumerate(files):
            image = _read(source)
            if image is None:
                continue
            out, encoded, suffix = apply_chain(image, chain)
            target = args.workdir / f"{chain}_{index:04d}{suffix}"
            target.write_bytes(encoded)
            result = compression.run(
                {"image": __import__("cv2").cvtColor(out, __import__("cv2").COLOR_BGR2RGB), "source_path": str(target)}
            )
            metrics = result.metrics or {}
            quality = float(metrics.get("quality_estimate") or -1.0)
            qualities.append(quality)
            generations.append(metrics.get("encode_generations"))
            if 0 < quality <= 80:
                low += 1

        if not qualities:
            continue
        valid = [q for q in qualities if q > 0]
        median = float(np.median(valid)) if valid else -1.0
        low_share = low / len(qualities)
        gen2 = sum(1 for g in generations if isinstance(g, (int, float)) and g >= 2) / len(generations)
        expected = _expected_tpr(median, thresholds)
        summary["chains"][chain] = {
            "label": CHAIN_LABEL[chain],
            "n": len(qualities),
            "quality_median": round(median, 1),
            "share_quality_le_80": round(low_share, 4),
            "share_generations_ge_2": round(gen2, 4),
            "expected_tpr": expected,
        }
        print(
            f"{CHAIN_LABEL[chain]:<24}{median:>14.1f}{low_share:>7.0%}{gen2:>7.0%}{expected:>13.1%}"
        )

    chain_rows = summary["chains"]
    if chain_rows:
        worst = min(chain_rows.values(), key=lambda row: row["expected_tpr"])
        summary["verdict"] = {
            "note": "prior only — replace with the real-channel probe when data exists",
            "share_quality_le_80_range": [
                round(min(r["share_quality_le_80"] for r in chain_rows.values()), 4),
                round(max(r["share_quality_le_80"] for r in chain_rows.values()), 4),
            ],
            "worst_chain": worst["label"],
            "worst_expected_tpr": worst["expected_tpr"],
            "b2_needed_if": "share_quality_le_80 > 0.5 on the real probe",
        }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary.get("verdict", {}), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())