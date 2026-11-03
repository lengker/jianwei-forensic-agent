"""Build the F-1 geometry-axis labeled set (original / scale / crop / screenshot).

Writes under ``eval/data/geometry_axis/{class}/`` and a JSONL manifest
``eval/manifests/geometry_axis.jsonl`` with label=0 for original, label=1 for
the three altered classes (binary "geometry degraded" task).
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import ManifestRow, file_sha256, load_manifest, write_manifest  # noqa: E402
from services.core.utils import imread, imwrite  # noqa: E402

OUT = ROOT / "eval" / "data" / "geometry_axis"
MANIFEST = ROOT / "eval" / "manifests" / "geometry_axis.jsonl"
CLASSES = ("original", "scale_0_5", "crop_edge_90", "screenshot")


def _rgb(path: Path) -> np.ndarray:
    import cv2

    bgr = imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _write_rgb(path: Path, rgb: np.ndarray, *, jpeg_q: int | None = None) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb.astype(np.uint8)), cv2.COLOR_RGB2BGR)
    if jpeg_q is not None:
        imwrite(path, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_q)])
    else:
        imwrite(path, bgr)


def transform(rgb: np.ndarray, kind: str) -> np.ndarray:
    import cv2

    h, w = rgb.shape[:2]
    if kind == "original":
        return rgb
    if kind == "scale_0_5":
        small = cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if kind == "crop_edge_90":
        nh, nw = int(h * 0.9), int(w * 0.9)
        y0, x0 = (h - nh) // 2, (w - nw) // 2
        crop = rgb[y0 : y0 + nh, x0 : x0 + nw]
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)
    if kind == "screenshot":
        # Letterboxed downscale + re-JPEG — the usual "phone screenshot of a photo".
        scale = min(1280 / max(w, 1), 720 / max(h, 1), 1.0)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((nh + 40, nw + 40, 3), 32, dtype=np.uint8)
        canvas[20 : 20 + nh, 20 : 20 + nw] = resized
        return canvas
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    bases = [
        r
        for r in load_manifest(ROOT / "eval" / "manifests" / "images_tamper.jsonl", split="test")
        if r.source == "casia2" and r.subset == "clean" and r.label == 0
    ]
    rng = random.Random(args.seed)
    rng.shuffle(bases)
    bases = bases[: args.per_class]
    if len(bases) < args.per_class:
        print(f"[warn] only {len(bases)} authentic CASIA2 clean-test images available")

    rows: list[ManifestRow] = []
    for kind in CLASSES:
        (OUT / kind).mkdir(parents=True, exist_ok=True)

    for src in bases:
        src_path = src.resolve(ROOT)
        rgb = _rgb(src_path)
        stem = Path(src.path).stem
        for kind in CLASSES:
            # Original must be a byte-copy of the camera JPEG — re-encoding
            # destroys the period-8 grid that the cues are supposed to detect.
            if kind == "original":
                out = OUT / kind / f"{stem}_original{src_path.suffix or '.jpg'}"
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path, out)
            elif kind == "screenshot":
                out = OUT / kind / f"{stem}_screenshot.jpg"
                _write_rgb(out, transform(rgb, kind), jpeg_q=75)
            else:
                # PNG keeps the *shifted/broken* JPEG block artifacts without
                # writing a fresh aligned 8×8 grid on top.
                out = OUT / kind / f"{stem}_{kind}.png"
                _write_rgb(out, transform(rgb, kind), jpeg_q=None)
            label = 0 if kind == "original" else 1
            rows.append(
                ManifestRow(
                    path=out.resolve().relative_to(ROOT.resolve()).as_posix(),
                    label=label,
                    source="geometry_axis",
                    split="test",
                    task="geometry_axis",
                    subset=kind,
                    sha256=file_sha256(out),
                    meta={"parent": src.path, "class": kind},
                )
            )

    write_manifest(MANIFEST, rows)
    counts = {k: sum(1 for r in rows if r.subset == k) for k in CLASSES}
    print(json.dumps({"wrote": len(rows), "per_class": counts, "manifest": str(MANIFEST)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
