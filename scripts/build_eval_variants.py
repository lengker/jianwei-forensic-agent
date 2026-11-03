"""Derive robustness variants from a clean-split manifest.

Reuses the same JPEG / scale / sharpen / blur transforms as
``scripts/eval_calibration.py``, written under ``eval/derived/`` and
appended to the target manifest with ``subset=<op_id>``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import (  # noqa: E402
    ManifestRow,
    file_sha256,
    load_manifest,
    write_manifest,
)

DATASETS_YAML = ROOT / "eval" / "datasets.yaml"
DERIVED = ROOT / "eval" / "derived"


def _load_ops() -> List[Dict[str, Any]]:
    cfg = yaml.safe_load(DATASETS_YAML.read_text(encoding="utf-8")) or {}
    return list(cfg.get("robustness_ops") or [])


def _read_rgb(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _write_rgb(path: Path, image: np.ndarray, *, jpeg_quality: int | None = None) -> None:
    """Persist a derived variant.

    Default is PNG: JPEG ops must NOT be re-saved as JPEG q95, or the container
    quant tables overwrite the history the ghost cue is supposed to recover
    (that bug made F-4 report mean factor 0.93 instead of ~0.74 on jpeg_q50).
    """
    from services.core.utils import imwrite

    path.parent.mkdir(parents=True, exist_ok=True)
    import cv2

    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        q = 95 if jpeg_quality is None else int(jpeg_quality)
        imwrite(path, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    else:
        imwrite(path, bgr)


def apply_op(image: np.ndarray, op: Dict[str, Any]) -> np.ndarray:
    import cv2

    kind = op["kind"]
    if kind == "jpeg":
        q = int(op.get("quality", 90))
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), q],
        )
        if not ok:
            raise RuntimeError("jpeg encode failed")
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if kind == "scale":
        f = float(op["factor"])
        return cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    if kind == "scale_roundtrip":
        f = float(op["factor"])
        h, w = image.shape[:2]
        small = cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if kind == "center_crop":
        keep = float(op.get("keep", 0.9))
        h, w = image.shape[:2]
        nh, nw = int(h * keep), int(w * keep)
        y0 = (h - nh) // 2
        x0 = (w - nw) // 2
        crop = image[y0 : y0 + nh, x0 : x0 + nw]
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)
    if kind == "sharpen":
        return cv2.addWeighted(image, 1.6, cv2.GaussianBlur(image, (3, 3), 0), -0.6, 0)
    if kind == "gaussian_blur":
        k = int(op.get("ksize", 3))
        if k % 2 == 0:
            k += 1
        return cv2.GaussianBlur(image, (k, k), float(op.get("sigma", 0.8)))
    raise ValueError(f"unknown op kind: {kind}")


def build(manifest_path: Path, *, split: str = "test", only_label: int | None = 0) -> Tuple[int, Path]:
    ops = _load_ops()
    existing = load_manifest(manifest_path)
    # Regenerate derived rows for this split; keep clean everywhere + other splits' derived.
    keep = [r for r in existing if r.subset == "clean" or r.split != split]
    bases = [
        r
        for r in keep
        if r.split == split and r.subset == "clean" and (only_label is None or r.label == only_label)
    ]
    derived_rows: List[ManifestRow] = []
    for row in bases:
        src = row.resolve(ROOT)
        if not src.exists():
            print(f"[skip] missing {src}")
            continue
        image = _read_rgb(src)
        for op in ops:
            op_id = str(op["id"])
            # JPEG ops: write the *first* encode as .jpg (single compression).
            # decode→PNG→re-JPEG double-compresses and collapses CAT-Net to
            # ~1.0 fake on every row; PNG was kept earlier for ghost cues, but
            # container QT on a true qNN .jpg is the correct signal for both.
            if op.get("kind") == "jpeg":
                import cv2

                q = int(op.get("quality", 90))
                out = DERIVED / row.task / row.split / op_id / f"{src.stem}_{op_id}.jpg"
                out.parent.mkdir(parents=True, exist_ok=True)
                ok, buf = cv2.imencode(
                    ".jpg",
                    cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                    [int(cv2.IMWRITE_JPEG_QUALITY), q],
                )
                if not ok:
                    raise RuntimeError(f"jpeg encode failed for {out}")
                out.write_bytes(buf.tobytes())
            else:
                out = DERIVED / row.task / row.split / op_id / f"{src.stem}_{op_id}.png"
                variant = apply_op(image, op)
                _write_rgb(out, variant)
            rel = out.resolve().relative_to(ROOT.resolve()).as_posix()
            derived_rows.append(
                ManifestRow(
                    path=rel,
                    label=row.label,
                    source=row.source,
                    split=row.split,
                    task=row.task,
                    subset=op_id,
                    sha256=file_sha256(out),
                    meta={"parent": row.path, "op": op_id, "format": "png"},
                )
            )

    merged: Dict[Tuple[str, str, str], ManifestRow] = {}
    for r in keep + derived_rows:
        merged[(r.path, r.subset, r.split)] = r
    write_manifest(manifest_path, merged.values())
    return len(derived_rows), manifest_path


def check(manifest_path: Path) -> int:
    """Validate paths exist, labels legal, no duplicate sha256 within a split."""
    rows = load_manifest(manifest_path)
    errors = 0
    seen: Dict[str, str] = {}
    for row in rows:
        path = row.resolve(ROOT)
        if not path.exists():
            print(f"[err] missing path: {row.path}")
            errors += 1
            continue
        if row.label not in (0, 1):
            print(f"[err] bad label {row.label} for {row.path}")
            errors += 1
        digest = row.sha256 or file_sha256(path)
        # Flag only when the same bytes appear twice under the same
        # (split, subset) — cross-subset variants intentionally share parents.
        key = f"{row.split}|{row.subset}|{digest}"
        if key in seen and seen[key] != row.path:
            print(f"[err] duplicate sha256 in {row.split}/{row.subset}: {row.path} vs {seen[key]}")
            errors += 1
        else:
            seen[key] = row.path
        try:
            from services.media.media_inspector import read_metadata

            read_metadata(path)
        except Exception as exc:
            print(f"[err] media_inspector failed on {row.path}: {exc}")
            errors += 1
    print(f"checked {len(rows)} rows, errors={errors}")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "eval" / "manifests" / "images_tamper.jsonl",
    )
    ap.add_argument("--split", default="test")
    ap.add_argument(
        "--all-labels",
        action="store_true",
        default=True,
        help="mutate both classes (needed for EER; default on)",
    )
    ap.add_argument(
        "--negatives-only",
        action="store_true",
        help="only mutate label=0 (FPR-focused authentic-only stress)",
    )
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.check:
        raise SystemExit(check(args.manifest))

    only = 0 if args.negatives_only else None
    n, path = build(args.manifest, split=args.split, only_label=only)
    print(f"wrote {n} derived rows -> {path}")
    # Also build aigc variants when present
    aigc = ROOT / "eval" / "manifests" / "images_aigc.jsonl"
    if aigc.exists() and aigc.stat().st_size > 0 and args.manifest.resolve() != aigc.resolve():
        n2, _ = build(aigc, split=args.split, only_label=only)
        print(f"wrote {n2} derived aigc rows -> {aigc}")


if __name__ == "__main__":
    main()
