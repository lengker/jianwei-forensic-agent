"""Last checkpoint before permanently closing CAT-Net: did we feed it wrong?

Checks on a sample of jpeg_q50 .jpg rows:
1. ``ephemeral_jpeg`` is False (DCT from file bytes, not RGB→re-JPEG);
2. jpeglib/jpegio succeeds (not block-DCT fallback);
3. qtable matches the file's own luma table;
4. spatial canvas is 8-aligned and not forced to a fixed 512² square when
   the native side is smaller than max_side.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import load_manifest  # noqa: E402
from services.image_forensics._catnet_preprocess import (  # noqa: E402
    build_catnet_inputs,
    jpeglib_available,
    jpegio_available,
    _read_jpeg_dct_jpeglib,
    _read_jpeg_dct_jpegio,
)


def _load_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def audit_one(path: Path, *, input_size: int = 1024) -> Dict[str, Any]:
    rgb = _load_rgb(path)
    _, q_tensor, meta = build_catnet_inputs(
        rgb, source_path=str(path), input_size=input_size, jpeg_quality=90
    )
    row: Dict[str, Any] = {
        "path": str(path),
        "suffix": path.suffix.lower(),
        "ephemeral_jpeg": bool(meta.get("ephemeral_jpeg")),
        "jpegio": bool(meta.get("jpegio")),
        "jpeglib": bool(meta.get("jpeglib")),
        "fallback": meta.get("fallback"),
        "spatial": meta.get("spatial"),
    }
    # Independent read of file QT.
    try:
        if jpegio_available():
            _, qt_file = _read_jpeg_dct_jpegio(path)
            row["qt_reader"] = "jpegio"
        else:
            _, qt_file = _read_jpeg_dct_jpeglib(path)
            row["qt_reader"] = "jpeglib"
        qt_fed = q_tensor.detach().cpu().numpy().reshape(8, 8)
        row["qtable_max_abs_diff"] = float(np.max(np.abs(qt_fed - qt_file)))
        row["qtable_match"] = row["qtable_max_abs_diff"] < 1e-6
    except Exception as exc:
        row["qtable_error"] = str(exc)
        row["qtable_match"] = False
    h, w = int(meta.get("spatial", [0, 0])[0]), int(meta.get("spatial", [0, 0])[1])
    row["eight_aligned"] = (h % 8 == 0) and (w % 8 == 0)
    longer = max(rgb.shape[0], rgb.shape[1])
    row["forced_upscale_to_512"] = bool(longer < 512 and max(h, w) == 512 and longer != 512)
    row["ok"] = (
        not row["ephemeral_jpeg"]
        and (row["jpegio"] or row["jpeglib"])
        and not row.get("fallback")
        and bool(row.get("qtable_match"))
        and bool(row["eight_aligned"])
        and not row["forced_upscale_to_512"]
    )
    return row


def main() -> int:
    rows = load_manifest(ROOT / "eval" / "manifests" / "images_tamper.jsonl", split="test")
    sample = [
        r
        for r in rows
        if r.subset == "jpeg_q50"
        and r.source == "casia2"
        and Path(r.path).name.startswith(("Tp_S_", "Au_"))
    ][:12]
    if not sample:
        print("no jpeg_q50 sample")
        return 2
    print(
        f"jpegio={jpegio_available()} jpeglib={jpeglib_available()} "
        f"n_sample={len(sample)}"
    )
    results: List[Dict[str, Any]] = []
    for r in sample:
        path = Path(r.path)
        if not path.is_absolute():
            path = ROOT / path
        results.append(audit_one(path))
    n_ok = sum(1 for r in results if r["ok"])
    out = {
        "n": len(results),
        "n_ok": n_ok,
        "gate": "PASS — input path clean" if n_ok == len(results) else "FAIL — feed anomaly",
        "rows": results,
    }
    dest = ROOT / "eval" / "reports" / "casia2-catnet-tps-q50" / "input_path_audit.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n", "n_ok", "gate")}, indent=2))
    for r in results:
        flag = "OK" if r["ok"] else "BAD"
        print(
            f"  [{flag}] ephemeral={r['ephemeral_jpeg']} jpeglib={r['jpeglib']} "
            f"qt_match={r.get('qtable_match')} spatial={r.get('spatial')} "
            f"{Path(r['path']).name}"
        )
    print(f"wrote {dest}")
    return 0 if n_ok == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
