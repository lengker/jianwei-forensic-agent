"""Evaluation harness: run operators / agent against labelled manifests."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from eval.metrics import summarize_binary
from services.core.logging import get_logger
from services.core.registry import get_adapter
from services.core.utils import clamp

logger = get_logger(__name__)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "eval" / "manifests"


@dataclass
class ManifestRow:
    path: str
    label: int
    source: str = "unknown"
    split: str = "test"
    task: str = "image_tamper"
    mask: Optional[str] = None
    subset: str = "clean"
    sha256: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ManifestRow":
        return cls(
            path=str(data["path"]),
            label=int(data["label"]),
            source=str(data.get("source", "unknown")),
            split=str(data.get("split", "test")),
            task=str(data.get("task", "image_tamper")),
            mask=data.get("mask"),
            subset=str(data.get("subset", "clean")),
            sha256=data.get("sha256"),
            meta=dict(data.get("meta") or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        if not out["meta"]:
            out.pop("meta")
        if out["mask"] is None:
            out.pop("mask")
        if out["sha256"] is None:
            out.pop("sha256")
        return out

    def resolve(self, root: Path = ROOT) -> Path:
        p = Path(self.path)
        return p if p.is_absolute() else (root / p)


def load_manifest(path: Path | str, *, split: Optional[str] = None) -> List[ManifestRow]:
    rows: List[ManifestRow] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = ManifestRow.from_dict(json.loads(line))
            if split is not None and row.split != split:
                continue
            rows.append(row)
    return rows


def write_manifest(path: Path | str, rows: Iterable[ManifestRow]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _load_image_rgb(path: Path) -> np.ndarray:
    import cv2

    from services.core.utils import imread

    image = imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _build_eval_payload(
    row: ManifestRow,
    path: Path,
    *,
    artifact_dir: Path,
    stem: str,
) -> Dict[str, Any]:
    """Build modality-appropriate adapter payload for image / audio / video manifests."""
    base: Dict[str, Any] = {
        "source_path": str(path),
        "subset": row.subset,
        "artifact_dir": artifact_dir,
        "stem": stem,
    }
    if row.task == "audio_spoof":
        from services.media.audio_extractor import load_audio

        samples, sr = load_audio(path, sample_rate=16000, mono=True)
        base["samples"] = samples
        base["sample_rate"] = sr
        return base

    if row.task == "video_deepfake":
        from services.face.detector import build_face_detector
        from services.media.frame_sampler import FrameSampler

        sampler = FrameSampler(sample_fps=8.0, max_frames=64)
        frames = sampler.sample(path)
        if not frames:
            raise ValueError(f"cannot decode frames from video: {path}")
        images = [f.image for f in frames]
        times = [float(getattr(f, "timestamp", i / 25.0)) for i, f in enumerate(frames)]
        span = times[-1] - times[0] if len(times) >= 2 else 0.0
        eff_fps = round((len(frames) - 1) / span, 4) if span > 1e-6 else 25.0
        detector = build_face_detector()
        faces = []
        last_f = []
        for i, img in enumerate(images):
            if i % 4 == 0 or not last_f:
                last_f = detector.detect(img)
            faces.append(last_f)
        base["frames"] = images
        base["video"] = np.stack(images, axis=0)
        base["frame_times"] = times
        base["fps"] = eff_fps
        base["faces"] = faces
        base["video_path"] = str(path)
        return base

    base["image"] = _load_image_rgb(path)
    return base


def run_operator(
    tool: str,
    rows: Sequence[ManifestRow],
    *,
    artifact_dir: Path,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Run one adapter over a manifest; returns row dicts with score/label."""
    adapter = get_adapter(tool)
    if adapter is None:
        raise RuntimeError(f"adapter not registered: {tool}")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    out: List[Dict[str, Any]] = []
    selected = list(rows)[: limit if limit is not None else None]
    for idx, row in enumerate(selected):
        path = row.resolve()
        record: Dict[str, Any] = {
            "tool": tool,
            "path": str(path),
            "label": row.label,
            "source": row.source,
            "split": row.split,
            "subset": row.subset,
            "task": row.task,
        }
        try:
            payload = _build_eval_payload(
                row,
                path,
                artifact_dir=artifact_dir / tool / f"{idx:05d}",
                stem=tool,
            )
            result = adapter.run(payload)
            record.update(
                {
                    "score": float(result.fake_score),
                    "localization": float(result.localization_score),
                    "reliability": float(result.reliability_score),
                    "status": result.status,
                    "backend": result.backend,
                    "error": None,
                }
            )
        except Exception as exc:
            logger.warning("operator %s failed on %s: %s", tool, path, exc)
            record.update(
                {
                    "score": float("nan"),
                    "localization": float("nan"),
                    "reliability": 0.0,
                    "status": "error",
                    "backend": None,
                    "error": str(exc),
                }
            )
        out.append(record)
    return out


def metrics_for_records(
    records: Sequence[Dict[str, Any]],
    *,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    ok = [r for r in records if r.get("status") in ("ok", "") and _finite(r.get("score"))]
    if not ok:
        return {"n": 0, "n_ok": 0, "auc": None, "eer": None}
    y_true = [int(r["label"]) for r in ok]
    y_score = [float(r["score"]) for r in ok]
    summary = summarize_binary(y_true, y_score, threshold=threshold)
    summary["n_ok"] = len(ok)
    summary["n_error"] = len(records) - len(ok)
    return summary


def _finite(v: Any) -> bool:
    try:
        return bool(np.isfinite(float(v)))
    except Exception:
        return False


def group_metrics(
    records: Sequence[Dict[str, Any]],
    keys: Sequence[str] = ("tool", "subset"),
) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for row in records:
        key = "|".join(str(row.get(k, "")) for k in keys)
        buckets.setdefault(key, []).append(row)
    return {key: metrics_for_records(vals) for key, vals in sorted(buckets.items())}


def run_end_to_end(
    rows: Sequence[ManifestRow],
    tools: Sequence[str],
    *,
    artifact_dir: Path,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Run ForensicAgent-style fusion per sample (serial, registry adapters)."""
    from services.orchestrator.evidence_fusion import fuse

    artifact_dir.mkdir(parents=True, exist_ok=True)
    out: List[Dict[str, Any]] = []
    selected = list(rows)[: limit if limit is not None else None]
    for idx, row in enumerate(selected):
        path = row.resolve()
        results = []
        shared_payload: Optional[Dict[str, Any]] = None
        try:
            shared_payload = _build_eval_payload(
                row,
                path,
                artifact_dir=artifact_dir / "e2e" / f"{idx:05d}",
                stem="e2e",
            )
        except Exception as exc:
            logger.warning("e2e payload build failed for %s: %s", path.name, exc)
        if shared_payload is not None:
            for tool in tools:
                adapter = get_adapter(tool)
                if adapter is None:
                    continue
                try:
                    results.append(adapter.run({**shared_payload, "stem": tool}))
                except Exception as exc:
                    logger.warning("e2e %s/%s: %s", tool, path.name, exc)
        fusion = fuse(results, planned=list(tools),
                      analysis_mode="aigc" if row.task == "image_aigc" else "forensics")
        out.append(
            {
                "path": str(path),
                "label": row.label,
                "source": row.source,
                "split": row.split,
                "subset": row.subset,
                "authenticity": fusion.authenticity_score,
                "verdict": fusion.verdict,
                "risk": fusion.risk_level.value,
                "coverage": fusion.coverage,
                "score": clamp(1.0 - float(fusion.authenticity_score)),
                "status": "ok" if results else "error",
            }
        )
    return out


def write_report(
    out_dir: Path,
    *,
    operator_metrics: Dict[str, Any],
    e2e_metrics: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "meta": meta or {},
        "operators": operator_metrics,
        "end_to_end": e2e_metrics or {},
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"# Eval report ({payload['generated_at']})",
        "",
        "## Operators",
        "",
        "| key | n | AUC | EER | FPR | FNR | uniq | binary? |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for key, m in operator_metrics.items():
        lines.append(
            "| {key} | {n} | {auc} | {eer} | {fpr} | {fnr} | {uniq} | {binary} |".format(
                key=key,
                n=m.get("n_ok", m.get("n", 0)),
                auc=_fmt(m.get("auc")),
                eer=_fmt(m.get("eer")),
                fpr=_fmt(m.get("fpr")),
                fnr=_fmt(m.get("fnr")),
                uniq=m.get("n_unique_scores", "—"),
                binary="yes" if m.get("score_nearly_binary") else "",
            )
        )
    if e2e_metrics:
        lines.extend(["", "## End-to-end", "", "```json", json.dumps(e2e_metrics, indent=2), "```"])
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics_path


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.3f}"
    except Exception:
        return str(v)
