"""Per-job evidence integrity manifest (M3-1 / D1).

Writes ``manifest.json`` next to analysis artifacts with SHA-256 digests of
inputs, operator weights, config snapshots, and output artefacts. Optional HMAC
over ``manifest_digest`` when ``SECRET_KEY`` / ``MANIFEST_HMAC_KEY`` is set.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from services.core.config import CONFIG_DIR, get_settings
from services.core.logging import get_logger

logger = get_logger(__name__)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _config_digests() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name in ("thresholds.yaml", "gates.yaml", "calibration.yaml", "models.yaml"):
        path = CONFIG_DIR / name
        if path.exists():
            out[name] = sha256_file(path)
    return out


def _source_digest() -> Optional[str]:
    """Digest of the source tree, for deployments without ``.git``.

    An air-gapped or client-side install often ships without git metadata, which
    would leave ``code_rev: null`` in every manifest — an evidence chain that
    cannot name the code that produced it. This falls back to a content digest
    over the runtime packages, so manifests stay comparable and tamper-evident
    even there.
    """
    root = CONFIG_DIR.parent
    digest = hashlib.sha256()
    found = False
    for package in ("services", "apps", "schemas"):
        base = root / package
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            digest.update(path.relative_to(root).as_posix().encode("utf-8"))
            try:
                digest.update(path.read_bytes())
            except OSError:  # pragma: no cover - transient FS errors
                continue
            found = True
    return f"src:{digest.hexdigest()[:16]}" if found else None


def code_revision() -> str:
    """Git revision when available, else a source-tree digest, else ``unknown``."""
    return _git_rev() or _source_digest() or "unknown"


def _git_rev() -> Optional[str]:
    head = CONFIG_DIR.parent / ".git" / "HEAD"
    if not head.exists():
        return None
    text = head.read_text(encoding="utf-8").strip()
    if text.startswith("ref:"):
        ref = text.split(" ", 1)[1].strip()
        ref_path = CONFIG_DIR.parent / ".git" / ref
        if ref_path.exists():
            return ref_path.read_text(encoding="utf-8").strip()[:40]
        return ref
    return text[:40]


def build_manifest(
    *,
    job_id: str,
    inputs: Sequence[Dict[str, Any]],
    operators: Sequence[Dict[str, Any]],
    artifacts: Sequence[Dict[str, Any]],
    started_at: Optional[str] = None,
    finished_at: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "version": "1",
        "job_id": job_id,
        "started_at": started_at or datetime.now(timezone.utc).isoformat(),
        "finished_at": finished_at or datetime.now(timezone.utc).isoformat(),
        "code_rev": code_revision(),
        "config_sha256": _config_digests(),
        "inputs": list(inputs),
        "operators": list(operators),
        "artifacts": list(artifacts),
    }
    if extra:
        payload["extra"] = dict(extra)
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = sha256_bytes(canonical.encode("utf-8"))
    payload["manifest_digest"] = digest
    key = (os.getenv("MANIFEST_HMAC_KEY") or os.getenv("SECRET_KEY") or "").strip()
    if key:
        payload["manifest_hmac"] = hmac.new(
            key.encode("utf-8"), digest.encode("utf-8"), hashlib.sha256
        ).hexdigest()
    return payload


def write_manifest(job_dir: Path, manifest: Dict[str, Any]) -> Path:
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("wrote integrity manifest %s digest=%s", path, manifest.get("manifest_digest"))
    return path


def collect_input_entry(path: Path) -> Dict[str, Any]:
    path = Path(path)
    return {
        "path": str(path),
        "size": path.stat().st_size if path.exists() else 0,
        "sha256": sha256_file(path) if path.exists() else None,
    }


def collect_artifact_entries(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists() or not p.is_file():
            continue
        out.append({"path": str(p), "size": p.stat().st_size, "sha256": sha256_file(p)})
    return out


def operator_weight_entry(tool: str, checkpoint: Optional[Path]) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"tool": tool}
    settings = get_settings()
    spec = settings.model(tool) if tool in settings.models else None
    if spec is not None:
        entry["backend"] = getattr(spec, "backend", None)
        entry["weight"] = float(getattr(spec, "weight", 0.0) or 0.0)
        ckpt = checkpoint or (Path(spec.checkpoint) if spec.checkpoint else None)
    else:
        ckpt = checkpoint
    if ckpt is not None:
        ckpt = Path(ckpt)
        if not ckpt.is_absolute():
            ckpt = CONFIG_DIR.parent / ckpt
        if ckpt.exists():
            entry["weight_path"] = str(ckpt)
            entry["weight_sha256"] = sha256_file(ckpt)
    return entry
