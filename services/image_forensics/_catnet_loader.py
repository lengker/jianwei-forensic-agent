"""Fail-loud CAT-Net weight loader (same spirit as ``_pscc_loader``).

Missing or mismatched checkpoints raise ``RuntimeError`` — never silent
identity scores.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from services.core.logging import get_logger

logger = get_logger(__name__)


def resolve_catnet_checkpoint(repo: Path, explicit: Optional[Path] = None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            repo / "output" / "splicing_dataset" / "CAT_full" / "CAT_full_v2.pth.tar",
            repo / "weights" / "CAT_full_v2.pth.tar",
            repo / "CAT_full_v2.pth.tar",
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    raise RuntimeError(
        "CAT-Net checkpoint missing. Expected CAT_full_v2.pth.tar under "
        f"{repo}/output/splicing_dataset/CAT_full/ or {repo}/weights/. "
        "Download from https://huggingface.co/jtz18/CAT-NET (do not invent scores)."
    )


def load_catnet_state(checkpoint: Path) -> Dict[str, Any]:
    import torch

    if not checkpoint.exists():
        raise RuntimeError(f"CAT-Net checkpoint missing: {checkpoint}")
    try:
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(str(checkpoint), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        return state["state_dict"]
    if isinstance(state, dict) and "model" in state:
        return state["model"]
    if isinstance(state, dict):
        return state
    raise RuntimeError(f"CAT-Net checkpoint unrecognised format: {checkpoint}")


def apply_state_dict(model: Any, state: Dict[str, Any], *, name: str = "catnet") -> Tuple[int, int]:
    """Load weights; fail if too many keys are missing (silent 0.5 is forbidden)."""
    cleaned = {}
    for k, v in state.items():
        nk = k[len("module.") :] if k.startswith("module.") else k
        cleaned[nk] = v
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    n_missing = len(missing) if missing is not None else 0
    n_unexpected = len(unexpected) if unexpected is not None else 0
    if n_missing > 20:
        sample = list(missing)[:5]
        raise RuntimeError(
            f"CAT-Net {name} checkpoint mismatch: {n_missing} weights missing "
            f"(e.g. {sample}). Refusing to run with a half-loaded network."
        )
    if n_unexpected:
        logger.warning("CAT-Net %s: %d unused weights", name, n_unexpected)
    return n_missing, n_unexpected
