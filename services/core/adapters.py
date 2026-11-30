"""Unified model adapter interface.

Every GitHub project integrated into the platform is wrapped in a subclass of
:class:`ForensicModelAdapter`, so the API never talks to a third-party repo
directly. The adapter contract is:

    load_model()              -> bool
    warmup()                  -> None
    predict(payload)          -> dict
    normalize_output(result)  -> ToolResult
    generate_visualization()  -> artifacts
    get_confidence()          -> float
    get_reliability()         -> float
    get_metadata()            -> dict
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from schemas.forensic_result import Modality, ToolResult
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)

#: Serialises the loading of the native weights across the operator thread
#: pool. Building two large networks at the same time can exhaust the GPU
#: memory before either of them is finished.
_LOAD_LOCK = threading.RLock()


class ForensicModelAdapter(ABC):
    """Base class for every forensic operator."""

    #: Stable identifier used in the API, the configs and the evidence chain.
    name: str = "adapter"
    #: Modality the operator primarily operates on.
    modality: Modality = Modality.IMAGE
    #: ``evidence`` votes on the verdict; ``conditioning`` describes the input
    #: and is used to weight other evidence (see evidence_fusion).
    role: str = "evidence"
    #: Backend selected when no explicit choice is made.
    default_backend: str = "native"
    #: Backends this adapter supports, in priority order.
    supported_backends: Tuple[str, ...] = ("native", "heuristic")

    def __init__(self, spec=None, **kwargs: Any) -> None:
        self.spec = spec
        self.backend = kwargs.pop("backend", None) or getattr(spec, "backend", None) or self.default_backend
        self.options: Dict[str, Any] = dict(getattr(spec, "options", {}) or {})
        self.options.update(kwargs)
        self.device: str = self._resolve_device()
        self._model: Any = None
        self._loaded_backend: Optional[str] = None
        self._last_result: Optional[ToolResult] = None
        self._last_used_at: float = 0.0
        #: Set when the native path was expected but this call used the
        #: heuristic implementation; used to down-rate the reported reliability.
        self._fell_back_this_call: bool = False

    def touch(self) -> None:
        self._last_used_at = time.monotonic()

    def unload_model(self) -> bool:
        """Release native weights from RAM/VRAM so smaller hosts never OOM."""
        had_model = self._model is not None or self._loaded_backend == "native"
        self._model = None
        self._loaded_backend = None
        if self.spec is not None:
            self.backend = str(getattr(self.spec, "backend", self.default_backend) or self.default_backend)
        else:
            self.backend = self.default_backend
        return had_model

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _resolve_device(self) -> str:
        requested = str(self.options.get("device", "auto")).lower()
        if requested != "auto":
            return requested
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    # ------------------------------------------------------------------ #
    # contract
    # ------------------------------------------------------------------ #
    def load_model(self) -> bool:
        """Load the underlying weights. Returns True for the native backend."""
        if self._loaded_backend is not None:
            return self._loaded_backend == "native"

        wants_native = self.spec.backend == "native" if self.spec else False
        if wants_native and "native" in self.supported_backends:
            try:
                # The operators run in a thread pool and several of them
                # build heavy networks at the same time. Loading is
                # serialised so the GPU never has to hold two models'
                # worth of weights while they are being transferred.
                with _LOAD_LOCK:
                    self._model = self._load_native()
                self.backend = "native"
                self._loaded_backend = "native"
                self.touch()
                return True
            except Exception as exc:
                logger.warning(
                    "%s: native backend unavailable (%s); falling back to heuristic",
                    self.name,
                    exc,
                )
                self._model = None

        self.backend = "heuristic"
        self._loaded_backend = "heuristic"
        try:
            self._load_heuristic_state()
        except Exception as exc:
            logger.warning("%s: heuristic init failed (%s)", self.name, exc)
        return False

    def retry_native(self) -> bool:
        """Try the native backend again after a failed load.

        The first load can fail for transient reasons — a CUDA context that
        is not ready yet, a GPU that is momentarily out of memory, a
        module that another thread was still importing. Retrying later
        recovers the operator instead of leaving it on the fallback for
        the rest of the process lifetime.
        """
        if self._loaded_backend == "native":
            return True
        with _LOAD_LOCK:
            try:
                self._model = self._load_native()
            except Exception as exc:
                logger.info("%s: native retry failed (%s)", self.name, exc)
                return False
            self.backend = "native"
            self._loaded_backend = "native"
            return True

    def warmup(self) -> None:
        """Pre-load the model so the first real request is fast."""
        self.load_model()

    def unload_model(self, release_shared_clip: bool = True) -> bool:
        """Release native network weights from RAM/VRAM for bounded-memory operation."""
        with _LOAD_LOCK:
            was_loaded = self._model is not None or self._loaded_backend == "native"
            self._model = None
            if self._loaded_backend == "native":
                self._loaded_backend = None
            try:
                from services.orchestrator import executor

                executor._LOADED.discard(self.name)
            except Exception:
                pass
            if release_shared_clip and self.name in ("spec_clip", "univfd"):
                try:
                    from services.image_forensics import spec_clip_adapter

                    spec_clip_adapter.release_shared_clip()
                except Exception:
                    pass
            return was_loaded

    def run(self, payload: Dict[str, Any]) -> ToolResult:
        """Execute the operator and return the normalised result."""
        if self._loaded_backend is None:
            self.load_model()
        self.touch()
        self._fell_back_this_call = False

        started = time.perf_counter()
        status = "ok"
        try:
            raw = self.predict(payload)
        except Exception as exc:
            logger.exception("%s: prediction failed", self.name)
            return ToolResult(
                tool=self.name,
                modality=self.modality,
                status="failed",
                reliability_score=0.0,
                backend=self.backend,
                latency_ms=int((time.perf_counter() - started) * 1000),
                warnings=[f"{type(exc).__name__}: {exc}"],
            )

        if not isinstance(raw, dict):
            raw = {"fake_score": float(raw or 0.0)}

        result = self.normalize_output(raw)
        result.tool = self.name
        result.modality = self.modality
        result.role = getattr(self, "role", "evidence")
        result.backend = "heuristic" if self._fell_back_this_call else self.backend
        result.status = str(raw.get("status") or status)
        result.latency_ms = int((time.perf_counter() - started) * 1000)

        # A fallback is not the model that was promised. Say so, and make the
        # reported reliability reflect it, so the fusion weight (which is
        # reliability-driven) cannot be carried by a heuristic stand-in.
        wants_native = self.spec is not None and getattr(self.spec, "backend", None) == "native"
        if wants_native and (self.backend != "native" or self._fell_back_this_call):
            if result.reliability_score > 0:
                result.reliability_score = clamp(result.reliability_score * 0.6)
            result.warnings.append("原生权重不可用，本次为启发式降级结果（可信度已下调）")

        self._last_result = result
        self._last_used_at = time.time()
        return result

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the model. Implemented by each concrete adapter."""
        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(payload)
            except Exception as exc:
                # A transient failure (an out-of-memory spike, a CUDA
                # hiccup) must not permanently downgrade the operator: the
                # next call retries the native path.
                logger.warning(
                    "%s: native inference failed (%s); using heuristic for this call",
                    self.name,
                    exc,
                )
                self._fell_back_this_call = True
        return self._predict_heuristic(payload)

    def normalize_output(self, raw: Dict[str, Any]) -> ToolResult:
        """Convert a raw model output into the unified :class:`ToolResult`."""
        fake_score = clamp(raw.get("fake_score", 0.0))
        localization = clamp(raw.get("localization_score", fake_score))
        reliability = clamp(raw.get("reliability_score", 0.5))
        confidence = raw.get("confidence")
        confidence = clamp(confidence if confidence is not None else fake_score * reliability)

        artifacts = list(raw.get("artifacts") or [])
        mask_uri = raw.get("mask_uri")
        heatmap_uri = raw.get("heatmap_uri")
        overlay_uri = raw.get("overlay_uri")
        if mask_uri and mask_uri not in artifacts:
            artifacts.insert(0, mask_uri)
        if heatmap_uri and heatmap_uri not in artifacts:
            artifacts.insert(1, heatmap_uri)
        if overlay_uri and overlay_uri not in artifacts:
            artifacts.insert(2, overlay_uri)

        return ToolResult(
            tool=self.name,
            modality=self.modality,
            status=raw.get("status", "ok"),
            fake_score=fake_score,
            localization_score=localization,
            reliability_score=reliability,
            confidence=confidence,
            mask_uri=mask_uri,
            heatmap_uri=heatmap_uri,
            overlay_uri=overlay_uri,
            artifacts=artifacts,
            warnings=list(raw.get("warnings") or []),
            metrics=dict(raw.get("metrics") or {}),
        )

    def generate_visualization(self, payload: Dict[str, Any]) -> List[str]:
        """Produce visualisation artefacts (masks, heatmaps, plots)."""
        return list(self._last_result.artifacts) if self._last_result else []

    def get_confidence(self) -> float:
        return self._last_result.confidence if self._last_result else 0.0

    def get_reliability(self) -> float:
        return self._last_result.reliability_score if self._last_result else 0.0

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "tool": self.name,
            "modality": self.modality.value,
            "backend": self.backend,
            "device": self.device,
            "options": dict(self.options),
            "loaded": self._loaded_backend is not None,
        }

    # ------------------------------------------------------------------ #
    # hooks
    # ------------------------------------------------------------------ #
    def _load_native(self) -> Any:
        raise NotImplementedError

    def _load_heuristic_state(self) -> None:
        """Optional preparation for the heuristic backend."""
        return None

    def _predict_native(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def _predict_heuristic(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Heuristic backend.

        Concrete adapters may implement either ``_predict_heuristic`` or the
        public ``heuristic_predict``; both are supported.
        """
        public = getattr(self, "heuristic_predict", None)
        if callable(public) and public is not HeuristicAdapter.heuristic_predict:
            return public(payload)
        raise NotImplementedError(f"{self.name} has no heuristic implementation")

    def heuristic_predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Public entry point for the heuristic backend (override me)."""
        raise NotImplementedError(f"{self.name} has no heuristic implementation")


class HeuristicAdapter(ForensicModelAdapter):
    """Base class for operators that only implement the heuristic backend."""

    default_backend = "heuristic"
    supported_backends = ("heuristic",)

    def _load_native(self) -> Any:
        raise RuntimeError(f"{self.name} has no native backend")

    def _predict_native(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._predict_heuristic(payload)

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.heuristic_predict(payload)
