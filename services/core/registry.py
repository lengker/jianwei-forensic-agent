"""Registry of forensic operators."""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Type

from services.core.adapters import ForensicModelAdapter
from services.core.logging import get_logger

logger = get_logger(__name__)

_ADAPTERS: Dict[str, Type[ForensicModelAdapter]] = {}
_INSTANCES: Dict[str, ForensicModelAdapter] = {}
#: Re-entrant because ``get_adapter`` holds it while the catalogue import
#: calls back into ``register``.
_INSTANCES_LOCK = threading.RLock()


def register(name: str, adapter_class: Type[ForensicModelAdapter]) -> None:
    """Register an adapter class under ``name``."""
    with _INSTANCES_LOCK:
        _ADAPTERS[name] = adapter_class
        _INSTANCES.pop(name, None)


def registered_names() -> List[str]:
    _ensure_catalog()
    return sorted(_ADAPTERS)


def get_adapter(name: str) -> Optional[ForensicModelAdapter]:
    """Return (and cache) the adapter instance for ``name``."""
    with _INSTANCES_LOCK:
        if name in _INSTANCES:
            return _INSTANCES[name]
        _ensure_catalog()
        adapter_class = _ADAPTERS.get(name)
        if adapter_class is None:
            return None
        from services.core.config import get_settings

        settings = get_settings()
        spec = settings.model(name)
        try:
            instance = adapter_class(spec)
        except Exception as exc:
            logger.exception("failed to instantiate adapter %s", name)
            instance = _FailedAdapter(name, str(exc))
        _INSTANCES[name] = instance
        return instance


_CATALOG_LOADED = False
_CATALOG_LOCK = threading.Lock()


_catalog_error: Optional[str] = None


def _ensure_catalog() -> None:
    """Import the operator catalogue once so the registry is populated.

    The operators run in a thread pool, so several threads can reach this
    function at the same time. Two invariants matter:

    * the flag is only set *after* a successful import — a failed import must
      not poison the process with a permanently empty registry (the previous
      version set it in the ``finally`` path, which turned every later job into
      a cascade of "unknown operator" and produced a confident verdict from the
      single adapter that happened to be registered);
    * a failed import is retried on the next call instead of being cached.
    """
    global _CATALOG_LOADED, _catalog_error
    if _CATALOG_LOADED:
        return
    with _CATALOG_LOCK:
        if _CATALOG_LOADED:
            return
        try:
            import services.core.operator_catalog  # noqa: F401
        except Exception as exc:
            _catalog_error = f"{type(exc).__name__}: {exc}"
            logger.exception("cannot load the operator catalog: %s", exc)
            return
        _CATALOG_LOADED = True
        _catalog_error = None


def catalog_status() -> Dict[str, Any]:
    """Expose the catalog state for ``/health`` and the model registry panel."""
    _ensure_catalog()
    return {
        "loaded": _CATALOG_LOADED,
        "error": _catalog_error,
        "registered": sorted(_ADAPTERS),
    }


def warmup_all() -> Dict[str, bool]:
    """Pre-load every registered adapter."""
    outcome: Dict[str, bool] = {}
    for name in registered_names():
        adapter = get_adapter(name)
        if adapter is None:
            continue
        try:
            outcome[name] = adapter.load_model()
        except Exception as exc:
            logger.warning("warmup failed for %s: %s", name, exc)
            outcome[name] = False
    return outcome


def adapter_status() -> Dict[str, Dict[str, Any]]:
    """Describe every registered adapter (for the /health and /models endpoints)."""
    _ensure_catalog()
    status: Dict[str, Dict[str, Any]] = {}
    for name in registered_names():
        adapter = get_adapter(name)
        if adapter is None:
            continue
        spec = getattr(adapter, "spec", None)
        status[name] = {
            "backend": adapter.backend,
            "configured_backend": getattr(spec, "backend", None),
            "enabled": bool(getattr(spec, "enabled", True)),
            "weight": float(getattr(spec, "weight", 1.0) or 1.0),
            "modality": adapter.modality.value,
            "device": adapter.device,
            "loaded": adapter._loaded_backend is not None,
            "repo": getattr(spec, "repo", None),
            "checkpoint": getattr(spec, "checkpoint", None),
        }
    return status


class _FailedAdapter(ForensicModelAdapter):
    """Placeholder used when an adapter cannot be instantiated."""

    def __init__(self, name: str, error: str) -> None:
        super().__init__(None)
        self.name = name
        self.error = error

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise RuntimeError(self.error)
