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


PROFILE_PRESETS: Dict[str, Dict[str, Any]] = {
    "lite": {"max_resident": 2, "evict_below_free_mb": 2400, "worker_concurrency": 1},
    "balanced": {"max_resident": 3, "evict_below_free_mb": 1800, "worker_concurrency": 1},
    "enterprise": {"max_resident": 8, "evict_below_free_mb": 1024, "worker_concurrency": 2},
}


def current_profile() -> str:
    from services.core.config import get_settings

    raw = str((get_settings().runtime or {}).get("profile") or "lite").strip().lower()
    return raw if raw in PROFILE_PRESETS else "lite"


def set_runtime_profile(profile: str) -> Dict[str, Any]:
    from services.core.config import get_settings

    key = str(profile or "").strip().lower()
    if key not in PROFILE_PRESETS:
        raise ValueError(f"unsupported profile '{profile}', allowed: {sorted(PROFILE_PRESETS)}")
    preset = PROFILE_PRESETS[key]
    settings = get_settings()
    settings.runtime["profile"] = key
    settings.runtime["max_resident_heavy_models"] = preset["max_resident"]
    settings.runtime["evict_below_free_mb"] = preset["evict_below_free_mb"]
    settings.runtime["worker_concurrency"] = preset["worker_concurrency"]
    evicted = enforce_memory_budget()
    return {"profile": key, **preset, "evicted": evicted, "pool": memory_pool_status()}


def resident_native_models() -> List[str]:
    with _INSTANCES_LOCK:
        items = [
            (name, getattr(inst, "_last_used_at", 0.0))
            for name, inst in _INSTANCES.items()
            if getattr(inst, "_loaded_backend", None) == "native" and getattr(inst, "_model", None) is not None
        ]
    items.sort(key=lambda pair: pair[1])
    return [name for name, _ in items]


def unload_adapter(name: str) -> bool:
    """Unload native weights of ``name`` and drop shared CLIP if no longer used."""
    with _INSTANCES_LOCK:
        inst = _INSTANCES.get(name)
        if inst is None:
            return False
        unloaded = inst.unload_model()
        clip_users_alive = any(
            getattr(_INSTANCES.get(u), "_loaded_backend", None) == "native"
            and getattr(_INSTANCES.get(u), "_model", None) is not None
            for u in ("spec_clip", "univfd")
        )
    if not clip_users_alive:
        try:
            from services.image_forensics import spec_clip_adapter

            spec_clip_adapter._SHARED_CLIP_MODEL = None
        except Exception:
            pass
    return unloaded


def evict_lru_models(
    *,
    max_resident: Optional[int] = None,
    exclude: Optional[set] = None,
    force_one: bool = False,
) -> List[str]:
    """Evict least-recently-used native models until within budget."""
    import gc

    exclude_set = set(exclude or ())
    if max_resident is None:
        from services.core.config import get_settings

        rt = get_settings().runtime or {}
        preset = PROFILE_PRESETS[current_profile()]
        max_resident = int(rt.get("max_resident_heavy_models", preset["max_resident"]))

    ordered = resident_native_models()
    candidates = [n for n in ordered if n not in exclude_set]
    evicted: List[str] = []

    if force_one and candidates:
        victim = candidates.pop(0)
        if unload_adapter(victim):
            evicted.append(victim)
            ordered = [n for n in ordered if n != victim]

    while len(ordered) > max(1, max_resident) and candidates:
        victim = candidates.pop(0)
        if unload_adapter(victim):
            evicted.append(victim)
            ordered = [n for n in ordered if n != victim]

    if evicted:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        logger.info("LRU memory pool evicted %s (remaining resident=%s)", evicted, ordered)
    return evicted


def enforce_memory_budget(exclude: Optional[set] = None) -> List[str]:
    """Ensure resident model count and host free RAM respect the active profile."""
    from services.core.config import get_settings

    rt = get_settings().runtime or {}
    preset = PROFILE_PRESETS[current_profile()]
    threshold_mb = int(rt.get("evict_below_free_mb", preset["evict_below_free_mb"]))
    evicted = evict_lru_models(exclude=exclude)
    try:
        import psutil

        free_mb = psutil.virtual_memory().available / (1024 * 1024)
        while free_mb < threshold_mb:
            more = evict_lru_models(exclude=exclude, force_one=True)
            if not more:
                break
            evicted.extend(more)
            free_mb = psutil.virtual_memory().available / (1024 * 1024)
    except Exception:
        pass
    return evicted


def memory_pool_status() -> Dict[str, Any]:
    """Snapshot of host RAM, CUDA VRAM, active profile and resident models."""
    from services.core.config import get_settings

    rt = get_settings().runtime or {}
    preset = PROFILE_PRESETS[current_profile()]
    ram: Dict[str, Any] = {}
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram = {
            "total_mb": round(vm.total / (1024 * 1024), 1),
            "available_mb": round(vm.available / (1024 * 1024), 1),
            "used_percent": round(float(vm.percent), 1),
        }
    except Exception:
        pass

    vram: Dict[str, Any] = {"available": False}
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram = {
                "available": True,
                "device": torch.cuda.get_device_name(0),
                "total_mb": round(total_b / (1024 * 1024), 1),
                "free_mb": round(free_b / (1024 * 1024), 1),
                "allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1),
            }
    except Exception:
        pass

    return {
        "profile": current_profile(),
        "max_resident_heavy_models": int(rt.get("max_resident_heavy_models", preset["max_resident"])),
        "resident_native_models": resident_native_models(),
        "ram": ram,
        "vram": vram,
    }


class _FailedAdapter(ForensicModelAdapter):
    """Placeholder used when an adapter cannot be instantiated."""

    def __init__(self, name: str, error: str) -> None:
        super().__init__(None)
        self.name = name
        self.error = error

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise RuntimeError(self.error)
