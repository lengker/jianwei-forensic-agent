"""Adaptive Model Memory Pool & Hardware Resource Profile Manager.

Solves two critical production challenges simultaneously:
1. Small-memory laptops / workstations (e.g., 8-16 GB RAM with <2.5 GB free + 8 GB VRAM)
   can run ALL 21 multimodal neural operators natively via LRU eviction, shared CLIP
   backbones, and sequential streaming (`load -> infer -> evict`) without ever hitting
   `MemoryError`, `CUDA OOM`, or degrading into low-trust heuristics.
2. High-memory enterprise GPU servers (>32 GB RAM / 24+ GB VRAM) automatically keep all
   operators warm and resident in VRAM for sub-second high-throughput concurrency.
"""
from __future__ import annotations

import gc
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from services.core.config import get_settings
from services.core.logging import get_logger

logger = get_logger(__name__)

VALID_RESOURCE_PROFILES = ("auto", "low_memory", "balanced", "enterprise")

# Tools that share `_SHARED_CLIP_MODEL` in-process
CLIP_SHARED_GROUP = {"spec_clip", "univfd"}

# Heavy models (>400 MB) eligible for aggressive streaming unload under tight RAM/VRAM
HEAVY_MODELS = {"effort", "spec_clip", "univfd", "trufor", "mvssnet", "fasnet", "deepfakebench", "npr"}


class ModelMemoryManager:
    """Process-wide LRU lifecycle and RAM/VRAM budget governor for forensic adapters."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._lru: "OrderedDict[str, float]" = OrderedDict()
        self._override_profile: Optional[str] = None

    # ------------------------------------------------------------------ #
    # Profile resolution & telemetry
    # ------------------------------------------------------------------ #
    def configured_profile(self) -> str:
        if self._override_profile in VALID_RESOURCE_PROFILES:
            return self._override_profile
        env_prof = (os.getenv("RESOURCE_PROFILE") or "").strip().lower()
        if env_prof in VALID_RESOURCE_PROFILES:
            return env_prof
        runtime = get_settings().runtime or {}
        cfg_prof = str(runtime.get("resource_profile") or "auto").strip().lower()
        return cfg_prof if cfg_prof in VALID_RESOURCE_PROFILES else "auto"

    def set_profile(self, profile: str) -> str:
        norm = (profile or "auto").strip().lower()
        if norm not in VALID_RESOURCE_PROFILES:
            raise ValueError(f"Unsupported resource_profile '{profile}'. Allowed: {VALID_RESOURCE_PROFILES}")
        with self._lock:
            self._override_profile = norm
        # If switching to low_memory immediately trim excess resident models
        eff = self.effective_profile()
        if eff == "low_memory":
            self.trim_to_budget(max_keep=1)
        elif eff == "balanced":
            self.trim_to_budget(max_keep=3)
        return eff

    def host_memory(self) -> Dict[str, float]:
        try:
            import psutil

            vm = psutil.virtual_memory()
            return {
                "total_mb": round(vm.total / (1024 * 1024), 1),
                "available_mb": round(vm.available / (1024 * 1024), 1),
                "used_percent": round(float(vm.percent), 1),
            }
        except Exception:
            return {"total_mb": 0.0, "available_mb": 4096.0, "used_percent": 0.0}

    def gpu_memory(self) -> Dict[str, Any]:
        try:
            import torch

            if not torch.cuda.is_available():
                return {"available": False, "total_mb": 0.0, "allocated_mb": 0.0, "reserved_mb": 0.0, "free_mb": 0.0}
            props = torch.cuda.get_device_properties(0)
            total = props.total_memory / (1024 * 1024)
            alloc = torch.cuda.memory_allocated(0) / (1024 * 1024)
            reserv = torch.cuda.memory_reserved(0) / (1024 * 1024)
            return {
                "available": True,
                "device_name": torch.cuda.get_device_name(0),
                "total_mb": round(total, 1),
                "allocated_mb": round(alloc, 1),
                "reserved_mb": round(reserv, 1),
                "free_mb": round(max(0.0, total - alloc), 1),
            }
        except Exception:
            return {"available": False, "total_mb": 0.0, "allocated_mb": 0.0, "reserved_mb": 0.0, "free_mb": 0.0}

    def effective_profile(self) -> str:
        cfg = self.configured_profile()
        if cfg != "auto":
            return cfg
        hm = self.host_memory()
        gm = self.gpu_memory()
        total_ram = hm["total_mb"]
        avail_ram = hm["available_mb"]
        vram_total = float(gm.get("total_mb") or 0.0)

        if (0 < total_ram <= 18500 and avail_ram < 3200) or avail_ram < 2400:
            return "low_memory"
        if (0 < vram_total <= 8600) or (0 < total_ram <= 24000):
            return "balanced"
        return "enterprise"

    def policy_limits(self, profile: Optional[str] = None) -> Dict[str, Any]:
        eff = profile or self.effective_profile()
        if eff == "low_memory":
            return {
                "profile": "low_memory",
                "max_resident_models": 2,
                "max_free_mb_floor_cap": 600,
                "video_max_side": 768,
                "video_max_frames": 96,
                "cascade_early_exit": True,
                "stream_evict_heavy": True,
            }
        if eff == "balanced":
            return {
                "profile": "balanced",
                "max_resident_models": 4,
                "max_free_mb_floor_cap": 950,
                "video_max_side": 960,
                "video_max_frames": 160,
                "cascade_early_exit": True,
                "stream_evict_heavy": False,
            }
        return {
            "profile": "enterprise",
            "max_resident_models": 16,
            "max_free_mb_floor_cap": 1500,
            "video_max_side": 1280,
            "video_max_frames": 300,
            "cascade_early_exit": False,
            "stream_evict_heavy": False,
        }

    # ------------------------------------------------------------------ #
    # LRU lifecycle & smart pre-load eviction
    # ------------------------------------------------------------------ #
    def mark_used(self, tool: str) -> None:
        with self._lock:
            self._lru[tool] = time.time()
            self._lru.move_to_end(tool)

    def mark_unloaded(self, tool: str) -> None:
        with self._lock:
            self._lru.pop(tool, None)

    def resident_models(self) -> List[str]:
        from services.core.registry import get_adapter, registered_names

        alive: List[str] = []
        for name in registered_names():
            ad = get_adapter(name)
            if ad is not None and getattr(ad, "_model", None) is not None and getattr(ad, "_loaded_backend", None) == "native":
                alive.append(name)
        return alive

    def _evict_one(self, victim: str, keep_shared_clip: bool = False) -> bool:
        from services.core.registry import get_adapter

        ad = get_adapter(victim)
        if ad is None or getattr(ad, "_model", None) is None:
            self.mark_unloaded(victim)
            return False
        ad.unload_model(release_shared_clip=not keep_shared_clip)
        self.mark_unloaded(victim)
        logger.info("memory_manager: evicted idle model '%s' to reclaim RAM/VRAM", victim)
        return True

    def prepare_for_operator(self, tool: str, requested_floor_mb: int) -> int:
        """Reclaim idle model memory BEFORE checking floor, and return effective floor MB."""
        limits = self.policy_limits()
        effective_floor = min(int(requested_floor_mb), int(limits["max_free_mb_floor_cap"]))

        with self._lock:
            resident = self.resident_models()
            for r in resident:
                if r not in self._lru:
                    self._lru[r] = 0.0

            if tool in resident:
                self.mark_used(tool)
                return 200  # Already resident in memory

            hm = self.host_memory()
            gm = self.gpu_memory()
            need_evict = (
                len(resident) >= int(limits["max_resident_models"])
                or hm["available_mb"] < max(effective_floor + 250, 900)
                or (gm.get("available") and float(gm.get("free_mb", 9999)) < 2200)
            )
            if need_evict and resident:
                keep_clip = tool in CLIP_SHARED_GROUP
                # Evict oldest unused models first (prefer non-CLIP-mates if loading a CLIP model)
                candidates = [k for k in list(self._lru.keys()) if k in resident and k != tool]
                if keep_clip:
                    candidates.sort(key=lambda k: (1 if k in CLIP_SHARED_GROUP else 0, self._lru.get(k, 0.0)))
                evicted_any = False
                for victim in candidates:
                    hm_now = self.host_memory()
                    gm_now = self.gpu_memory()
                    alive_now = self.resident_models()
                    enough_slots = len(alive_now) < int(limits["max_resident_models"])
                    enough_ram = hm_now["available_mb"] >= max(effective_floor + 150, 750)
                    enough_vram = (not gm_now.get("available")) or float(gm_now.get("free_mb", 9999)) >= 2200
                    if enough_slots and enough_ram and enough_vram:
                        break
                    if self._evict_one(victim, keep_shared_clip=keep_clip):
                        evicted_any = True
                if evicted_any:
                    self._collect_garbage()

        return effective_floor

    def after_operator_run(self, tool: str) -> None:
        self.mark_used(tool)
        limits = self.policy_limits()
        if not limits["stream_evict_heavy"] or tool not in HEAVY_MODELS:
            return
        hm = self.host_memory()
        gm = self.gpu_memory()
        tight_ram = hm["available_mb"] < 1400
        tight_vram = bool(gm.get("available")) and float(gm.get("free_mb", 9999)) < 1800
        if tight_ram or tight_vram:
            with self._lock:
                # Keep shared CLIP if the companion operator might run next, unless memory is critically low
                keep_clip = (tool in CLIP_SHARED_GROUP) and hm["available_mb"] >= 900
                self._evict_one(tool, keep_shared_clip=keep_clip)
                self._collect_garbage()

    def trim_to_budget(self, max_keep: int = 1) -> List[str]:
        evicted: List[str] = []
        with self._lock:
            resident = self.resident_models()
            candidates = [k for k in list(self._lru.keys()) if k in resident]
            for r in resident:
                if r not in candidates:
                    candidates.insert(0, r)
            while len(candidates) > max(0, max_keep):
                victim = candidates.pop(0)
                if self._evict_one(victim, keep_shared_clip=False):
                    evicted.append(victim)
            if evicted:
                self._collect_garbage()
        return evicted

    def unload_all(self) -> Dict[str, Any]:
        before_ram = self.host_memory()
        before_gpu = self.gpu_memory()
        evicted = self.trim_to_budget(max_keep=0)
        # Also explicitly drop shared CLIP singleton if loaded
        try:
            from services.image_forensics import spec_clip_adapter

            spec_clip_adapter.release_shared_clip()
        except Exception:
            pass
        self._collect_garbage()
        after_ram = self.host_memory()
        after_gpu = self.gpu_memory()
        return {
            "unloaded_models": evicted,
            "ram_before_mb": before_ram["available_mb"],
            "ram_after_mb": after_ram["available_mb"],
            "vram_free_before_mb": before_gpu.get("free_mb", 0.0),
            "vram_free_after_mb": after_gpu.get("free_mb", 0.0),
        }

    @staticmethod
    def _collect_garbage() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def snapshot(self) -> Dict[str, Any]:
        eff = self.effective_profile()
        return {
            "configured_profile": self.configured_profile(),
            "effective_profile": eff,
            "limits": self.policy_limits(eff),
            "host_memory": self.host_memory(),
            "gpu_memory": self.gpu_memory(),
            "resident_models": self.resident_models(),
        }


_MANAGER: Optional[ModelMemoryManager] = None


def get_memory_manager() -> ModelMemoryManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = ModelMemoryManager()
    return _MANAGER
