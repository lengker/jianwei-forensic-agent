"""Parallel execution of forensic operators, with per-operator deadlines.

A single hung operator must never hang the whole job: every tool runs with the
``timeout_sec`` from ``configs/models.yaml`` and a late result is reported as
``status="timeout"`` instead of silently blocking the analysis.

Python threads cannot be killed, so a timed-out call keeps running in the pool
in the background. That is deliberate: the caller gets its verdict back, and
the runaway thread is reaped by the interpreter when the inference returns.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any, Callable, Dict, List, Optional

from schemas.forensic_result import ToolResult
from services.core.config import get_settings
from services.core.logging import get_logger

logger = get_logger(__name__)

#: Default budget when a model spec does not define one.
DEFAULT_TIMEOUT_SEC = 300.0

#: Only one native (weight-loading) operator runs at a time. Loading Effort
#: (CLIP-L/14) + NPR + UnivFD + TruFor + MVSS concurrently on a laptop exhausts
#: host RAM and the process dies with `bad allocation`, which takes the whole
#: API down rather than failing one operator.
_HEAVY_LOCK = threading.Lock()

#: Operators that have already loaded their weights *in this process*. They are
#: resident, so running them again needs almost no new memory — the per-model
#: floor must not apply to them, otherwise a busy machine reports
#: "可用内存不足" forever while the models sit happily in RAM.
_LOADED: set = set()

#: Refuse to start a native operator when the host is this close to the edge.
DEFAULT_MIN_FREE_MB = 700

#: Below this, even a heuristic pass is unsafe — reject instead of degrading.
DEFAULT_HARD_FLOOR_MB = 200


def operator_min_free_mb(tool: str) -> int:
    """Per-operator memory floor.

    Big backbones declare their own footprint in ``configs/models.yaml``
    (``options.min_free_mb``) — a CLIP-L/14 based detector needs ~2.5 GB while a
    ResNet-based one is happy with 1 GB, and a single global floor either blocks
    the small models or lets the big ones kill the process.
    """
    floor = min_free_mb()
    try:
        spec = get_settings().model(tool)
        override = (getattr(spec, "options", None) or {}).get("min_free_mb")
        if override is not None:
            floor = max(floor, int(override))
    except Exception:
        pass
    return floor


def heavy_concurrency() -> int:
    try:
        return max(1, int(os.getenv("HEAVY_CONCURRENCY", "1")))
    except (TypeError, ValueError):
        return 1


def min_free_mb() -> int:
    try:
        value = int(os.getenv("MIN_FREE_MB", str(DEFAULT_MIN_FREE_MB)))
        return max(0, value)
    except (TypeError, ValueError):
        return DEFAULT_MIN_FREE_MB


def hard_floor_mb() -> int:
    try:
        return max(0, int(os.getenv("MIN_FREE_HARD_MB", str(DEFAULT_HARD_FLOOR_MB))))
    except (TypeError, ValueError):
        return DEFAULT_HARD_FLOOR_MB


def available_mb() -> Optional[float]:
    """Free physical memory in MB, or ``None`` when it cannot be measured."""
    try:
        import psutil

        return psutil.virtual_memory().available / (1024 * 1024)
    except Exception:  # pragma: no cover - psutil is an optional dependency
        return None


def release_memory() -> None:
    """Drop cached allocations after a job so the next one can load weights."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:  # pragma: no cover - older torch builds
                pass
    except Exception:
        pass


class OperatorContext:
    """Shared payload passed to every operator."""

    def __init__(
        self,
        job_id: str,
        media: Any,
        artifact_dir: Any,
        stem: str = "result",
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.job_id = job_id
        self.media = media
        self.artifact_dir = artifact_dir
        self.stem = stem
        self.extra: Dict[str, Any] = extra or {}

    def payload_for(self, tool: str) -> Dict[str, Any]:
        payload = dict(self.extra)
        payload["artifact_dir"] = self.artifact_dir
        payload["stem"] = f"{self.stem}_{tool}"
        payload["media"] = self.media
        # Normalise the frame container so adapters always receive plain
        # numpy arrays rather than the Frame dataclass.
        frames = payload.get("frames")
        if frames:
            payload["frames"] = [
                f.image if hasattr(f, "image") else f for f in frames
            ]
            payload["frame_times"] = [
                float(getattr(f, "timestamp", i / 25.0)) for i, f in enumerate(frames)
            ]
        return payload

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "stem": self.stem,
            "extra_keys": sorted(self.extra.keys()),
        }


def timeout_for(tool: str) -> float:
    """The per-operator budget declared in the model registry."""
    try:
        spec = get_settings().model(tool)
        value = float(getattr(spec, "timeout_sec", 0) or 0)
        return value if value > 0 else DEFAULT_TIMEOUT_SEC
    except Exception:
        return DEFAULT_TIMEOUT_SEC


def run_operator(tool: str, context: OperatorContext) -> ToolResult:
    """Run a single registered adapter."""
    from services.core.registry import get_adapter

    adapter = get_adapter(tool)
    if adapter is None:
        return ToolResult(
            tool=tool,
            modality=context.media.modality if context.media else None,
            status="unavailable",
            reliability_score=0.0,
            warnings=[f"未知算子 '{tool}'（适配器未注册）"],
        )
    if not adapter.spec.enabled:
        return ToolResult(
            tool=tool,
            modality=adapter.modality,
            status="skipped",
            reliability_score=0.0,
            warnings=[f"算子 '{tool}' 在 configs/models.yaml 中被禁用"],
        )
    payload = context.payload_for(tool)
    tool_extra = context.extra.get(tool)
    if isinstance(tool_extra, dict):
        payload.update(tool_extra)

    logger.info("operator %s starting (backend=%s)", tool, adapter.backend)

    wants_native = adapter.backend == "native" or getattr(
        getattr(adapter, "spec", None), "backend", None
    ) == "native"

    degraded_for_memory = ""
    if wants_native:
        hard = hard_floor_mb()
        is_resident = tool in _LOADED or getattr(adapter, "_model", None) is not None
        if is_resident:
            _LOADED.add(tool)
        raw_floor = hard if is_resident else operator_min_free_mb(tool)
        if not is_resident and callable(getattr(adapter, "unload_model", None)):
            try:
                from services.core.memory_manager import get_memory_manager

                get_memory_manager().prepare_for_operator(tool, raw_floor)
            except Exception as exc:
                logger.debug("memory_manager prepare skipped: %s", exc)
        free = available_mb()
        if free is not None and free < hard:
            logger.warning(
                "operator %s rejected: only %.0f MB free (< hard floor %d MB)",
                tool,
                free,
                hard,
            )
            return ToolResult(
                tool=tool,
                modality=adapter.modality,
                status="rejected_memory",
                reliability_score=0.0,
                warnings=[
                    f"可用内存仅 {free:.0f} MB，低于硬下限 {hard} MB，无法安全执行任何算子"
                ],
            )
        floor = raw_floor
        if not is_resident and free is not None and free < floor:
            # First try evicting LRU resident native models so low-RAM hosts
            # stream models cleanly instead of silently downgrading to heuristics.
            try:
                from services.core.registry import evict_lru_models

                evicted = evict_lru_models(exclude={tool}, force_one=True)
                for ev in evicted:
                    _LOADED.discard(ev)
                if evicted:
                    free = available_mb()
            except Exception:
                pass
        if free is not None and free < floor:
            # Degrade instead of skipping: heuristics need no weights, so the
            # operator still contributes evidence at reduced trust. Skipping
            # would drop coverage to zero and the verdict to "证据不足".
            degraded_for_memory = (
                f"可用内存仅 {free:.0f} MB（低于该模型所需的 {floor} MB），"
                f"本次以启发式路径运行，未加载原生权重"
            )
            logger.warning("operator %s degraded to heuristic: %s", tool, degraded_for_memory)
            adapter.backend = "heuristic"
            adapter._loaded_backend = "heuristic"

    lock = _HEAVY_LOCK if wants_native and not degraded_for_memory and heavy_concurrency() == 1 else None
    if lock is not None:
        lock.acquire()
    try:
        # An operator that fell back earlier gets another chance at the native
        # weights — but only inside the lock and only when memory allows it, so
        # the retry itself cannot become the allocation that kills the process.
        if (
            wants_native
            and not degraded_for_memory
            and adapter.backend != "native"
            and getattr(getattr(adapter, "spec", None), "backend", None) == "native"
        ):
            try:
                adapter.retry_native()
            except Exception as exc:  # pragma: no cover - adapter specific
                logger.warning("operator %s retry_native failed: %s", tool, exc)
        result = adapter.run(payload)
    except (MemoryError, RuntimeError) as exc:
        message = str(exc)
        fatal = isinstance(exc, MemoryError) or "alloc" in message.lower()
        logger.error("operator %s crashed (%s): %s", tool, type(exc).__name__, message[:200])
        return ToolResult(
            tool=tool,
            modality=adapter.modality,
            status="failed",
            reliability_score=0.0,
            warnings=[
                ("内存不足，算子执行失败（进程未受影响）：" if fatal else "算子执行异常：")
                + message[:180]
            ],
        )
    finally:
        if lock is not None:
            lock.release()

    if result.backend == "native" and result.status == "ok":
        _LOADED.add(tool)
        if callable(getattr(adapter, "unload_model", None)):
            try:
                from services.core.memory_manager import get_memory_manager

                get_memory_manager().after_operator_run(tool)
            except Exception:
                pass
        try:
            from services.core.registry import enforce_memory_budget

            for ev in enforce_memory_budget(exclude={tool}):
                _LOADED.discard(ev)
        except Exception:
            pass
    if degraded_for_memory:
        result.warnings.append(degraded_for_memory)

    logger.info(
        "operator %s finished: status=%s backend=%s fake=%.3f reliability=%.2f (%d ms)",
        tool,
        result.status,
        result.backend,
        result.fake_score,
        result.reliability_score,
        result.latency_ms,
    )
    return result


def run_operators(
    tools: List[str],
    context: OperatorContext,
    max_workers: int = 4,
    on_start: Optional[Callable[[str], None]] = None,
    on_finish: Optional[Callable[[ToolResult], None]] = None,
) -> List[ToolResult]:
    """Run several operators in parallel, preserving the input order."""
    if not tools:
        return []
    results: Dict[int, ToolResult] = {}
    workers = max(1, min(max_workers, len(tools)))
    started_at = time.monotonic()

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="operator")
    try:
        futures: Dict[Future, int] = {}
        deadlines: Dict[Future, float] = {}
        for index, tool in enumerate(tools):
            if on_start:
                on_start(tool)
            future = pool.submit(run_operator, tool, context)
            futures[future] = index
            deadlines[future] = time.monotonic() + timeout_for(tool)

        pending = set(futures)
        while pending:
            nearest = min(deadlines[f] for f in pending)
            remaining = max(0.0, nearest - time.monotonic())
            done, pending = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
            for future in done:
                index = futures[future]
                tool = tools[index]
                try:
                    results[index] = future.result()
                except Exception as exc:  # pragma: no cover - defensive
                    logger.exception("operator %s crashed", tool)
                    results[index] = ToolResult(
                        tool=tool,
                        modality=context.media.modality if context.media else None,
                        status="failed",
                        reliability_score=0.0,
                        warnings=[f"{type(exc).__name__}: {exc}"],
                    )
                if on_finish:
                    on_finish(results[index])
            now = time.monotonic()
            for future in list(pending):
                if now < deadlines[future]:
                    continue
                index = futures[future]
                tool = tools[index]
                budget = timeout_for(tool)
                logger.warning("operator %s exceeded its %.1fs budget", tool, budget)
                results[index] = ToolResult(
                    tool=tool,
                    modality=context.media.modality if context.media else None,
                    status="timeout",
                    reliability_score=0.0,
                    latency_ms=int(budget * 1000),
                    warnings=[f"算子超时（>{budget:.0f}s），结果已丢弃"],
                )
                future.cancel()
                pending.discard(future)
                if on_finish:
                    on_finish(results[index])
    finally:
        # Never block the caller on a runaway inference: the thread keeps
        # running in the background and the result is already discarded.
        pool.shutdown(wait=False, cancel_futures=True)

    logger.info(
        "operator wave finished in %.1fs (%d tools)",
        time.monotonic() - started_at,
        len(tools),
    )
    return [results[i] for i in sorted(results)]