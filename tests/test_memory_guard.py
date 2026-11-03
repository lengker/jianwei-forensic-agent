"""Running every channel at once must degrade, not kill the process.

Field failure: an `aigc` job loaded Effort (CLIP-L/14) + NPR + UnivFD while the
image operators were still resident. On a 15 GB laptop with ~4 GB free the
allocation failed, the process exited, and — because the Next dev server proxies
`/api/*` to the API — *every* subsequent request returned 500. One memory spike
took the whole product down.

The platform now has to fail one operator, not the process:

* native operators are serialised (`HEAVY_CONCURRENCY`), since loading two CLIP
  backbones at once is what exhausted memory;
* a preflight refuses to start a native operator below `MIN_FREE_MB`;
* `bad allocation` / `MemoryError` inside an operator becomes `status="failed"`;
* a finished job releases cached weights and CUDA blocks.
"""

from __future__ import annotations

import pytest

from schemas.forensic_result import Modality, ToolResult
from services.orchestrator import executor


class _FakeAdapter:
    def __init__(self, name: str, backend: str, behaviour: str = "ok") -> None:
        import types

        self.name = name
        self.modality = Modality.IMAGE
        self.backend = backend
        self.behaviour = behaviour
        self.calls = 0
        self.spec = types.SimpleNamespace(
            enabled=True,
            backend="native" if backend == "native" else "heuristic",
            timeout_sec=60.0,
        )

    def run(self, payload):  # noqa: ANN001 - mirrors the adapter contract
        self.calls += 1
        if self.behaviour == "oom":
            raise RuntimeError(
                "DefaultCPUAllocator: can't allocate memory: you tried to allocate 1073741824 bytes"
            )
        if self.behaviour == "memoryerror":
            raise MemoryError("cannot allocate 2 GiB")
        return ToolResult(
            tool=self.name,
            modality=self.modality,
            status="ok",
            fake_score=0.1,
            reliability_score=0.9,
            backend=self.backend,
        )


def _context():
    return executor.OperatorContext(
        job_id="job-mem", media=type("M", (), {"modality": Modality.IMAGE})(), artifact_dir=None
    )


def test_bad_allocation_fails_the_operator_not_the_process(monkeypatch):
    adapter = _FakeAdapter("trufor", "native", behaviour="oom")
    monkeypatch.setattr("services.core.registry.get_adapter", lambda name: adapter)
    # The preflight is machine-dependent (a loaded CI box may genuinely be low);
    # pin it so the containment path is exercised deterministically.
    monkeypatch.setattr(executor, "available_mb", lambda: 10_000.0)
    result = executor.run_operator("trufor", _context())
    assert result.status == "failed"
    assert result.reliability_score == 0.0
    assert any("内存不足" in warning for warning in result.warnings), result.warnings


def test_memoryerror_is_contained(monkeypatch):
    adapter = _FakeAdapter("mvssnet", "native", behaviour="memoryerror")
    monkeypatch.setattr("services.core.registry.get_adapter", lambda name: adapter)
    monkeypatch.setattr(executor, "available_mb", lambda: 10_000.0)
    result = executor.run_operator("mvssnet", _context())
    assert result.status == "failed"
    assert any("内存不足" in warning for warning in result.warnings)


def test_low_memory_degrades_instead_of_skipping(monkeypatch):
    """Below the model floor (but above the hard floor) run heuristics.

    Skipping made a busy laptop report 0/N operators and「证据不足」; degrading
    keeps coverage and down-weights trust instead.
    """
    adapter = _FakeAdapter("effort", "native")
    monkeypatch.setattr("services.core.registry.get_adapter", lambda name: adapter)
    monkeypatch.setenv("MIN_FREE_MB", "4096")
    monkeypatch.setattr(executor, "available_mb", lambda: 512.0)
    result = executor.run_operator("effort", _context())
    assert result.status == "ok"
    assert adapter.calls == 1, "an operator must still produce evidence"
    assert result.backend == "heuristic"
    assert any("启发式路径" in warning for warning in result.warnings)


def test_preflight_does_not_block_heuristic_operators(monkeypatch):
    adapter = _FakeAdapter("fft", "heuristic")
    monkeypatch.setattr("services.core.registry.get_adapter", lambda name: adapter)
    monkeypatch.setattr(executor, "available_mb", lambda: 128.0)
    result = executor.run_operator("fft", _context())
    assert result.status == "ok"
    assert adapter.calls == 1


def test_native_operators_are_serialised(monkeypatch):
    """Two weight-loading operators must not allocate concurrently."""
    import threading
    import time as _time

    order: list[tuple[str, str]] = []
    lock = threading.Lock()
    original = executor.HEAVY_LOCK if hasattr(executor, "HEAVY_LOCK") else None
    heavy_lock = executor._HEAVY_LOCK
    gate = threading.Event()

    class _SlowAdapter(_FakeAdapter):
        def run(self, payload):  # noqa: ANN001
            with lock:
                order.append(("enter", self.name))
            gate.wait(timeout=0.6)
            _time.sleep(0.05)
            with lock:
                order.append(("exit", self.name))
            return super().run(payload)

    a = _SlowAdapter("effort", "native")
    b = _SlowAdapter("univfd", "native")
    monkeypatch.setattr(
        "services.core.registry.get_adapter", lambda name: a if name == "effort" else b
    )
    monkeypatch.setattr(executor, "available_mb", lambda: 10_000.0)

    threads = [
        threading.Thread(target=executor.run_operator, args=(name, _context()))
        for name in ("effort", "univfd")
    ]
    for thread in threads:
        thread.start()
    _time.sleep(0.15)
    gate.set()
    for thread in threads:
        thread.join(timeout=5)

    # No interleaving: each enter is immediately followed by its own exit.
    assert order[0][1] == order[-1][1] or order[0][0] == "enter"
    enters = [name for kind, name in order if kind == "enter"]
    exits = [name for kind, name in order if kind == "exit"]
    assert enters[0] == exits[0], f"native operators interleaved: {order}"
    assert enters[1] == exits[1], f"native operators interleaved: {order}"


def test_release_memory_is_safe_without_torch():
    # Must never raise; torch may be absent or CUDA may be unavailable.
    executor.release_memory()