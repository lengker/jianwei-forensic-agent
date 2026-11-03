"""A busy machine must degrade, not refuse to work.

The memory guard shipped with a per-model floor (CLIP-L/14 = 2600 MB) and simply
returned ``rejected_memory``. On a laptop already holding 13 GB with other
applications, every operator was rejected, coverage collapsed to 0/5 and the
verdict became「证据不足」— i.e. the guard turned a working product into a useless
one. Correct behaviour:

* a *hard* floor (default 200 MB) still refuses outright;
* between the hard floor and the model floor, the operator runs its **heuristic**
  path — no weights, no OOM, coverage preserved, trust down-weighted;
* an operator whose weights are already resident in this process ignores the
  model floor entirely (nothing new has to be allocated).
"""

from __future__ import annotations

import types

import pytest

from schemas.forensic_result import Modality, ToolResult
from services.orchestrator import executor


class _Adapter:
    def __init__(self, name: str, backend: str = "native") -> None:
        self.name = name
        self.modality = Modality.IMAGE
        self.backend = backend
        self._loaded_backend = backend
        self.calls = 0
        self.spec = types.SimpleNamespace(enabled=True, backend="native", timeout_sec=60.0)

    def run(self, payload):  # noqa: ANN001
        self.calls += 1
        return ToolResult(
            tool=self.name,
            modality=self.modality,
            status="ok",
            fake_score=0.2,
            reliability_score=0.8,
            backend=self.backend,
        )


def _context():
    return executor.OperatorContext(
        job_id="job-mem",
        media=types.SimpleNamespace(modality=Modality.IMAGE),
        artifact_dir=None,
    )


@pytest.fixture(autouse=True)
def _reset_loaded_state():
    executor._LOADED.clear()
    yield
    executor._LOADED.clear()


def test_busy_machine_degrades_to_heuristic_instead_of_skipping(monkeypatch):
    adapter = _Adapter("effort")
    monkeypatch.setattr("services.core.registry.get_adapter", lambda name: adapter)
    monkeypatch.setattr(executor, "available_mb", lambda: 656.0)
    monkeypatch.setattr(executor, "operator_min_free_mb", lambda tool: 2600)
    monkeypatch.setattr(executor, "hard_floor_mb", lambda: 200)

    result = executor.run_operator("effort", _context())

    assert result.status == "ok", result
    assert adapter.calls == 1, "the operator must still run"
    assert result.backend == "heuristic"
    assert any("启发式路径" in warning for warning in result.warnings), result.warnings


def test_below_the_hard_floor_nothing_runs(monkeypatch):
    adapter = _Adapter("effort")
    monkeypatch.setattr("services.core.registry.get_adapter", lambda name: adapter)
    monkeypatch.setattr(executor, "available_mb", lambda: 120.0)
    monkeypatch.setattr(executor, "hard_floor_mb", lambda: 200)

    result = executor.run_operator("effort", _context())
    assert result.status == "rejected_memory"
    assert adapter.calls == 0


def test_resident_weights_ignore_the_model_floor(monkeypatch):
    """Once loaded, re-running allocates nothing — the floor must not fire."""
    adapter = _Adapter("effort")
    monkeypatch.setattr("services.core.registry.get_adapter", lambda name: adapter)
    monkeypatch.setattr(executor, "operator_min_free_mb", lambda tool: 2600)
    monkeypatch.setattr(executor, "hard_floor_mb", lambda: 200)

    # First run with plenty of memory: the model becomes resident.
    monkeypatch.setattr(executor, "available_mb", lambda: 8000.0)
    first = executor.run_operator("effort", _context())
    assert first.backend == "native"
    assert "effort" in executor._LOADED

    # Now the host is busy, but the weights are already in RAM.
    monkeypatch.setattr(executor, "available_mb", lambda: 700.0)
    second = executor.run_operator("effort", _context())
    assert second.status == "ok"
    assert second.backend == "native"
    assert not any("启发式路径" in warning for warning in second.warnings)


def test_heuristic_operators_are_never_guarded(monkeypatch):
    adapter = _Adapter("fft", backend="heuristic")
    adapter.spec = types.SimpleNamespace(enabled=True, backend="heuristic", timeout_sec=60.0)
    monkeypatch.setattr("services.core.registry.get_adapter", lambda name: adapter)
    monkeypatch.setattr(executor, "available_mb", lambda: 300.0)
    result = executor.run_operator("fft", _context())
    assert result.status == "ok"
    assert result.backend == "heuristic"