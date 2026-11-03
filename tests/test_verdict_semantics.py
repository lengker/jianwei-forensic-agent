"""Regression tests for the verdict semantics.

Each test pins one behaviour that the first version got wrong:

* a run where operators failed must not come out as "medium risk";
* a single operator must not claim "perfect agreement";
* an honest score cannot be manufactured out of missing evidence;
* video operators must receive the *sampled* frame rate, not the container fps;
* a dead localiser must not vote;
* the heuristic image operators must not flag a clean photograph;
* a hung operator must time out instead of blocking the job;
* report generation must survive an inconclusive verdict.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from schemas.forensic_result import (
    ForensicResult,
    FusionResult,
    JobStatus,
    Modality,
    RiskLevel,
    ToolResult,
)
from services.orchestrator import policy
from services.orchestrator.evidence_fusion import fuse


def _tool(
    name: str,
    score: float,
    reliability: float = 0.8,
    status: str = "ok",
    backend: str = "native",
    modality=Modality.IMAGE,
    loc: float | None = None,
) -> ToolResult:
    return ToolResult(
        tool=name,
        modality=modality,
        status=status,
        fake_score=score,
        localization_score=score if loc is None else loc,
        reliability_score=reliability,
        confidence=score * reliability,
        backend=backend,
    )


def test_all_operators_failed_is_inconclusive_not_medium():
    results = [
        _tool("trufor", 0.0, 0.0, status="failed"),
        _tool("fft", 0.0, 0.0, status="unavailable"),
        _tool("mvssnet", 0.0, 0.0, status="timeout"),
    ]
    fusion = fuse(results, planned=["trufor", "fft", "mvssnet"])
    assert fusion.verdict == "inconclusive"
    assert fusion.risk_level == RiskLevel.INCONCLUSIVE
    assert fusion.n_usable == 0
    assert fusion.coverage == 0.0
    # fft is gated (feature-only) so it does not count as "missing evidence"
    assert {m["tool"] for m in fusion.missing_tools} == {"trufor", "mvssnet"}
    assert any(g["tool"] == "fft" for g in fusion.gated_tools)


def test_missing_operators_block_a_confident_verdict():
    # One usable operator out of four planned: evidence coverage is 25 %, which
    # must not be reported as a confident "manipulated" verdict.
    # (Do not use gated tools like fft here — they are excluded from n_planned.)
    results = [
        _tool("deepfakebench", 0.9, 0.9, modality=Modality.VIDEO),
        _tool("rppg", 0.0, 0.0, status="failed", modality=Modality.VIDEO),
        _tool("optical_flow", 0.0, 0.0, status="unavailable", modality=Modality.VIDEO),
        _tool("temporal_consistency", 0.0, 0.0, status="failed", modality=Modality.VIDEO),
    ]
    fusion = fuse(
        results, planned=["deepfakebench", "rppg", "optical_flow", "temporal_consistency"]
    )
    assert fusion.coverage == pytest.approx(0.25)
    assert fusion.verdict == "inconclusive"
    # Absolute usable floor fires before the coverage-ratio message.
    assert ("覆盖度" in fusion.inconclusive_reason) or ("决断门槛" in fusion.inconclusive_reason)


def test_two_operators_can_agree_but_one_cannot():
    single = fuse([_tool("deepfakebench", 0.8, 0.9, modality=Modality.VIDEO)], planned=["deepfakebench"])
    assert single.agreement is None

    pair = fuse(
        [
            _tool("deepfakebench", 0.8, 0.9, modality=Modality.VIDEO),
            _tool("optical_flow", 0.78, 0.9, modality=Modality.VIDEO),
        ],
        planned=["deepfakebench", "optical_flow"],
    )
    assert pair.agreement is not None and pair.agreement > 0.9


def test_inconclusive_operator_does_not_count_as_agreement():
    results = [
        _tool("mvssnet", 0.5, 0.0, status="inconclusive"),
        _tool("trufor", 0.8, 0.9),
    ]
    fusion = fuse(results, planned=["mvssnet", "trufor"])
    assert fusion.n_usable == 1
    assert fusion.agreement is None
    assert "mvssnet" in [item["tool"] for item in fusion.missing_tools]


def test_localisation_cannot_outvote_the_classifier():
    # A hot heat-map on an otherwise clean classifier must not turn into a
    # "certain fake": the old fusion took max(fake, 0.9*loc).
    blended = _tool("trufor", 0.1, 0.9, loc=1.0)
    fusion = fuse([blended], planned=["trufor"])
    assert fusion.authenticity_score > 0.7


def test_degraded_backend_contributes_less_than_native():
    native = fuse([_tool("trufor", 0.9, 0.9, backend="native")], planned=["trufor"])
    heuristic = fuse([_tool("trufor", 0.9, 0.54, backend="heuristic")], planned=["trufor"])
    assert heuristic.authenticity_score > native.authenticity_score


def test_verdict_band_is_respected():
    # Image channel requires ≥2 usable ops after gates.
    decisive = fuse(
        [_tool("trufor", 0.95, 0.9), _tool("mvssnet", 0.92, 0.9)],
        planned=["trufor", "mvssnet"],
    )
    assert decisive.verdict == "manipulated"
    assert decisive.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)

    ambiguous = fuse(
        [_tool("trufor", 0.5, 0.9), _tool("mvssnet", 0.5, 0.9)],
        planned=["trufor", "mvssnet"],
    )
    assert ambiguous.verdict == "inconclusive"

    single = fuse([_tool("trufor", 0.95, 0.9)], planned=["trufor", "mvssnet"])
    assert single.verdict == "inconclusive"


def test_sampling_fps_uses_the_sampled_sequence():
    from services.orchestrator.forensic_agent import ForensicAgent

    class Frame:
        def __init__(self, timestamp: float) -> None:
            self.timestamp = timestamp

    # 25 fps container sampled to every third frame -> ~8.33 fps.
    frames = [Frame(i / 8.3333) for i in range(31)]
    assert ForensicAgent._sampling_fps(frames) == pytest.approx(8.33, abs=0.05)
    assert ForensicAgent._sampling_fps(frames[:1]) == 25.0


def test_fft_heuristic_does_not_flag_a_clean_photo(sample_image: Path):
    import cv2

    from services.core.registry import get_adapter

    image = cv2.cvtColor(cv2.imread(str(sample_image)), cv2.COLOR_BGR2RGB)
    result = get_adapter("fft").run({"image": image})
    assert result.status == "ok"
    assert result.fake_score < policy.tool_threshold("fft"), (
        "a clean synthetic scene must stay below the fft decision threshold"
    )


def test_psccnet_is_input_dependent():
    """A localiser whose score is identical for two different images is dead."""
    from services.core.registry import get_adapter

    adapter = get_adapter("psccnet")
    adapter.load_model()
    if adapter.backend != "native":
        pytest.skip("PSCC-Net weights not available")

    black = np.zeros((256, 256, 3), dtype=np.uint8)
    noise = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    first = adapter.run({"image": black})
    second = adapter.run({"image": noise})
    if first.status == "inconclusive" and second.status == "inconclusive":
        pytest.skip("PSCC-Net localisation unavailable in this environment")
    assert abs(first.fake_score - second.fake_score) > 1e-3


def test_operator_timeout_is_enforced(monkeypatch):
    from services.orchestrator import executor

    class Media:
        modality = Modality.IMAGE

    def slow_operator(tool, context):  # noqa: ANN001
        time.sleep(5)
        return ToolResult(tool=tool, modality=Modality.IMAGE, status="ok")

    monkeypatch.setattr(executor, "run_operator", slow_operator)
    monkeypatch.setattr(executor, "timeout_for", lambda tool: 0.4)

    context = executor.OperatorContext(
        job_id="job-test", media=Media(), artifact_dir=Path(".")
    )
    started = time.perf_counter()
    results = executor.run_operators(["trufor"], context, max_workers=1)
    elapsed = time.perf_counter() - started
    assert elapsed < 3.0
    assert results[0].status == "timeout"


def test_retention_purges_only_old_job_dirs(tmp_path):
    import os

    from services.storage.retention import purge_expired

    old = tmp_path / "job-old"
    new = tmp_path / "job-new"
    keep = tmp_path / "not-a-job"
    for path in (old, new, keep):
        path.mkdir()
        (path / "result.json").write_text("{}", encoding="utf-8")
    stale = time.time() - 30 * 86400
    os.utime(old, (stale, stale))
    os.utime(keep, (stale, stale))

    removed = purge_expired(7, [tmp_path])
    assert removed[str(tmp_path)] == 1
    assert not old.exists()
    assert new.exists()
    assert keep.exists()


def test_report_renders_for_an_inconclusive_verdict():
    """Report generation must survive verdict=inconclusive and agreement=None."""
    from services.reporting.json_report import to_json
    from services.reporting.report_builder import build_report

    result = ForensicResult(
        job_id="job-report",
        status=JobStatus.COMPLETED,
        fusion=FusionResult(
            authenticity_score=0.5,
            authenticity_score_confidence=0.2,
            risk_level=RiskLevel.INCONCLUSIVE,
            verdict="inconclusive",
            coverage=0.25,
            n_usable=1,
            n_planned=4,
            inconclusive_reason="证据覆盖度仅 25%",
            agreement=None,
            missing_tools=[{"tool": "rppg", "status": "failed", "reason": "boom"}],
            confidence_reasons=["r"],
        ),
        tool_results=[
            ToolResult(tool="deepfakebench", status="ok", fake_score=0.2, reliability_score=0.8)
        ],
    )
    payload = to_json(build_report(result))
    assert "无法判定" in payload
    assert "不适用" in payload