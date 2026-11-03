"""Admission gate + fusion feature-only behaviour."""
from __future__ import annotations

from schemas.forensic_result import Modality, ToolResult
from services.core.gates import assert_models_weights_match_gates, decide
from services.orchestrator.evidence_fusion import fuse


def _tool(name: str, score: float, reliability: float = 0.9) -> ToolResult:
    return ToolResult(
        tool=name,
        modality=Modality.IMAGE,
        status="ok",
        fake_score=score,
        localization_score=score,
        reliability_score=reliability,
        backend="native",
    )


def test_fft_is_gated_out():
    d = decide("fft")
    assert d.passed is False
    assert d.weight == 0.0
    assert d.feature_only is True


def test_trufor_passes_gate():
    d = decide("trufor")
    assert d.passed is True
    assert d.weight > 0


def test_psccnet_gated_after_transfer_fail():
    d = decide("psccnet")
    assert d.passed is False
    assert d.weight == 0.0


def test_psccnet_gated_after_transfer_fail():
    d = decide("psccnet")
    assert d.passed is False
    assert d.weight == 0.0


def test_gated_tools_do_not_dilute_coverage():
    fusion = fuse(
        [_tool("trufor", 0.9), _tool("fft", 0.1), _tool("wavelet", 0.1)],
        planned=["trufor", "fft", "wavelet"],
    )
    # Only trufor counts toward planned-for-fusion → coverage 1.0
    assert fusion.n_planned == 1
    assert fusion.n_usable == 1
    assert fusion.coverage == 1.0
    assert any(g["tool"] == "fft" for g in fusion.gated_tools)
    assert any(c.get("feature_only") for c in fusion.weighted_contributions if c["tool"] == "fft")


def test_models_yaml_weights_match_gates():
    errors = assert_models_weights_match_gates()
    assert errors == [], errors
