"""Operating-point helpers: per-modality band + offline decision + acceptance."""
from __future__ import annotations

from services.orchestrator.evidence_fusion import (
    band_decision,
    decide_verdict,
    resolve_decision_band,
    suppress_genuine_by_sensitivity,
)
from eval.verdict_metrics import apply_decision, clopper_pearson, hard_verdict_table


def test_resolve_decision_band_legacy_list():
    band = resolve_decision_band({"decision_band": [0.35, 0.65]}, {"image"})
    assert band == (0.35, 0.65)


def test_resolve_decision_band_per_modality():
    cfg = {
        "decision_band": {
            "image": [0.42, 0.58],
            "aigc": [0.35, 0.65],
            "default": [0.40, 0.60],
        }
    }
    assert resolve_decision_band(cfg, {"image"}) == (0.42, 0.58)
    assert resolve_decision_band(cfg, {"aigc"}) == (0.35, 0.65)
    assert resolve_decision_band(cfg, {"image", "aigc"}) == (0.40, 0.60)


def test_apply_decision_mirrors_fusion():
    assert apply_decision(0.9, 0.8, 1.0, 2, band=(0.4, 0.6), conf_floor=0.3) == "genuine"
    assert apply_decision(0.1, 0.8, 1.0, 2, band=(0.4, 0.6), conf_floor=0.3) == "manipulated"
    assert apply_decision(0.5, 0.8, 1.0, 2, band=(0.4, 0.6), conf_floor=0.3) == "inconclusive"
    assert apply_decision(0.1, 0.2, 1.0, 2, band=(0.4, 0.6), conf_floor=0.3) == "inconclusive"


def test_decide_verdict_is_the_unique_band_plus_sensitivity_entry():
    """Eval scripts and fuse() must share this path — not a parallel copy."""
    v, _ = band_decision(0.9, 1.0, 0.8, 2, 0.5, (0.4, 0.6), conf_floor=0.3)
    assert v == "genuine"
    v2, reason = suppress_genuine_by_sensitivity(
        v, "", {"expected_tpr": 0.111, "min_tpr_for_genuine": 0.6, "quality": 50}
    )
    assert v2 == "inconclusive"
    assert "阴性不构成排除" in reason
    # Combined entry matches.
    v3, _ = decide_verdict(
        0.9, 1.0, 0.8, 2,
        band=(0.4, 0.6),
        conf_floor=0.3,
        sensitivity={"expected_tpr": 0.111, "min_tpr_for_genuine": 0.6, "quality": 50},
    )
    assert v3 == "inconclusive"
    # High sensitivity leaves genuine alone.
    v4, _ = decide_verdict(
        0.9, 1.0, 0.8, 2,
        band=(0.4, 0.6),
        conf_floor=0.3,
        sensitivity={"expected_tpr": 0.794, "min_tpr_for_genuine": 0.6, "quality": 92},
    )
    assert v4 == "genuine"


def test_clopper_pearson_zero_events_upper_bound():
    lo, hi = clopper_pearson(0, 300)
    assert lo == 0.0
    assert hi <= 0.013  # ~1.2% at n=300


def test_hard_verdict_table_counts():
    rows = (
        [{"label": 0, "verdict": "genuine"}] * 90
        + [{"label": 0, "verdict": "manipulated"}] * 2
        + [{"label": 0, "verdict": "inconclusive"}] * 8
        + [{"label": 1, "verdict": "manipulated"}] * 80
        + [{"label": 1, "verdict": "inconclusive"}] * 18
        + [{"label": 1, "verdict": "genuine"}] * 2
    )
    t = hard_verdict_table(rows)
    assert t["n_authentic"] == 100
    assert t["hard_false_accuse"] == 0.02
    assert t["hard_tpr"] == 0.8
    assert t["hard_miss"] == 0.02
    assert t["counts"]["forg_genuine"] == 2
