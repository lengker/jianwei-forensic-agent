"""E2: verdict × sensitivity copy matrix."""

from __future__ import annotations

from services.reporting.report_builder import verdict_copy


def test_genuine_high_tpr():
    assert verdict_copy("genuine", {"expected_tpr": 0.86, "min_tpr_for_genuine": 0.6}) == "未发现篡改证据"


def test_genuine_low_tpr_warns():
    text = verdict_copy("genuine", {"expected_tpr": 0.31, "min_tpr_for_genuine": 0.6})
    assert "不能据此排除篡改" in text
    assert "31%" in text


def test_manipulated_plain():
    assert "篡改" in verdict_copy("manipulated", {})
