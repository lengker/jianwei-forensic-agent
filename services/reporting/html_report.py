"""Self-contained HTML report rendering."""

from __future__ import annotations

import html
from typing import Any, Dict, List

from schemas.report import Report

_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
         margin: 0; padding: 32px; background: #f5f6f8; color: #1f2933; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  header {{ background: #1f2933; color: #fff; padding: 24px 28px; border-radius: 12px; }}
  header h1 {{ margin: 0 0 6px; font-size: 22px; }}
  header p {{ margin: 0; opacity: .8; font-size: 13px; }}
  .cards {{ display: flex; gap: 14px; flex-wrap: wrap; margin: 18px 0; }}
  .card {{ flex: 1 1 180px; background: #fff; border-radius: 10px; padding: 16px 18px;
           box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  .card .label {{ font-size: 12px; color: #6b7280; margin-bottom: 6px; }}
  .card .value {{ font-size: 24px; font-weight: 600; }}
  section {{ background: #fff; border-radius: 10px; padding: 20px 24px; margin-bottom: 16px;
             box-shadow: 0 1px 3px rgba(0,0,0,.06); }}
  section h2 {{ font-size: 16px; margin: 0 0 12px; border-left: 3px solid #3b82f6;
                padding-left: 10px; }}
  ul {{ margin: 0; padding-left: 20px; line-height: 1.85; font-size: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid #e5e7eb; }}
  th {{ background: #f9fafb; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px;
            font-weight: 600; }}
  .b-critical, .b-high {{ background: #fee2e2; color: #b91c1c; }}
  .b-medium {{ background: #fef3c7; color: #b45309; }}
  .b-low {{ background: #dbeafe; color: #1d4ed8; }}
  .b-minimal, .b-info {{ background: #dcfce7; color: #15803d; }}
  footer {{ text-align: center; color: #9ca3af; font-size: 12px; padding: 18px 0; }}
</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>{title}</h1>
  <p>任务 ID：{job_id} ｜ 生成时间：{generated_at}</p>
</header>

<div class="cards">
  <div class="card"><div class="label">真实性得分</div><div class="value">{authenticity:.3f}</div></div>
  <div class="card"><div class="label">风险等级</div><div class="value"><span class="badge b-{risk}">{risk_label}</span></div></div>
  <div class="card"><div class="label">结论置信度</div><div class="value">{confidence:.3f}</div></div>
  <div class="card"><div class="label">跨算子一致性</div><div class="value">{agreement_text}</div></div>
</div>

{body}

<footer>{disclaimer}</footer>
</div>
</body>
</html>
"""


def render(report: Report) -> str:
    """Render the report into a standalone HTML document."""
    parts: List[str] = []
    for section in report.sections:
        bullets = ""
        if section.bullets:
            items = "".join(f"<li>{html.escape(str(b))}</li>" for b in section.bullets)
            bullets = f"<ul>{items}</ul>"
        body = ""
        if section.body:
            body = f"<p>{html.escape(section.body)}</p>"
        parts.append(
            f"<section><h2>{html.escape(section.title)}</h2>{body}{bullets}"
            f"{_table_for(section.key, section.data)}</section>"
        )

    risk = report.fusion.risk_level.value
    # ``agreement`` is None when fewer than two operators were usable: there is
    # nothing to agree with. Formatting it directly crashed the HTML report
    # endpoint with "unsupported format string passed to NoneType".
    agreement = report.fusion.agreement
    agreement_text = "不适用" if agreement is None else f"{float(agreement):.3f}"
    return _TEMPLATE.format(
        title=html.escape(report.title),
        job_id=html.escape(report.job_id),
        generated_at=html.escape(report.generated_at),
        authenticity=report.fusion.authenticity_score,
        risk=risk,
        risk_label=_risk_label(risk),
        confidence=report.fusion.authenticity_score_confidence,
        agreement_text=agreement_text,
        body="\n".join(parts),
        disclaimer=html.escape(report.disclaimer),
    )


def _risk_label(risk: str) -> str:
    return {
        "minimal": "极低风险",
        "low": "低风险",
        "medium": "中风险",
        "high": "高风险",
        "critical": "极高风险",
    }.get(risk, risk)


def _table_for(key: str, data: Dict[str, Any]) -> str:
    if key == "tool_results":
        rows = data.get("tools", [])
        if not rows:
            return ""
        head = "<tr><th>算子</th><th>后端</th><th>状态</th><th>fake_score</th><th>reliability</th><th>耗时(ms)</th></tr>"
        body = "".join(
            f"<tr><td>{html.escape(str(r['tool']))}</td>"
            f"<td>{html.escape(str(r['backend']))}</td>"
            f"<td>{html.escape(str(r['status']))}</td>"
            f"<td>{r['fake_score']:.3f}</td>"
            f"<td>{r['reliability']:.3f}</td>"
            f"<td>{r['latency_ms']}</td></tr>"
            for r in rows
        )
        return f"<table>{head}{body}</table>"
    return ""
