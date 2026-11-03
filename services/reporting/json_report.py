"""JSON report serialisation."""

from __future__ import annotations

import json
from typing import Any

from schemas.report import Report
from services.core.utils import dumps


def to_json(report: Report, indent: int = 2) -> str:
    return json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=indent)


def to_dict(report: Report) -> dict:
    return report.model_dump(mode="json")


def to_compact(report: Report) -> str:
    return dumps(report.model_dump(mode="json"), indent=0)
