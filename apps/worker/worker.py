"""Standalone worker entrypoint.

Usage::

    python -m apps.worker.worker            # inline (single node)
    celery -A apps.worker.tasks worker -Q forensic -l info
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.core.logging import get_logger, setup_logging  # noqa: E402

logger = get_logger("worker")


def main() -> int:
    parser = argparse.ArgumentParser(description="Forensic analysis worker")
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="pre-load all model adapters before accepting jobs",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="print the adapter status and exit",
    )
    args = parser.parse_args()

    setup_logging()

    from services.core.operator_catalog import register_all  # noqa: F401
    from services.core.registry import adapter_status, warmup_all

    if args.check:
        for name, meta in adapter_status().items():
            print(f"{name:22s} backend={meta.get('backend')} enabled={meta.get('enabled')}")
        return 0

    if args.warmup:
        logger.info("warming up adapters ...")
        warmup_all()

    logger.info("worker ready (inline mode). Use celery for distributed execution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
