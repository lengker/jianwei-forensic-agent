"""Show the full traceback of a native backend that fails to load."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.core.config import get_settings  # noqa: E402
from services.core.registry import get_adapter  # noqa: E402


def main() -> int:
    name = sys.argv[1]
    adapter = get_adapter(name)
    assert adapter is not None, name

    try:
        model = adapter._load_native()
        print("OK:", type(model))
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
