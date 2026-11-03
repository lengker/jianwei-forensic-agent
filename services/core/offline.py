"""D5: refuse runtime weight downloads when OFFLINE=1."""
from __future__ import annotations

import os


def offline_mode() -> bool:
    return os.getenv("OFFLINE", "").strip() in ("1", "true", "TRUE", "yes", "YES")


def assert_online_allowed(action: str) -> None:
    if offline_mode():
        raise RuntimeError(
            f"OFFLINE=1: refusing runtime download/network action ({action}). "
            "Vendor weights under models/ before start."
        )
