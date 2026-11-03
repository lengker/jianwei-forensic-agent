"""OpenAI-compatible chat client for the reasoning layer.

Design constraints that come from being inside a forensic pipeline:

* **Never block a job.** Every failure mode (no key, wrong model name, timeout,
  rate limit) returns ``None`` and the caller falls back to the deterministic
  template narrative.
* **Never log the key** — not even a prefix.
* **Configurable endpoint** — the platform is deployed behind gateways whose
  base URL and model id differ, so both come from ``configs/reasoning.yaml`` and
  can be overridden with ``LLM_BASE_URL`` / ``LLM_MODEL`` / ``LLM_API_KEY``.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from services.core.logging import get_logger

logger = get_logger(__name__)

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_TIMEOUT = 25.0


def _load_yaml_config() -> Dict[str, Any]:
    try:
        import yaml

        from services.core.config import CONFIG_DIR

        path = CONFIG_DIR / "reasoning.yaml"
        if not path.exists():
            return {}
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:  # pragma: no cover - config is optional
        return {}


def reasoning_config() -> Dict[str, Any]:
    config = _load_yaml_config()
    if os.getenv("LLM_BASE_URL"):
        config["base_url"] = os.environ["LLM_BASE_URL"]
    if os.getenv("LLM_MODEL"):
        config["model"] = os.environ["LLM_MODEL"]
    return config


def api_key() -> str:
    """Read the key from the environment or ``.env`` — never from git-tracked YAML."""
    for name in ("LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            if name.strip() in ("LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
                return value.strip().strip('"').strip("'")
    return ""


def is_enabled() -> bool:
    config = reasoning_config()
    if not config.get("enabled", False):
        return False
    return bool(api_key())


def complete(
    messages: List[Dict[str, str]],
    *,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> Optional[str]:
    """Single chat completion. Returns ``None`` on any failure."""
    key = api_key()
    if not key:
        logger.info("reasoning: no API key configured; template narrative will be used")
        return None

    config = reasoning_config()
    base_url = str(config.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
    model = str(config.get("model") or DEFAULT_MODEL)
    timeout = float(config.get("timeout_sec") or DEFAULT_TIMEOUT)
    retries = max(0, int(config.get("retries") or 0))
    body = {
        "model": model,
        "messages": messages,
        "temperature": float(
            config.get("temperature", 0.2) if temperature is None else temperature
        ),
        "max_tokens": int(config.get("max_tokens", 900) if max_tokens is None else max_tokens),
    }
    if config.get("response_format") == "json":
        body["response_format"] = {"type": "json_object"}

    payload = json.dumps(body).encode("utf-8")
    url = f"{base_url}/chat/completions"

    for attempt in range(retries + 1):
        request = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8", "replace")
            data = json.loads(raw)
            choices = data.get("choices") or []
            if not choices:
                logger.warning("reasoning: empty choices from model %s", model)
                return None
            content = (choices[0].get("message") or {}).get("content") or ""
            return content.strip() or None
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:200].decode("utf-8", "replace")
            logger.warning("reasoning: HTTP %s from %s (%s)", exc.code, url, detail)
            if exc.code in (401, 403, 404):
                return None
        except Exception as exc:  # timeout, DNS, malformed JSON
            logger.warning("reasoning: call failed (%s)", type(exc).__name__)
        if attempt < retries:
            time.sleep(1.0 + attempt)
    return None


def health() -> Dict[str, Any]:
    """Cheap self-check used by the UI / smoke script (no key material echoed)."""
    config = reasoning_config()
    return {
        "enabled": bool(config.get("enabled", False)),
        "has_key": bool(api_key()),
        "base_url": str(config.get("base_url") or DEFAULT_BASE_URL),
        "model": str(config.get("model") or DEFAULT_MODEL),
    }