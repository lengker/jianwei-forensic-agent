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
    # The API key reader already supports .env. Endpoint/model must follow the
    # same precedence, including workers launched without dotenv initialization.
    from dotenv import dotenv_values
    local = dotenv_values(Path(__file__).resolve().parents[2] / ".env")
    for name, field in (("LLM_BASE_URL", "base_url"), ("LLM_MODEL", "model")):
        value = os.getenv(name) or local.get(name)
        if value:
            config[field] = str(value).strip()
    return config


def api_key() -> str:
    """Read the key from the environment or ``.env`` — never from git-tracked YAML."""
    from dotenv import dotenv_values
    local = dotenv_values(Path(__file__).resolve().parents[2] / ".env")
    # A project-specific LLM key must beat unrelated SDK credentials inherited
    # from the host (e.g. OPENAI_API_KEY used by another application).
    for name in ("LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        value = os.getenv(name) or local.get(name)
        if value and str(value).strip():
            return str(value).strip()
    return ""



def is_enabled() -> bool:
    config = reasoning_config()
    if not config.get("enabled", False):
        return False
    return bool(api_key())


def model_candidates(config: Optional[Dict[str, Any]] = None) -> List[str]:
    """Primary model first, then configured fallbacks.

    Gateways routinely list models that are not activated for the account
    ("The product is not activated"), so the layer walks a short chain instead of
    failing the whole narrative on one unavailable id.
    """
    config = config if config is not None else reasoning_config()
    primary = str(config.get("model") or DEFAULT_MODEL)
    chain: List[str] = [primary]
    for extra in config.get("fallback_models") or []:
        name = str(extra)
        if name and name not in chain:
            chain.append(name)
    return chain


#: Model that produced the most recent successful answer (diagnostics only).
LAST_MODEL: Optional[str] = None


def complete(
    messages: List[Dict[str, str]],
    *,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> Optional[str]:
    """Single chat completion. Returns ``None`` on any failure."""
    global LAST_MODEL

    key = api_key()
    if not key:
        logger.info("reasoning: no API key configured; template narrative will be used")
        return None

    config = reasoning_config()
    base_url = str(config.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
    timeout = float(config.get("timeout_sec") or DEFAULT_TIMEOUT)
    retries = max(0, int(config.get("retries") or 0))
    url = f"{base_url}/chat/completions"

    for model in model_candidates(config):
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
        # Reasoning-style models (Qwen3 among them) default to a long hidden
        # thinking pass and blow past any sane timeout on a structured prompt;
        # 9 s vs >45 s with it disabled. Gateways that do not know the field
        # ignore it.
        for key_name, value in (config.get("extra_body") or {}).items():
            body[key_name] = value
        payload = json.dumps(body).encode("utf-8")
        payload_plain = json.dumps(
            {k: v for k, v in body.items() if k != "response_format"}
        ).encode("utf-8")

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
                    break
                content = (choices[0].get("message") or {}).get("content") or ""
                content = content.strip()
                if content:
                    LAST_MODEL = model
                    return content
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:300].decode("utf-8", "replace")
                logger.warning("reasoning: HTTP %s model=%s", exc.code, model)
                if exc.code in (401, 403):
                    return None
                if exc.code == 400 and "response_format" in detail:
                    # Some gateways (Qwen compatible-mode among them) reject JSON
                    # mode unless the prompt itself mentions json; retry once
                    # without the flag rather than losing the whole narrative.
                    retry = urllib.request.Request(
                        url,
                        data=payload_plain,
                        method="POST",
                        headers={
                            "Authorization": f"Bearer {key}",
                            "Content-Type": "application/json",
                            "Accept": "application/json",
                        },
                    )
                    try:
                        with urllib.request.urlopen(retry, timeout=timeout) as response:
                            data = json.loads(response.read().decode("utf-8", "replace"))
                        choices = data.get("choices") or []
                        content = (
                            (choices[0].get("message") or {}).get("content") or ""
                        ).strip() if choices else ""
                        if content:
                            LAST_MODEL = model
                            return content
                    except Exception as inner:
                        logger.warning("reasoning: plain retry failed (%s)",
                                       type(inner).__name__)
                # 400/404: model id wrong or product not activated → next candidate.
                break
            except Exception as exc:  # timeout, DNS, malformed JSON
                logger.warning("reasoning: call failed (%s) model=%s", type(exc).__name__, model)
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
        "models": model_candidates(config),
        "last_model": LAST_MODEL,
    }
