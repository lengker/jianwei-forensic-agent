"""Platform configuration loaded from ``configs/*.yaml`` plus env overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from services.core.logging import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


@dataclass
class ModelSpec:
    """The configuration of a single forensic operator."""

    name: str
    enabled: bool = True
    weight: float = 1.0
    backend: str = "native"
    repo: Optional[str] = None
    checkpoint: Optional[str] = None
    modality: str = "image"
    timeout_sec: int = 300
    device: Optional[str] = None
    options: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, name: str, data: Dict[str, Any]) -> "ModelSpec":
        data = data or {}
        options = dict(data.get("options") or {})
        for key in ("device", "timeout_sec", "repo", "checkpoint", "backend", "modality"):
            if key in data and data[key] is not None:
                options.setdefault(key, data[key])
        return cls(
            name=name,
            enabled=bool(data.get("enabled", True)),
            weight=float(data.get("weight", 1.0)),
            backend=str(data.get("backend", "native")),
            repo=data.get("repo"),
            checkpoint=data.get("checkpoint"),
            modality=str(data.get("modality", "image")),
            timeout_sec=int(data.get("timeout_sec", 300)),
            device=data.get("device"),
            options=options,
        )


class Settings:
    """Global settings object (loaded once per process)."""

    def __init__(self) -> None:
        self.models: Dict[str, ModelSpec] = {}
        self.thresholds: Dict[str, Any] = {}
        self.policy: Dict[str, Any] = {}
        self.runtime: Dict[str, Any] = {}
        self.calibration: Dict[str, Any] = {}
        self.gates: Dict[str, Any] = {}
        self._load()

    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        models = _read_yaml(CONFIG_DIR / "models.yaml") or {}
        self.models = {
            name: ModelSpec.from_dict(name, spec)
            for name, spec in (models.get("models") or {}).items()
        }
        self.thresholds = _read_yaml(CONFIG_DIR / "thresholds.yaml") or {}
        self.policy = _read_yaml(CONFIG_DIR / "agent_policy.yaml") or {}
        self.runtime = _read_yaml(CONFIG_DIR / "runtime.yaml") or {}
        self.calibration = _read_yaml(CONFIG_DIR / "calibration.yaml") or {}
        self.gates = _read_yaml(CONFIG_DIR / "gates.yaml") or {}

        # Environment overrides.
        device = os.getenv("DEVICE")
        if device:
            self.device = device
        else:
            self.device = str(self.runtime.get("device", "auto"))

        self.max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", self.runtime.get("max_upload_mb", 512)))
        self.use_queue = _as_bool(os.getenv("USE_QUEUE"), bool(self.runtime.get("use_queue", False)))
        self.redis_url = os.getenv("REDIS_URL", str(self.runtime.get("redis_url", "redis://localhost:6379/0")))
        self.cors_origins = list(self.runtime.get("cors_origins", ["*"]))

        root = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data")))
        self.upload_dir = Path(os.getenv("UPLOAD_DIR", str(root / "uploads")))
        self.artifact_dir = Path(os.getenv("ARTIFACT_DIR", str(root / "artifacts")))
        self.result_dir = Path(os.getenv("RESULT_DIR", str(root / "results")))
        self.model_dir = Path(os.getenv("MODEL_DIR", str(PROJECT_ROOT / "models")))

    # ------------------------------------------------------------------ #
    def ensure_dirs(self) -> None:
        for directory in (self.upload_dir, self.artifact_dir, self.result_dir, self.model_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def model(self, name: str) -> ModelSpec:
        """Return the spec for ``name`` (a disabled placeholder if unknown)."""
        spec = self.models.get(name)
        if spec is None:
            return ModelSpec(name=name, enabled=False, backend="heuristic")
        return spec

    def model_dir_for(self, name: str) -> Path:
        return self.model_dir / name


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        logger.warning("config file not found: %s", path)
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except Exception as exc:
        logger.error("cannot parse %s: %s", path, exc)
        return {}


def _as_bool(value: Optional[str], default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reload_settings() -> Settings:
    global _settings
    _settings = Settings()
    return _settings


def gpu_status() -> Dict[str, Any]:
    """Describe the available compute devices."""
    info: Dict[str, Any] = {
        "available": False,
        "device_count": 0,
        "devices": [],
        "torch_version": None,
        "cuda_version": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            info["available"] = True
            info["device_count"] = torch.cuda.device_count()
            info["cuda_version"] = torch.version.cuda
            info["devices"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
    except Exception:
        pass
    return info
