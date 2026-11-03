"""Isolated loader for the vendored PSCC-Net repository.

PSCC-Net uses the top-level package names ``models`` and ``utils``. Other
vendored forensic repositories (rPPG-Toolbox, DeepfakeBench, ...) use the
same names, so importing PSCC-Net through ``sys.path`` makes the two
libraries overwrite each other.

This module therefore loads the upstream files under a dedicated alias
(``psccnet_vendored``) using :mod:`importlib`, which keeps the upstream
source untouched while isolating its namespace.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Optional

from services.core.logging import get_logger

logger = get_logger(__name__)

_ALIAS = "psccnet_vendored"


def _load_module(name: str, path: Path) -> ModuleType:
    """Import ``path`` as ``{alias}.{name}``."""
    full_name = "%s.%s" % (_ALIAS, name)
    if full_name in sys.modules:
        return sys.modules[full_name]

    spec = importlib.util.spec_from_file_location(full_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load PSCC-Net module %s from %s" % (name, path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(full_name, None)
        raise
    return module


def _ensure_package(repo: Path) -> ModuleType:
    """Create the ``psccnet_vendored`` package and its ``models`` sub-package."""
    if _ALIAS in sys.modules:
        return sys.modules[_ALIAS]

    package = ModuleType(_ALIAS)
    package.__path__ = [str(repo)]  # type: ignore[attr-defined]
    sys.modules[_ALIAS] = package

    models_pkg = ModuleType("%s.models" % _ALIAS)
    models_pkg.__path__ = [str(repo / "models")]  # type: ignore[attr-defined]
    sys.modules["%s.models" % _ALIAS] = models_pkg
    package.models = models_pkg  # type: ignore[attr-defined]

    return package


class _TopLevelAlias:
    """Temporarily expose a module under a top-level name.

    The upstream PSCC-Net sources use ``from models.seg_hrnet_config import
    get_hrnet_cfg``. Those absolute imports must resolve while the upstream
    modules are executed, but the name ``models`` must not stay in
    ``sys.modules`` afterwards because other vendored repositories use it
    too.
    """

    def __init__(self, name: str, module: ModuleType) -> None:
        self.name = name
        self.module = module
        self._previous: Optional[ModuleType] = None
        self._had_previous = False

    def __enter__(self) -> ModuleType:
        self._had_previous = self.name in sys.modules
        if self._had_previous:
            self._previous = sys.modules[self.name]
        sys.modules[self.name] = self.module
        return self.module

    def __exit__(self, *exc_info: Any) -> None:
        if self._had_previous and self._previous is not None:
            sys.modules[self.name] = self._previous
        else:
            sys.modules.pop(self.name, None)


def build_pscc_network(repo: Path) -> Any:
    """Build the upstream PSCC-Net triple and load its three checkpoints.

    Upstream contract (``proteus1991/PSCC-Net``):
      * ``models/seg_hrnet.py::get_seg_model``          -> HRNet backbone,
      * ``models/NLCDetection.py::NLCDetection``        -> localisation head,
      * ``models/detection_head.py::DetectionHead``     -> classification head,
      * the checkpoints live in ``checkpoint/<Name>_checkpoint/<Name>.pth``.
    """
    import torch

    from services.image_forensics.pscc_adapter import _PSCCNet

    repo = Path(repo)
    package = _ensure_package(repo)
    models_pkg = sys.modules["%s.models" % _ALIAS]

    config_module = _load_module("config", repo / "utils" / "config.py")
    seg_hrnet_config = _load_module(
        "seg_hrnet_config", repo / "models" / "seg_hrnet_config.py"
    )

    # The upstream modules import each other with absolute ``models.*``
    # imports; expose the alias under that name while they are executed.
    with _TopLevelAlias("models", models_pkg):
        seg_hrnet = _load_module("seg_hrnet", repo / "models" / "seg_hrnet.py")
        nlc = _load_module("NLCDetection", repo / "models" / "NLCDetection.py")
        detection_head = _load_module(
            "detection_head", repo / "models" / "detection_head.py"
        )

    args = config_module.get_pscc_args()

    backbone = seg_hrnet.get_seg_model(seg_hrnet_config.get_hrnet_cfg())
    seg_head = nlc.NLCDetection(args)
    cls_head = detection_head.DetectionHead(args)

    def _load(module: Any, name: str) -> None:
        path = repo / "checkpoint" / ("%s_checkpoint" % name) / ("%s.pth" % name)
        if not path.exists():
            raise RuntimeError("PSCC-Net checkpoint missing: %s" % path)
        state = torch.load(str(path), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        # The upstream checkpoints were saved from a DataParallel wrapper, so
        # every key carries a ``module.`` prefix. Loading them as-is with
        # ``strict=False`` silently loaded *nothing* and left the network on its
        # random initialisation — the operator then emitted a constant score for
        # every image. Strip the prefix and fail loudly on a mismatch instead.
        if any(key.startswith("module.") for key in state):
            state = {
                (key[len("module."):] if key.startswith("module.") else key): value
                for key, value in state.items()
            }
        missing, unexpected = module.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.endswith("num_batches_tracked")]
        if missing:
            raise RuntimeError(
                "PSCC-Net %s checkpoint mismatch: %d weights missing (e.g. %s)"
                % (name, len(missing), missing[0])
            )
        if unexpected:
            logger.warning("PSCC-Net %s: %d unused weights", name, len(unexpected))

    _load(backbone, "HRNet")
    _load(seg_head, "NLCDetection")
    _load(cls_head, "DetectionHead")

    return _PSCCNet(backbone, seg_head, cls_head, args)
