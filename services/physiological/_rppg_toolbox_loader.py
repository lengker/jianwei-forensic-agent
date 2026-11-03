"""Loader for the vendored rPPG-Toolbox unsupervised rPPG methods.

``BMI-Lab-IITH/rPPG-Toolbox`` ships the classical rPPG algorithms under
``unsupervised_methods/methods``:

    POS_WANG        - Wang et al. 2016, Plane-Orthogonal-to-Skin
    CHROME_DEHAAN   - de Haan & Jeanne 2013, CHROM
    GREEN           - green-channel rPPG
    LGI             - Localized Grouping Index
    PBV             - Positional Bounding Box
    ICA_POH         - ICA / Plane-Orthogonal-to-Heart

The upstream modules use ``numpy.mat``, which was removed in NumPy 1.24, and
they import each other with the absolute package name
``unsupervised_methods``. Both are handled here so the upstream sources stay
untouched.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Optional

_ALIAS = "rppgtoolbox_unsupervised"

#: Upstream method name -> (module file, needs the sampling rate).
#:
#: The upstream call signature differs per method
#: (``unsupervised_predictor.py``): ``POS_WANG``, ``CHROME_DEHAAN`` and
#: ``ICA_POH`` take ``(frames, fs)`` while ``GREEN``, ``LGI`` and ``PBV``
#: only take ``(frames)``.
_METHOD_MODULES = {
    "pos": ("POS_WANG.py", True),
    "chrom": ("CHROME_DEHAAN.py", True),
    "ica": ("ICA_POH.py", True),
    "green": ("GREEN.py", False),
    "lgi": ("LGI.py", False),
    "pbv": ("PBV.py", False),
}


class _TopLevelAlias:
    """Temporarily expose a module under a top-level name."""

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


def _load_module(name: str, path: Path) -> ModuleType:
    full_name = "%s.%s" % (_ALIAS, name)
    if full_name in sys.modules:
        return sys.modules[full_name]

    spec = importlib.util.spec_from_file_location(full_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load rPPG-Toolbox module %s from %s" % (name, path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(full_name, None)
        raise
    return module


def _ensure_package(repo: Path) -> ModuleType:
    if _ALIAS in sys.modules:
        return sys.modules[_ALIAS]

    package = ModuleType(_ALIAS)
    package.__path__ = [str(repo / "unsupervised_methods")]  # type: ignore[attr-defined]
    sys.modules[_ALIAS] = package

    methods_pkg = ModuleType("%s.methods" % _ALIAS)
    methods_pkg.__path__ = [str(repo / "unsupervised_methods" / "methods")]  # type: ignore[attr-defined]
    sys.modules["%s.methods" % _ALIAS] = methods_pkg
    package.methods = methods_pkg  # type: ignore[attr-defined]

    return package


def _ensure_scipy_compat() -> None:
    """Restore the SciPy aliases removed in SciPy 1.13/1.15.

    The upstream rPPG-Toolbox methods call ``scipy.signal.hanning`` and
    ``scipy.signal.hamming``. SciPy 1.13 moved them to
    ``scipy.signal.windows`` and SciPy 1.15 additionally renamed
    ``hanning`` to ``hann``.
    """
    try:
        from scipy import signal
    except Exception:  # pragma: no cover - scipy is a hard dependency
        return

    windows = getattr(signal, "windows", None)
    if windows is None:  # pragma: no cover - very old scipy
        return

    for name in ("hanning", "hamming", "blackman", "bartlett"):
        if hasattr(signal, name):
            continue
        replacement = getattr(windows, name, None)
        if replacement is None and name == "hanning":
            # SciPy >= 1.15 renamed the window to ``hann``.
            replacement = getattr(windows, "hann", None)
        if replacement is not None:
            setattr(signal, name, replacement)


def load_unsupervised_methods(repo: Path) -> Dict[str, Any]:
    """Return ``{method_name: callable}`` for the upstream rPPG algorithms.

    Each callable has the signature ``(frames, fs) -> np.ndarray`` where
    ``frames`` is a ``(T, H, W, 3)`` uint8 stack — exactly what the upstream
    code expects.
    """
    repo = Path(repo)
    methods_dir = repo / "unsupervised_methods" / "methods"
    if not methods_dir.exists():
        raise RuntimeError("rPPG-Toolbox unsupervised methods not found at %s" % methods_dir)

    _ensure_scipy_compat()

    package = _ensure_package(repo)
    utils = _load_module("utils", repo / "unsupervised_methods" / "utils.py")
    # ``from unsupervised_methods import utils`` has to resolve, so the
    # sub-module is attached to the alias package.
    package.utils = utils  # type: ignore[attr-defined]

    loaded: Dict[str, Any] = {}
    for name, (filename, needs_fs) in _METHOD_MODULES.items():
        path = methods_dir / filename
        if not path.exists():
            continue
        # The upstream modules import each other with the absolute package
        # name ``unsupervised_methods``, which has to be resolvable while
        # they are executed.
        with _TopLevelAlias("unsupervised_methods", package):
            module = _load_module(filename[:-3], path)
        # The upstream modules call ``utils.detrend`` etc.
        if hasattr(module, "utils"):
            module.utils = utils
        func = None
        # The upstream entry points are named after the module file
        # (``POS_WANG.py`` -> ``POS_WANG``), not after the short key.
        stem = filename[:-3]
        candidate = getattr(module, stem, None)
        if callable(candidate):
            func = candidate
        else:
            for attr in dir(module):
                if attr.lower().startswith(name):
                    maybe = getattr(module, attr)
                    if callable(maybe):
                        func = maybe
                        break
        if func is None:
            logger_missing(name)
            continue
        # Normalise the signature so every method is called as (frames, fs).
        if needs_fs:
            loaded[name] = func
        else:
            loaded[name] = _wrap_without_fs(func)

    return loaded


def logger_missing(name: str) -> None:
    """Report a method that could not be resolved."""
    import logging

    logging.getLogger(__name__).debug(
        "rPPG-Toolbox method '%s' could not be resolved", name
    )


def _wrap_without_fs(func: Any) -> Any:
    """Adapt a ``(frames)`` method to the ``(frames, fs)`` signature."""

    def _call(frames: Any, fs: float) -> Any:
        return func(frames)

    _call.__name__ = getattr(func, "__name__", "rppg_method")
    return _call
