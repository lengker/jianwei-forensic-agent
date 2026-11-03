"""Fetch the upstream forensic repositories and their official weights.

The script clones each upstream project into ``models/`` and downloads the
corresponding official checkpoints. It is idempotent: a repository that is
already present is not cloned again, and an existing checkpoint is not
re-downloaded.

Usage::

    python scripts/fetch_upstream_models.py            # all repositories
    python scripts/fetch_upstream_models.py trufor aasist
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def _run(args: List[str], cwd: Optional[Path] = None) -> int:
    printable = " ".join(args)
    print("  $ %s" % printable)
    return subprocess.call(args, cwd=str(cwd) if cwd else None)


def _clone(url: str, target: Path) -> bool:
    if target.exists() and any(target.iterdir()):
        print("  [skip] %s already present" % target.name)
        return True
    print("  cloning %s" % url)
    # HTTP/1.1 and a partial clone keep the download small and resilient on
    # flaky connections.
    code = _run(
        [
            "git",
            "-c",
            "http.version=HTTP/1.1",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            url,
            str(target),
        ],
        cwd=MODELS,
    )
    return code == 0


def _download(url: str, target: Path) -> bool:
    if target.exists() and target.stat().st_size > 0:
        print("  [skip] %s already present" % target.name)
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    print("  downloading %s" % url)
    code = _run(
        [
            "curl.exe",
            "-sL",
            "--max-time",
            "1800",
            "-o",
            str(target),
            url,
        ]
    )
    if code != 0:
        print("  ! download failed: %s" % url)
        return False
    return True


# --------------------------------------------------------------------- #
# per-repository handlers
# --------------------------------------------------------------------- #
def _fetch_trufor() -> None:
    _clone("https://github.com/grip-unina/TruFor.git", MODELS / "trufor")
    pkg = MODELS / "trufor" / "TruFor_train_test"
    weights = pkg / "pretrained_models" / "weights" / "trufor.pth.tar"
    if weights.exists():
        print("  [skip] TruFor weights already present")
        return

    archive = MODELS / "trufor_weights.zip"
    if not _download(
        "https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip", archive
    ):
        return
    print("  extracting %s" % archive.name)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(pkg / "pretrained_models")
    archive.unlink(missing_ok=True)


def _fetch_mvssnet() -> None:
    _clone("https://github.com/dong03/MVSS-Net.git", MODELS / "mvssnet")
    ckpt_dir = MODELS / "mvssnet" / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # gdown occasionally exits non-zero even after every file has been
    # written, so the download is validated by content rather than by the
    # exit status.
    expected = ["mvssnet_casia.pt", "mvssnet_defacto.pt"]
    if all((ckpt_dir / name).exists() and (ckpt_dir / name).stat().st_size > 0 for name in expected):
        print("  [skip] MVSS-Net weights already present")
        return

    folder = "https://drive.google.com/drive/folders/1CztGkd91xF1QqEXuc2n8rVDTBJ7X695U"
    print("  MVSS-Net weights are hosted on Google Drive.")
    print("  Folder: %s" % folder)
    try:
        import gdown  # type: ignore

        gdown.download_folder(folder, output=str(ckpt_dir), quiet=False)
    except Exception as exc:
        print("  ! gdown unavailable or failed (%s)" % exc)

    missing = [
        name
        for name in expected
        if not (ckpt_dir / name).exists() or (ckpt_dir / name).stat().st_size == 0
    ]
    if missing:
        print("  ! still missing after download: %s" % ", ".join(missing))
        print("  Download them manually into %s :" % ckpt_dir)
        for name in missing:
            print("    - %s" % name)
    else:
        print("  MVSS-Net weights are ready.")


def _fetch_psccnet() -> None:
    _clone("https://github.com/proteus1991/PSCC-Net.git", MODELS / "psccnet")
    ckpt = MODELS / "psccnet" / "checkpoint" / "HRNet_checkpoint" / "HRNet.pth"
    if ckpt.exists():
        print("  [skip] PSCC-Net checkpoints already present (shipped with the repo)")
    else:
        print("  ! PSCC-Net checkpoints are missing; they ship with the repository.")


def _fetch_deepfakebench() -> None:
    _clone("https://github.com/SCLBD/DeepfakeBench.git", MODELS / "deepfakebench")
    training = MODELS / "deepfakebench" / "training"

    pretrained = training / "pretrained" / "xception-b5690688.pth"
    if not pretrained.exists():
        archive = MODELS / "deepfakebench_pretrained.zip"
        if _download(
            "https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.0/pretrained.zip",
            archive,
        ):
            print("  extracting ImageNet backbones")
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(training / "pretrained")
            archive.unlink(missing_ok=True)
            # The archive contains a nested ``pretrained/`` folder.
            nested = training / "pretrained" / "pretrained"
            if nested.exists():
                for item in nested.iterdir():
                    shutil.move(str(item), str(training / "pretrained" / item.name))
                nested.rmdir()

    detector = training / "weights" / "xception_best.pth"
    if not detector.exists():
        _download(
            "https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/xception_best.pth",
            detector,
        )


def _fetch_rppg() -> None:
    _clone("https://github.com/BMI-Lab-IITH/rPPG-Toolbox.git", MODELS / "rppg")
    weights = MODELS / "rppg" / "final_model_release" / "UBFC-rPPG_DeepPhys.pth"
    if weights.exists():
        print("  [skip] rPPG-Toolbox weights already present (shipped with the repo)")
    else:
        print("  ! rPPG-Toolbox weights are missing; they ship with the repository.")


def _fetch_aasist() -> None:
    _clone("https://github.com/clovaai/aasist.git", MODELS / "aasist")
    weights = MODELS / "aasist" / "models" / "weights" / "AASIST.pth"
    if weights.exists():
        print("  [skip] AASIST weights already present (shipped with the repo)")
    else:
        print("  ! AASIST weights are missing; they ship with the repository.")


_HANDLERS: Dict[str, callable] = {
    "trufor": _fetch_trufor,
    "mvssnet": _fetch_mvssnet,
    "psccnet": _fetch_psccnet,
    "deepfakebench": _fetch_deepfakebench,
    "rppg": _fetch_rppg,
    "aasist": _fetch_aasist,
}


# Files that must exist for a repository to be considered usable. The value is
# the path relative to the repository root.
_REQUIRED: Dict[str, List[str]] = {
    "trufor": ["TruFor_train_test/pretrained_models/weights/trufor.pth.tar"],
    "mvssnet": ["ckpt/mvssnet_casia.pt"],
    "psccnet": ["checkpoint/HRNet_checkpoint/HRNet.pth"],
    "deepfakebench": ["training/weights/xception_best.pth"],
    "rppg": ["final_model_release/UBFC-rPPG_DeepPhys.pth"],
    "aasist": ["models/weights/AASIST.pth"],
}


def _verify(name: str) -> List[str]:
    """Return the list of missing required files for ``name``."""
    root = MODELS / name
    missing = []
    for rel in _REQUIRED.get(name, []):
        path = root / rel
        if not path.exists() or path.stat().st_size == 0:
            missing.append(rel)
    return missing


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(_HANDLERS)

    failures: List[str] = []
    for name in names:
        handler = _HANDLERS.get(name)
        if handler is None:
            print("unknown repository: %s" % name)
            continue
        print("\n=== %s ===" % name)
        try:
            handler()
        except Exception as exc:
            failures.append(name)
            print("  ! failed: %s: %s" % (type(exc).__name__, exc))

    print("\n--- summary ---")
    incomplete: List[str] = []
    for name in names:
        if _HANDLERS.get(name) is None:
            continue
        missing = _verify(name)
        if name in failures:
            status = "FAILED"
        elif missing:
            status = "INCOMPLETE (%s)" % ",".join(missing)
            incomplete.append(name)
        else:
            status = "ok"
        print("  %-16s %s" % (name, status))
    print("\nVerify the integration with:")
    print("  python scripts/verify_all_backends.py")
    return 1 if (failures or incomplete) else 0


if __name__ == "__main__":
    raise SystemExit(main())
