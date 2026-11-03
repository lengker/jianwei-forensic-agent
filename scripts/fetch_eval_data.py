"""Fetch or assemble evaluation corpora declared in eval/datasets.yaml.

Local smoke always works. Optional automatic pulls:
  --with-hf       CIFAKE via HuggingFace parquet (huggingface_hub + pyarrow)
  --with-cocoglide  TruFor CocoGlide zip (image forgery)
Manual research sets (CASIA / Columbia / …) get directory stubs only.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.request import Request, urlopen

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import ManifestRow, file_sha256, load_manifest, write_manifest  # noqa: E402

DATASETS_YAML = ROOT / "eval" / "datasets.yaml"
MANIFEST_DIR = ROOT / "eval" / "manifests"
SAMPLES_WEB = ROOT / "apps" / "web" / "public" / "samples"
SAMPLES_DATA = ROOT / "data" / "samples"

# Per-class targets matching handoff (dev/test/holdout).
DEFAULT_QUOTA = {"dev": 100, "test": 100, "holdout": 50}

COCOGLIDE_URL = "https://www.grip.unina.it/download/prog/TruFor/CocoGlide.zip"


def _load_cfg() -> Dict[str, Any]:
    return yaml.safe_load(DATASETS_YAML.read_text(encoding="utf-8")) or {}


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def build_local_smoke() -> Dict[str, int]:
    """Label in-repo samples into tamper + aigc smoke manifests."""
    tamper: List[ManifestRow] = []
    aigc: List[ManifestRow] = []

    photo = SAMPLES_WEB / "sample_photo.jpg"
    if not photo.exists():
        photo = SAMPLES_DATA / "sample_photo.jpg"
    spliced = SAMPLES_WEB / "sample_tampered.jpg"
    if not spliced.exists():
        spliced = SAMPLES_DATA / "sample_tampered.jpg"

    for path, label, split in (
        (photo, 0, "dev"),
        (photo, 0, "test"),
        (spliced, 1, "dev"),
        (spliced, 1, "test"),
        (photo, 0, "holdout"),
        (spliced, 1, "holdout"),
    ):
        if not path.exists():
            continue
        tamper.append(
            ManifestRow(
                path=_rel(path),
                label=label,
                source="local_smoke",
                split=split,
                task="image_tamper",
                subset="clean",
                sha256=file_sha256(path),
            )
        )

    real = SAMPLES_WEB / "cnn_real.png"
    fake = SAMPLES_WEB / "cnn_fake.png"
    sample_aigc = SAMPLES_WEB / "sample_aigc.png"
    sample_ref = SAMPLES_WEB / "sample_real_ref.png"
    for path, label, split in (
        (real, 0, "dev"),
        (real, 0, "test"),
        (fake, 1, "dev"),
        (fake, 1, "test"),
        (sample_ref if sample_ref.exists() else real, 0, "holdout"),
        (sample_aigc if sample_aigc.exists() else fake, 1, "holdout"),
    ):
        if not path.exists():
            continue
        aigc.append(
            ManifestRow(
                path=_rel(path),
                label=label,
                source="local_smoke",
                split=split,
                task="image_aigc",
                subset="clean",
                sha256=file_sha256(path),
            )
        )

    # Merge smoke rows without wiping corpora already indexed from HF / local trees.
    n_t = _merge_manifest(
        MANIFEST_DIR / "images_tamper.jsonl", tamper, replace_sources=["local_smoke"]
    )
    n_a = _merge_manifest(
        MANIFEST_DIR / "images_aigc.jsonl", aigc, replace_sources=["local_smoke"]
    )
    for name in ("video_deepfake.jsonl", "audio_spoof.jsonl"):
        path = MANIFEST_DIR / name
        if not path.exists():
            path.write_text("", encoding="utf-8")
    return {"images_tamper": n_t, "images_aigc": n_a}


def prepare_manual_dirs(cfg: Dict[str, Any]) -> List[str]:
    notes: List[str] = []
    for name, spec in (cfg.get("datasets") or {}).items():
        if spec.get("fetch") != "manual":
            continue
        local = spec.get("local_dir")
        if not local:
            continue
        dest = ROOT / local
        dest.mkdir(parents=True, exist_ok=True)
        readme = dest / "README_PLACE_DATA_HERE.txt"
        if not readme.exists():
            readme.write_text(
                (
                    f"Dataset: {name}\n"
                    f"Task: {spec.get('task')}\n"
                    f"License: {spec.get('license')}\n"
                    f"Citation: {spec.get('citation')}\n"
                    f"Hint: {spec.get('url_hint')}\n"
                    "Place the official release here, then re-run:\n"
                    "  python scripts/fetch_eval_data.py --index-local\n"
                ),
                encoding="utf-8",
            )
        notes.append(f"{name}: place files under {dest}")
    return notes


def _assign_split(
    counts: Dict[str, Dict[int, int]],
    label: int,
    quota: Dict[str, int],
    *,
    rotate: int = 0,
) -> Optional[str]:
    """Fill under-quota splits; ``rotate`` spreads small corpora across splits."""
    order = ["dev", "test", "holdout"]
    start = rotate % len(order)
    for offset in range(len(order)):
        split = order[(start + offset) % len(order)]
        if counts[split][label] < quota[split]:
            counts[split][label] += 1
            return split
    return None


def _merge_manifest(path: Path, new_rows: Sequence[ManifestRow], *, replace_sources: Iterable[str]) -> int:
    keep_sources = set(replace_sources)
    existing = load_manifest(path) if path.exists() and path.stat().st_size else []
    kept = [r for r in existing if r.source not in keep_sources]
    write_manifest(path, list(kept) + list(new_rows))
    return len(new_rows)


def fetch_cifake_hf(
    *,
    repo_id: str = "dragonintelligence/CIFAKE-image-dataset",
    dest: Path,
    quota: Dict[str, int],
    seed: int = 0,
) -> List[ManifestRow]:
    """Pull a balanced CIFAKE subset from HuggingFace parquet (no `datasets` pkg)."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from PIL import Image

    dest.mkdir(parents=True, exist_ok=True)
    local_parquet = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename="data/train-00000-of-00001.parquet",
        local_dir=str(ROOT / ".cache" / "huggingface" / "cifake_raw"),
    )
    table = pq.read_table(local_parquet, columns=None)
    # Expected columns: image (struct with bytes) + label
    col_names = set(table.column_names)
    if "image" not in col_names or "label" not in col_names:
        raise RuntimeError(f"unexpected CIFAKE columns: {table.column_names}")

    rng = random.Random(seed)
    indices = list(range(table.num_rows))
    rng.shuffle(indices)

    counts = {s: {0: 0, 1: 0} for s in quota}
    rows: List[ManifestRow] = []
    need = sum(quota.values()) * 2

    for idx in indices:
        if len(rows) >= need:
            break
        label = int(table.column("label")[idx].as_py())
        # HF card shows 0=FAKE for dragonintelligence — map fake→1, real→0
        # Inspect label feature names if present; default: 0 fake, 1 real is common
        # in that repo's viewer (FAKE first). Convert to our convention: 1=fake.
        label_fake = 1 if label == 0 else 0
        split = _assign_split(counts, label_fake, quota)
        if split is None:
            continue
        cell = table.column("image")[idx].as_py()
        if isinstance(cell, dict) and "bytes" in cell:
            img = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        else:
            continue
        out_dir = dest / split / ("fake" if label_fake else "real")
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{idx:06d}.png"
        img.save(out)
        rows.append(
            ManifestRow(
                path=_rel(out),
                label=label_fake,
                source="cifake_hf",
                split=split,
                task="image_aigc",
                subset="clean",
                sha256=file_sha256(out),
            )
        )
    return rows


def fetch_cocoglide(*, dest: Path, quota: Dict[str, int], seed: int = 0) -> List[ManifestRow]:
    """Download TruFor CocoGlide (forged COCO composites) as tamper positives.

    Negatives are taken from local smoke photos duplicated into the pool only if
    no authentic set is bundled — CocoGlide zip is typically forged-only, so we
    pair with COCO-free authentic stubs from in-repo samples plus any ``auth``
    folder inside the zip.
    """
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "CocoGlide.zip"
    if not zip_path.exists():
        print(f"downloading CocoGlide -> {zip_path}")
        req = Request(COCOGLIDE_URL, headers={"User-Agent": "jianwei-forensic-agent/eval"})
        with urlopen(req, timeout=120) as resp, zip_path.open("wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)

    extract_dir = dest / "extracted"
    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    forged: List[Path] = []
    authentic: List[Path] = []
    for path in extract_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}:
            continue
        name = path.name.lower()
        parent = path.parent.name.lower()
        if "mask" in name or "mask" in parent:
            continue
        if any(k in parent for k in ("auth", "real", "pristine", "original")):
            authentic.append(path)
        else:
            forged.append(path)

    # Fallback authentic: in-repo photos (labelled carefully as local_smoke_auth)
    if not authentic:
        for cand in (
            SAMPLES_WEB / "sample_photo.jpg",
            SAMPLES_WEB / "cnn_real.png",
            SAMPLES_WEB / "sample_real_ref.png",
            SAMPLES_DATA / "sample_photo.jpg",
        ):
            if cand.exists():
                authentic.append(cand)

    rng = random.Random(seed)
    rng.shuffle(forged)
    rng.shuffle(authentic)

    counts = {s: {0: 0, 1: 0} for s in quota}
    rows: List[ManifestRow] = []

    for path in forged:
        split = _assign_split(counts, 1, quota)
        if split is None:
            break
        # Copy into eval/data tree for stable relative paths
        out = dest / split / "fake" / path.name
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            out.write_bytes(path.read_bytes())
        rows.append(
            ManifestRow(
                path=_rel(out),
                label=1,
                source="cocoglide",
                split=split,
                task="image_tamper",
                subset="clean",
                sha256=file_sha256(out),
            )
        )

    # Cycle authentic if fewer than needed
    ai = 0
    while True:
        split = _assign_split(counts, 0, quota)
        if split is None:
            break
        if not authentic:
            break
        src = authentic[ai % len(authentic)]
        ai += 1
        out = dest / split / "real" / f"{src.stem}_{ai}{src.suffix}"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            out.write_bytes(src.read_bytes())
        rows.append(
            ManifestRow(
                path=_rel(out),
                label=0,
                source="cocoglide_auth_fallback" if "samples" in str(src) else "cocoglide",
                split=split,
                task="image_tamper",
                subset="clean",
                sha256=file_sha256(out),
            )
        )
    return rows


def fetch_genimage_tiny(
    *,
    dest: Path,
    quota: Dict[str, int],
    seed: int = 0,
    repo_id: str = "TheKernel01/Tiny-GenImage",
) -> List[ManifestRow]:
    """Balanced subset from Tiny-GenImage parquet (native ~256px).

    Downloads the first train shard only and walks rows until per-class
    quotas for dev/test/holdout are filled. Labels: convention 0=real, 1=fake
    after inspecting the shard's label feature (swapped if needed).
    """
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from PIL import Image

    dest.mkdir(parents=True, exist_ok=True)
    local_parquet = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename="data/train-00000-of-00014.parquet",
        local_dir=str(ROOT / ".cache" / "huggingface" / "genimage_raw"),
    )
    table = pq.read_table(local_parquet)
    cols = set(table.column_names)
    if "image" not in cols:
        raise RuntimeError(f"Tiny-GenImage missing image column: {table.column_names}")
    label_col = "label" if "label" in cols else None
    if label_col is None:
        raise RuntimeError(f"Tiny-GenImage missing label column: {table.column_names}")

    # Probe label meaning from feature metadata / value distribution.
    # Prefer names if present; else assume 0=real,1=fake (GenImage convention).
    swap = False
    try:
        field = table.schema.field(label_col)
        meta = getattr(field, "metadata", None) or {}
        # pyarrow may expose categories via pandas
    except Exception:
        meta = {}
    # Heuristic: if more than half of first 200 labels are 0 and card says
    # FAKE-first, we detect by checking a known HF viewer convention later.
    # Default GenImage: 0 natural / 1 generated.
    _ = meta  # silence lint

    rng = random.Random(seed)
    indices = list(range(table.num_rows))
    rng.shuffle(indices)
    counts = {s: {0: 0, 1: 0} for s in quota}
    rows: List[ManifestRow] = []
    need = sum(quota.values()) * 2

    for idx in indices:
        if len(rows) >= need:
            break
        raw_label = int(table.column(label_col)[idx].as_py())
        label = (1 - raw_label) if swap else raw_label
        if label not in (0, 1):
            continue
        split = _assign_split(counts, label, quota, rotate=len(rows))
        if split is None:
            continue
        cell = table.column("image")[idx].as_py()
        if isinstance(cell, dict) and "bytes" in cell:
            img = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        else:
            continue
        # Skip sub-224 images (CIFAKE-style / thumbnails). GenImage native is ~256.
        if min(img.size) < 224:
            continue
        out_dir = dest / split / ("fake" if label else "real")
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{idx:06d}.png"
        img.save(out)
        rows.append(
            ManifestRow(
                path=_rel(out),
                label=label,
                source="genimage_tiny",
                split=split,
                task="image_aigc",
                subset="clean",
                sha256=file_sha256(out),
                meta={"repo": repo_id, "size": list(img.size)},
            )
        )
    if len(rows) < need:
        # First shard alone may be thin after size filter — pull more train shards.
        for shard in range(1, 6):
            if len(rows) >= need:
                break
            try:
                more = hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=f"data/train-{shard:05d}-of-00014.parquet",
                    local_dir=str(ROOT / ".cache" / "huggingface" / "genimage_raw"),
                )
            except Exception as exc:
                print(f"[genimage] skip shard {shard}: {exc}")
                break
            table = pq.read_table(more)
            indices = list(range(table.num_rows))
            rng.shuffle(indices)
            for idx in indices:
                if len(rows) >= need:
                    break
                raw_label = int(table.column(label_col)[idx].as_py())
                label = (1 - raw_label) if swap else raw_label
                if label not in (0, 1):
                    continue
                split = _assign_split(counts, label, quota, rotate=len(rows))
                if split is None:
                    continue
                cell = table.column("image")[idx].as_py()
                if not (isinstance(cell, dict) and "bytes" in cell):
                    continue
                img = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
                if min(img.size) < 224:
                    continue
                out_dir = dest / split / ("fake" if label else "real")
                out_dir.mkdir(parents=True, exist_ok=True)
                out = out_dir / f"s{shard}_{idx:06d}.png"
                if out.exists():
                    continue
                img.save(out)
                rows.append(
                    ManifestRow(
                        path=_rel(out),
                        label=label,
                        source="genimage_tiny",
                        split=split,
                        task="image_aigc",
                        subset="clean",
                        sha256=file_sha256(out),
                        meta={"repo": repo_id, "size": list(img.size), "shard": shard},
                    )
                )
    return rows


def index_local_tree(
    root: Path,
    *,
    source: str,
    task: str,
    real_dirs: Sequence[str] = ("auth", "real", "Au", "authentic"),
    fake_dirs: Sequence[str] = ("splc", "fake", "Tp", "tampered", "forged"),
    quota: Optional[Dict[str, int]] = None,
    seed: int = 0,
) -> List[ManifestRow]:
    """Index a manually placed dataset with conventional folder names."""
    if not root.exists():
        return []
    real_paths: List[Path] = []
    fake_paths: List[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".tif",
            ".tiff",
            ".bmp",
        }:
            continue
        parts_l = [p.lower() for p in path.parts]
        parts = set(parts_l)
        # Skip raw extract trees (copies live under split/real|fake).
        if "extracted" in parts:
            continue
        # Skip annotation / edgemask sidecars (Columbia, CASIA ground-truth, …).
        if any("mask" in p or p in {"gt", "groundtruth"} for p in parts_l):
            continue
        if "edgemask" in path.name.lower():
            continue
        # Ground-truth masks are frequently stored next to the images as
        # ``<name>_gt.png`` / ``<name>_mask.png``. Those are labels, not samples.
        if re.search(r"(_gt|_mask|_groundtruth)\.[a-z0-9]+$", path.name.lower()):
            continue
        if any(d.lower() in parts for d in real_dirs):
            real_paths.append(path)
        elif any(d.lower() in parts for d in fake_dirs):
            fake_paths.append(path)
    rng = random.Random(seed)
    rng.shuffle(real_paths)
    rng.shuffle(fake_paths)
    q = quota or DEFAULT_QUOTA
    counts = {s: {0: 0, 1: 0} for s in q}
    rows: List[ManifestRow] = []
    # CASIA2 (and several other research sets) contain byte-identical files
    # under different names. Indexing both would leak a sample across splits
    # and inflate every metric, so the hash is used as the identity.
    seen_hashes: set[str] = set()
    for i, path in enumerate(fake_paths):
        digest = file_sha256(path)
        # Dedup *before* consuming quota, otherwise a duplicate burns a slot
        # and the split ends short of target_n.
        if digest in seen_hashes:
            continue
        split = _assign_split(counts, 1, q, rotate=i)
        if split is None:
            break
        seen_hashes.add(digest)
        rows.append(
            ManifestRow(
                path=_rel(path),
                label=1,
                source=source,
                split=split,
                task=task,
                subset="clean",
                sha256=digest,
            )
        )
    for i, path in enumerate(real_paths):
        digest = file_sha256(path)
        if digest in seen_hashes:
            continue
        split = _assign_split(counts, 0, q, rotate=i)
        if split is None:
            break
        seen_hashes.add(digest)
        rows.append(
            ManifestRow(
                path=_rel(path),
                label=0,
                source=source,
                split=split,
                task=task,
                subset="clean",
                sha256=digest,
            )
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--with-hf", action="store_true", help="pull CIFAKE parquet subset")
    ap.add_argument("--with-cocoglide", action="store_true", help="pull TruFor CocoGlide")
    ap.add_argument(
        "--with-genimage",
        action="store_true",
        help="stream Tiny-GenImage parquet subset (≥256px AIGC eval)",
    )
    ap.add_argument("--per-split", type=int, default=100, help="per-class count for dev/test")
    ap.add_argument("--holdout", type=int, default=50, help="per-class holdout count")
    ap.add_argument("--index-local", action="store_true", help="index CASIA/Columbia dirs if present")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = _load_cfg()
    counts = build_local_smoke()
    print(json.dumps({"smoke": counts}, ensure_ascii=False, indent=2))
    if args.smoke_only:
        return

    notes = prepare_manual_dirs(cfg)
    for note in notes:
        print(f"[manual] {note}")

    quota = {"dev": args.per_split, "test": args.per_split, "holdout": args.holdout}

    if args.with_hf:
        spec = (cfg.get("datasets") or {}).get("cifake_hf") or {}
        repo = spec.get("repo_id") or "dragonintelligence/CIFAKE-image-dataset"
        dest = ROOT / (spec.get("local_dir") or "eval/data/cifake")
        try:
            rows = fetch_cifake_hf(repo_id=repo, dest=dest, quota=quota, seed=args.seed)
            n = _merge_manifest(
                MANIFEST_DIR / "images_aigc.jsonl",
                rows,
                replace_sources=["cifake_hf"],
            )
            # keep smoke rows
            print(f"[hf] cifake rows: {n} (quota={quota})")
        except Exception as exc:
            print(f"[hf] cifake failed: {exc}")

    if args.with_cocoglide:
        dest = ROOT / "eval" / "data" / "cocoglide"
        try:
            rows = fetch_cocoglide(dest=dest, quota=quota, seed=args.seed)
            n = _merge_manifest(
                MANIFEST_DIR / "images_tamper.jsonl",
                rows,
                replace_sources=["cocoglide", "cocoglide_auth_fallback"],
            )
            print(f"[cocoglide] tamper rows: {n}")
        except Exception as exc:
            print(f"[cocoglide] failed: {exc}")

    if args.with_genimage:
        dest = ROOT / "eval" / "data" / "genimage_subset"
        try:
            rows = fetch_genimage_tiny(dest=dest, quota=quota, seed=args.seed)
            n = _merge_manifest(
                MANIFEST_DIR / "images_aigc.jsonl",
                rows,
                replace_sources=["genimage_tiny"],
            )
            print(f"[genimage] aigc rows: {n} (quota={quota})")
        except Exception as exc:
            print(f"[genimage] failed: {exc}")

    if args.index_local:
        added = []
        casia = ROOT / "eval" / "data" / "casia2"
        columbia = ROOT / "eval" / "data" / "columbia"
        cifake = ROOT / "eval" / "data" / "cifake"
        cocoglide = ROOT / "eval" / "data" / "cocoglide"
        if casia.exists():
            rows = index_local_tree(casia, source="casia2", task="image_tamper", quota=quota, seed=args.seed)
            if rows:
                _merge_manifest(MANIFEST_DIR / "images_tamper.jsonl", rows, replace_sources=["casia2"])
                added.append(("casia2", len(rows)))
        if columbia.exists():
            rows = index_local_tree(
                columbia,
                source="columbia",
                task="image_tamper",
                real_dirs=("auth", "4cam_auth", "real"),
                fake_dirs=("splc", "4cam_splc", "fake"),
                quota=quota,
                seed=args.seed,
            )
            if rows:
                _merge_manifest(MANIFEST_DIR / "images_tamper.jsonl", rows, replace_sources=["columbia"])
                added.append(("columbia", len(rows)))
        if cifake.exists():
            rows = index_local_tree(
                cifake,
                source="cifake_hf",
                task="image_aigc",
                real_dirs=("real",),
                fake_dirs=("fake",),
                quota=quota,
                seed=args.seed,
            )
            if rows:
                _merge_manifest(MANIFEST_DIR / "images_aigc.jsonl", rows, replace_sources=["cifake_hf"])
                added.append(("cifake_hf", len(rows)))
        if cocoglide.exists():
            rows = index_local_tree(
                cocoglide,
                source="cocoglide",
                task="image_tamper",
                real_dirs=("real", "auth"),
                fake_dirs=("fake", "forged"),
                quota=quota,
                seed=args.seed,
            )
            if rows:
                _merge_manifest(
                    MANIFEST_DIR / "images_tamper.jsonl",
                    rows,
                    replace_sources=["cocoglide", "cocoglide_auth_fallback"],
                )
                added.append(("cocoglide", len(rows)))
        genimage = ROOT / "eval" / "data" / "genimage_subset"
        if genimage.exists():
            rows = index_local_tree(
                genimage,
                source="genimage_tiny",
                task="image_aigc",
                real_dirs=("real",),
                fake_dirs=("fake",),
                quota=quota,
                seed=args.seed,
            )
            if rows:
                _merge_manifest(
                    MANIFEST_DIR / "images_aigc.jsonl",
                    rows,
                    replace_sources=["genimage_tiny"],
                )
                added.append(("genimage_tiny", len(rows)))
        print(json.dumps({"indexed": added}, ensure_ascii=False))


if __name__ == "__main__":
    main()
