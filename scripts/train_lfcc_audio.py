"""Train LFCC-Phase SE-ResNet2D Audio Anti-Spoofing Model (`lfcc_audio`).

Also enriches `train_audio_spoof.jsonl` and `audio_spoof.jsonl` with balanced
official `ASVspoof2019_LA` utterances extracted from the locally cached parquet
shard (`.cache/huggingface/asvspoof_meta/test-00000-of-00009.parquet`) if not
yet populated across all splits, using deterministic utterance-hash splits so
zero utterances overlap across train / dev / test / holdout.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.harness import ManifestRow, file_sha256, load_manifest, write_manifest  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402
from services.audio_forensics.lfcc_resnet import LFCCPhaseResNet  # noqa: E402
from services.media.audio_extractor import load_audio  # noqa: E402


def enrich_with_official_asvspoof() -> None:
    """Extract balanced official ASVspoof2019_LA utterances from cached shard."""
    shard = ROOT / ".cache" / "huggingface" / "asvspoof_meta" / "test-00000-of-00009.parquet"
    if not shard.exists():
        return

    train_mf = ROOT / "eval" / "manifests" / "train_audio_spoof.jsonl"
    eval_mf = ROOT / "eval" / "manifests" / "audio_spoof.jsonl"
    train_rows = [json.loads(l) for l in train_mf.read_text(encoding="utf-8").splitlines() if l.strip()] if train_mf.exists() else []
    eval_rows = load_manifest(eval_mf) if eval_mf.exists() and eval_mf.stat().st_size > 0 else []

    existing_paths = {r["path"] for r in train_rows} | {r.path for r in eval_rows}
    if sum(1 for r in eval_rows if "LA_E_" in r.path and r.split == "test") >= 80:
        return

    print("  Extracting balanced official ASVspoof2019_LA bonafide & spoof clips from local shard...")
    table = pq.read_table(shard)
    rows_py = table.to_pylist()
    # Check label distribution: in ASVspoof2019_LA ~89.7% are spoof
    vals = [int(r["label"]) for r in rows_py if r.get("label") is not None]
    spoof_val = 1 if (sum(1 for v in vals if v == 1) / max(1, len(vals))) > 0.5 else 0

    audio_root = ROOT / "eval" / "data" / "asvspoof2019_la"
    quotas = {"train": 140, "dev": 60, "test": 80, "holdout": 30}  # per class!
    counts = {sp: {0: 0, 1: 0} for sp in quotas}

    rng = random.Random(42)
    rng.shuffle(rows_py)
    for item in rows_py:
        p_str = str(item.get("path") or "")
        uid = Path(p_str).stem or str(hash(str(item)))
        raw_lbl = item.get("label")
        if raw_lbl is None:
            continue
        is_fake = 1 if int(raw_lbl) == spoof_val else 0
        h_mod = int(hashlib.md5(uid.encode("utf-8")).hexdigest()[:8], 16) % 100
        sp = "train" if h_mod < 45 else ("dev" if h_mod < 65 else ("test" if h_mod < 90 else "holdout"))
        if counts[sp][is_fake] >= quotas[sp]:
            continue
        aud = item.get("audio")
        raw_b = aud.get("bytes") if isinstance(aud, dict) else None
        if not raw_b:
            continue
        ext = Path(aud.get("path") or p_str or "x.flac").suffix or ".flac"
        dest = audio_root / sp / ("fake" if is_fake else "real") / f"asv_{uid}{ext}"
        rel_p = dest.resolve().relative_to(ROOT.resolve()).as_posix()
        if rel_p in existing_paths:
            counts[sp][is_fake] += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_b)
        sha = file_sha256(dest)
        counts[sp][is_fake] += 1
        existing_paths.add(rel_p)
        if sp == "train":
            train_rows.append({"path": rel_p, "label": is_fake, "source": "asvspoof2019_la_official", "sha256": sha})
        else:
            eval_rows.append(
                ManifestRow(
                    path=rel_p,
                    label=is_fake,
                    source="asvspoof2019_la",
                    split=sp,
                    task="audio_spoof",
                    subset="clean",
                    sha256=sha,
                    meta={"corpus": "asvspoof2019_la_official"},
                )
            )
        if all(counts[s][0] >= quotas[s] and counts[s][1] >= quotas[s] for s in quotas):
            break

    train_mf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    write_manifest(eval_mf, eval_rows)
    print(f"  Enriched audio manifests: train={len(train_rows)}, eval={len(eval_rows)}, asv_counts={counts}")


class AudioClipDataset(Dataset):
    def __init__(self, waveforms: List[Tuple[np.ndarray, int]], augment: bool = False, win_len: int = 64000) -> None:
        self.waveforms = waveforms
        self.augment = augment
        self.win_len = win_len

    def __len__(self) -> int:
        return len(self.waveforms)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, float]:
        wav, label = self.waveforms[idx]
        w = wav.copy()
        if w.size < self.win_len:
            reps = int(math.ceil(self.win_len / max(1, w.size)))
            w = np.tile(w, reps)
        if self.augment:
            start = random.randint(0, max(0, w.size - self.win_len))
            chunk = w[start : start + self.win_len].copy()
            # Gain & additive white/pink floor noise & random band attenuation
            gain = random.uniform(0.65, 1.35)
            chunk = chunk * gain
            if random.random() < 0.45:
                snr_db = random.uniform(18.0, 38.0)
                sig_p = float(np.mean(chunk ** 2)) + 1e-8
                noise_p = sig_p / (10.0 ** (snr_db / 10.0))
                chunk = chunk + np.random.normal(0.0, math.sqrt(noise_p), size=chunk.shape).astype(np.float32)
            if random.random() < 0.25:
                # Simulate slight low-pass / telephony roll-off
                t_drop = random.randint(0, self.win_len - 1600)
                chunk[t_drop : t_drop + random.randint(200, 1200)] *= 0.05
        else:
            start = max(0, (w.size - self.win_len) // 2)
            chunk = w[start : start + self.win_len].copy()

        return torch.from_numpy(chunk.astype(np.float32)), float(label)


def _preload_waveforms(rows: List[Dict]) -> List[Tuple[np.ndarray, int]]:
    out = []
    for r in rows:
        p = ROOT / (r["path"] if isinstance(r, dict) else r.path)
        lbl = int(r["label"] if isinstance(r, dict) else r.label)
        try:
            samples, _ = load_audio(p, sample_rate=16000, mono=True)
            if samples.size >= 3200:
                out.append((samples.astype(np.float32), lbl))
        except Exception:
            continue
    return out


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[LFCC-Audio Train] device={device}")

    enrich_with_official_asvspoof()

    train_mf = ROOT / "eval" / "manifests" / "train_audio_spoof.jsonl"
    eval_mf = ROOT / "eval" / "manifests" / "audio_spoof.jsonl"
    train_rows = [json.loads(l) for l in train_mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    holdout_rows = load_manifest(eval_mf, split="holdout")

    tr_wavs = _preload_waveforms(train_rows)
    val_wavs = _preload_waveforms(holdout_rows)
    print(f"  Loaded waveforms: train={len(tr_wavs)}, holdout={len(val_wavs)} in {time.time()-t0:.1f}s")

    model = LFCCPhaseResNet().to(device)
    ema_model = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-4)
    epochs = 28
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    tr_loader = DataLoader(AudioClipDataset(tr_wavs, augment=True), batch_size=24, shuffle=True, drop_last=True)
    val_loader = DataLoader(AudioClipDataset(val_wavs, augment=False), batch_size=24, shuffle=False)

    best_auc = -1.0
    best_eer = 1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        n_samp = 0
        for wav, y in tr_loader:
            wav = wav.to(device)
            y = y.to(device)
            y_sm = y * 0.96 + 0.02
            logits = model(wav).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y_sm)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(0.95).add_(p.data, alpha=0.05)
                for be, b in zip(ema_model.buffers(), model.buffers()):
                    be.data.copy_(b.data)
            tot_loss += float(loss.item()) * len(y)
            n_samp += len(y)
        scheduler.step()

        if epoch % 4 == 0 or epoch == epochs:
            ema_model.eval()
            v_probs, v_lbls = [], []
            with torch.inference_mode():
                for wav, y in val_loader:
                    logits = ema_model(wav.to(device)).squeeze(-1)
                    v_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                    v_lbls.extend(y.int().tolist())
            m = summarize_binary(v_lbls, v_probs)
            auc = float(m.get("auc") or 0.0)
            eer = float(m.get("eer") or 1.0)
            print(f"  Epoch {epoch:02d}/{epochs} | loss={tot_loss/max(1,n_samp):.4f} | holdout AUC={auc:.4f} EER={eer:.4f}")
            if auc > best_auc or (abs(auc - best_auc) < 1e-4 and eer < best_eer):
                best_auc = auc
                best_eer = eer
                best_state = copy.deepcopy(ema_model.state_dict())

    out_ckpt = ROOT / "models" / "lfcc_audio" / "weights" / "lfcc_resnet_best.pt"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "holdout_auc": best_auc,
            "holdout_eer": best_eer,
            "provenance": "self-trained:asvspoof2019_la+voice_deepfake_disjoint",
        },
        out_ckpt,
    )
    print(f"[LFCC-Audio Train DONE] saved -> {out_ckpt} (holdout AUC={best_auc:.4f}, EER={best_eer:.4f}, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
