"""Aggregate every stored job result into a detection-effectiveness report.

Pure offline analysis: reads ``data/results/*/result.json`` only, no models,
no network. Use it to answer "does the platform actually separate genuine
from manipulated media?" with numbers instead of impressions.

Usage::

    python scripts/eval_results.py                # full report
    python scripts/eval_results.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results"


def load_jobs() -> list[dict]:
    jobs = []
    for path in sorted(RESULTS.glob("*/result.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        data.setdefault("job_id", path.parent.name)
        jobs.append(data)
    return jobs


def label_of(job: dict) -> str:
    name = (job.get("media") or {}).get("filename") or ""
    low = name.lower()
    if "tampered" in low or "fake" in low or "cnnfake" in low:
        return "manipulated"
    if "aigc" in low or low.endswith(".png"):
        return "aigc"
    if low.startswith("sample_") or low.startswith("test-sample"):
        return "genuine"
    return "unknown"


def auc(pos: list[float], neg: list[float]) -> float:
    """Probability that a random manipulated sample scores higher than genuine."""
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def describe(values: list[float]) -> str:
    if not values:
        return "n=0"
    return (
        f"n={len(values)} mean={st.mean(values):.3f} median={st.median(values):.3f} "
        f"sd={st.pstdev(values):.3f} min={min(values):.3f} max={max(values):.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, help="write the raw summary as JSON")
    args = ap.parse_args()

    jobs = load_jobs()
    if not jobs:
        print("no stored results under data/results")
        return

    print(f"jobs on disk: {len(jobs)}")
    print("status:", dict(Counter(j.get("status") for j in jobs)))
    print("modality:", dict(Counter((j.get("media") or {}).get("modality") for j in jobs)))
    print("filename:", dict(Counter((j.get("media") or {}).get("filename") for j in jobs).most_common(12)))
    print("label:", dict(Counter(label_of(j) for j in jobs)))

    # ---- per-tool backend / failure accounting -----------------------------
    tool_backend: dict[str, Counter] = defaultdict(Counter)
    tool_status: dict[str, Counter] = defaultdict(Counter)
    tool_scores: dict[str, list[float]] = defaultdict(list)
    tool_latency: dict[str, list[float]] = defaultdict(list)
    degraded_warn = Counter()
    for job in jobs:
        for tr in job.get("tool_results") or []:
            name = tr.get("tool", "?")
            tool_backend[name][tr.get("backend", "?")] += 1
            tool_status[name][tr.get("status", "?")] += 1
            if tr.get("status") == "ok":
                tool_scores[name].append(float(tr.get("fake_score") or 0.0))
            if tr.get("latency_ms"):
                tool_latency[name].append(float(tr["latency_ms"]))
            for w in tr.get("warnings") or []:
                if "unavailable" in w.lower() or "fallback" in w.lower() or "heuristic" in w.lower():
                    degraded_warn[(name, w[:80])] += 1

    print("\n== operator backends (what actually ran) ==")
    for name in sorted(tool_backend):
        print(f"  {name:<22} backend={dict(tool_backend[name])} status={dict(tool_status[name])}"
              f" latency_p50={st.median(tool_latency[name]):.0f}ms" if tool_latency[name] else f"  {name}")

    print("\n== silent degradation warnings ==")
    if not degraded_warn:
        print("  none")
    for (tool, msg), count in degraded_warn.most_common(20):
        print(f"  {count:>4}x {tool}: {msg}")

    print("\n== per-operator fake_score distribution ==")
    for name in sorted(tool_scores):
        print(f"  {name:<22} {describe(tool_scores[name])}")

    # ---- separation by label, per modality --------------------------------
    print("\n== authenticity_score by (modality, label) ==")
    buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    for job in jobs:
        fusion = job.get("fusion") or {}
        score = fusion.get("authenticity_score")
        if score is None:
            continue
        mod = (job.get("media") or {}).get("modality") or "?"
        buckets[(mod, label_of(job))].append(float(score))
    for key in sorted(buckets):
        print(f"  {key[0]:<8} {key[1]:<12} {describe(buckets[key])}")

    # ---- image: genuine vs tampered --------------------------------------
    img = [j for j in jobs if (j.get("media") or {}).get("modality") == "image"
           and (j.get("fusion") or {}).get("authenticity_score") is not None]
    genuine = [1 - float(j["fusion"]["authenticity_score"]) for j in img if label_of(j) == "genuine"]
    manip = [1 - float(j["fusion"]["authenticity_score"]) for j in img if label_of(j) == "manipulated"]
    aigc = [1 - float(j["fusion"]["authenticity_score"]) for j in img if label_of(j) == "aigc"]
    print("\n== image fake_score (1 - authenticity) ==")
    for title, vals in (("genuine", genuine), ("manipulated", manip), ("aigc", aigc)):
        print(f"  {title:<12} {describe(vals)}")
    if genuine and manip:
        a = auc(manip, genuine)
        # best achievable accuracy over a threshold sweep
        best = (0.0, 0.5)
        for t in [i / 100 for i in range(5, 100)]:
            acc = (sum(v >= t for v in manip) + sum(v < t for v in genuine)) / (len(manip) + len(genuine))
            if acc > best[0]:
                best = (acc, t)
        print(f"  AUC(manip vs genuine) = {a:.3f}")
        print(f"  best accuracy = {best[0]:.3f} at threshold fake_score >= {best[1]:.2f}")
        print(f"  at shipped threshold 0.5: "
              f"TPR={sum(v >= 0.5 for v in manip)/len(manip):.3f} "
              f"FPR={sum(v >= 0.5 for v in genuine)/len(genuine):.3f}")
        # d-prime style separation
        if len(genuine) > 1 and len(manip) > 1:
            pooled = math.sqrt((st.pvariance(genuine) + st.pvariance(manip)) / 2) or 1e-9
            print(f"  d' = {(st.mean(manip) - st.mean(genuine)) / pooled:.3f}")

    # ---- fusion health ----------------------------------------------------
    print("\n== fusion health ==")
    agreements = [float((j.get("fusion") or {}).get("agreement") or 0) for j in jobs if j.get("fusion")]
    conflicts = [len(j.get("conflicts") or []) for j in jobs if j.get("fusion")]
    dur = [float(j.get("duration_ms") or 0) for j in jobs]
    print(f"  agreement      {describe(agreements)}")
    print(f"  conflicts/job  {describe([float(c) for c in conflicts])}"
          f"  jobs_with_any={sum(1 for c in conflicts if c)}/{len(conflicts)}")
    print(f"  duration_ms    {describe(dur)}")
    risky = [j for j in jobs if (j.get("fusion") or {}).get("risk_level") in ("high", "critical")]
    print(f"  risk=high/critical: {len(risky)}/{len(jobs)}")
    counts = Counter((j.get("fusion") or {}).get("risk_level") for j in jobs if j.get("fusion"))
    print(f"  risk distribution: {dict(counts)}")

    # ---- stability of the same input across repeated runs -----------------
    print("\n== repeatability (same filename, same modality) ==")
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for job in jobs:
        media = job.get("media") or {}
        score = (job.get("fusion") or {}).get("authenticity_score")
        if score is None or not media.get("filename"):
            continue
        groups[(media["filename"], media.get("modality") or "?")].append(float(score))
    for key, vals in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(vals) < 3:
            continue
        spread = max(vals) - min(vals)
        print(f"  {key[0]:<22} {key[1]:<6} runs={len(vals):<4} {describe(vals)}")
        if spread > 0.10:
            print(f"      spread={spread:.3f}  <-- unstable verdict for identical input")

    if args.json:
        summary = {
            "jobs": len(jobs),
            "backends": {k: dict(v) for k, v in tool_backend.items()},
            "scores": {k: {"mean": st.mean(v), "sd": st.pstdev(v), "n": len(v)} for k, v in tool_scores.items()},
            "image": {"genuine": genuine, "manipulated": manip, "aigc": aigc},
        }
        args.json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()