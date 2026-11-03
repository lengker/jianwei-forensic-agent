# 图像通道 operating point（P0-1）

## 对外承诺（2026-11-02，full n_auth=500）

| 子集 | hard_false_accuse | hard_TPR | manip→genuine | inconclusive |
|------|-------------------|----------|---------------|--------------|
| CASIA2 clean | **0.2%**（CI95 [0.01%, 1.11%]） | 86.4% | 3.4% | 8.6% |
| CASIA2 jpeg_q50 | **0.8%**（CI95 [0.22%, 2.04%]） | 31.2% | 24.6% | 29.2% |

选点：`decision_band.image = [0.31, 0.59]`，`decisive_confidence = 0.30`；`aigc` 保持 `[0.35, 0.65]`。

### 承诺怎么写

- **clean ≤1% / 重压缩 ≤2%**（CI 背书）：q50 点估计 0.8%≤1%，但 CP 上界 2.04%，对外用 ≤2%。
- **q50 miss≤2% 不可达**：要压到 ≤2% 需 `band_high≳0.85`，inconclusive 飙到 ≳80%。真漏是分数层问题，不用 band 硬凑；acceptance 只作回归天花板（当前 0.27）。
- **clean miss** 在 FA+inc 绑死后略超 2%（3.4%），acceptance 写成 0.04。

## 三条约束（为什么不能直接拍 band）

1. **样本量**：n_auth=100 时 0 次误判 CP95 上界 ≈3%。验收必须 `n_authentic ≥ 300`。
2. **召回四件套**：hard_TNR / hard_TPR / manip→genuine / inconclusive 必须同表。
3. **模态隔离**：只动 `decision_band.image`；AIGC 独立 band，不做无端连带。

## 字段约定（e2e → 调参）

`scripts/eval_conditioning_e2e.py` → `runs.jsonl`：

```
run_id, tag, path, source, subset, split, label,
authenticity, confidence, coverage, n_usable, n_planned, verdict,
condition_factors_combined, condition_factor_parts, conditions
```

调参只重放 `eval.verdict_metrics.apply_decision`，不重跑 GPU。

## 命令

```bash
python scripts/eval_conditioning_e2e.py --subset clean --source casia2 \
  --out eval/reports/casia2-cond-e2e-clean
python scripts/eval_conditioning_e2e.py --subset jpeg_q50 --source casia2 \
  --expected-quality 50 --out eval/reports/casia2-cond-e2e-jpeg_q50-full

python scripts/tune_operating_point.py --phase band_then_conf --write-acceptance --apply-thresholds \
  --runs eval/reports/casia2-cond-e2e-clean/runs.jsonl \
         eval/reports/casia2-cond-e2e-jpeg_q50-full/runs.jsonl

python scripts/check_acceptance.py \
  --runs eval/reports/casia2-cond-e2e-clean/runs.jsonl \
         eval/reports/casia2-cond-e2e-jpeg_q50-full/runs.jsonl
```

## 几何 cue 工作点

按 **FPR≤8%** 选阈值（不是 max AUC）。当前：`resample_threshold=0.5784`，tpr≈0.36，fpr=0.08；写入 `gates.yaml: geometry_cue`。
