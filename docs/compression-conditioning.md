# P1-F · 压缩历史条件算子（compression）

> 落地时间：2026-11-02 · 状态：**质量轴已验证；几何轴 BAS 相位扫描 AUC 0.786 过门并启用；局部 ghost 已接线但与 TruFor 一致性未过关**
> 测试：`tests/test_compression_conditioning.py` + `tests/test_geometry_and_local_ghost.py`

---

## 1. 为什么做这个算子

稳健性扫实验（CASIA2 test，n=1000）给出了明确结论：

| subset | TruFor EER | MVSS EER |
|---|---|---|
| clean | 0.091 | 0.083 |
| jpeg_q70 | 0.239 | 0.165 |
| jpeg_q50 | 0.259 | 0.203 |
| scale_0_5_up | 0.225 | 0.135 |
| crop_edge_90 | 0.179 | 0.099 |

模型没坏，是输入离开了标定分布。正确做法不是继续调模型，而是**测出输入被做了什么，再让融合据此降权**。所以这个算子不是"投票者"，而是**条件算子**（`role="conditioning"`）。

## 2. 它测什么

| 指标 | 方法 | 验证状态 |
|---|---|---|
| `quality_estimate` / `quality_source` | 真实 JPEG 量化表（PIL 读容器），按 IJG 表反查质量 | ✅ 精确：写入 95/70/45 → 读出 95/70/45（±3） |
| 同上（无量化表时） | **JPEG ghost**：按 25…95 逐级重编码，取块级误差曲线的全局最小值 | ✅ PNG 导出件仍可恢复：q90→90、q70→70、q50→50 |
| `double_compression_score` | ghost 曲线上第二个分离的局部极小 | ⚠️ 弱：双压缩（80→50）未稳定检出，仅作诊断 |
| `geometry_score` / `resample_score` | **BAS 相位扫描**（Fan–de Queiroz 块效应 × 8×8 相位） | ✅ F-1：`geometry_axis` n=400，AUC **0.786** ≥ 0.75 → `use_resample_cue: true` |
| 旧 8×8 网格对比度 / Sobel 周期谱 | — | ❌ 未过门（AUC 0.46 / 0.57），仅诊断 |
| `local_inconsistency` + ghost 异常图 | 块级最优质量相对众数的偏离图 | ⚠️ F-3：已产出热力图；与 TruFor mask IoU≈0，**暂不作证据** |

## 3. 融合怎么用它

1. **不投票**：不进 `per_modality`、不进 `weighted_contributions`、不计入 coverage 分母。
2. **打分收缩**：`score ← 0.5 + (score − 0.5) × factor`（只乘权重会在加权平均里约掉）。
3. **权重下调**：`weight = gate × reliability × trust × factor`。
4. **几何轴**：`resample_score ≥ 0.5` 时再乘 `resample_penalty`（0.75）。阈值按标定集 FPR≈3% 选取。

factor 由 `configs/thresholds.yaml: conditioning` 决定。

## 4. F-4 端到端 — 先纠正一个假结论

### 4.1 旧报告 mean factor 0.93 是错的（已查清）

根因：`build_eval_variants` 对 JPEG 类 op 做完 q50 重编码后，又按**源后缀**写成 `.jpg` 并用 `imwrite(..., q=95)` 落盘。容器量化表变成 ~95，融合优先信 container → factor≈1.0；只有源为 `.tif` 的变体写成非 JPEG、走 ghost 才得到 q_est=50 / factor≈0.74。约一半 jpg + 一半 tif → 均值 ≈0.93。

**不是** clean 混入，也不是 `fuse()` 丢掉 `source_path`。

修复：derived **一律写 PNG**（保留像素级 JPEG 历史，不写新容器表）。复查 60/60：`detection_rate=1.0`，`q_est=50`，`factor_mean≈0.73`。

旧文件 `eval/reports/casia2-cond-e2e-jpeg_q50/metrics.json` **作废**；以 `*-v2` 或重建后全量重跑为准。e2e 现在强制打印 conditioning 三件套（检出率 / source 分布 / factor 分布），`alarm_mean_factor_too_high` 会直接非零退出。

### 4.2 判决层 vs 分数层（设计如此，不是失败）

即便 factor 正确：score FPR 下降而 `authentic→manipulated` 两端都可停在 ~2%，因为判决带 + `min_usable` 把越过阈值的真图收成 `inconclusive`。要「更少冤枉好人」应调 **operating point**（`decision_band` / 置信度门槛），不是再堆 cue。

## 5. F-1 几何轴 + 副作用

- 标注集：`eval/data/geometry_axis/{original,scale_0_5,crop_edge_90,screenshot}` 各 100（original = CASIA Au JPEG **字节拷贝**，其余为 PNG/截图 JPEG）。
- 过门方法：`bas_phase_scan` AUC **0.786**，EER 0.29；class mean：original 0.14 / scale 0.33 / crop 0.32 / screenshot 0.71。
- **cue FPR（original 被判重采样）**：@阈值 0.5 → **12%**；@EER 阈值 → 29%。
- 双 cue 相乘：q50（≈0.74）× 几何（0.75）≈0.55；已加 `min_combined_factor: 0.55`，并在 `condition_factor_parts` 记录 quality/resample/product/combined。

## 6. F-3 局部 ghost

- 实现：块级 anomaly map → `*_ghost_anomaly.png/.npy`，可选与 TruFor mask 算 IoU。
- 实测（CASIA2 clean，40+40）：authentic anomaly_area 0.024 > forged 0.013；IoU≈0。
- **结论：接线正确，但 CASIA 拼接的压缩史差异不足以构成正交证据**——保持诊断，不进加权。下一步需要真正的"局部重压缩"语料再评。

## 7. 脚本入口

```bash
python scripts/eval_conditioning_e2e.py --subset jpeg_q50 --source casia2
python scripts/build_geometry_axis.py --per-class 100
python scripts/eval_geometry_axis.py
python scripts/eval_local_ghost.py --limit 80
```

## 8. 仍开放

| # | 项 | 状态 |
|---|---|---|
| F-2 | 二次压缩 | 仍弱，仅展示 |
| F-3+ | 局部 ghost 在真实局部重压缩语料上复测 | 未做 |
| F-4+ | 收紧质量惩罚 / ghost 可信度，使 mean factor 更接近理论 q50 | 可选 |
