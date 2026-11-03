# 平台现状评估（2026-11-01）

> **更新**：本报告列出的缺陷已在同日修复，改动与复测结果见 [fixes-2026-11-01.md](fixes-2026-11-01.md)。
> 下文保留为修复前的基线，用于对照。

评估对象：本仓库 `jianwei-forensic-agent`（多模态取证智能体平台）。
评估方式：读代码 + 跑测试 + 离线统计 `data/results/` 里 285 个历史任务 + 用真实算子对受控样本做标定实验。
可复现脚本：

```bash
python scripts/eval_results.py        # 汇总 285 个历史任务（后端/分布/可复现性/冲突）
python scripts/eval_calibration.py    # 真实算子 × 受控图片变体（本文件所有标定数字来自这里）
```

---

## 0. 一句话结论

**工程完成度高、胶水层是对的、"AIGC 生成检测"这一路是真的能打；但"篡改/伪造取证"这一路的检测准确度目前没有被证明，而且现场就有几个硬缺陷：PSCC-Net 接线是死的、rPPG 用了错误的帧率、融合把"算子缺失"当成"证据缺失"、真实照片会被判成 medium/high 风险。**

---

## 1. 已经做好的部分（真实有效）

| 项 | 证据 |
|---|---|
| 分层架构 / 适配器契约 | 15 个算子统一 `load_model/predict/normalize_output`，API 层不感知具体仓库 |
| 双后端降级 | 权重缺失自动降级 heuristic 并写入 `warnings`，平台不会因缺权重而不可用 |
| 队列与事件流 | Celery + Redis 镜像状态、WebSocket 增量 + 历史重放，`verify_ws_queue.py` 可验 |
| 测试 | `pytest tests/ -q` → **35 passed**，覆盖上传/算子契约/融合/报告/WS |
| 报告与产物 | JSON/HTML/PDF/QR、mask/heatmap 落盘、证据链可回溯到算子输出 |
| **AIGC 通道** | Effort + NPR 原生权重工作正常：`cnn_real` → 0.000 / 0.000；`cnn_fake` → 1.000 / 1.000；干净分离 |
| 图像主算子 | TruFor 原生可跑：合成场景 0.048 vs 粗糙拼接 0.947 |

这是"能交付"的部分。AIGC 通道是全平台目前唯一有可信区分度的通道。

---

## 2. 检测效果：现有数字与它们的边界

### 2.1 历史任务统计（285 个任务，全部 completed）

```
图像 220 / 视频 36 / 音频 29
图像 fake_score（1-authenticity）
  genuine      (sample_photo.jpg, 171 次)  mean 0.222  sd 0.065
  manipulated  (sample_tampered.jpg, 43 次) mean 0.748  sd 0.037
  AUC = 1.000   d' = 9.98   阈值 0.5 时 TPR 1.000 / FPR 0.023
```

看起来完美，但**这批数据只有 2 个文件**，而且都是 `scripts/make_samples.py` 自己生成的：

- `sample_photo.jpg` = 三条正弦渐变 + σ=3 高斯噪声；
- `sample_tampered.jpg` = 在渐变上贴一块「×0.75 亮度 + σ=8 噪声」的补丁。

对"渐变压平 + 噪声跳变"，任何噪声残差类方法都能 100% 分开。**AUC=1.0 是玩具集上的 1.0，不能外推**；平台目前没有任何真实篡改库（CASIA / Columbia / NIST16 / Defacto）上的评测。

### 2.2 真实照片标定（`scripts/eval_calibration.py`）

用 `apps/web/public/samples/cnn_real.png`（一张真实照片）及其常见"非篡改"后处理：

| 变体 | authenticity | 风险等级 |
|---|---|---|
| 原图（真实照片） | **0.535** | **medium** |
| JPEG q55 重压缩 | **0.351** | **high** |
| 0.5× 缩小再放大 | **0.370** | **high** |
| 亮度 +12% + 8 | 0.552 | medium |
| 锐化 | 0.533 | medium |
| 合成场景（平台自称真实） | 0.769 | low |
| 合成拼接 | 0.195 | critical |
| cnn_fake（AI/伪造样本） | 0.678 | low ← 漏检 |

结论：

1. **一张真实照片进来就是 medium（0.535）**，已经"半可疑"。
2. **只要经过微信/朋友圈级别的重压缩或缩放，真实照片直接变 high**。这是取证场景最不能接受的假阳性：后处理 ≠ 篡改，而平台没有压缩历史/重采样一致性建模，也没有"降质 → 降低置信"的机制。
3. 真正该报的 `cnn_fake` 反而被判 low（走的是 forensics 通道，AIGC 通道才会抓到它——说明通道选择对结果影响极大，但前端默认不给提示）。

---

## 3. 检测层面的硬缺陷（按严重度）

### P0-1 PSCC-Net 原生接线是死的（输出与输入无关）

对 black / white / 纯噪声 / 渐变 / 棋盘格 5 张极端图：

```
psccnet  fake=0.537  loc=0.623  classification_fake=0.490463  peak_prob=0.623144  tampered_area_ratio=1.0
```

**8 个受控变体 + 5 张极端图，输出到小数点后 6 位完全一致**，且 `tampered_area_ratio=1.0`（整幅图都判为篡改）。追到 `_PSCCNet.forward`：`m.backbone(t)` 的第一路特征 `feat0` 是 **mean=0, std=0 的全零张量** —— HRNet 主干对任何输入都输出 0，两个 head 因此只能输出常数。

后果：它给**每一张图**投一个 0.537 的"假"票（权重 1.0、reliability 0.8），系统性拉低所有 authenticity，并制造大量假冲突。`verify_all_backends.py` 这类"加载成功"检查抓不到这个问题，因为权重确实加载成功了。

### P0-2 rPPG 用了容器帧率，而不是采样帧率（BPM 错约 3 倍）

- `FrameSampler` 以 `frame_sample_fps = 8.0` 抽帧（25fps 的片子 step=3 → 实际 8.33 fps）；
- `forensic_agent._load_video` 却把 `payload["fps"] = media.fps`（25）传给算子；
- `estimate_bpm / signal_quality / heart_rate_series` 把 `fps` 当作采样率用于 `rfftfreq(len(sig), 1/fps)`。

于是真正的 1.2 Hz 心搏在假定轴上落在 3.6 Hz，**落在 0.7–3.5 Hz 通带之外** → "没有脉搏" → `fake_score` 被推到 0.7–1.0。

历史数据佐证：36 个视频任务的 `rppg` native 输出 0.701–1.000（均值 0.921），把一段"真实"视频压到 authenticity 0.463（medium）。**对真实视频这是系统性假阳性**，且 rPPG 权重 1.1、模态权重 0.60，足以主导结论。

### P0-3 融合把"算子没跑"当成"没有伪造证据"

两处证据：

1. `job-2e53cdb0bd2f` / `job-7118b6c4dea2`：7 个算子中 6 个返回 `unknown operator`（catalog 导入失败后 `_CATALOG_LOADED=True` 被永久置位，注册表残缺），只剩 deepfakebench=0.215 参与融合 →
   `authenticity=0.785, risk=low, confidence=0.72, agreement=1.00`。
   **"6 个算子没跑"最后呈现为"低风险、高把握、完全一致"。**
2. `fuse()` 的兜底：无可用结果时返回 `authenticity=0.5, risk=medium`；历史上有 4 个任务 4 个算子全 failed，报告仍写"真实性 0.50、风险 medium"，而不是"无法判定"。

取证语义上必须区分 **"测了，没发现"** 和 **"没测"**。当前实现把两者混同，且 `agreement` 在只有 1 个算子时仍取值 1.0。

### P1-1 算子分数没有标定，reliability 是硬编码常数

- `psccnet` reliability 恒 0.8、`mvssnet` 恒 0.8、`spectrogram` 恒 0.35、`wavelet` 恒 0.7、`noise` 恒 0.4；
- TruFor 的 heuristic 回退反而拿到 reliability **0.955**（噪声残差"均值"），高于多数原生模型 → 降级路径会比原生路径更有话语权；
- 融合权重 `weight × reliability`，因此这些常数直接决定结论，而它们和"这条证据有多可信"没有关系。

### P1-2 启发式算子的分数分布是退化/二值的

| 算子 | 现象 |
|---|---|
| `fft` | 在平台自己的"真实"样本上恒为 0.580 > 自身阈值 0.55（**必投假票**），拼接 0.785，真实照片 0.397 —— 分数区间与真伪不单调；"top-16 分块均值"是极值统计，天然偏高 |
| `wavelet` | 输出几乎只有 0 / 1（z>3 才触发），真实照片变体全部 0.000、纯噪声也 0.000 |
| `noise` | 稳健 z 分数没有上界：渐变图上 `max_zscore=55944` → fake=1.000 |
| `spectrogram` | 29 次全部恰好 0.500（宽度为 0），等于一个不投票的算子 |
| `optical_flow` / `temporal_consistency` | 34 次输出恒定 0.145 / 0.319 |

这些算子目前是"装饰性"的：不提供信息，但参与加权、参与冲突判定（`agreement` 中位数只有 0.42，`conflicts/job` 平均 4.8，258/285 个任务都有冲突）。

### P1-3 定位分数的重复计数

`_effective_fake()` 对 trufor/mvssnet/psccnet 取 `max(fake_score, 0.9 × localization_score)`，再加 `spatial_peak ≥ 0.7 → combined_fake = max(combined_fake, peak×0.85)` 的地板。
真实照片上 TruFor 给出 `loc=0.777 → 有效票 0.699`，于是"分类头说 0.664"被放大成"定位头说 0.699"，并且这一路最大值可以单独把全局结论按住。定位图与分类分数高度相关，等于同一份证据投了两票。

### P1-4 模型 OOD 行为未受控

- TruFor 对 256×256 真实照片给 0.664、q55 重压缩给 0.764（它是 512+ 训练、且对重压缩敏感），平台没有任何分辨率/压缩质量前置检查；
- MVSSNet 对纯平滑渐变给 **0.999**；
- Effort/NPR（AIGC）在低分辨率下反而稳，说明不是"模型都这样"，而是 forensics 通道缺前置条件判断。

### P2 工程与运维缺口

| 项 | 现状 |
|---|---|
| 算子超时 | `models.yaml` 里每个算子都有 `timeout_sec`，但**全代码没有任何地方使用它**；`run_operators` 用 `ThreadPoolExecutor` 无超时、无取消。历史最长任务 151 s，异常时会挂死 |
| 注册表毒化 | `_ensure_catalog()` 导入失败也会把 `_CATALOG_LOADED=True` 置位（`registry.py:66-77`），之后该进程永久缺算子 |
| 二次核对的配置错误 | `agent_policy.yaml` 的 `secondary_validation.cross_check.video` 含 `mvssnet`、`psccnet`（只吃单张图）→ 必然 `ValueError: requires 'image'`，历史上有 10 次这类失败 |
| 数据保留 | `retention_days: 7` 配置存在但无人执行；`data/` 已累积 285 个任务目录 |
| 访问安全 | `API_KEY` 未设置时全部接口开放（含 `DELETE /analysis/{id}`），`cors_origins: ["*"]`，`host: 0.0.0.0`。取证数据默认裸奔 |
| 日志噪音 | Effort 加载时把 ~400 行权重键名比对打到 stdout；`api.log` 里 `/analysis/{id}` 轮询把访问日志刷满 |
| 错误可见性 | `failed`/`unavailable` 在 UI 上只是"本次未启用"，不阻断结论；`risk_level` 没有 "inconclusive" 这一档 |

---

## 4. 建议的修复顺序

1. **PSCC-Net**：修 `_PSCCNet.forward` 的 `seg_head(features)[0]` 取法与 `_pscc_loader` 的 `strict=False`，加回归测试"黑图 / 棋盘 / 真实照片三者的 `fake_score` 必须不同"；修好前把 `enabled: false`。
2. **rPPG 时间基**：`payload["fps"]` 改为**实际采样率**（`len(frames)/duration` 或 `frame_times` 差分），并加断言 `abs(payload.fps - 采样率) < 0.5`；同时把"无脉搏 → 伪造"改成"无脉搏 → 不可判定"，除非 SNR 与周期性同时达标。
3. **融合语义**：引入 `inconclusive` 结论；`coverage = 实际可用算子/计划算子` 进入置信度；`n<2` 时 `agreement = None`；必需算子失败直接降级为"无法判定"而不是 medium。
4. **标定**：用真实库（CASIA2/Columbia/NIST16 + FF++/Celeb-DF + ASVspoof）建 dev/test，按算子做 Platt/isotonic 校准，报告 FPR@重压缩/缩放、EER，而不是只报一个 AIGC 玩具对的 AUC。
5. **清理装饰算子**：`wavelet`/`noise`/`spectrogram`/`optical_flow`/`temporal_consistency` 在没有区分度前不要进入融合加权（或权重置 0、仅作展示）。
6. **工程**：执行 `timeout_sec`；`_ensure_catalog` 失败要抛错并允许重试；修 `cross_check.video`；接上 `retention_days`；`API_KEY` 未配置时拒绝 `DELETE` 并只监听 127.0.0.1。

---

## 5. 复现命令

```bash
# 历史任务统计（本文件第 2.1 节）
python scripts/eval_results.py

# 真实算子 × 受控变体（第 2.2、3 节）
python scripts/eval_calibration.py --json .cache/calibration.json

# 单元测试
python -m pytest tests/ -q      # 35 passed
```