# 后续完善清单（交接给下一位执行者）

> 生成时间：2026-11-02 · 基线：本仓库当前 HEAD 状态（48 个测试全绿，前后端可运行）
> 配套文档：[evaluation-2026-11-01.md](evaluation-2026-11-01.md)（修复前基线）、[fixes-2026-11-01.md](fixes-2026-11-01.md)（本轮修复）

---

## 0. 先读这一段：交接约束

### 0.1 这个系统现在是什么

一个多模态数字取证平台：上传图像/视频/音频 → 15 个算子（TruFor、MVSS-Net、PSCC-Net、DeepfakeBench、Effort、NPR、rPPG、pyVHR、AASIST + 6 个自研信号算子）并行取证 → 证据融合 → 结构化证据链 + JSON/HTML/PDF 报告 + 实时 WebSocket 事件。FastAPI + Celery/Redis + Next.js。

### 0.2 绝对不要破坏的五条语义（已写进 `tests/test_verdict_semantics.py`）

1. **"没测" ≠ "没发现"**：算子失败/超时/未注册一律不进融合，而是计入 `coverage` 与 `missing_tools`；覆盖度不足时结论必须是 `inconclusive`。
2. **少于 2 个可用算子时 `agreement = None`**，不得伪造 1.00。
3. **定位分数不是第二张票**：单算子得分 = `0.8·fake + 0.2·loc`，不得回到 `max(fake, 0.9·loc)`。
4. **降级路径必须降权**：`trust(heuristic)=0.55`，且适配器层再乘 0.6。
5. **无法判定时不得输出风险等级**：`risk_level="inconclusive"`，绝不能落回 `medium`。

### 0.3 每轮提交前必须跑的验证

```bash
python -m pytest tests/ -q                       # 必须全绿（当前 48）
python scripts/eval_results.py                   # 历史任务统计（不加载模型）
python scripts/eval_calibration.py               # 真实照片 × 后处理变体（需要 GPU/权重）
cd apps/web && npx tsc --noEmit && npm run build  # 前端类型检查 + 生产构建
```

### 0.4 工作方式建议

- 一次只动一个里程碑；每个 PR 附"改前/改后"的数字（用 `scripts/eval_calibration.py` 或新的评测 harness 产出），不要只写"优化了"。
- 改动算子行为时，同步更新 `configs/thresholds.yaml`（`tool_thresholds`、`trust`）并补一条回归测试。
- 涉及 vendored 上游代码（`models/`）的修改要单独 commit 并在 `README` 的"上游兼容性补丁"表里登记。

### 0.5 算子准入与评测纪律（2026-11-02 起强制）

1. **准入 gate**：`configs/gates.yaml`；规则 `EER > 0.35` 或 `uniq_ratio < 0.20` → `weight=0`（仅展示，不进融合、不稀释 coverage）。提交前跑 `python scripts/eval_suite.py --check-gates`。
2. **先 gate 后校准**：EER>0.35 的算子不得写入 `calibrated: true`；校准表必须带 `eer_at_fit` / `uniq_at_fit`。
3. **baseline 指纹**：`eval/baseline.json` 必须含 `operator_set` + `manifest_sha256` + `git_rev`；`local_smoke` 只做 plumbing，永不进质量结论。
4. **禁止 AUC 单指标验收**：报告固定 **AUC + EER + FPR@5% + uniq_ratio** 四件套（wavelet/noise 曾出现 AUC=1.0 / EER≈0.5 的假象）。
5. **图像通道真相**（CASIA2 clean test n=1000）：TruFor/MVSS/PSCC 过门；fft/wavelet/noise 归零（对合成样本过拟合）。

---

## 1. 现状快照

| 维度 | 状态 |
|---|---|
| 测试 | 48 passed（含判定语义 13 条） |
| 算子 | 15 个注册；其中 TruFor / MVSS-Net / PSCC-Net / DeepfakeBench / Effort / NPR / rPPG / pyVHR / AASIST 走原生权重 |
| AIGC 通道 | Effort + NPR，真实 0.000 / AI 生成 1.000，干净的分离 |
| 篡改通道 | 合成拼接 0.391（manipulated），合成真实 0.959（genuine）；真实小图 → inconclusive |
| 评测数据 | **只有 4 个合成样本 + 2 张真实照片**（`scripts/make_samples.py`、`apps/web/public/samples/`） |
| 前端 | 深色取证控制台，KPI 带 / 判定轨 / 覆盖度 / 算子矩阵 / 证据链 / 原图-热力图并排 |
| 缺口 | 无任务历史、无 CI、无真实库评测、无校准曲线、依赖未锁版本 |

---

## 2. 里程碑路线（建议按序）

```
M1 评测与校准 ──► M2 模型质量 ──► M3 证据可审计 ──► M4 工程化 ──► M5 前端产品化 ──► M6 交付合规
      │                 │
      └── 没有 M1，M2 的所有改动都无法证明是改进
```

---

## 3. 任务清单

## M1 · 评测与校准（最高优先级，其他一切都依赖它）

### M1-1 建立真实评测集与数据契约 ｜ P0

**现状**：`data/samples/` 只有 4 个合成件；`apps/web/public/samples/` 有 2 张真实照片和 2 张 CIFAKE 样本。所有"效果"数字都建立在这上面，不能外推。

**目标**：一个可版本化、可复现、带来源与许可的评测集，覆盖四类任务。

**做法**
1. 建目录：

```
eval/
  datasets.yaml          # 每个数据集：名称/任务/本地路径/类别/许可/引用
  manifests/
    images_tamper.jsonl  # {"path":..,"label":0|1,"mask":..,"source":"casia2","split":"test"}
    images_aigc.jsonl
    video_deepfake.jsonl
    audio_spoof.jsonl
  derived/               # 后处理变体（脚本生成，不手放）
```

2. 建议数据集（许可自行确认，**图像级篡改优先**）：
   - 图像拼接/复制移动/移除：CASIA v2、Columbia、NIST16、Defacto、Fantastic Reality；
   - 图像 AIGC：GenImage（已有 CIFAKE 样本可作冒烟）、AIGIBench；
   - 视频深伪：FaceForensics++（需签协议）、Celeb-DF v2、DFDC preview；
   - 音频伪造：ASVspoof 2019 LA、WaveFake。
3. 每类至少 **dev 200 / test 200**（正负各半），并保留 **20% 作为 holdout 永不调参**。
4. 用 `scripts/build_eval_variants.py` 从 test 集派生鲁棒性子集：JPEG q90/70/50、缩放 0.75/0.5、放大回原尺寸、截图裁边 90%、轻度锐化、轻度高斯模糊。**这部分是"真实世界假阳性"的主要来源，必须独立报告。**

**验收**
- `eval/manifests/*.jsonl` 每行可被 `services/media/media_inspector.read_metadata` 读取；
- `python scripts/build_eval_variants.py --check` 能校验每个路径存在、标签合法、无重复 sha256；
- 数据集不入 git（写进 `.gitignore`），只入 manifest 与下载脚本 `scripts/fetch_eval_data.py`。

**坑**
- 不要把 dev 与 test 的同一张图的不同变体跨集混用（会高估指标）；
- NIST16 的 mask 是稀疏标注，算 IoU 前要先按官方协议处理；
- 视频深伪数据集帧率/编码各异，评测前统一走 `services/media/frame_sampler.py`，否则算子行为不可比。

---

### M1-2 评测 harness：逐算子 + 端到端，输出可对比的表 ｜ P0

**现状**：`scripts/eval_results.py`（历史任务统计）、`scripts/eval_calibration.py`（受控变体）都是临时脚本，没有统一指标。

**目标**：一条命令产出 `eval/reports/<date>/metrics.json` + `summary.md`，含每个算子的 AUC / AP / EER / FPR@TPR95、端到端判定混淆矩阵、鲁棒性分表、耗时分布。

**做法**
1. 新建 `eval/harness.py`：
   - `run_operator(tool, manifest) -> DataFrame(score, label, subset)`——直接调 `services.core.registry.get_adapter`，**不要**走 API；
   - `metrics(df)` 用 sklearn（加进 requirements）：`roc_auc_score`、`average_precision_score`、EER 用 `scipy` 插值算；
   - 端到端：对每个样本跑 `ForensicAgent`（可 `--limit`），收集 `fusion.verdict / authenticity_score / coverage`；
   - 输出按 `(operator, subset)` 分组的表。
2. 新建 `scripts/eval_suite.py`：`--quick`（每类 40 个）/ `--full`，`--ops trufor,psccnet`，`--out eval/reports/xxxx`。
3. 把结果落成 markdown 表 + `metrics.json`，并写 `eval/baseline.json`（当前基线），供 M1-4 做门禁。
4. 复用现有 `scripts/eval_calibration.py` 的变体生成逻辑，别重写。

**验收**
- `python scripts/eval_suite.py --quick` 在 20 分钟内跑完并写出报告；
- 报告里每个数字都能追溯到 manifest 的具体文件；
- 同一份代码跑两次，AUC 差异 < 0.005（否则先修确定性，见 M3-2）。

**坑**
- PSCC/TruFor 在 GPU 上批量跑要注意显存：harness 里串行、每个算子独立进程更稳；
- EER 在小样本上不稳定，报告里要带置信区间（bootstrap 1000 次）。

---

### M1-3 逐算子概率校准（Platt / isotonic）｜ P0

**现状**：`effective_fake` 直接使用模型原始输出；`trust(0.55)`、`LOCALISATION_SHARE(0.2)`、`decision_band(0.4/0.6)`、`tool_thresholds` 全是经验值。

**目标**：把"模型输出"变成"概率"，并把融合权重从拍脑袋变成可解释。

**做法**
1. 用 M1-2 的 dev 集，对每个算子拟合 `calibrator: sigmoid(a·logit+b)`（PSCC/TruFor 用 Platt）或 `IsotonicRegression`（样本量 > 500 时）；
2. 落盘 `configs/calibration.yaml`：

```yaml
version: 2026-11-15
fitted_on: eval/manifests/images_tamper.jsonl#dev
tools:
  trufor:   {method: platt, a: 1.34, b: -0.21, n: 412, auc: 0.91}
  psccnet:  {method: isotonic, file: configs/iso_psccnet.json, n: 412}
  deepfakebench: {method: platt, a: 0.87, b: 0.05, n: 380}
```

3. `evidence_fusion.effective_fake()` 里先查校准表再混合定位；无校准条目时**保持 identity 并在 `warnings` 里标注**（不要静默）。
4. 每个算子的 `tool_threshold` 改为"在 dev 上 FPR=5% 的分位点"，写回 `configs/thresholds.yaml` 并注明来源与日期。
5. 校准表要带 `fitted_on` + `n` + `auc`，防止拿旧校准套新权重。

**验收**
- 校准后每个算子的 reliability diagram（可在 harness 里出图）接近对角线；
- 端到端在 dev 上 FPR ≤ 10%、TPR ≥ 80%（图像篡改任务，合成+真实混合集）；
- 回归测试：给固定输入，`effective_fake` 输出与基线误差 < 1e-3。

**坑**
- 校准必须**按数据集族分别拟合**（CASIA 与 Defacto 的分布差异很大），否则一个族校准会毁掉另一个族；
- 不要在 test 上拟合；不要把 holdout 用于任何调参。

---

### M1-4 CI 门禁 ｜ P0

**现状**：仓库没有 `.github/`，没有流水线，全靠手动跑测试。

**做法**
1. `.github/workflows/ci.yml`：Python 3.10 + CPU-only（GPU 任务另开 self-hosted job），跑 `pytest -q`、`ruff`/`black --check`、`cd apps/web && npx tsc --noEmit && npm run build`。
2. `.github/workflows/eval.yml`（nightly + 手动）：`python scripts/eval_suite.py --quick`，与 `eval/baseline.json` 比：
   - 任一算子 AUC 下降 > 0.02 → fail；
   - 端到端 FPR（真实照片族）上升 > 3pp → fail；
   - 覆盖率或 `inconclusive` 比例异常波动 → warn。
3. 把 `metrics.json` 作为 artifact 上传，PR 里贴摘要表。

**验收**：故意把一个算子改成常数输出，CI 能在 eval job 里失败。

**坑**：CPU runner 跑不动 TruFor/Effort，需要 `--ops` 子集 + 单独的 GPU runner，否则 CI 时间会爆。

---

## M2 · 模型与算子质量

### M2-1 TruFor：分辨率与重压缩鲁棒性 ｜ P0

**现状**：`services/image_forensics/trufor_adapter.py` 已加"分辨率适配度"（短边 < 384px 折算 reliability），但在 256px 真实照片上仍给 0.66 fake —— 模型 OOD，靠降权兜底。

**做法**
1. 复现上游预处理：确认输入归一化/尺寸（TruFor 官方 `test.py` 默认不缩放，按 512 的倍数 pad），当前实现是否直接喂原图；
2. 内部统一 resize 到短边 512（保持长宽比，pad 到 32 的倍数），再看分数是否回落 —— 这一步通常能消掉大部分低分辨率假阳性；
3. 若仍偏高：在 `payload` 里加 `jpeg_quality_estimate`（可用 `services/image_forensics/noise_analyzer` 的残差统计粗估），把重压缩强烈的样本单独标注为"压缩历史复杂"，让融合层降低该算子权重；
4. 输出增加 `metrics.resize_policy`，便于审计。

**验收**：`eval/derived/images_tamper` 的 jpeg70 / down_up_0.5 子集上，FPR 从当前值降到 ≤ 15%，且 spliced 子集 TPR 不下降超过 2pp。

**坑**：TruFor 的 Noiseprint++ 分支对 resize 敏感，resize 后再算 noiseprint 会失真；如果上游是"原图算 noiseprint + resize 后算分割"，必须分开处理，不要整图 resize 一遍了事。

---

### M2-2 PSCC-Net：定位头几乎无空间结构 ｜ P1

**现状**：修好 `module.` 前缀后分类头正常（上游样本 authentic 0.18 / forged 0.91），但**定位图几乎是平的**（std ≈ 1e-4，`tampered_area_ratio` 恒为 1.0），已在适配器里降级为"只采信分类"。

**做法**
1. 核对 `_PSCCNet.forward` 与上游 `test.py` 的一致性：上游也是 `SegNet(feat)[0]`，但上游输入是**原始尺寸**且 `args.crop_size=[256,256]`，head 内部会把 4 个尺度 resize 到 256；
2. 试两条路：(a) 强制输入 256×256 再算 mask，最后 resize 回原尺寸看是否出现结构；(b) 用 `mask4 → mask3 → mask2 → mask1` 的 progressive 结果按上游 `train.py` 的监督方式融合（注意 mask 是 sigmoid 后的概率，不能直接加权 logits）；
3. 若定位仍不可用：`configs/models.yaml` 里 `psccnet.enabled: false` 并在 README 明确"分类可用、定位不可用"，避免误导使用者把平图当"整图篡改"。

**验收**：上游 `models/psccnet/sample/splice1.png` 的 mask 上，`(mask>0.5).mean()` 落在 0.02–0.35（局部），且与 `authentic1.png` 有显著差异（KS 检验 p<0.01）。

**坑**：PSCC 的 `crop_size` 语义是"head 内部工作分辨率"，不是"必须喂 256"；直接喂 256 会让小目标的定位能力归零。

---

### M2-3 DeepfakeBench：帧聚合与人脸裁剪策略 ｜ P1

**现状**：`services/video_forensics/deepfakebench_adapter.py` 对同一段合成视频稳定输出 0.215；不同帧的分布行为未评估。rPPG 与它在同一视频上给出 0.78 vs 0.215 的相反结论。

**做法**
1. 明确三件事并写进 adapter docstring：采样帧数（`frame_budget`）、聚合方式（当前是均值？改 top-k 均值更贴近视频级判定）、是否用人脸裁剪（Xception 训练在 FF++ 的 face crop 上，喂整帧会掉点）；
2. 用 `services/face/detector.py` 的结果裁人脸，人物占画面比例 < 10% 时退化为整帧并打 warning；
3. 在 Celeb-DF 上对比"均值 / top-3 均值 / 最大值"三种聚合的 AUC，选最优写进 config（`options.aggregation`）。

**验收**：Celeb-DF dev 上 AUC 相比当前实现提升 ≥ 3pp；同一视频重复跑 3 次结果完全一致。

**坑**：top-k 聚合会让"只有 2 帧异常"的长视频被判伪造，需配合"异常帧占比"一起报告。

---

### M2-4 rPPG：门控与质量判定 ｜ P1

**现状**：采样率已修（8.33fps），但 `_fake_score_from_quality` 把"信号质量低"直接映射为"伪造"，而低质量可能来自压缩、遮挡、低分辨率、运动。

**做法**
1. 拆成两级门控：
   - **可测性**（fps ≥ 15、人脸面积 ≥ 5%、时长 ≥ 5s、SNR ≥ 阈值）不满足 → `status="inconclusive"`，不投票；
   - **可测且质量高** → 才让"无脉搏"进入伪造证据，并给出 `bpm / snr_db / quality_score` 三项；
2. 采样率断言：`abs(payload["fps"] - 实际采样率) > 0.5` 直接 `inconclusive`（防止再次出现时间基错配）；
3. 阈值从 `configs/thresholds.yaml: rppg` 读，不要硬编码；
4. 用真实人脸视频（含压缩版本）做 FPR 测试，目标：真实视频的假阳性 < 10%。

**验收**：真实人脸视频（UBFC/PURE 的样本）→ 多数为 `genuine` 或 `inconclusive`，不能出现大面积"伪造"。

**坑**：8.33fps 对 rPPG 偏低（心率 1–2Hz 尚可，但 SNR 差）；若要严肃做，把 `frame_sample_fps` 提到 15–30（代价是推理成本），或在 rPPG 路径单独按 30fps 抽帧（推荐：**rPPG 单独解码**，不共用视觉帧）。

---

### M2-5 音频算子 ｜ P2

**现状**：AASIST 原生可用（真实语音 0.00）；`spectrogram` 修好后是连续值但仍很粗糙（跳变占比 + 高频平坦度）。

**做法**：AASIST 输入需 4s / 16kHz、按 utterance 切窗聚合（当前如何聚合未验证）；`spectrogram` 增加"两次压缩检测"（谱隙周期性）作为更硬的线索；两者在 ASVspoof 2019 LA 上出 EER。

**验收**：ASVspoof LA dev 上 AASIST EER ≤ 5%（上游水平）。

---

### M2-6 装饰性算子的处置 ｜ P2

**现状**：`optical_flow`（0.145 恒定）、`temporal_consistency`（0.319 恒定）、`wavelet`（近二值）在单样本上无区分度。

**做法**：三选一 —— ①重新设计打分（optical flow 用"面部区域流场残差"而非全局比例；temporal 用"帧间差异的稳健 z"）；②降级为 feature-only（`weight: 0`，只展示不参与融合）；③删掉并从 `agent_policy` 移除。**不要**让它们继续以低权重参与加权而不做验证。

**验收**：在 ≥3 个不同视频上输出方差 > 0.01；或已明确标记 weight=0。

---

## M3 · 证据可审计性（取证的立身之本）

### M3-1 证据清单与完整性 ｜ P0

**现状**：`ForensicResult.artifacts` 是 uri 字典；没有逐文件哈希，没有 manifest，没有签名。

**做法**
1. 每次任务产出 `data/artifacts/<job>/manifest.json`：
   ```json
   {"job_id":..,"input":{"sha256":..,"size":..},"artifacts":[{"path":..,"sha256":..,"bytes":..}],
    "operator_versions":{"trufor":"weights sha256","code_commit":"git rev"},
    "started_at":..,"finished_at":..,"pipeline_version":"fusion-v2"}
   ```
2. `DELETE /analysis/{id}` 改为软删 + 审计记录（谁删的、何时）。
3. 可选：Ed25519 签名 manifest（`cryptography` 已在环境里？否则用 `hashlib`+HMAC 起步）。

**验收**：`python scripts/verify_manifest.py <job>` 能重算所有哈希并报告不一致项。

---

### M3-2 确定性（同输入同结论）｜ P0

**现状**：未验证。torch 非确定算子、帧采样、线程并发顺序都可能让同一文件两次结果不同。

**做法**：`torch.use_deterministic_algorithms(True)`（或至少固定 seed + `cudnn.benchmark=False`）；`FrameSampler` 用固定步长（已是）；算子顺序固定；把"两次跑同一文件结果一致"写成测试（对 3 个样本各跑 2 次，`verdict` 与 `authenticity_score` 差值 < 1e-4）。

**坑**：部分 CUDA kernel 不支持确定性，会抛错；用 `warn_only=True` 并记录哪些算子非确定。

---

### M3-3 报告与结论表述 ｜ P1

**现状**：JSON/HTML/PDF 都能出（已修 `inconclusive` 与 `agreement=None`）；PDF 用 STSong-Light CID 字体（中文可用，但未做像素级验证）；报告缺少"局限"章节与证据缺口表。

**做法**：报告加三块 —— ①判定 + 覆盖度 + 缺口；②"本结论不能证明什么"（模型边界、已知偏差、数据集外推限制）；③附录：每个算子的原始分数、后端、耗时、权重、哈希。PDF 用 `office-render` 之类工具渲染成图做目视回归（本仓库已有 `scripts/verify_3d.py` 可参考）。

**验收**：一份 PDF 能被非技术人员读懂"为什么无法判定"。

---

### M3-4 审计与合规日志 ｜ P2

`retention` 已实现（启动时清理），但缺"谁在何时上传/查看/导出"的 append-only 日志；多用户场景需要。放到 M4 之后再做。

---

## M4 · 工程化

| 编号 | 任务 | 现状 / 做法 | 验收 |
|---|---|---|---|
| M4-1 | 队列一致性 | inline（`job_runner._job_state`）与 Celery（Redis mirror）两条路径行为不同；统一为"状态只写 Redis"，并补"任务丢失检测"（pending 超过 N 分钟 → failed） | 两种模式跑同一上传脚本，`/status` 行为一致 |
| M4-2 | GPU 显存治理 | 15 个算子全加载约需 8–12GB；当前无 LRU、无并发信号量。做法：`registry` 加"按需加载 + 最久未用卸载"、`asyncio.Semaphore` 控制并发推理、OOM 时自动重试到 CPU | 连续 20 个混合任务不 OOM；显存峰值 < 卡容量 80% |
| M4-3 | 结果缓存 | 同 sha256 直接复用结果（取证语义允许：输入相同则证据相同），加 `?force=true` 重跑 | 二次上传同文件 < 1s 返回 |
| M4-4 | 可观测性 | 加 Prometheus 指标（任务数、各算子耗时/失败率、队列深度）+ 结构化 trace（job_id 贯穿）；慢算子告警 | `/metrics` 可被抓取；一个任务能在日志里按 job_id 串起来 |
| M4-5 | 限流与配额 | 上传速率、并发任务数、单 IP 配额；`slowapi` 或中间件实现 | 超过配额返回 429 |
| M4-6 | 上传校验 | 现在是后缀白名单 + 大小上限；补 magic-byte 校验（`python-magic` 或 `PIL`/`ffprobe` 复检）、文件名净化、zip 解压保护 | 改后缀的 exe 被拒；畸形文件不崩服务 |
| M4-7 | 依赖锁定 | `requirements.txt` 全是 `>=`；改 `uv lock` / `pip-compile` 出 `requirements.lock.txt`，并记录 torch/cuda 矩阵 | 新机器 `pip install -r requirements.lock.txt` 一次成功 |
| M4-8 | 权重完整性 | `models/` 约 24GB，无 sha256 清单；`fetch_upstream_models.py` 下载后校验 | `scripts/verify_weights.py` 全绿 |
| M4-9 | 日志卫生 | 根目录散落 `api*.log`、`celery*.log`、`wsdbg*.log`；统一到 `.runtime/logs/` 并轮转 | 仓库根目录只剩配置与文档 |

---

## M5 · 前端产品化

### M5-1 任务历史与列表 API ｜ P0

**现状**：`apps/api/routes/analysis.py` 只有单条查询；前端只能看到"当前这一次"。`data/results/` 里已有 285 个历史任务却没有入口。

**做法**
1. 后端加 `GET /analysis?limit=&offset=&modality=&verdict=&q=`（读 `data/results/*/result.json`，先用文件系统实现，量大了再上 SQLite）；
2. 前端加左侧任务列表（时间、文件名、判定色点、覆盖度），点击加载历史结果；
3. 判定色点规则：`genuine` 绿 / `manipulated` 红 / `inconclusive` 紫。

**验收**：刷新页面后仍能打开昨天的任务；列表 1000 条时首屏 < 500ms。

---

### M5-2 报告预览 ｜ P1

把 `/report/{id}/html` 内嵌为"报告"标签页（iframe 或直接复用渲染逻辑），提供"下载 PDF / 复制 JSON"。

### M5-3 批量与队列视图 ｜ P1

多文件拖入 → 队列面板 → 批量判定表；配合 M4-1 的队列状态。

### M5-4 模型详情 ｜ P2

点击算子名打开抽屉：权重来源、许可、校准表版本、dev 集指标（AUC/EER）、当前 trust。数据来自 `/health.models` + `configs/calibration.yaml`。

### M5-5 可用性与国际化 ｜ P2

键盘可达、`aria-live` 播报判定结果、对比度 ≥ 4.5:1、深浅色切换、中英双语（i18n 字典，已有 `toolLabels` 可复用）。

### M5-6 前端体积 ｜ P2

ECharts 全量引入（首屏 445kB）；改按需（`echarts/core` + 仅 gauge/radar/line）+ 动态 import 图表，目标 < 250kB。

---

## M6 · 交付与合规

1. **Docker**：`infra/docker-compose.yml` 从未验证过；跑一遍 `docker compose up --build`，修 healthcheck、GPU profile、卷挂载（models 只读挂载）；补 `.dockerignore`。
2. **模型许可**：TruFor（非商用？需核对）、DeepfakeBench（MIT）、AASIST（MIT）、rPPG-Toolbox（MIT）、Effort（需核对）、InsightFace（非商用需替换为 MediaPipe/RetinaFace 或购买）。在 `docs/model-cards.md` 写清"每个模型的许可 + 商用限制 + 训练数据"。
3. **法律声明**：README 已有"自动化分流建议"段落，需扩成独立 `docs/legal-scope.md`：能做/不能做、不得作为唯一证据、数据留存策略。
4. **API 契约**：把 `/docs` 的 OpenAPI JSON 落盘 `docs/openapi.json` 并在 CI 里做 schema diff，避免前端悄悄 break。
5. **版本与迁移**：`ForensicResult` 加 `schema_version`，旧结果可读；`result.json` 结构变更要写迁移脚本。

---

## 4. 已知残留缺陷清单（可直接开工）

| # | 缺陷 | 位置 | 影响 | 建议 |
|---|---|---|---|---|
| 1 | `risk_phrase` 缺 `inconclusive` | `services/core/tool_labels.py` | 其他调用点会回退原始英文 | 补一条 + 单测 |
| 2 | matplotlib 首导入线程冲突 → rPPG 图不生成 | `services/physiological/rppg_visualizer.py:25,76` | 前端少了 BPM 波形产物 | 在模块顶部 `matplotlib.use("Agg")` + 全局锁，或改用 numpy 画图 |
| 3 | 失败算子在表格显示 `0% / 0%` | `apps/web/app/page.tsx` 算子表 | 读者会误以为"分数为 0" | `status !== 'ok'` 时显示 `—` |
| 4 | 无任务历史 API | `apps/api/routes/analysis.py` | 见 M5-1 | 见 M5-1 |
| 5 | retention 只在 API 启动时跑 | `services/storage/retention.py` | 长期运行不清理 | 加到 Celery beat 或 APScheduler |
| 6 | `inline` 与 `celery` 状态不同源 | `apps/worker/job_runner.py` | 见 M4-1 | 见 M4-1 |
| 7 | 依赖未锁版本 | `requirements.txt` | 环境漂移 | uv lock |
| 8 | 无 CI | 无 `.github/` | 回归靠人肉 | 见 M1-4 |
| 9 | 权重无校验和 | `models/`、`scripts/fetch_upstream_models.py` | 下载损坏静默降级 | 见 M4-8 |
| 10 | `trust` / `LOCALISATION_SHARE` / `decision_band` 为经验值 | `configs/thresholds.yaml`、`evidence_fusion.py` | 结论偏保守或偏激进 | 见 M1-3 |
| 11 | 无并发/限流保护 | `apps/api` | 多设备同时上传会打爆 GPU | 见 M4-5 |
| 12 | 上传仅校验后缀 | `apps/api/routes/upload.py` | 改后缀可绕过 | 见 M4-6 |
| 13 | 首请求冷启动 10–30s（Effort 更久） | 各 adapter `_load_native` | 体验差、易超时 | 启动时后台 `warmup_all()`（`apps/worker/worker.py --warmup` 已有，接到 API lifespan） |
| 14 | PDF 中文备用字体未像素级验证 | `services/reporting/pdf_report.py` | 可能缺字 | 渲染成图目视 + 回归图 |
| 15 | 前端首屏 445kB | `apps/web` | 移动端慢 | 见 M5-6 |
| 16 | 根目录日志文件散落 | 仓库根 | 脏 | 见 M4-9 |

---

## 5. 明确的"不要做"

1. **不要**为了"看起来准确"把 `inconclusive` 改回 `medium`，或让缺失算子默认贡献 0.5。
2. **不要**在评测 harness 之外用"单张图表现"证明改进；每次改动都要有 dev 集数字。
3. **不要**把校准参数直接写在代码里（必须进 `configs/calibration.yaml`，可追溯）。
4. **不要**为通过测试而放宽 `tests/test_verdict_semantics.py` 的断言——那 13 条是语义护栏。
5. **不要**修改 `models/` 下的上游代码而不登记到 README 的"上游兼容性补丁"表。
6. **不要**把 `data/` 里 285 个历史任务当成评测集（它们是同一批合成样本的重复运行）。

---

## 6. 建议的第一个 PR

如果只做一件事，做 **M1-2 + M1-3**：评测 harness + 逐算子校准。它会让后面所有工作第一次变得"可证明"。具体顺序：

1. `eval/datasets.yaml` + `scripts/fetch_eval_data.py`（先接 2 个图像数据集，各 100 张，够跑通）；
2. `eval/harness.py` + `scripts/eval_suite.py`，先支持 `trufor/mvssnet/psccnet/fft/wavelet/noise`；
3. 跑出第一份 `eval/reports/.../summary.md`，把当前 AUC/EER 记进 `eval/baseline.json`；
4. 用 dev 集拟合校准，写 `configs/calibration.yaml`，改 `effective_fake` 读它；
5. 复跑，对比表贴到 PR 描述里。

做完这一步，M2 的每个模型改动都会有明确的"好/坏"判据。

---

## 7. 追加交付（2026-11-02 · P1-F）

### 已交付：压缩历史条件算子 `compression`

- 代码：`services/image_forensics/compression_history.py`（`role="conditioning"`）、`schemas` 新增 `role` / `quality_profile` / `condition_factors`、`evidence_fusion` 增加条件分支。
- 验证数字见 [compression-conditioning.md](compression-conditioning.md)：容器量化表精确（写入 95/70/45 → 读出 95/70/45）；PNG 导出件由 JPEG ghost 恢复（q90/70/50 → 90/70/50）；clean 不误伤（factor 1.0）；q70 → 0.912、q50 → 0.738。
- 关键设计：**同时做分数收缩**（`0.5 + (s − 0.5) · factor`）。只乘权重没有意义——统一系数会在加权平均里约掉。
- 顺手修：`cv2.imread` 在非 ASCII 路径下静默返回 `None`（上传中文文件名会误报"无法解码"）→ 新增 `services/core/utils.imread()`；`imwrite` 兜底分支此前会丢掉 JPEG 参数，已修。

### F-1…F-4 本轮结果（2026-11-02）

| # | 项 | 结果 |
|---|---|---|
| F-1 | 几何轴 | ✅ BAS AUC **0.786**；`use_resample_cue: true`；**cue FPR@0.5 = 12%**（original）；报告 `eval/reports/geometry-axis/` |
| F-2 | 二次压缩 | ⏸ 仍弱，仅展示 |
| F-3 | 局部 ghost | ⚠️ 已接线；CASIA 上 IoU≈0 → 诊断保留；`eval/reports/local-ghost/` |
| F-4 | 条件化 e2e | ⚠️ 首轮 mean factor 0.93 **作废**（derived `.jpg` 被 q95 重写容器表）；已改 PNG 落盘，复查 60/60 检出 q50、factor≈0.73；e2e 现强制输出 conditioning 三件套。旧 `casia2-cond-e2e-jpeg_q50` 不可信，以 v2/重跑为准。 |
| — | 组合 cue 下限 | ✅ `min_combined_factor: 0.55` + `condition_factor_parts` / `condition_factors_combined` |
| — | 确定性 | ✅ `tests/test_determinism.py` |

细节见 [compression-conditioning.md](compression-conditioning.md)。

### P0-1 operating point（已落地）

- 选点 `decision_band.image=[0.31,0.59]`；承诺 **clean≤1% / 重压缩≤2%**（详见 [operating-point.md](operating-point.md)）。
- full 基线 n_auth=500：clean FA=0.2% TPR=86.4% miss=3.4% inc=8.6%；q50 FA=0.8% TPR=31.2% miss=24.6% inc=29.2%。
- q50 miss≤2% 在 inc≤30% 下不可达（需 band_high≳0.85）；acceptance 用实测回归天花板。
- 几何 cue：FPR≤8% → `resample_threshold=0.5784`（tpr≈0.36）。
- CI：`scripts/check_acceptance.py` 按 acceptance band 重打分。

### 下一轮入口

| # | 项 | 说明 |
|---|---|---|
| P1 | 视频/音频 | 真实库 gate，或「含未验证模态 → 强制 inconclusive」硬规则 |
| M3-1 | 证据完整性 | manifest.json + 产物 sha256 |

---

## 8. 追加交付（2026-11-02 · 灵敏度感知判决）

### 问题

operating point 落地（`decision_band.image = [0.31, 0.59]`）后暴露了新的失衡：**q50 上 24.6% 的篡改样本被判为 `genuine`**（clean 上 3.4%）。误判压到 0.8% 的代价是漏判成"清白"，而 `genuine` 这个标签在不同质量档下**含义不同**——这比对外的 FA 指标更危险。

### 已交付

- `configs/thresholds.yaml: sensitivity`：质量档 → 实测 hard-TPR 表（`≤60 → 0.31`；`≤80 → 0.31`（未实测取保守下界）；`>80 → 0.86`），数据来自 `eval/reports/operating-point/search.json`。
- `evidence_fusion.estimate_sensitivity()` + 判决规则：`verdict == "genuine"` 且该质量档实测 TPR < `min_tpr_for_genuine (0.60)` 时 **改判 `inconclusive`**，理由写明"实测检出率仅 31%，阴性结果不足以排除篡改"。
- `FusionResult.sensitivity`（`expected_tpr / band_label / source / measured`）随报告与 UI 输出；前端「检材信息」新增「检出灵敏度」行（<60% 标琥珀）。
- 测试 `tests/test_sensitivity_policy.py`（5 条）；全量 **92 passed**；前端 `tsc` + `build` 通过。
- 质量未知（无量化表且 ghost 未恢复）走 `unknown_quality_tpr: 0.31` 兜底，同样不允许 `genuine`。

### 行为对照

| 输入 | 真实性得分 | 改前 | 改后 |
|---|---|---|---|
| clean q92，算子低分 | 0.981 | genuine | **genuine**（实测 TPR 86%） |
| q50，算子低分 | 0.855 | genuine | **inconclusive**（"实测检出率仅 31%"） |
| q45，算子高分 | 0.05 | manipulated | **manipulated**（高敏结论不受抑制） |

### 下一步（已被数据锁定）

1. **M2-1a TruFor 512 — 已否决（smoke n=100）**：目标 q50 hard-TPR ≥60%、FA ≤1%。
   - `short_side_512` / `min_side_512` 均 **NO-PASS**（TPR 0.36→0.14/0.16；manip fake 0.61→0.35）。
   - 报告：`eval/reports/trufor-resize-ab-q50-smoke/CONCLUSION.md`。默认 `resize_policy: none` 不动。
   - **M2-1b MVSS 多尺度 — full NO-PASS**：`eval/reports/mvss-multiscale-ab-q50-full/CONCLUSION.md` — TPR 31.2%→**43.2%（+12pp）**，FA 0.8%→**3.2%**。默认 `scale_policy: single` 不改。可选后续：`--multi-scales 512,768 --scale-fuse mean` 保守试探；否则转 JPEG 域 / 局部 ghost。
2. **补齐 q60–80 实测点**（现取保守下界 0.31），否则 q75 的正常图会被过度抑制成 inconclusive。
3. 视频/音频通道仍未验证（最大未验证权重）：要么 Celeb-DF / ASVspoof gate，要么「含未验证模态 → 强制 inconclusive」。
4. 确定性测试 + `manifest.json`（M3-1/M3-2）仍是对外交付前置。

### 措辞（对外 FA）

clean 点估计 0.2%、CI95 上界 1.11%（1/500）。对外写「≤1%」须括号注明点估计与 CI；若要**证明** ≤1%，需要 0/300 或 0/500（上界 ≈0.7% / 0.74%）。
---
