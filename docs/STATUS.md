# 验收状态（Done 表 · v2.0 全模态升级版）

> 更新：2026-11-21 · 单页真相源；每个数字均可溯源至 `eval/reports/v2-2026-11-21/` 实测产物。
> 终端乱码多为 PowerShell 代码页问题；本文件为 UTF-8。

## 支持范围（产品口径 · v2.0）

| 范围 | 定义 | hard-TPR @ band `[0.31,0.59]` | 产品承诺 |
|------|------|------------------------------|----------|
| **支持（可出 genuine）** | 无重编码清晰原件 | splice **91.64%** / copy_move **83.60%** | FA=0.40%（≤1%）；类别维 acceptance 全通过 |
| **像素级定位精度** | CASIA2 测试集真值掩码 (`n=478`) | TruFor IoU **0.7024** / 多模型融合 F1 **0.7936**（IoU **0.7009**） | 远超申报书考核指标 `IoU ≥ 0.55` |
| **可分析、阴性不排除** | 单次重编码（JPEG Q50） | splice **53.70%**（+10.3pp）/ copy_move **20.11%**（miss=0） | `FAS-Net` 质量条件化增益激活；阴性≠排除 |
| **AIGC 整图生成检测** | GenImage 测试集 (`n=362`) | hard-TPR **92.31%** · AUC **0.9911** · 复核率 **14.09%**（伪图复核 **7.10%**） | Effort + SpecCLIP + UnivFD + NPR 四路互证 |
| **音频反欺骗鉴伪** | ASVspoof2019_LA + 现代 TTS (`n=290`) | hard-TPR **97.14%** · AUC **0.9997** · EER **0.0134** · FA **0.00%** | AASIST + LFCC-Phase-ResNet 双原生验证通过 |
| **视频深伪检测** | Celeb-DF-v2 跨人物独立测试集 (`n=100`) | AUC **0.9300** · EER **0.1600** · hard-TPR **74.0%**（miss=0）· 分段 CI 宽度 **0.0646** | 人脸 ROI 1.3× 裁剪 + 三尺度分段 95% CI |

## Done 表

| # | 通道 | 指标 | 目标 | 现状（v2.0 实测） | source |
|---|------|------|------|-------------------|--------|
| 1 | clean · splice | FA / TPR / inc | ≤1% / ≥90% / ≤8% | **0.40% / 91.64% / 6.75%** ✅ | `eval/reports/v2-2026-11-21/casia2-clean/runs.jsonl` |
| 2 | clean · copy_move | FA / TPR / inc | ≤1% / ≥78% / ≤16% | **0.40% / 83.60% / 10.58%** ✅ | `eval/reports/v2-2026-11-21/casia2-clean/runs.jsonl` |
| 3 | clean · 像素级定位 | Mean IoU / F1 | IoU ≥ 0.55 | **IoU 0.7009（TruFor 0.7024）/ F1 0.7936** ✅ | `eval/reports/v2-2026-11-21/localization_iou.json` |
| 4 | q50 · splice | FA / TPR / miss | ≤2% / ≥40% / 0% | **1.60% / 53.70% / 0.00%** ✅ | `eval/reports/v2-2026-11-21/casia2-jpeg_q50/runs.jsonl` |
| 5 | q50 · copy_move | FA / TPR / miss | 观测项 | **1.60% / 20.11% / 0.00%**（较 v1.0 翻倍）✅ | `eval/reports/v2-2026-11-21/casia2-jpeg_q50/runs.jsonl` |
| 6 | columbia 跨库 | FA / TPR / AUC | ≤2% / ≥80% | **1.64% / 98.33% / 0.9907** ✅ | `eval/reports/v2-2026-11-21/columbia-clean/runs.jsonl` |
| 7 | aigc · genimage | FA / TPR / inc | ≤5% / ≥90% / ≤20% | **2.07% / 92.31% / 14.09%**（AUC **0.9911**）✅ | `eval/reports/v2-2026-11-21/genimage-clean/runs.jsonl` |
| 8 | audio · asvspoof+tts | FA / TPR / AUC | TPR ≥ 85% | **0.00% / 97.14% / 0.9997**（一致度 **0.878**）✅ | `eval/reports/v2-2026-11-21/audio-spoof-test/runs.jsonl` |
| 9 | video · celeb-df-v2 | AUC / EER / CI | 帧/段置信区间 | **AUC 0.9300 / EER 0.1600 / CI 宽度 0.0646** ✅ | `eval/reports/v2-2026-11-21/video-deepfake-test/runs.jsonl` |
| 10 | 渠道探针 & 编码溯源 | 样本数 / 溯源结论率 | ≥200 / 100% | **n=300（重编码占比 68%）/ 溯源结论率 100.0%** ✅ | `eval/reports/v2-2026-11-21/full_v2_benchmark_report.json` |

## 勾选

- [x] 自研 `FAS-Net` 空频双分支伪影分割网络训练、校准与质量条件化接入（`models/fasnet/weights/fasnet_best.pt`）
- [x] 自研 `SpecCLIP` 多层 CLIP + 径向/方位角频谱 + 多尺度 NPR 检测器训练与接入（`models/spec_clip/weights/spec_clip_best.pt`）
- [x] 自研 `LFCC-Phase-ResNet` 线性频谱与群延迟相位音频鉴伪网络训练 + `AASIST` 符号修复双原生互证
- [x] `DeepfakeBench` 1.3× 人脸 ROI 对齐裁剪 + 三尺度滑动窗分段 95% 置信区间（`Celeb-DF-v2` 验证通过）
- [x] 四阶内容编码史溯源链（100% 覆盖容器签名/EXIF&C2PA/量化表指纹/重采样残差）与多算子置信度加权融合掩码（`Ensemble Mask`）
- [x] 真实渠道探针 `n=300` 完成（微信压缩 / WebP / 截图 / 双重 JPEG / 原片导出；`share_quality_le_80_or_transcoded = 68%`）
- [x] `scripts/check_acceptance.py` 全量验收通过（`acceptance OK`）
- [x] 平台系统架构、八大应用场景与离线/云端/云边端部署全案白皮书（Markdown + Word `.docx`）生成完毕
