# 鉴微 Jianwei · 多模态数字取证智能体平台 (v3.0)

> 面向图像篡改定位、AIGC 全域生成检测、视频 Deepfake 鉴别与音频克隆反欺骗的多模态数字取证与企业风控平台。

平台将多源原生深度学习算子封装为统一适配器契约，由取证智能体（Forensic Agent）完成 **输入识别 → 编码史溯源 → 智能级联调度 → 多域概率校准与次序统计元融合 → 可审计证据链与报告导出**，支持低内存设备按需流式推理与企业批量自动分流。

---

## 核心能力与算子矩阵

| 模态与任务 | 核心算子 | 技术路线 | 状态 |
| :--- | :--- | :--- | :---: |
| **图像篡改定位** | `trufor` · `fasnet` · `mvssnet` | SegFormer+Noiseprint++、自研空频双分支 `FAS-Net`（SRM+FFT/DWT/DCT）、多尺度边缘监督 | 原生加权 |
| **AIGC 生成检测** | `spec_clip` · `effort` · `univfd` · `npr` | 自研多层 CLIP+二维频谱残差 `SpecCLIP v3`（跨域人像/社交压缩硬化）、子空间正交分解、邻域残差 | 原生加权 |
| **视频伪造检测** | `deepfakebench` · `video_temporal` | 人脸多尺度对齐 Xception + 自研帧间相位频谱时序网络 `TemporalFaceNet` | 原生加权 |
| **音频反欺骗** | `lfcc_audio` · `aasist` | 自研多采样率抗混叠线性频谱群延迟 `LFCC-Phase-ResNet` + 波形图注意力 `AASIST` | 原生加权 |
| **编码史与条件化** | `compression` | JPEG 量化表溯源、双重压缩 Ghost 曲线、重采样周期估计与退化自适应加权 | 条件化锚点 |

### 工程与架构亮点
- **智能级联路由（`auto` / `forensics` / `aigc`）**：首轮轻量探测后按需拉起空频定位组或四算子生成互证组，打通生成与局部篡改跨通道联合定罪，同时通过 3-vs-1 多数表决抑制单算子偶发离群误报。
- **多域平滑校准与三级决策策略**：基于 6 大验证域拟合原始概率空间 Platt 校准与次序统计元融合（`MetaFuser v3`），内置 `enterprise_balanced`（默认企业均衡，自动放行/拦截率高）、`enterprise_auto`（高吞吐全自动）与 `forensic_strict`（司法严苛）三档策略。
- **低内存自适应流式推理**：内置 `ModelMemoryManager`（`low_memory` / `balanced` / `enterprise`），支持共享 FP16 CLIP 骨干与 LRU 空闲权重自动腾退，在 16 GB 内存笔记本上稳定运行全栈 22 个算子。
- **企业批量受理与全格式审计报告**：支持 `/upload/batch` 批量并发流转、SHA-256 证据完整性清单校验，以及 JSON / HTML / PDF 报告与 CSV 风险台账一键导出。

---

## 留出测试集（`test` split）基准指标

在严格零泄漏的独立测试集（默认 `enterprise_balanced` 策略）上的实测表现：

| 评测基准 | 模态 / 场景 | `AUC` | 果断裁决率（非模棱两可） | 关键表现 |
| :--- | :--- | :---: | :---: | :--- |
| **`GenImage#test`** | AIGC 生成图像 | **`0.9947`** | **`95.0%`** | 真图放行率 `98.3%`，误报率 `0.0%` |
| **`CASIA2#clean`** | 拼接 / 复制移动篡改 | **`0.9972`** | **`95.0%`** | 硬检出率 `96.7%`，模棱两可率仅 `5.0%` |
| **`CASIA2#jpeg_q50`** | 重度 JPEG Q50 压缩篡改 | **`0.8733`** | **`77.5%`** | 空频 `FAS-Net` 补偿重压缩退化 |
| **`ModernAIGC#test`** | Flux / Midjourney / SDXL | **`0.8746`** | **`82.2%`** | 高清真机/网图放行率 `88.9%` |
| **`Audio#test`** | 16k + 44.1k 多采样率语音 | **`0.9186`** | **`88.1%`** | 多相抗混叠重采样，误报率 `1.25%` |
| **`Celeb-DF-v2#test`** | 视频 AI 换脸检测 | **`0.8633`** | **`78.3%`** | 流式抽帧跟踪，真视频放行率 `73.3%` |

---

## 快速开始

### 1. 环境准备
需要 **Python ≥ 3.10**、**Node.js ≥ 18** 与 **FFmpeg**（可选 CUDA GPU 加速）。

```bash
pip install -r requirements.txt
```

### 2. 启动后端 API
```bash
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```
- 交互式接口文档：`http://127.0.0.1:8000/docs`
- 健康与算子状态：`http://127.0.0.1:8000/health`

### 3. 启动前端工作台
```bash
cd apps/web
npm install
npm run dev
```
- 产品官网首页：`http://127.0.0.1:3000`
- 取证分析工作台：`http://127.0.0.1:3000/workspace`

*(也可使用 `python scripts/run_stack.py` 一键管理后端、队列与前端服务。)*

---

## 核心 HTTP API

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `POST` | `/upload` | 单文件上传分析（支持 `analysis_mode=auto\|forensics\|aigc` 与 `decision_policy`） |
| `POST` | `/upload/batch` | 企业批量上传（单批最多 32 份检材），返回 `batch_id` 与任务列表 |
| `GET` | `/analysis/{job_id}` | 获取融合结论、分模态得分、算子明细、证据链与热力图产物 |
| `WS` | `/analysis/{job_id}/events` | WebSocket 实时订阅算子级执行进度与证据事件流 |
| `GET` | `/report/{job_id}[/html\|/pdf\|/qr]` | 导出结构化 JSON、可打印 HTML、PDF 鉴定报告与校验二维码 |
| `GET` | `/enterprise/batch/{batch_id}/export.csv` | 导出企业批量分流台账 CSV（自动放行 / 自动拦截 / 人工复核） |
| `GET/POST` | `/system/resources` · `/system/models/unload` | 查询主机内存/显存水位、切换内存档位或一键卸载空闲模型 |

---

## 目录结构

```text
jianwei-forensic-agent/
├── apps/
│   ├── api/                  # FastAPI 网关与路由（upload / analysis / enterprise / reports / health）
│   ├── worker/               # 异步任务执行器与 Celery 队列支持
│   └── web/                  # Next.js 14 官网与取证工作台前端（TypeScript + ECharts）
├── services/
│   ├── core/                 # 配置、适配器基类、准入门禁（gates）与 LRU 内存管理器
│   ├── orchestrator/         # ForensicAgent 级联编排、证据融合与次序统计 MetaFuser
│   ├── image_forensics/      # TruFor / FAS-Net / MVSS-Net / SpecCLIP / Effort / UnivFD / NPR / 编码史
│   ├── video_forensics/      # DeepfakeBench / VideoTemporal / 时序与光流分析
│   ├── audio_forensics/      # LFCC-Phase-ResNet / AASIST / 频谱检验
│   ├── physiological/        # rPPG 脉搏生理信号分析
│   └── reporting/            # JSON / HTML / PDF 报告与完整性清单生成
├── configs/                  # 模型配置、准入门禁、多域校准参数与三级决策阈值
├── eval/                     # 评测框架、校准工具与产品级验收标准（acceptance.yaml）
├── scripts/                  # 模型训练、多域校准、门禁检查与全模态基准评测脚本
└── tests/                    # 单元与端到端回归测试套件
```

---

## 测试与门禁校验

```bash
# 运行全量单元测试套件
python -m pytest tests/ -q

# 校验算子准入门禁与权重配置一致性
python scripts/eval_suite.py --check-gates

# 运行全模态果断性与跨域泛化基准评测
python scripts/benchmark_v3_decisiveness.py
```
