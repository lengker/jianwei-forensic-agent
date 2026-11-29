# 多模态数字取证智能体平台

> Forensic Agent Platform —— 图像篡改定位、视频 Deepfake 检测、rPPG 生理信号取证、音频伪造检测，统一证据链与报告输出。

把成熟的开源取证模型（TruFor、MVSS-Net、PSCC-Net、DeepfakeBench、rPPG-Toolbox、rPPG-Deepfake-Detection、AASIST、InsightFace）包装成统一的算子适配器，由一个取证智能体负责**输入识别 → 任务规划 → 并行调度 → 证据融合 → 报告生成**。

## 适用范围（v1.0）

图像通道在本条件下给出可信结论：**单次编码、质量 ≥80**（原件或高质量导出）。
CASIA2 test（n=1000，FA ≤1%，band `[0.31,0.59]` + 灵敏度策略）：

| 篡改类型 | 检出率（hard TPR） | 未发现率 |
|---|---|---|
| 拼接（不同源） | 90.7% | 2.2% |
| 复制粘贴（同源） | 79.4% | 5.3% |

输入若经过重编码（聊天软件发送、平台转发、截图后压缩）：

| 篡改类型 | 检出率 | 无法判定 | 说明 |
|---|---|---|---|
| 拼接 | 43.4% | 56.6% | 仍可部分检出；`genuine` 已抑制为无法判定 |
| 复制粘贴 | 11.1% | 88.9% | 该类证据（双重 JPEG 痕迹）在重编码后基本消失 |

**此类输入上的「未发现篡改证据」不构成排除**：平台实测检出率仅 11–43%，且 `genuine` 结论会被自动抑制为「无法判定」。
视频、音频通道尚未在真实语料上验证，一律只输出「无法判定」。
AIGC 生成检测（GenImage ≥224px）：FA 1.04% / 检出 94.7%。

停止规则与 won't-do：`docs/stop-rule-compression.md`。状态页：`docs/STATUS.md`。

---

## 目录

- [核心特性](#核心特性)
- [快速开始](#快速开始)
- [目录结构](#目录结构)
- [架构](#架构)
- [统一适配器契约](#统一适配器契约)
- [Agent 编排](#agent-编排)
- [HTTP API](#http-api)
- [接入真实的开源模型](#接入真实的开源模型)
- [配置](#配置)
- [部署](#部署)
- [测试](#测试)
- [设计说明](#设计说明)

---

## 核心特性

| 能力 | 算子 | 实现方式 | 上游仓库 |
|---|---|---|---|
| 图像像素级篡改定位 | `trufor` | **TruFor 原生网络**（CMX/SegFormer-B2 + Noiseprint++） | [grip-unina/TruFor](https://github.com/grip-unina/TruFor) |
| 多尺度篡改分割 | `mvssnet` | **MVSS-Net 原生网络**（ResNet-50 + Sobel 约束） | [dong03/MVSS-Net](https://github.com/dong03/MVSS-Net) |
| 拼接/复制移动/修复检测 | `psccnet` | **PSCC-Net 原生三网络**（HRNet + NLC + 检测头） | [proteus1991/PSCC-Net](https://github.com/proteus1991/PSCC-Net) |
| 频域篡改分析 | `fft` | 分块高频残差 + 稳健 z 分数 | 自研信号处理 |
| 小波域篡改分析 | `wavelet` | Haar 细节带 tile z 分数 + 连通域集中度 | 自研信号处理 |
| 噪声/压缩不一致性 | `noise` | 局部噪声方差稳健 z 分数 | 自研信号处理 |
| 视频 Deepfake 检测 | `deepfakebench` | **DeepfakeBench Xception 原生检测器** | [SCLBD/DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) |
| 帧间一致性 / 拼接检测 | `temporal_consistency` | 逐帧差分 + 稳健统计 | 自研信号处理 |
| 光流分析 | `optical_flow` | Farneback 光流 + 运动异常 | 自研信号处理 |
| rPPG 生理取证 | `rppg` | **DeepPhys 原生网络**（注意力卷积） | [BMI-Lab-IITH/rPPG-Toolbox](https://github.com/BMI-Lab-IITH/rPPG-Toolbox) |
| 通用 rPPG 算法库 | `pyvhr` | **上游 POS / CHROM / GREEN / LGI / ICA** | rPPG-Toolbox `unsupervised_methods` |
| 音频伪造检测 | `aasist` | **AASIST 原生网络**（GAT 时空注意力） | [clovaai/aasist](https://github.com/clovaai/aasist) |
| Mel 频谱与音频异常 | `spectrogram` | Mel 频谱 + 能量跳变检测 | 自研信号处理 |
| 人脸检测 / 跟踪 / 对齐 | 内建 | InsightFace → OpenCV Haar → 肤色色度回退 | — |

**双后端设计**：7 个深度学习/算法算子默认走 `native` 后端，直接加载上游仓库代码与官方权重；权重缺失时自动降级为 `heuristic`（自研可解释算法）并在 `warnings` 中标注，保证平台永远不会因缺少权重而无法运行。

---

## 快速开始

### 环境要求

- Python ≥ 3.10
- Node.js ≥ 18（前端）
- FFmpeg（视频/音频处理）
- 可选：CUDA + PyTorch（GPU 加速）

### 1. 安装依赖

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
```

GPU / 人脸 / 队列等可选依赖：

```bash
pip install -e ".[gpu,face,queue,audio,report]"
```

### 2. 生成示例数据（可选）

```bash
python scripts/make_samples.py
```

会在 `data/samples/` 生成一张自然图像、一张拼接篡改图像、一个合成视频和一个合成音频。

### 3. 一键准备环境（Windows 便携式）

本仓库自带全部运行时的安装脚本，**所有缓存与依赖都落在项目目录内**，不写入系统盘：

```bash
python scripts/setup_env.py          # 把 pip/torch/HF/InsightFace 缓存指向 .cache/
python scripts/install_cuda_torch.py # 下载并安装 CUDA 版 PyTorch（可断点续传）
python scripts/setup_redis.py        # 下载便携式 Redis 7 到 .runtime/redis
python scripts/fetch_insightface.py  # 下载 InsightFace buffalo_l 权重
```

之后一键拉起整条链路：

```bash
python scripts/run_stack.py          # Redis + Celery + API + 前端
python scripts/run_stack.py --status # 查看运行状态
python scripts/run_stack.py --stop   # 停止全部
```

环境自检：

```bash
python scripts/check_environment.py  # GPU / torch / 权重 / 队列 / 算子 一次看完
```

### 4. 启动后端（手动）

```bash
uvicorn apps.api.main:app --reload --port 8000
```

- API 文档：<http://localhost:8000/docs>
- 健康检查：<http://localhost:8000/health>

### 5. 启动前端

```bash
cd apps/web
npm install
npm run dev
```

打开 <http://localhost:3000> 查看鉴微产品首页，点击「进入工作台」或直接访问 <http://localhost:3000/workspace>，上传或拖入样本即可看到实时证据链。

### 6. 访问鉴权

设置 `API_KEY` 后所有 HTTP 路由都需要 `X-API-Key` 头（或 `Authorization: Bearer`），
WebSocket 需要 `?api_key=` 查询参数。密钥仅保存在浏览器会话中（`sessionStorage`）。

```bash
set API_KEY=your-secret-key
```

### 7. 一键自检

```bash
python scripts/smoke_test.py           # 直接跑 Agent，输出证据链
python scripts/api_test.py             # 跑完整 HTTP 流程
python scripts/audit_operators.py      # 审计每个算子是否真在跑原生模型
python scripts/verify_queue.py         # 验证 Celery + Redis 队列
python scripts/verify_auth.py          # 验证鉴权拦截
python scripts/verify_ws_queue.py      # 验证跨进程事件流
python scripts/e2e_bench.py            # 浏览器端到端（Playwright）
python scripts/verify_3d.py            # 3D 与动效渲染校验
```

---

## 目录结构

```text
forensic-agent-platform/
├── apps/
│   ├── api/                  # FastAPI 服务
│   │   ├── main.py           # 应用入口、生命周期、静态产物挂载
│   │   ├── dependencies.py   # 依赖注入（配置、存储、事件总线、鉴权）
│   │   ├── middleware.py     # 请求 ID、耗时日志、上传体积限制
│   │   └── routes/
│   │       ├── upload.py     # POST /upload
│   │       ├── analysis.py   # GET /analysis/{job_id} 及子资源
│   │       ├── events.py     # WS  /analysis/{job_id}/events
│   │       ├── reports.py    # GET /report/{job_id}[/html|/pdf|/qr]
│   │       └── health.py     # GET /health, /health/ready, /models
│   ├── worker/               # 任务执行
│   │   ├── worker.py         # 独立 worker 入口（--warmup / --check）
│   │   ├── job_runner.py     # 内联线程池 + Celery 分发
│   │   ├── tasks.py          # Celery 任务定义
│   │   ├── task_queue.py     # 队列配置
│   │   └── task_registry.py  # 任务类型注册表
│   └── web/                  # Next.js 前端
│       ├── app/              # 页面与全局样式
│       ├── components/       # 上传、播放器、掩码叠加、图表等
│       └── lib/              # API 客户端、类型、WebSocket 封装
│
├── services/
│   ├── core/                 # 配置、日志、事件总线、适配器基类、注册表
│   ├── orchestrator/         # 取证智能体（规划 / 执行 / 融合 / 策略）
│   ├── media/                # 媒体探测、解码、抽帧、音频提取
│   ├── face/                 # 人脸检测、关键点、对齐、跟踪
│   ├── image_forensics/      # TruFor / MVSS / PSCC / FFT / 小波 / 噪声 / 掩码
│   ├── video_forensics/      # DeepfakeBench / 时序一致性 / 光流
│   ├── physiological/        # rPPG 核心算法、SNR、BPM、可视化
│   ├── audio_forensics/      # AASIST、频谱、语音评分
│   ├── reporting/            # 报告构建、JSON / HTML / PDF
│   └── storage/              # 对象存储、产物库、结果库
│
├── schemas/                  # Pydantic 数据契约
├── configs/                  # models / thresholds / agent_policy / runtime
├── models/                   # 第三方仓库与权重（gitignored）
├── infra/                    # Dockerfile、docker-compose、nginx
├── scripts/                  # 示例生成、自检、诊断脚本
├── tests/                    # pytest 测试
├── data/                     # 上传、产物、结果（运行时生成）
└── pyproject.toml
```

---

## 架构

```text
┌──────────────────────────────────────────────┐
│                 Web Frontend                 │
│  Next.js · TypeScript · ECharts              │
│  上传 / 播放器 / Mask叠加 / 频谱 / rPPG图     │
│  证据链 / 雷达图 / 时间轴 / 报告导出           │
└──────────────────┬───────────────────────────┘
                   │ REST / WebSocket
┌──────────────────▼───────────────────────────┐
│              API Gateway (FastAPI)           │
│  /upload · /analysis/{id} · /events · /report │
└──────────────────┬───────────────────────────┘
                   │
┌──────────────────▼───────────────────────────┐
│             Forensic Agent                   │
│  识别输入 → 规划 → 并行调度 → 融合 → 报告    │
└──────┬──────────────┬──────────────┬──────────┘
       │              │              │
┌──────▼─────┐ ┌──────▼─────┐ ┌──────▼──────┐
│ Image      │ │ Video      │ │ Audio      │
│ TruFor     │ │ DFB        │ │ AASIST     │
│ MVSS-Net   │ │ 光流        │ │ Mel 频谱   │
│ PSCC-Net   │ │ 时序一致性  │ │ 语音评分   │
│ FFT/小波    │ │ 人脸跟踪    │ │            │
└──────┬─────┘ └──────┬─────┘ └──────┬──────┘
       └──────────────┼──────────────┘
                      │
              ┌───────▼─────────┐
              │ Physiological   │  rPPG Toolbox / NFI / pyVHR
              │ Forensics       │  BPM · SNR · HR
              └───────┬─────────┘
                      │
              ┌───────▼─────────┐
              │ Evidence Fusion │  分数融合 · 可靠性 · 冲突 · 证据图
              └─────────────────┘
```

---

## 统一适配器契约

所有第三方项目都通过 `ForensicModelAdapter` 暴露，API 层完全看不到具体仓库：

```python
class ForensicModelAdapter:
    def load_model(self) -> bool: ...
    def warmup(self) -> None: ...
    def predict(self, payload: dict) -> dict: ...
    def normalize_output(self, raw: dict) -> ToolResult: ...
    def generate_visualization(self, payload: dict) -> list[str]: ...
    def get_confidence(self) -> float: ...
    def get_reliability(self) -> float: ...
    def get_metadata(self) -> dict: ...
```

统一输出格式：

```json
{
  "tool": "trufor",
  "modality": "image",
  "status": "ok",
  "fake_score": 0.91,
  "localization_score": 0.87,
  "reliability_score": 0.82,
  "confidence": 0.75,
  "mask_uri": "/artifacts/job-xxx/trufor_mask.png",
  "heatmap_uri": "/artifacts/job-xxx/trufor_heatmap.png",
  "artifacts": ["/artifacts/job-xxx/trufor_mask.png"],
  "warnings": [],
  "backend": "native",
  "latency_ms": 1240,
  "metrics": {}
}
```

**双后端设计**：每个适配器都可以在 `native`（真实模型权重）和 `heuristic`（自研可解释算法）之间切换。权重缺失时自动降级并在 `warnings` 中说明，平台永远不会因为缺少权重而无法运行。

---

## Agent 编排

```text
1. 识别输入类型          image / video / audio / av
2. 检测是否存在人脸      InsightFace → Haar → 肤色色度
3. 判断是否需要抽帧      按 fps 均匀采样，上限 300 帧
4. 选择取证算子          configs/agent_policy.yaml
5. 并行执行独立算子      线程池，同模态算子并发
6. 检查证据是否冲突      跨算子 fake_score 差异检测
7. 触发二次验证          结果落在模糊区间时追加交叉模型
8. 融合多个模型分数      可靠性加权 + 分模态聚合
9. 生成结构化证据链      面向人类的可解释步骤
10. 推送前端可视化事件    WebSocket 增量推送
```

规划策略完全配置化（`configs/agent_policy.yaml`）：

```yaml
image:
  required: [trufor, fft]
  optional: [mvssnet, psccnet, wavelet, noise]

video:
  required: [deepfakebench, face_tracking]
  optional: [rppg, pyvhr, optical_flow, temporal_consistency, trufor, fft]

audio:
  required: [aasist]
  optional: [spectrogram]
```

### 判定语义（v2）

融合不再只输出一个分数，而是输出**判定 + 风险等级 + 证据完整度**三件事：

| 字段 | 含义 |
|---|---|
| `verdict` | `genuine` / `manipulated` / `inconclusive` |
| `risk_level` | `minimal` … `critical`；无法判定时为 `inconclusive`（不再是 `medium`） |
| `coverage` | 实际产出证据的算子 / 计划算子 |
| `missing_tools` | 失败、超时、未注册或不可用的算子及其原因 |
| `agreement` | 少于 2 个可用算子时为 `null`（不适用），不再伪造 1.00 |

规则（见 `configs/thresholds.yaml`）：

- `decision_band.image = [0.31, 0.59]`（AIGC 独立 `[0.35, 0.65]`）：authenticity ≥ 上沿 → genuine；≤ 下沿 → manipulated；中间 → **inconclusive**；
- `coverage < 50%` 或把握度 < 30% → **inconclusive**，明确写出原因，绝不编一个"中等风险"；
- 降级到 heuristic 的算子 `trust = 0.55`，其 `reliability` 另外再折 0.6，不能与原生模型同权；
- 定位分数只占单算子得分的 20%，不再用 `max(fake, loc)` 让一张热力图等于第二张票。

### 质量门

- **算子超时**：`configs/models.yaml` 的 `timeout_sec` 生效，超时算子标记 `status="timeout"` 并被剔除；
- **分辨率适配**：TruFor 短边 < 384px 时按比例折算可信度并写入 warning；可选 `resize_policy=short_side_512`（默认 `none`）。M2-1 对照：`python scripts/eval_trufor_resize_ab.py --subset jpeg_q50`（目标 hard-TPR ≥60%、FA ≤1%）；
- **灵敏度感知判决**：质量档实测 TPR < 0.60 时禁止输出 `genuine`（改 `inconclusive`），见 `thresholds.yaml: sensitivity`；
- **退化输入**：噪声基底过低、频谱无变化、定位图完全平坦的算子返回 `inconclusive`，不投票。

前端展示的是**结构化证据事件**，而不是模型内部隐式思维链：

```text
[1] 识别输入类型：静态图像
[2] 规划算子：trufor, fft, wavelet
[3] trufor 发现局部异常区域（fake_score 0.91）
[4] rPPG 信号 SNR 偏低（4.2 dB）
[5] AASIST 检测到音频伪造风险
[6] 多模型结果一致
[7] 输出高风险结论
```

---

## HTTP API

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/upload` | 上传样本，创建任务并自动开始分析 |
| `GET` | `/analysis/{job_id}` | 获取完整分析结果 |
| `GET` | `/analysis/{job_id}/status` | 任务状态摘要 |
| `GET` | `/analysis/{job_id}/evidence` | 证据链与冲突 |
| `GET` | `/analysis/{job_id}/timeline` | 帧级风险时间轴 |
| `GET` | `/analysis/{job_id}/artifacts` | 产物清单 |
| `DELETE` | `/analysis/{job_id}` | 删除任务及其数据 |
| `WS` | `/analysis/{job_id}/events` | 实时证据事件流（含历史重放） |
| `GET` | `/report/{job_id}` | JSON 报告 |
| `GET` | `/report/{job_id}/html` | HTML 报告 |
| `GET` | `/report/{job_id}/pdf` | PDF 报告 |
| `GET` | `/report/{job_id}/qr` | 报告二维码（SVG） |
| `GET` | `/health` | 健康状态、GPU、模型清单、队列状态 |
| `GET` | `/models` | 各算子后端与权重状态 |

示例：

```bash
JOB=$(curl -s -F "file=@sample.jpg" http://localhost:8000/upload | jq -r .job_id)
curl -s http://localhost:8000/analysis/$JOB | jq .fusion
```

设置环境变量 `API_KEY` 后，所有接口都需要携带 `X-API-Key` 头。

---

## 接入真实的开源模型

平台通过 `models/` 目录接入上游开源仓库与官方权重。一键脚本会自动克隆仓库、下载权重并完成解压：

```bash
python scripts/fetch_upstream_models.py
```

脚本会拉取以下仓库并放置对应的官方权重：

| 目录 | 上游仓库 | 权重来源 |
|---|---|---|
| `models/trufor/` | [grip-unina/TruFor](https://github.com/grip-unina/TruFor) | `grip.unina.it/download/prog/TruFor/TruFor_weights.zip`（含 Noiseprint++ 与 SegFormer-B2） |
| `models/mvssnet/` | [dong03/MVSS-Net](https://github.com/dong03/MVSS-Net) | Google Drive `ckpt/mvssnet_casia.pt` |
| `models/psccnet/` | [proteus1991/PSCC-Net](https://github.com/proteus1991/PSCC-Net) | 仓库自带 `checkpoint/`（HRNet / NLCDetection / DetectionHead） |
| `models/deepfakebench/` | [SCLBD/DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) | GitHub Releases `xception_best.pth` + ImageNet 骨干 |
| `models/rppg/` | [BMI-Lab-IITH/rPPG-Toolbox](https://github.com/BMI-Lab-IITH/rPPG-Toolbox) | 仓库自带 `final_model_release/*_DeepPhys.pth` |
| `models/aasist/` | [clovaai/aasist](https://github.com/clovaai/aasist) | 仓库自带 `models/weights/AASIST.pth` |

权重路径在 `configs/models.yaml` 中配置：

```yaml
models:
  trufor:
    enabled: true
    backend: native
    repo: models/trufor/TruFor_train_test
    checkpoint: models/trufor/TruFor_train_test/pretrained_models/weights/trufor.pth.tar
    weight: 1.4          # 融合权重
    modality: image
    options:
      device: auto
      reliability_map: true
```

手动克隆仓库：

```bash
git clone --depth 1 https://github.com/grip-unina/TruFor.git models/trufor
git clone --depth 1 https://github.com/SCLBD/DeepfakeBench.git models/deepfakebench
git clone --depth 1 https://github.com/clovaai/aasist.git models/aasist
```

### 上游兼容性补丁

不同上游仓库对依赖版本的要求互相冲突，平台在 `models/` 内做了最小化的兼容修补（不影响算法本身）：

| 位置 | 问题 | 处理 |
|---|---|---|
| `psccnet/models/seg_hrnet.py` | `np.int` 在 NumPy ≥ 1.24 已移除 | 改为 `int(...)` |
| `deepfakebench/training/detectors/__init__.py` | 训练用检测器强制依赖 `dlib` / `lmdb` | 可选检测器改为容错导入 |
| `rppg/unsupervised_methods/*` | 使用已被移除的 `numpy.mat` | 加载器中做 `numpy` 兼容处理 |
| `scipy.signal.hanning` | SciPy ≥ 1.15 已重命名为 `hann` | 加载器中注入兼容别名 |

Python 命名空间冲突（多个上游仓库都叫 `models` / `utils`）通过 `importlib` 别名隔离解决，见 `services/image_forensics/_pscc_loader.py` 与 `services/physiological/_rppg_toolbox_loader.py`。

检查接入状态：

```bash
curl -s http://localhost:8000/models | jq '.models.trufor'
# { "backend": "native", "enabled": true, ... }

# 一键校验所有原生后端
python scripts/verify_all_backends.py
```

---

### 关于取证结论的边界

平台的 `authenticity_score` 是**自动化取证分流建议**：它由上述算子的模型输出加权融合而成，用于排序与优先级判断。正式司法或行政结论必须经具备资质的人工专家独立复核后方可使用。

## 配置

| 文件 | 用途 |
|---|---|
| `configs/models.yaml` | 算子清单、权重、融合权重、开关、单算子超时 |
| `configs/thresholds.yaml` | 风险等级阈值、融合参数（`trust` / `min_coverage` / `decision_band`）、SNR 门限 |
| `configs/agent_policy.yaml` | 算子规划、二次验证、冲突处置策略 |
| `configs/runtime.yaml` | 抽帧率、队列、并发、设备、路径、`retention_days` |

环境变量覆盖（见 `.env.example`）：`DEVICE`、`MAX_UPLOAD_MB`、`USE_QUEUE`、`REDIS_URL`、`API_KEY`、`LOG_LEVEL` 等。

两处默认安全行为：

- **未配置 `API_KEY`** 时，写操作（上传 / 删除）仅允许环回地址访问，启动日志会给出告警；`/health` 的 `auth` 字段可查当前状态。
- **`retention_days`**（默认 7）在 API 启动时执行，超期任务目录（`job-*`）从 uploads / artifacts / results 中清理。

---

## 部署

```bash
cd infra
docker compose up -d --build
# 前端  http://localhost:3000
# API   http://localhost:8000/docs
```

启用 GPU worker（需要 NVIDIA Container Runtime）：

```bash
docker compose --profile gpu up -d --build
```

服务拆分（`docker-compose.yml`）：

```text
api          FastAPI 网关
worker       Celery 通用 worker
worker-gpu   CUDA worker（--profile gpu）
web          Next.js 前端
redis        队列与事件总线
nginx        反向代理（含 WebSocket 升级）
```

单机开发模式默认使用进程内线程池（`USE_QUEUE=false`），无需 Redis。设为 `true` 后自动切换到 Celery：

```bash
celery -A apps.worker.tasks worker -Q forensic -l info
```

---

## 测试

```bash
python -m pytest tests/ -q
```

覆盖内容：

| 文件 | 范围 |
|---|---|
| `test_upload.py` | 上传、分析、报告、404 处理 |
| `test_trufor_adapter.py` | 图像算子契约、篡改/自然图像区分度 |
| `test_rppg_adapter.py` | POS/CHROM/Green 心率还原、SNR 区分度 |
| `test_score_fusion.py` | 加权融合、冲突检测、风险映射、二次验证 |
| `test_report_schema.py` | 报告构建、JSON/HTML/PDF 导出 |
| `test_events_stream.py` | WebSocket 事件流与历史重放 |
| `test_verdict_semantics.py` | 判定语义回归：缺口→不可判定、单算子无一致度、定位不重复计票、降级降权、采样率契约、算子超时、PSCC 输入相关性、保留策略 |

离线评估脚本（不加载模型即可跑历史任务）：

```bash
python scripts/eval_results.py        # 汇总 data/results 的历史任务
python scripts/eval_calibration.py    # 真实算子 × 受控样本（重压缩/缩放/锐化）
```

---

## 设计说明

**为什么用稳健 z 分数而不是绝对阈值。** 篡改检测的本质是「同一张图内部的不一致」，而不是「这张图和某张参考图的差异」。用中位数/MAD 估计图自身的基线，检测结果就与图像内容、分辨率、压缩强度无关——这是启发式后端能真正区分自然图像与拼接图像的关键。

**为什么 rPPG 是强证据。** 视频合成器不会重现血容量脉搏。真实人脸视频能提取出高 SNR、高周期性的心搏信号；深度伪造视频要么完全提取不到，要么只有微弱、非周期性的伪信号。因此 rPPG 的信号质量（SNR + 周期性）本身就是独立的伪造指标，而不只是辅助特征。

**为什么展示事件而不是思维链。** 模型内部推理既不可验证也不适合作为取证依据。平台只输出**结构化证据**：做了什么、观测到什么、分数多少、由哪个算子得出、可靠性如何。每一条结论都可以回溯到具体的模型输出和产物文件。

**为什么融合要按可靠性加权。** 不同算子的置信度差异很大（原生权重模型 vs 启发式回退）。直接取平均会让低可靠性的算子稀释高可靠性的结论。融合按 `reliability × 配置权重` 加权，并在各模态内先聚合再跨模态合并，避免单一模态主导全局结论。

> ⚠️ 本平台的输出是**自动化取证分流建议**。所有分数来自所列算子的模型输出或启发式分析，仅用于优先级排序。正式司法或行政结论必须经具备资质的人工专家独立复核后方可使用。
