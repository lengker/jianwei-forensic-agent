# 验收状态（Done 表）

> 更新：2026-11-03 · 单页真相源；每个数字带 source。
> 终端乱码多为 PowerShell 代码页问题；本文件为 UTF-8。

## 支持范围（产品口径）

| 范围 | 定义 | hard-TPR @ band `[0.31,0.59]` | 产品承诺 |
|------|------|------------------------------|----------|
| **支持（可出 genuine）** | 无重编码清晰原件 | splice **90.7%** / copy_move **79.4%** | FA≤1%；类别维 acceptance |
| **可分析、阴性不排除** | 单次重编码（平坦区） | splice **43.4%** / copy_move **11.1%**（miss→0 via sensitivity） | 可跑 pipeline；阴性≠排除 |
| **不在支持范围** | 多次重编码；copy_move×重编码 | copy_move **11.1%** · 无法判定 **88.9%** | 强制提示；genuine 禁用 |

**禁止**再单独报「q50 = 31.2%」——那是 splice/copy_move 混合。

配置无关排序能力（同批分数）：

| 子集 | 类别 | n | AUC | TPR@FA2% |
|------|------|---|-----|----------|
| clean | splice | 311 | 0.996 | 94.5% |
| clean | copy_move | 189 | 0.989 | 90.5% |
| q50 | splice | 311 | 0.907 | 48.5% |
| q50 | copy_move | 189 | 0.830 | 21.7% |

运行期灵敏度取**最差类别**（copy_move）：clean **0.794** / 重编码 **0.111**。

## Done 表

| # | 通道 | 指标 | 目标 | 现状 | source |
|---|------|------|------|------|--------|
| 1 | clean · splice | FA / TPR / inc | ≤1% / ≥90% / ≤8% | **0.2% / 90.7% / 7.1%** ✅ | rescored `[0.31,0.59]` |
| 2 | clean · copy_move | FA / TPR / inc | ≤1% / ≥78% / ≤16% | **0.2% / 79.4% / 15.3%** ✅ | 同上 |
| 3 | q50 · splice | FA / TPR / 无法判定 | ≤2% / ≥40% | **0.8% / 43.4% / 56.6%**（miss=0）⚠️ 观测 | deployed=band+sensitivity |
| 4 | q50 · copy_move | — | supported: false | hard-TPR **11.1%** · 无法判定 **88.9%** · miss=0 | 观测并明示 |
| 5 | columbia | FA / TPR | ≤2% / ≥80% | **1.6% / 98.3%** ✅ | n=121 |
| 6 | aigc · genimage | FA / TPR | ≤5% / ≥90% | **1.04% / 94.7%** ✅ | full |
| 7 | video / audio | decisive | false + 披露 | **decisive_allowed=false** ✅ | |
| 8 | repro / integrity / 文档 | Δ / sha256 / won't-do | 达标 | ✅ | STATUS↔acceptance↔stop-rule |

## 勾选

- [x] 类别维 acceptance / sensitivity.by_category / 报告·前端
- [x] CAT-Net **永久关闭**（Tp_S AUC 0.617；输入路径审计 PASS）
- [x] band 质量轴关闭；won't-do 记档
- [x] per-category.json（`decide_verdict` 唯一入口；q50 hard_miss=0）
- [x] 双压缩误晋升 / 无损容器灵敏度已修；原生栈冒烟四例通过
- [x] acceptance 按最终灵敏度重跑 OK（clean miss 2.2%/5.3% 仍达标）
- [x] B2 预置方案写入 stop-rule（探针 go 后直接执行）
- [ ] 真实渠道探针 ≥200 —— 决定 B2（share_quality_le_80 >50% 才启动）
- [ ] `git init` + 打 v1.0 tag（本机无 Docker 时用原生栈验收即可）

## 停止规则

见 [stop-rule-compression.md](stop-rule-compression.md)。B2 仅在探针显示 **>50% 输入为重编码** 时启动，否则永不做。

## 对外措辞（待探针分布后定稿）

- clean：按类报 splice / copy_move。
- 重编码：按最差类披露「复制粘贴约 11%，阴性不构成排除」；`genuine` 抑制后无法判定 57–89%。
- copy_move@重编码为 **非承诺**。
- 对外口径以 README「适用范围（v1.0）」为准。
