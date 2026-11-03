# 压缩鲁棒性停止规则

## won't-do（禁止再开；后人勿重跑）

| 项 | 原因 |
|----|------|
| TruFor 512 放大 / 多尺度 / `native_grid8` | 三次否决；预处理方向关闭 |
| Noiseprint++ | 噪声残差正是 q50 抹掉的东西 |
| band 放宽到 `[0.33,0.59]` / `[0.34,0.59]` | FA 翻倍换 +3pp；test 零余量或破预算（见 `quality-axis-search.json#rejected`） |
| q60–80 full | 类别解释力 > 质量；平坦区已由 smoke 标定 |
| F-3 局部 ghost 加权 | IoU≈0 |
| 未验证模态出决断 | 已硬规则 |
| **CAT-Net 条件接入** | Tp_S@q50 专项 AUC 0.617 / TPR@FA2% 10.1%；输入路径审计无误喂 → **永久关闭** |

## 已否决实验记录

1. **M2-1a** TruFor `short_side_512` — TPR 0.36→0.14；放大有害。
2. **M2-1b** MVSS 多尺度 max — 未过锁定门槛；TPR 涨点用 FA 换。
3. **B1** CAT-Net 融合 — 混合集 AUC≈0.65，融合 q50 TPR 31%→27%。
4. **M2-1c** TruFor `native_grid8` — 两臂构造等价，Δ=0；**FAIL** 非 HOLD。
5. **质量轴 band** — heldout `[0.33]` / full `[0.34]` 产品拒绝；类别分层后假落差消失。
6. **CAT-Net Tp_S 专项** — n=689 AUC 0.617 < 0.80；配对 ΔTPR −25.7pp。

**共同解释：** 推理期技巧 / 工作点微调挖不出 q50·copy_move；根因是双重 JPEG 证据被重编码抹掉。

## 产品口径（定稿）

- **支持（可出 genuine）**：无重编码清晰原件；按类报 splice / copy_move。
- **可分析、阴性不排除**：单次重编码；运行期灵敏度取最差类（copy_move ≈25%）。
- **不在支持范围**：多次重编码；**copy_move × 重编码**（`supported: false`）。
- **禁止**单独报「q50 = 31.2%」。

## 决策树（B2）

| 路线 | 条件 | 动作 |
|------|------|------|
| C | 真实输入多数为无重编码原件 | 收窄口径交付，**B2 永不做** |
| D | 真实渠道探针 **share_quality_le_80 > 50%** | **B2 必需**（须披露 `provenance: self-trained`） |

真实渠道探针（IMD2020 / PS-Battles / 自有 App 导出）是判定 C/D 的**唯一**依据。

## B2 预置方案（探针 go 后直接执行，不再议）

| 项 | 内容 |
|----|------|
| 模型 | MVSS-Net（q50 EER 0.203 < TruFor 0.259） |
| 训练 | CASIA2 **train** 池；拼接到网前：JPEG q∈[45,85] + 30% 二次压缩 |
| 验证 | holdout；**绝不碰 test** |
| 判据（三条同时） | q50·copy_move hard TPR ≥40%；clean·copy_move ≥75%；FA ≤2% |
| 交叉验证 | Columbia + CocoGlide 迁移不掉 >5pp |
| 产物 | `models/mvssnet/ckpt/mvss_aug_q50.pt`；`gates.yaml` 标 `provenance: self-trained` |
| 失败 | 任一判据不达标 → 不进加权，记 won't-do，口径维持现状 |

预期上限：B2 也只能把 copy_move@q50 拉到 ~40%，不是整体好看数字。对外仍按类报。

## 历史条款（仍有效）

- B2 若开启：必须披露 `provenance: self-trained`。
- B1+B2 之后若 copy_move@重编码 hard-TPR 仍 \<40%：停止攻坚，维持收窄口径。
