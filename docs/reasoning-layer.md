# 分析意见层（reasoning layer）

> 作用：把「一堆算子分数 + 证据不足」变成一份可入库的分析意见。
> 位置：`services/reasoning/`，注入到报告的「分析意见」小节。
> 状态：**已接通并跑通**（网关 `https://maas.qianwenaiapi.com/compatible-mode/v1`）。
> 注意：账号下 `vanchin/deepseek-v4.1-flash` 等 DeepSeek 产品**未开通**（返回 400 The product is not activated），
> 目前实际回答的是 `qwen3.8-max`；DeepSeek 开通后会自动切回（模型链按顺序尝试）。

## 1. 为什么需要它

原来的报告只有数字和一句「证据不足」。真实使用中readability 的缺口很具体：

- 两个算子给出相反结论（如 0.87 vs 0.32）时，报告不说**为什么**会相反、也不说**该信谁**；
- 「无法判定」不说**下一步该查什么**；
- 输入质量、灵敏度、准入筛除这些约束散落在各处，读者要自己拼。

分析意见层用平台**自己的结构化证据**生成这四段：结论、一致性分析、局限与不确定性、建议的人工复核。

## 2. 硬约束（写进代码，不靠提示词自觉）

| 约束 | 实现 |
|---|---|
| 不得改变判定 | 数字、verdict、confidence 全部来自融合层，模型只能复述 |
| 不得编造数字 | 每个数字必须能在证据摘要里找到（含百分比换算），否则**整句丢弃** |
| 不得引入新算子 | 只允许摘要里出现过的算子名 |
| 正文不得暴露起草方式 | 命中 `AI/大模型/生成式/自动生成/DeepSeek/…` 的词被清除；报告正文无任何署名 |
| 不得拖垮任务 | 无 key、超时、JSON 非法、守卫拒绝 → 回落到原模板，任务照常完成 |

透明度放在**机器可读层**：`manifest.json` 的 `extra.narrative` 记录是否启用、丢弃了几行；报告正文与界面不显示。证据链仍然可核验，读者不会被技术细节干扰。

## 3. 配置

```yaml
# configs/reasoning.yaml（不含密钥）
enabled: true
base_url: "https://maas.qianwenaiapi.com/compatible-mode/v1"
model: "vanchin/deepseek-v4.1-flash"      # 首选；未开通时自动降级
fallback_models: ["vanchin/deepseek-v4.1-flash-1017", "vanchin/deepseek-v4-pro",
                  "qwen3.8-max", "qwen3.8-omni-flash"]
response_format: "json"
extra_body: {enable_thinking: false}      # 关键：否则单次调用 >45s 超时
max_tokens: 800
timeout_sec: 45
```

### 两个实测坑

1. **思考模式必须关掉**：Qwen3 默认先"想"一轮，同一提示 9s → >45s 超时（`enable_thinking: false`）。
2. **网关会列出未开通的模型**：`/models` 有 100+ 个条目，但只有部分能调用；模型链按顺序 400 → 下一个，不会因为首选不可用而丢结果。
3. **JSON 模式要求提示里出现 "json"**：Qwen 兼容模式会直接 400，客户端会在收到该错误后**去掉 `response_format` 重试一次**。

密钥只走环境变量或 `.env`（已 gitignore）：

```
LLM_API_KEY=sk-...
LLM_BASE_URL=          # 网关不是官方地址时填这里
LLM_MODEL=             # 覆盖模型 id
```

自检：`GET /api/models` 返回 `reasoning: {enabled, has_key, base_url, model}`。

## 4. 已验证的行为

| 场景 | 结果 |
|---|---|
| 正常回答 | 生成「分析意见」小节，四段结构化文本 |
| 编造数字（"73% 的像素被篡改"） | 该句丢弃，其余保留 |
| 数字口径不一致（写 11% vs 证据 11.1%） | 丢弃——实测被拦下 |
| 出现"AI/大模型"字样 | 清除后入文 |
| 无 key / 超时 / 非 JSON | 回落模板，任务完成 |

测试：`tests/test_reasoning_narrative.py`（10 条）。

## 5. 待办

1. **提供正确的网关 base URL**（当前 key 形如 `sk-ws-…`，不属于 DeepSeek 官方端点），或换新 key；
2. 模型 id 按网关实际名称填写（"deepseek v4.1 flash" 若不在网关目录里会 404）；
3. 接入后再跑一次 `smoke_channels.py`，确认 `GET /api/models` 的 `reasoning.enabled=true` 且任务报告里出现「分析意见」。