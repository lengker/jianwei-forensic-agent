# v1.0 发布核对表（docker 实跑 + tag）

> 状态：代码侧已收口（acceptance OK、单测全绿、判决唯一入口）。本文只覆盖发布前最后两步。
> 唯一未完成的外部依赖：真实渠道探针（数据未到位）。它**不阻塞**发布，只决定 B2 是否启动。

---

## 0. 准备

```powershell
$env:API_KEY = (python -c "import secrets;print(secrets.token_urlsafe(24))")
# 记下这个 key，UI 首次上传需要它（浏览器端在 X-API-Key 头里带）
```

`API_KEY` **必填**：`HOST=0.0.0.0` 时 `apps/api/main.py` 的 lifespan 守卫会拒绝启动，compose 用
`${API_KEY:?...}` 在更早一层就报错退出（避免容器 crash-loop 而看不出原因）。

---

## 1. 构建（本地验证 Build Context 已瘦身）

```powershell
# 应在 10 秒内完成并显示很小的 context 体积；若上 GB，说明 .dockerignore 没生效
docker compose -f infra/docker-compose.yml build api
```

`.dockerignore` 已排除：`eval/data`（1.5 GB）、`eval/derived`、`eval/reports`、`eval/manifests/*.jsonl`、`models/`、`data/`、`.cache/`、`node_modules`、`.next`、`.git`。
**保留** `eval/*.py`——`eval/calibrate.py` 是运行期依赖（`apply_calibration`），别整个目录排掉。

---

## 2. 起栈

```powershell
docker compose -f infra/docker-compose.yml up -d
docker compose -f infra/docker-compose.yml ps   # 六个服务，api/web 应为 healthy
```

关键点：

| 项 | 期望 |
|---|---|
| `api` 健康检查 | `curl -fsS http://127.0.0.1:8000/health` |
| `web` 健康检查 | `node -e fetch(...)`（alpine 无 curl） |
| `models` 挂载 | `../models:/app/models:ro`（只读；原 `./models` 指向 `infra/models`，路径是错的，已修） |
| `OFFLINE` / `HF_HUB_OFFLINE` | `1`，禁止运行期下载权重 |
| uvicorn | `--proxy-headers --forwarded-allow-ips *`（否则经 nginx 的请求 client IP 是代理地址） |

---

## 3. 冒烟（4 条，全绿才算过）

```powershell
# ① 健康与目录
curl -H "X-API-Key: $env:API_KEY" http://127.0.0.1:8000/health
#    -> catalog.status=ok, auth.api_key_enabled=true

# ② 经 nginx 上传（这条最容易翻车：无 API_KEY 时中间件 403）
curl -X POST http://127.0.0.1/api/jobs -H "X-API-Key: $env:API_KEY" `
     -F "file=@apps/web/public/samples/sample_photo.jpg"

# ③ 结果与证据链
curl -H "X-API-Key: $env:API_KEY" http://127.0.0.1/api/jobs/<job_id>
#    -> fusion.sensitivity / quality_profile / gated_tools 齐全
#    -> data/artifacts/<job_id>/manifest.json 存在且 sha256 与产物一致

# ④ 前端
# 浏览器开 http://127.0.0.1/ ，上传同一张图，检查：
#    verdict 徽标 / 输入压缩质量 / 检出灵敏度 / 按类检出率 四块都在
```

**② 的设计说明**：`LocalOnlyWhenUnsecuredMiddleware` 在无 `API_KEY` 时只放行 loopback 写入。
docker 里 nginx→api 的源地址是私网 IP，所以"无 key + nginx"必然是 403。这不是 bug，是预期；结合
`--proxy-headers` 后，真实客户端 IP 会透传，本机浏览器访问是被允许的，局域网访问需带 key。

---

## 4. 拒发条件（任一命中就别打 tag）

- `catalog.status != ok`（有权重没挂上 → 会静默降级成 heuristic）
- `/health` 的 `auth.api_key_enabled=false`（说明 key 没生效）
- `manifest.json` 缺 `config_sha256` 或产物 sha256 不匹配
- 报告里缺「检出灵敏度」或「按类检出率」
- `docker compose logs api` 出现 `event bus redis unavailable`（栈内不该出现，Redis 是容器内服务）

---

## 5. 打 tag

```powershell
python -m pytest tests/ -q                     # 预期 190+ passed
python scripts/check_acceptance.py             # 预期 PASS（q50 行 observe）
git add -A
git commit -m "release: v1.0 — image forensics with quality-aware verdicts"
git tag -a v1.0 -m "v1.0: clean 90.7/79.4; re-encoded 43.4/11.1 (genuine suppressed); aigc FA 1.04/TPR 94.7"
git push && git push --tags
```

tag message 里带数字，是为了让以后任何人 `git tag -n99` 就能看到 v1.0 到底承诺了什么。

---

## 6. 发布材料（与代码同版本）

| 文件 | 作用 |
|---|---|
| `README.md` 适用范围（v1.0） | 对外承诺的 2×2 表 + "重编码输入不给 genuine" 声明 |
| `docs/STATUS.md` | Done 表 + 权威数字 + source |
| `docs/stop-rule-compression.md` | 三次否决 + won't-do + B2 预置方案 |
| `eval/acceptance.yaml` | 类别维门槛（含 `q50.copy_move: supported: false`） |
| `eval/reports/per-category.json` | 四格权威数字 |

---

## 7. 发布后第一件事

真实渠道探针（IMD2020 / PS-Battles / 自有设备过真实 App）→

```powershell
python scripts/eval_per_category.py <runs.jsonl> --json-out eval/reports/channel-probe.json
```

`share_quality_le_80 > 50%` → 启动 B2（方案见 `stop-rule-compression.md`）；否则 v1.0 口径长期有效，B2 永不做。