# 遥测收集端（Cloudflare Worker + D1）

接收 `finesub.telemetry` 发来的匿名用量记录，存进一张 D1 表；维护者用 `tools/telemetry/pull.py` 拉回本机并删掉线上已拉的行。
用户能看到的说明在 [`docs/manual/guide/telemetry.md`](../../docs/manual/guide/telemetry.md)。

## 它做什么

- `POST /v1/records`：公开。只查信封（1–20 条记录、每条有 32 位十六进制的 `record_id` 与 `install_id`、整数 `schema`、`created_at`，
  整个请求不超过约 257 KB），不查取值：新模型、新开关不用重新部署。`record_id` 已存过的忽略，客户端重发同一批不会重复计。
- `GET /v1/export?after=<seq>&limit=<n>`、`POST /v1/delete {"through": seq, "limit": n}`（`limit` 可省，每次至多删 2000 行）、`POST /v1/forget {"install_id": …}`：只给维护者
  （请求头 `X-Maintainer-Token`）。`forget` 用于处理用户的删除请求：用 `python -m tools.telemetry.pull --token-file <文件> --forget <install_id>`，
  它同时删掉线上与本机已拉回的那台机器的记录。导出一页至多 2000 行、正文合计约 2 MB，大记录多时页自动变小。
- 不存 IP：限流按来访地址只在当次请求里用；`wrangler.jsonc` 关掉了请求日志。

## 部署（一次性）

在本目录下，已 `npx wrangler login`（登录的是哪个 Cloudflare 账号，见下面「免费档的余量」）：

```powershell
npx wrangler d1 create finesub-telemetry              # 把输出的 database_id 填进 wrangler.jsonc
npx wrangler d1 execute finesub-telemetry --remote --file schema.sql
npx wrangler deploy                                    # 先部署：还没设 token 时维护者接口一律 403
npx wrangler secret put MAINTAINER_TOKEN              # 粘贴一串随机值，并存进本机文件（拉取脚本读它）
```

部署后的地址是 `https://finesub-telemetry.<账号子域>.workers.dev`。客户端写死的地址在 `src/finesub/telemetry/upload.py` 的
`_PACKED_ENDPOINT`（异或折叠存放，只为躲开扫仓库的爬虫，不是安全措施），现在指向子域 `spurtcarl`。子域不同就换掉它并随发版发出
（旧版本客户端会继续往旧地址发）：

```powershell
python -c "from finesub.telemetry.upload import fold; print(fold('https://finesub-telemetry.<子域>.workers.dev/v1/records'))"
```

验证第一条记录（本机没设 `FINESUB_NO_TELEMETRY` / `DO_NOT_TRACK`，遥测是开的）：先跑一次任意转写或纠错，让本机攒下一条，然后

```powershell
python -m finesub.telemetry send                      # 应显示 sent 1 以上
python -m tools.telemetry.pull --token-file <存 token 的文件> --keep    # 拉回 data/telemetry/，不删线上
```

之后的日常拉取去掉 `--keep`：拉回、删掉线上已拉的行。

## 免费档的余量

全账号共享，和 `finesub-share`（用 Durable Objects）一起算：每天 10 万次 Worker 请求（被限流的 429、满库的 503 也算），
D1 每天 10 万行写入（删除也算；每插或删一行连同 `record_id` 索引计两行）、500 万行读取，单库 500 MB。

- **正常用量**：每台机器每天至多发一次，一次至多 10 个请求、每个至多 20 条；限流是每个来访地址每分钟 5 个请求，后台发送遇到 429 等一分钟接着发，
  进程先结束的话剩下的第二天再发。
- **库快满时**：存下的记录正文超过 300 MB，公开接口回 503，客户端把记录留在本地；拉取并删掉之后自动恢复（按正文字节计，不看库文件大小：
  SQLite 删行后文件不缩小）。
- **拉取的删除额度**：拉取脚本一次至多删 2 万行（`--max-delete`，约 4 万行写入），分块从旧到新删，积压多时分几天拉完。
- **最坏情况**：有人故意灌数据，一个地址每天就能写约 7200 × 20 = 14.4 万条（约 29 万行写入），超过全账号当天 10 万行的写入额度；
  换着地址刷请求还能把全账号当天 10 万次请求用完，`finesub-share` 当天也就打不开了。库到 300 MB 后不再接收，直到维护者拉取清空。
  要彻底隔开，就把收集端放在单独的 Cloudflare 账号下。

## 测试

只用 Node 自带的东西（`node:test`、`node:sqlite`），不用 `npm install`：

```powershell
node --test test/worker.test.mjs    # Node ≥ 22.13；22.5–22.12 要加 --experimental-sqlite
```

默认的 `python -m pytest` 经 `test/test_telemetry_worker.py` 跑同一组。`env.DB` 是 `node:sqlite` 上的替身，只实现本 Worker 用到的
D1 接口（`prepare` / `bind` / `run` / `all`、`batch` 走一个事务）；真 workerd 与真 D1 只在部署后验证。
