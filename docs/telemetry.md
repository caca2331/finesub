# 用量遥测（开发者）

`src/finesub/telemetry/` 的开发者文档：数据从哪里来、去敏的规矩、按运行采集的口径、加字段时改哪里。用户看到的说明（收什么、不收什么、怎么关）在
[`manual/guide/telemetry.md`](manual/guide/telemetry.md)，那一页是对用户的承诺：收的东西变了，两边同一次改。收集端（Worker、D1、维护者拉取）在
[`../deploy/telemetry-worker/README.md`](../deploy/telemetry-worker/README.md)。模块分工见 [`architecture.md`](architecture.md) 的 `telemetry/` 一行。

## 收它做什么

- 知道用户实际用哪些模型、通道、走法、开关、转写后端，常转多长的音视频，哪里失败、多慢、哪些子功能有人用。
- 校准 token 估算器（[`experiments/llm-token-usage.md`](experiments/llm-token-usage.md)）：现在只用维护者自己的素材拟合，样本偏。拟合还没接上遥测数据，见
  [`ledgers/llm_followups.md`「前端与分发」](ledgers/llm_followups.md#前端与分发)。
- 不做：自动回写 `token_scale` 或估算系数；给 `tasks.json` 加字段（旧前端会拒）。取舍记录在
  [`ledgers/decisions.md`「用量遥测」](ledgers/decisions.md#用量遥测)。

## 去敏的规矩

**只收数字、枚举与名字，不收文本。** 新字段先过下面几条与 `test_telemetry_collect.py` 的去敏测试（往 fixture 里塞文件名、本机路径、字幕句、网址、key 名、
像网址的自建供应商名、带账号的裸代理、校验错误原文、`config.toml` 的未知键与自定义池名，断言序列化出的整段 JSON 里一个都没有）。

- 抽取按字段名单挑，不整份转发记录（记录里夹着 prompt 与回答）。记录 id、批次 id 现场随机生成，不用由文件名派生的 `task_id`。
- 模型名、预设名、供应商名（内置与用户自建的）照实收；像路径或网址的折叠成 `<local-path>` / `<url>`（`deid.fold_name`：含盘符、反斜杠、以 `/`、`~/`、`./`、`../`
  开头、含 `://`、裸 IPv4、`localhost:端口`、含 `@` 而不是 `模型@日期` 这类版本钉，或在本机确实存在）；`org/repo` 照收。
- key 名一律不收：名单显式排除 `api_key_label`、搜索回退里的 `key_id` 之类字段。
- 代理只取协议：先判有没有 `://`，再映射到闭合枚举，没有协议头的记 `other`。链接只记站点：输入 URL 的主机名匹配内置的公开站点名单，其余记 `other`。
- 用户随手写的文本（旁轨的来源与语言、`--llm-model` 的组名之类）一律映射到固定类别加 `other`，不照收。
- 校验错误只收代码：产生校验错误的地方在旁边的 `validation_error_codes` 里带一个短代码（如 `repeat_id`），原消息列表不动（还要拿去提示模型修答案）；
  代码不设集中登记表，测试保证每条错误都带代码。异常只收类名：`finesub.*` 与标准库的类名，第三方只记顶层包名，不带消息（调度器的 `ItemResult.error_type` / `error_module`）。
- 配置只收已登记的键名：`settings.REGISTRY` 与已知固定表（`[providers]`、`[pools]`、`[llm]` 等）里命中的键名，外加未知键的个数；不收用户自定义的表名。

## 采集的口径

- **一次运行、每个源一条记录**：批量时共用随机的 `batch_id` 与 `batch_size`，LLM 调用是记录里的数组。三个入口（`pipeline`、`correction_translation`、
  `reference_ingest`）开头 `begin`、每个源结束时 `add_source`。`correction_translation` 默认的 `plan` 模式与 `reference_ingest --dry-run` 不算真实运行、不采集。
- **只报这次运行的**：LLM 调用只读 `task-artifacts.jsonl` 里 `created_at` 不早于运行开始的记录（链接输入的任务目录下载完才定，所以按时间不按字节偏移），续跑不重复上报；
  LLM 阶段被复用时不重复上报旧的伪对话会话用量。云端转写的请求计数由 `speech.joint.cache.CallCache.fetch` 按缓存目录记，`stages._record_cloud_calls` 不论阶段成败写进
  run sidecar 的 `cloud_asr`（带写入时刻，遥测只取这次运行写的；批处理的自动重试按条目的开始时刻认作同一次运行、累加；没发请求也没读缓存的运行不写），细节见
  [`joint-asr.md`](joint-asr.md) 里缓存那一行。
- ⚠ **每次运行都带的**：素材时长、字幕长度直方图（采集时从 raw / final SRT 现算，不写进产物）、raw-srt 的后处理计数、转写各阶段的记录。全复用的续跑也会再报一遍，
  分析时按 `transcription.run.stages.*.status`（`reused`）筛。`outcome.elapsed_sec` 从任务入队算起，批量里含排队等待；看真实耗时用各阶段的 `elapsed_sec`。
- `run_count`（`<stem>-metadata.json`）由遥测在每个源结束时加一，所以只数遥测开着时的运行；单独纠错与资料收录没有。
- 警告按进程计数（`reporting.warning_tally`，批量时整批共用一份，经 FanOut 只计一次）；拿不到 reporter 的裸 `print("Warning: …")` 直接 `tally_warning`。
- 每次 LLM 调用的元数据（prompt 版本、思考档与预算、校验结论与错误代码、输入构成 token、修复轮）由公共 helper 写进所有计入 token 账本的响应记录；
  输入构成现在只有纠错窗、准备任务与知识更新有，其余阶段见 [`ledgers/llm_followups.md`「前端与分发」](ledgers/llm_followups.md#前端与分发)。

## 发送

- **启动时发旧的，结束时落新的**（照版本提醒 `finesub_bootstrap/update_check.py`）：`begin()` 起 daemon 线程把 outbox 里攒下的记录发出去（每天至多一次、首次运行不发），
  结束时至多等一小会儿、不阻塞退出；本次运行的记录在结束时同步写进 outbox。这样没有退出时被掐断的竞态。
- outbox 一条记录一个文件（原子写入），发完只删对应文件，并发的进程不会互相覆盖；超过 200 条或 30 天的丢最旧的。一次 POST 至多 20 条、256 KB，记录里不写空值；
  单条仍超上限时截掉调用数组的尾部并标 `calls_truncated`，不整条丢、不堵队列。
- HTTP 复用 `api_http` 的代理解析（国内直连 `workers.dev` 常不通，不走代理样本会偏），但不接它的 `HOST_BREAKER` 与醒目告警；短超时、不跟重定向、失败静默、裸 User-Agent。
  只把收集端自己的 400 / 413 当拒收（删记录），遇 429 等一分钟再发。
- 管理命令（`finesub telemetry status|on|off|show|send|reset-id`）在安装版外壳自己的解释器上跑（可能是 3.10），不经 `run_in_runtime`，运行环境没装或坏了也能关；
  所以这个包的命令面只依赖标准库、`httpx` 与 `finesub.paths`、`finesub.settings`（`test_import_boundaries.py` 钉着），外壳透传 `FINESUB_TELEMETRY_DIR` 与 `FINESUB_CONFIG_FILE`。

## 加东西时改哪里

| 场景 | 遥测这边要做的 |
| --- | --- |
| 新的 LLM 阶段或调用 | 无：记录经公共 helper 写元数据，在 `token_books` 登记后新阶段按名字照收 |
| 改 prompt、加模型或预设 | 无：名字随记录走，Worker 不校验取值 |
| 新的用户选项或配置键 | 配置键进 `settings.REGISTRY` 就自动进键名统计；开关值想上报时在 `collect` 的字段名单与手册遥测页各加一行 |
| 新的警告 | 无：调 `reporter.warning(code, …)`，代码自动计数 |
| 改某个响应记录的形状 | 改遥测抽取；去敏与抽取的测试会红 |
| 改外壳的环境透传或子命令分发 | `FINESUB_TELEMETRY_DIR` 与 `telemetry` 子命令各一行，有测试钉着 |
| 记录结构变了 | 升 `telemetry.SCHEMA_VERSION`；Worker 只查信封（含整数 `schema`），不查取值 |
