# 本机 Agent、运行环境与 Key 池参考

本页汇总本机 Agent 后端的高级参数与各 CLI 边界、硬件/下载镜像/运行环境修复规则，以及 `.env` Key 池与额度冻结细则。快速上手与防扣费警告见 [用本机 AI 订阅跑](../guide/agent.md)、[硬件、磁盘与维护](../guide/resources.md) 与 [环境变量与 API Key 详解](../guide/env.md)。

## 本机 Agent 后端高级配置与工具边界

### 并发、超时与执行策略（`[llm]`）

- `execution_policy`：限制 LLM 路由后端（`agent-text-preferred` / `api-only` / `agent-only`），完整说明见 [模型路由与自定义端点参考](routing-and-custom-models.md#一次调用是怎么选出模型的)。
- `local_agent_max_parallel`：本机同时活跃的 Agent 进程上限（默认 `4`）。**不要设得比 `--max-parallel-tasks` 小**，否则多余任务在起步处干等。
- `local_agent_timeout_seconds`：单次 Agent 调用超时秒数（默认 `1680`，即 28 分钟）。
- `local_agent_reasoning_effort`：全局覆盖本机 Agent 思考深度（默认留空 `""` 按模型表走，盖不过 `thinking = false`；全局压低可设 `"low"`）。
- `local_agent_exit_on_accept`：交稿通过后是否提前结束 Agent（默认 `auto`，agy / Claude Code / CodeBuddy 启用，Codex、dsh、OpenCode 关闭以保留用量统计；对 Codex 强行设 `on` 会导致本次调用用量记为未知、不进任务报告 token 合计）。
- `local_agent_keep_episodes`：默认 `false`；设为 `true` 排查问题时，**成功调用也会全部留存且不封顶**（同时 Codex 保留自身会话），磁盘会持续增长，查完务必关闭再跑 `finesub agent-clean`。

### 会话档位（`agent_session`）

在自定义预设下用 `[llm.presets.<名>.agent_session]` 按 `"任务组/难度"` 调整同一运行中各次调用的会话复用方式（默认 `per-window`）：

- `per-window`（默认）：一个窗口连同格式修复重试共用一次会话。
- `api`：每次调用全新会话，完全独立（dsh 不支持）。
- `resume`（实验）：整次运行跨窗口续同一会话，历史无上限，长素材易撑满上下文（dsh、OpenCode 不支持）。
- `pseudo-conversational`（已冻结）：整次运行常驻单个 CLI，按整会话记账（报告里逐窗看到 `0 token` 不等于没花钱，且实测常比 `resume` 更贵）。
- **带音视频调用**在任何档位下都单独开一次会话。

### 对话式接手（`conversational`，已冻结但可用）

把任务交给本机已开着的 Claude Code / Codex 会话：将任务组绑到独占组 `conversational-agent` 并使用 `--llm-media text`（仅纯文本）：

- 运行出现提示后 **1 小时内**在已有 Agent 会话里执行 `finesub agent-join` 接手。
- 静默超过 `local_agent_timeout_seconds + 2 分钟`（默认 30 分钟）任务退回等待，执行 `finesub agent-task status` 取回；断线可重跑 `finesub agent-join`，同任务反复退回第 3 次后报错停止。
- 单次回复写不完时，分次写入文件后用 `finesub agent-task submit --text-file <文件>` 提交。

### 各工具补充边界、探测与现场清理

- **agy**：`agy --version` 需 `≥ 1.5.20`（旧版 `agy update`）。全局 hook 会打 `Warning:` 提示但不拦截，只要求 FineSub 自己的只读边界 hook 完好。**Gemini 池**（`AGY_GEMINI`，Helium、Hydrogen 与 Neon 共用，Helium 失败依次由 Hydrogen、Neon 接续）与 **Claude 池**（`AGY_ANTHROPIC`，Sonnet / Opus 共用）分开计量，Claude 池耗尽不影响音视频任务继续用 agy Gemini。
- **Codex**：
  - 独立登录命令为 `finesub agent-codex-login`（`--device-auth` / `--status` / `--logout`；源码运行 `python -m finesub.llm.agent.codex_login`），存在 `user-data` 或源码根 `.agent-codex-home` 下（卸载默认保留除非 `--purge-user-data`）。
  - 沿用 `~/.codex/config.toml` 里选的 `model_provider`——若指向本机代理而端口未监听，判为不可用并切其他候选，**不会悄悄改走直连登录号**。
  - 查不出独立登录状态（`codex login status` 未答上来）时退回个人 `~/.codex` 并提醒一次；靠环境变量 Key 连接的自定义 provider 不碰个人规则，`agent-codex-login` 直接提示不需要登录。
- **CodeBuddy**：
  - 中国站选 Chinese Site、国际站选 International Site；环境变量 `CODEBUDDY_INTERNET_ENVIRONMENT` 可固定为 `internal` 或 `external`。
  - 国际站用户须按自己账号可用模型在 `model_catalog.toml` 加行（随便传一个不存在的 `--model`，报错里列出的才是当前账号可用模型）。
  - CLI 需 `≥ 2.178.1` 才能隔绝个人 `~/.codebuddy/CODEBUDDY.md`，更旧版本照常运行但会读入个人规则并每次提醒升级。
- **dsh（DeepSeek Harness）**：
  - `npm install -g @deepseek-ai/dsh`（需 Node `≥ 24.9`，验证版本 `0.2.2-rc.1`）。仅纯文本，**只能绑按窗口跑的格子**（绑 `api` 或 `resume` 会话档直接报错），不能续会话、无法报告 token 用量，别接慢速限流端点。
  - FineSub 用 dsh 的 `headless` 配置，**不读 `~/.dsh/.credentials.yaml`**（报 `MISSING_CREDENTIAL` 多半因此），把 `DEEPSEEK_API_KEY` 设环境变量或写进 `~/.dsh/.env`。开 `--llm-retrieval native` 时搜索走这把 Key 且**每次搜索扣少量费用**（接自定义网关也走它）。
  - 出厂模型组：`dsh-capable`（`local-dsh-deepseek-v4_1-flash` → `local-dsh-deepseek-v4-pro`）与 `dsh-basic`（`local-dsh-deepseek-v4_1-flash`），无预设自动绑定。
  - **接自定义网关**：在 `~/.dsh/profiles/headless/cordis.patch.yml` 的 `llm-pi-ai` 声明 provider（Key 放 `~/.dsh/.env`），再在 `model_catalog.toml` 登记 `provider_tier = "LOCAL_DSH"` 与 `api_model_id = "<provider>/<model>"`（不想触发搜索扣费设 `supports_native_search = false`）。
- **OpenCode**：需 `≥ 2.3.2`。仅纯文本，不能续会话，没有原生搜索。每次调用用自己的临时配置与数据目录，不读写你的 OpenCode 配置、会话与登录，因此只能用免费模型，付费模型会报不可用。
- **探测、自动停用与现场清理**：
  - `finesub agent-ping [--tier LOCAL_AGY|<池名>] [--timeout <秒>] [--json]`（默认等 120 秒，`--timeout` 可改；耗微量额度，探 CodeBuddy 付费模型扣微量积分，探 `hy4flash-free` 不触发转付费）。
  - 运行中途崩溃先按重试次数重试；同一额度池连续失败两次后自动探测一次，再失败停用 2 小时（`finesub quota thaw agent` 提前解冻）。探测复用同一配置，额度耗尽与配置错误在探测看来相同，遇到停用请先读**实际报错原文**。
  - 失败现场最多保留最近 20 份（成功不留）：`finesub agent-clean` 清空；`finesub agent-clean --all-domains` 跨位置清理（**务必先停掉所有 FineSub 任务**；交互输 `DELETE`，脚本自动化加 `--force`）；`finesub agent-clean --locate '<JSON>'` 按日志定位串查路径（搬盘后也有效，不删文件）。
  - **会话记录与隐私**：每次调用（含失败与 `agent-ping`）记在 `user-data\agent-sessions.jsonl`（清理和搬盘不改动）；除 OpenCode 外，各家客户端还会各自留存会话记录（未单独登录时 Codex 进 `~/.codex`，CodeBuddy 归在 FineSub 工作目录名下），`finesub agent-clean` **不会**删客户端记录，须手动删各客户端 `sessions` 目录或删 `.agent-codex-home` 重登。

## 硬件平台细节、下载镜像与运行环境维护

### 下载镜像与手动覆盖

所有下载文件均有固定哈希校验，某类镜像连续失败自动回退官方源（不影响其他类）。跑 `finesub doctor` 可看 `download` 一行（如 `download cn (自动检测，缓存) pypi=… huggingface=… github=…`）。VPN 导致区域误判或模型下载慢时（只换 PyPI 源管不到模型），可用环境变量覆盖：

- `FINESUB_DOWNLOAD_REGION`：`cn` / `global` / `auto`（默认）。
- `FINESUB_PYPI_INDEX` / `FINESUB_HF_ENDPOINT` / `FINESUB_GITHUB_FILE_PROXY`：分别覆盖依赖包、模型权重、GitHub 文件；设为空字符串 `""` 强制该类走官方源。

```powershell
$env:FINESUB_DOWNLOAD_REGION = "global"     # 当前终端强制走官方源
Remove-Item Env:FINESUB_DOWNLOAD_REGION     # 恢复自动探测
```

### 运行环境核对、重建与新版本提醒

- **手动核对与修复**：`finesub doctor --verify-hashes` 逐文件校验；`finesub setup --repair` 手动重建（有活动任务时不重建）。
- **`config.toml` 的 `[runtime]`**：
  - `integrity_check`：`auto`（默认：新装或升级后，直到成功跑完一次转写前每次都查，转写失败后也查一次）/ `on`（每次转写前）/ `off`（不自动查）。
  - `auto_repair`：`true`（默认：对不上锁时自动按锁重建）/ `false`（只提示不自动重建，不影响首次安装）。
- **外置包与杀毒白名单**：重建会移除直接装进 `runtime` 的包——额外 Python 包请装到外部目录并用 `FINESUB_EXTRA_PYTHONPATH`（`;` 分隔）指过去；文件反复缺失多半被杀毒软件隔离，把 `<FINESUB_HOME>\runtime` 与 `<FINESUB_HOME>\cache` 加入白名单。
- **yt-dlp 自动更新**：给链接的任务会先看 PyPI 上有没有新版 yt-dlp（每天最多一次），有就换上；查不到或下载失败就用已装的。
- **关闭新版本提醒**：安装版每天至多在后台查一次 FineSub 的 PyPI 正式版，绝不自动升级 FineSub。关闭方法：`config.toml` 写 `[cli]` + `update_check = false`，或设环境变量 `FINESUB_NO_UPDATE_CHECK=1`。

### 搬盘、平台与显卡细节

- **首次选盘与搬盘内部细节**：
  - `FINESUB_HOME` 控制 `runtime` 与默认大文件根（设后须一直保留，删掉会回 C 盘重装 `runtime`）；只改大文件首次可用 `finesub setup --dirs-only --data-dir D:\FineSub` 或 `$env:FINESUB_BIG_DATA_DIR = "D:\FineSub"`（仅首次有效，不搬已有数据）。
  - `runtime` 与 `cache\uv` 同盘时硬链接共用存储；单独 `finesub relocate` 把大文件迁去异盘后，C 盘不会腾出 `uv` 缓存空间且目标盘多占约 4–5 GB（总占多 4–5 GB）；要同盘硬链接须连 `runtime` 一起迁（`relocate` → `uninstall` → 设 `FINESUB_HOME` → 重装 `runtime`）。
  - 搬盘前须无运行中任务或安装；中断后重跑 `finesub relocate` 可接续；同一台机子两套安装可对同一目录各跑 `relocate` 共用模型；自建目录联接（`mklink /J`）原样保留不复制；手工挪走大文件后双击新目录里的 `register-location.cmd` 补登记。
- **AMD 显卡**：RX 6700 XT 等近似目标可设 `HSA_OVERRIDE_GFX_VERSION`；多卡用 `HIP_VISIBLE_DEVICES=<编号>` 选独显；结果异常先加 `--device cpu` 对照。
- **Intel Arc 显卡**：设备名 `--device xpu`（写 `--device cuda` 也会自动落上去）；仅人声分离、Silero 辅助与语言重解上卡，**语音识别（`cpu-fallback`）、`--qwen-verify` 尾段校验、说话人分离（`diarization-on-cpu`）与强制对齐留 CPU 属正常**；多卡用 `ZE_AFFINITY_MASK`。
- **双栈判定与支持等级告警**：人声分离与第二模型校验用 PyTorch，语音识别用 CTranslate2，两边各自决定是否上卡，可能部分阶段在 CPU 上跑；PyTorch 用不了显卡时，要跑分离或本地识别的任务在开工前停下（写明 `--device cpu` 或 `--gpu-tier cpu` 才用 CPU），只有 CTranslate2 用不了时照跑并提示；跑在「实验支持」组合上会打 `unverified-accelerator` 告警（不改行为，CPU 路径不打）。
- **源码数据目录隔离**：源码运行默认使用仓库自己的 `.env`、`config.toml` 和 `knowledge/`，不碰 `%LOCALAPPDATA%\FineSub`（设 `FINESUB_CHECKOUT_DATA=0` 切回共用目录）。

## Key 池规则、环境变量与额度冻结

- **`.env` 路径与保护细节**：可用 `FINESUB_ENV_FILE` 指定 `.env` 路径；系统环境变量同名变量优先覆盖 `.env`。Windows 自动 DPAPI 加密（勿删首行 `FINESUB_KEYRING`；`finesub doctor` 的 `env-keys` 报告 `protected` / `plaintext` / `unreadable` 数量；保护失败会退回明文并打 `Warning:`）；Linux / macOS 仅基础混淆。
- **`[providers]` 与 `[pools]` 规则**：
  - `[pools]` 省略或写空列表 `[]` 均按默认规则启用：Gemini Free 取前 2 把，Exa / Parallel / Nimble / Tavily / MOSS Pro / ElevenLabs / Qwen 取前 3 把，**Gemini Paid 默认全部启用**且无推荐上限。
  - `[providers]` 各项不写就是开。`exa`、`parallel`、`nimble`、`tavily` 没填 Key 也会用它们的免 Key 额度，写 `false` 把两种方式一起关掉。
  - **停用整家服务**：写 `[]` **不会停用**，必须把 `[providers]` 对应项设为 `false`（`gemma4_grounded` 复用 `GEMINI_FREE`，也可单独关；只配 `GEMINI_PAID` 或 `execution_policy = "agent-only"` 时不启用 Gemma 4 检索）。
  - 引用 `.env` 不存在的名字直接报配置错误；显式多配超过推荐数量**不截断**，仅打一次告警防风控。
- **Gemini 计数与镜像**：
  - 本地离线计数工具 `tokcount`（约 9 MB）首次跑 LLM 自动下载（自备版本可设 `GEMINI_TOKEN_COUNTER_EXE` 或放 PATH）；装不上退回免费 `countTokens` 接口，再不可用退回本地估算并打告警。
  - `GEMINI_BASE_URL` 仅替换生成接口地址（文件上传、计数与联网检索仍直连 Google；完整代理用 `[api] proxy`）。
- **LLM API 临时过载**：模型与 Key 的组合耗尽临时错误重试次数后，20 分钟内跳过该组合，之后先试一次。音视频文件只能用上传它的 Key 读取，因此遇到冷却直接尝试下一候选模型。没有可用候选时会报错。调试日志里的 `llm api backoff` 记录每次重试前的等待，和请求本身耗时、限流排队分开。
- **各服务冷却时长与 `finesub quota thaw`**：
  - Gemini 纠错模型连续 3 次撞日上限、`gemini-transcribe` 撞 1 次日上限（免费档 300 次/项目/日，付费 Key 按它所在项目的档位）→ 该 Key 在该模型上冻结至太平洋时间零点（其他模型照用）。
  - MOSS Pro 遇 HTTP 402 → 冻结至北京时间零点（本机另记当日时长估免费余量）。
  - 本机 Agent 连续失败且探测失败 → 冻结 2 小时（任一次成功即解除）。
  - 联网搜索的 Key 无效、余额用完或撞限额 → 冻结 1 小时；免 Key 的额度用完 → 按对方说的时长（没说就 1 小时）搁置，改用这家的 Key 或下一家；Gemma 4 撞限额、用 Key 时任何一家的 HTTP 403 不冻结，这条查询换下一把 Key 或下一家。
  - ElevenLabs（Scribe）余额不足 5 分钟 → 冻结至刷新时间（查不到时 24 小时）。
  - 解冻命令：`finesub quota thaw <完整名|前缀|--all>`（前缀支持 `elevenlabs`、`moss-pro`、`GEMINI_FREE`、`agent`、`search`）。解冻对其他运行中的 FineSub 立即生效，只清搁置标记，**不清 MOSS Pro 当天已记用量**，也不增加上游真实额度。
