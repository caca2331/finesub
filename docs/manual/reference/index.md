# FineSub 精确参考（Agent 操作入口）

本目录是 FineSub 用户操作的精确规格与边界真相源，供外部编码 Agent 替用户调用、配置、排错时按需查阅，也供进阶用户查表。常规概念、选型对比与首次上手见 [使用手册首页](../index.md)。

## 操作前必守的硬不变量

1. **区分两套入口与数据目录，不要混用**：
   - **安装版（`finesub`）**：个人配置与密钥在 `%LOCALAPPDATA%\FineSub\user-data\`（`.env`、`config.toml`、`model_catalog.toml`、`knowledge\`、`logs\`），运行环境与大文件在 `FINESUB_HOME`（默认 `%LOCALAPPDATA%\FineSub`，大文件搬盘后以 `finesub relocate --show` 为准）。单输入任务目录在 `<大文件目录>\tasks\<名字>-<时间>-<后缀>\`（输入路径未写在选项之前时落到当前目录 `out/`）。
   - **源码运行**：仓库**没有** `finesub` 命令（PATH 上的 `finesub` 只能来自安装版）。配置与知识库默认读写仓库根目录（`.env`、`config.toml`、`knowledge/`、`logs/`，设 `FINESUB_CHECKOUT_DATA=0` 切回共用目录），任务产物落在当前目录 `out/<名字>/`。在 git worktree 里默认重定向回主 checkout，且跳过知识库自动写入（`FINESUB_KNOWLEDGE_WRITE=1` 才写）。命令对照如下（`setup` / `doctor` / `keys` / `relocate` / `uninstall` 只属安装版）：
     - 主管线：`python -m finesub.pipeline`
     - 知识库：`knowledge` → `python -m finesub.llm.knowledge`、`knowledge-update` → `python -m finesub.llm.knowledge.update`、`knowledge-share` → `python -m finesub.llm.knowledge.share`
     - 旁轨与额度：`side-tracks` → `python -m finesub.llm.side_tracks`、`quota` → `python -m finesub.quota_command`、`telemetry` → `python -m finesub.telemetry`
     - 本机 Agent：`agent-ping` → `python -m finesub.llm.agent.agent_ping`、`agent-codex-login` → `python -m finesub.llm.agent.codex_login`、`agent-clean` → `python -m finesub.llm.agent.agent_cleanup`、`agent-join` → `python -m finesub.llm.agent.agent_join`、`agent-task` → `python -m finesub.llm.agent.agent_task_control`
2. **阶段按文件存在性跳过**：改参数直接重跑**不会**重算已有阶段产物；要重跑某一步，必须先按 [重跑与产物清理规则](rerun-and-batch.md#重跑与产物清理规则) 删掉该阶段及下游文件。
3. **默认 `--stage raw-srt`，花额度与写库前先确认**：不写 `--stage` 只出原文字幕，不调用 LLM（但命令行传云端 `--asr` 或 `config.toml` 设了云端 `[asr] backend` 时，转写阶段就会调云端 API，除非命中缓存或传入 `--asr-transcript`）。要出最终中文字幕须加 `--stage final-srt`（会花 LLM 额度）；涉及付费转写/LLM 或 `knowledge` 维护命令加 `--apply` 前先获用户确认。
4. **安装版单输入认回原任务目录**：源路径必须写在所有选项参数**之前**（例如 `finesub input.mp4 --stage final-srt`），启动打印 `Continuing task ...` 才算续跑原目录；显式指定目录用 `-o <SRT 路径>`。
5. **严禁误删两类文件**：绝不删除 `<名字>-cloud/`（已付费云端转写缓存）和用户手改过的精修字幕副本；修改字幕前先另存副本。
6. **配置文件与清单编码**：`.env`、`config.toml`、`model_catalog.toml`、`tasks.jsonl`、`control.jsonl` 一律用 **UTF-8 无 BOM**（Windows PowerShell 5.1 避免用 `Add-Content` 或 `>` 写含中文的行）。
7. **密钥安全**：绝不在聊天记录、日志或提交中写入或回显明文 API Key；需要用户填 Key 时只生成占位模板。安装版用 `finesub keys`（默认打码）验证；源码运行无此命令，跑一次任务看是否报缺 Key。

## 按任务找参考页

按用户诉求或报错命中下面第一列，先打开对应那一页：

| 用户诉求 / 操作场景 | 读取文档 | 涵盖内容 |
| --- | --- | --- |
| 查或调命令行参数、默认值、字幕长短/停留时间锁定、`[chunking]` 上限、重试与对半拆窗 | [命令行选项与配置全表](cli-options.md) | 识别侧与 LLM 侧完整选项表、默认值与锁定边界 |
| 任务报错停下（重试用尽）该重跑、换一家转写还是放行（`--accept-flawed`）、重跑某一步该删什么、批量 `tasks.jsonl`、`queue.jsonl` / `control.jsonl` 实时控队、`--resume-batch`、日志 | [重跑清理与批量控制面](rerun-and-batch.md) | 重试用尽之后的几条路、产物上下游依赖链、完整重跑清理表、批量清单 schema、PS 5.1 避坑与续批优先级 |
| 切转写后端细节、补漏转、强制对齐、`moss-diarization-aligner`、`--asr-transcript`、说话人分离续跑与三个 pass | [转写后端与说话人分离细节](asr-and-diarization.md) | 云端 429/402 策略、`--asr-repair` / `--asr-aligner`、词级 JSON 格式、说话人续跑矩阵、三个 pass 与一步纠错兼认人 |
| 模型 ID、自定义模型组/预设、路由优先级、`execution_policy`、`thinking`、接入自定义端点 `model_catalog.toml`、Decisions | [模型路由与自定义端点参考](routing-and-custom-models.md) | 出厂模型名、路由引擎与覆盖顺序、`efficiency` 续跑边界、配置键速查、补丁与窗口硬门槛 |
| 本机 Agent 后端参数（`local_agent_*`、`agent_session`、`conversational`、各 CLI 边界）、镜像与环境修复、Key 池与冻结 | [本机 Agent、运行环境与 Key 池参考](agent-and-runtime.md) | 各本机 CLI 补充边界与自定义网关、下载镜像变量、`[runtime]`、AMD/Intel 细节、`[providers]`/`[pools]` 与冷却解冻 |
| 知识库 `rendered/` 行文法与 CLI、外部笔记/网页或「待归类」蒸馏入库（`knowledge ingest`）、风格限制、旁轨锁定与告警恢复 | [知识库、资料吸收与旁轨参考](knowledge-and-sidetracks.md) | `[标记]` 与四列竖线格式、命令全表、`knowledge ingest` 三步流与收录判据、旁轨锁定/`side-tracks-media-suspect`/弹幕浓缩回退 |
| Linux / macOS / AMD / Intel 源码安装、补丁版 CTranslate2 | [从源码安装](../guide/source-install.md) | 平台矩阵、ROCm / XPU 安装命令、CT2 报错对照与自检 |
| 字幕组自建共享知识库（Cloudflare Worker / VPS / `relay` / `review`） | [自建共享知识库](../guide/share-server.md) | Worker 部署、签名密钥、三步审核循环与备份搬家 |
| 按报错现象或症状定位原因 | [故障排查速查表](../guide/troubleshooting.md) | 报错 → 对应手册章节路由与提 Issue 清单 |
| 其余常规场景（安装/搬盘/卸载、`config.toml` 总表、产物与 `-annotated.csv` / `spk`、中文只纠错、遥测、Key 申请与防扣费） | [使用手册首页](../index.md) | 第二级功能手册按场景总索引 |
| （仅源码仓库）离线诊断已完成 run、校验失败或知识库健康 | [`agent-tasks/run-audit/SKILL.md`](../../../agent-tasks/run-audit/SKILL.md) | 只读摘要脚本 `extract_digest.py`、双轨道审计流程与归因 |
| （仅源码仓库）把报错现场或精修语料打成桌面 zip | [`agent-tasks/feedback-pack/SKILL.md`](../../../agent-tasks/feedback-pack/SKILL.md) | `pack.py` 的 `debug`/`corpus` 模式、隐私清单与绝不代发边界 |
