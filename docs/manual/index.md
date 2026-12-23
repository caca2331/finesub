# FineSub 使用手册

欢迎使用 FineSub。这份手册按**「先跑通，再按需查，细节给 Agent 或进阶查表」**分成三级，不需要从头看到尾。

![FineSub 手册阅读路线](assets/manual-levels.svg)

> 不想记命令行参数和手写配置文件？直接看 [让 AI Agent 替你调用与维护 FineSub](guide/use-with-agent.md)，用自然语言让 Claude Code / Codex / Antigravity / Cursor 替你操作。

---

## 第一级：快速上手

刚接触 FineSub？按顺序看这四页即可跑出第一份中文字幕，只留首次跑通必需的步骤：

1. [上手总览](quickstart/index.md) —— 电脑配置要求与三步路线图
2. [安装 FineSub](quickstart/install.md) —— Windows x64 安装与 `finesub doctor` 自检
3. [接入 AI 纠错翻译](quickstart/setup-ai.md) —— 配置网络代理（如需要）与免费 Gemini API Key
4. [跑出第一份中文字幕](quickstart/first-subtitle.md) —— 拿 5 分钟片段试跑、找到成品 SRT 与断点续跑

---

## 第二级：完整功能手册

跑通第一份字幕后，遇到具体需求再来查对应这一页。

### 核心工作流

| 主题 | 你能在这里查到什么 |
| --- | --- |
| [运行产物与阶段控制](guide/outputs.md) | 每个文件是干什么的、`--stage` 怎么选、用 `-annotated.csv` 抽查低置信行、改字幕与常用重跑 |
| [转写后端选择](guide/asr-backends.md) | 本机 Whisper、本地 MOSS 与云端五家（MAI2 / Scribe / MOSS Pro / Qwen / Gemini）怎么选、费用与防扣费 |
| [说话人分离](guide/diarization.md) | 多人对谈自动分轨（`--diarize`）、按人导出原文、读懂说话人（`spk`）列与商用许可署名 |
| [中文素材处理](guide/chinese.md) | 中文视频只纠错不翻译、忠实版 vs 润色版、统一简体与推荐后端 |
| [批量处理](guide/batch.md) | 一次跑多个视频、任务清单（`tasks.jsonl`）写法与断点续批 |

### 进阶增强

| 主题 | 你能在这里查到什么 |
| --- | --- |
| [知识库与翻译风格](guide/knowledge.md) | 记住主播专名与游戏译名、下载游戏专名表、固定翻译风格、精修字幕回喂与社区共享 |
| [背景媒体与直播弹幕（旁轨）](guide/side-tracks.md) | 陪看直播喂入作品字幕与直播弹幕，区分作品原声与主播吐槽 |
| [自建共享知识库](guide/share-server.md) | 用 Cloudflare 信箱或自托管服务器给字幕组搭建共享词库 |
| [让 AI Agent 替你调用与维护 FineSub](guide/use-with-agent.md) | 通过自然语言 Prompt 让 Claude Code / Codex / Antigravity 替你操作 FineSub（含 6 组示例与源码任务包） |

### 模型、路由与本机订阅

| 主题 | 你能在这里查到什么 |
| --- | --- |
| [模型一览与选型](guide/models.md) | Whisper 模型对比、人声分离与二次校验、各家 LLM 的实际使用体验 |
| [模型路由与代理](guide/model-routing.md) | 切换模型方案（预设）、平衡质量与额度（难度档）、长视频快速粗纠与配置 `[api] proxy` |
| [接入自定义模型与端点](guide/custom-models.md) | 接 DeepSeek、OpenRouter 或自建 OpenAI / Anthropic 兼容接口的最小闭环 |
| [用本机 AI 订阅跑](guide/agent.md) | 让 FineSub 内部调用 Antigravity / Codex / Claude Code / dsh / CodeBuddy 订阅（或 OpenCode 的免费模型）替代 API 额度 |

### 配置、硬件与排查

| 主题 | 你能在这里查到什么 |
| --- | --- |
| [参数调优参考](guide/tuning.md) | 调整字幕长短、停留时间、直接传视频链接与大致耗时 |
| [环境变量与 API Key 详解](guide/env.md) | `.env` 账户级加密、多把 Key 池化、各家 Key 申请与额度解冻 |
| [硬件、磁盘与维护](guide/resources.md) | 显卡支持与五档位、大文件搬盘、`config.toml` 总表、升级清理与卸载 |
| [从源码安装](guide/source-install.md) | Linux / macOS / AMD / Intel 显卡用户与开发者的源码安装及补丁版 CTranslate2 |
| [故障排查速查表](guide/troubleshooting.md) | 按报错和现象快速定位解决办法，以及提交 Issue 的准备清单 |
| [匿名用量数据（遥测）](guide/telemetry.md) | 收什么、不收什么、什么时候发，怎么查看待发数据、怎么关 |

---

## 第三级：精确参考（供 Agent 与进阶查阅）

把全量选项表、重跑清理矩阵、JSONL / TOML 精确契约与边界规则集中在这里，既供编码 Agent 按需直读，也供进阶用户查表：

| 参考页 | 内容 |
| --- | --- |
| [精确参考总入口（Agent 路由页）](reference/index.md) | 操作硬不变量 + 按用户诉求直达各参考页的触发词路由表 |
| [命令行选项与配置全表](reference/cli-options.md) | 识别侧与 LLM 侧完整选项表、默认值与 `[chunking]` 边界 |
| [重跑清理与批量控制面](reference/rerun-and-batch.md) | 产物依赖链与完整重跑清理表、`tasks.jsonl` / `control.jsonl` / `--resume-batch` 契约 |
| [转写后端与说话人分离细节](reference/asr-and-diarization.md) | 补漏转、强制对齐、`moss-diarization-aligner`、`--asr-transcript`、说话人续跑矩阵与三个 pass |
| [模型路由与自定义端点参考](reference/routing-and-custom-models.md) | 出厂模型 ID、路由引擎与覆盖顺序、`model_catalog.toml` 配置键、Decisions 与窗口硬门槛 |
| [本机 Agent、运行环境与 Key 池参考](reference/agent-and-runtime.md) | `local_agent_*`、`agent_session`、各 CLI 边界、下载镜像、`[runtime]`、AMD/Intel 细节与 Key 池规则 |
| [知识库、资料吸收与旁轨参考](reference/knowledge-and-sidetracks.md) | `rendered/` 行文法、命令全表、`knowledge ingest` 操作规范、风格与旁轨锁定/告警恢复 |

---

## 实战示例与效果演示

- [示例总览与图文教程](../../examples/README.md) —— 日语直播切片、多人陪看旁轨、批量处理手把手走一遍
- [交互式效果对比页](../../examples/showcase/index.html) —— 用浏览器打开，直接对比原生 Whisper、稳定化与 LLM 精修中文的效果

> 想了解底层算法、架构设计与实验基线？请看 [开发者说明](../../README_DEV.md) 与 [docs/README.md](../README.md)。
