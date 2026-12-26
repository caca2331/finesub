# 用本机 AI 订阅跑（Agent 模式）

如果你电脑上已经装好并登录了 **Antigravity（agy）**、**Codex CLI**、**Claude Code**、**DeepSeek Harness（dsh）** 或 **CodeBuddy Code CLI**，或者装了 **OpenCode**（不用登录），可以直接让 FineSub 调用它们跑纠错和翻译，消耗你现有的订阅额度，省去单独买 API 的麻烦。

> **注意区分**：本页讲的是让 FineSub **内部**调用本机 AI 订阅跑字幕纠错翻译；如果你想用自然语言发 Prompt，让 Claude Code / Codex / Antigravity **替你操作** FineSub（配参数、跑任务、排错），请看 [让 AI Agent 替你调用与维护 FineSub](use-with-agent.md)。

## 哪些工具能用，各有什么特点

| 工具 | 能否听音看画 | 登录方式 | 一句话建议 |
| --- | :---: | --- | --- |
| **agy**（[Antigravity](https://antigravity.google)） | ✅ 音频 / 视频 | 在 agy 中登录 Google 账号（需 `≥ 1.5.20`） | 出厂自带 `agy` / `agy-hybrid` 预设，配置最省事 |
| **[Codex CLI](https://github.com/openai/codex)** | 仅 GPT-6.3 Astra 能收音频 / 视频，其余纯文本 | 建议给 FineSub [单独登录一次](#codex-单独登录) | 需手动写预设，适合纯文本纠错与知识更新（GPT-6.2 Sol 需 `≥ 0.169.1`） |
| **[Claude Code](https://code.claude.com/docs/en/setup)** | ❌ 纯文本 | `claude /login` | 需手动写预设，支持原生联网检索 |
| **dsh**（DeepSeek Harness） | ❌ 纯文本 | 设环境变量 `DEEPSEEK_API_KEY` 或 `~/.dsh/.env` | 需 Node ≥ 24.9，仅按窗口运行、不支持续会话，别接限速端点 |
| **CodeBuddy Code CLI** | ❌ 纯文本 | 运行 `codebuddy` 登录（独立 CLI，非桌面端自带） | 需手动写预设，注意免费额度与积分扣费规则（见下文） |
| **[OpenCode](https://opencode.ai)** | ❌ 纯文本 | 不用登录 | 用它自带的限时免费模型，见[下文](#5-使用-opencode-的免费模型) |

> **代理与搜索**：`config.toml` 的 `[api] proxy` **不会**传给这些本机工具，它们各自使用自己的代理或系统环境变量。除 OpenCode 外都支持 `--llm-retrieval native` 原生联网搜索（仅 agy 不报来源网址）。

## 快速启用

### 1. 使用 Antigravity（agy）

在 `config.toml` 里写两行即可：

```toml
[llm]
preset = "agy-hybrid"   # 先用 Gemini 免费 API，用完再切 agy；只想纯用订阅改写 "agy"
```

> **agy 使用建议**：虽然 agy 支持传视频，但视频消耗的 token 远高于音频，日常保持默认音频模式即可，只有必须看画面字幕牌时再开 `--llm-media video`。

### 2. 使用 Codex 或 Claude Code

出厂预设没绑定它们，在 `config.toml` 建一个自定义预设（记得把默认媒体设为 `text`）：

```toml
[llm]
preset = "my-agent"

[llm.presets.my-agent]
name = "本机 Codex"

[llm.presets.my-agent.defaults]
media = "text"
retrieval = "native"   # 用 Codex / Claude Code 自带的联网搜索

[llm.presets.my-agent.bindings]
"correction-text/quality" = "local-codex-gpt-6-luna"
"research/quality"        = "local-codex-gpt-6-luna"
"knowledge/quality"       = "local-codex-gpt-6_2-sol"   # 知识更新推荐 Sol，不推荐 Luna
```

换成 Claude Code 时把三行模型名改成 `local-claude-sonnet`（或 `local-claude-opus`）即可。想让 Codex 边听音频边纠错，把模型写成 `local-codex-gpt-6_3-astra`（另绑 `correction-mm/quality`）、`media` 写 `"audio"`（要看画面写 `"video"`），并先[单独登录](#codex-单独登录)。未绑定的 `intermediate` / `efficiency` 格会自动向上沿用 `quality` 的绑定。

`retrieval = "native"` 走订阅自带的搜索，不占搜索服务的免费额度；搜几次由模型自己定，FineSub 限制不了。想改用本地搜索，删掉这一行，或单次加 `--llm-retrieval local`。

#### Codex 单独登录

使用 ChatGPT 账号登录 Codex 时，建议给 FineSub 单独授权一份隔离登录（避免把你个人 `~/.codex/AGENTS.md` 混进字幕任务）：

```powershell
finesub agent-codex-login          # 浏览器授权（无浏览器加 --device-auth）
finesub agent-codex-login --status # 查看状态
finesub agent-codex-login --logout # 退出 FineSub 的独立登录，不影响你自己的 Codex
```

（源码运行请使用 `python -m finesub.llm.agent.codex_login`。）

让 Codex 听音频或看视频时必须先登录这一次：没登录的任务在转写之前就停下，并给出要运行的命令。纯文本任务不登录也能跑。

### 3. 使用 CodeBuddy

先安装独立 CLI `npm install -g @tencent-ai/codebuddy-code` 并运行 `codebuddy` 登录（出厂三个模型针对中国站；国际站与旧版 CLI 边界见 [本机 Agent 后端高级配置与工具边界](../reference/agent-and-runtime.md#本机-agent-后端高级配置与工具边界)）。

在 `config.toml` 里绑定模型（推荐 `local-codebuddy-deepseek-v4_1-flash`，出厂已将它的纠错思考档压低防超时）：

```toml
[llm]
preset = "my-codebuddy"

[llm.presets.my-codebuddy]
name = "本机 CodeBuddy"

[llm.presets.my-codebuddy.defaults]
media = "text"

[llm.presets.my-codebuddy.bindings]
"correction-text/quality" = "local-codebuddy-deepseek-v4_1-flash"
"research/quality"        = "local-codebuddy-deepseek-v4_1-flash"
```

**额度与防自动扣费**：一个 CodeBuddy 登录背后有**两份额度**——免费的 `hy4flash-free` 独享自己的每日免费额度；付费的 `hy4flash` 与 `deepseek-v4.1-flash` 共用同一份积分余额。

> **重要提醒**：`hy4flash-free` 当日免费额度用尽后，默认会自动切到付费的 `hy4flash` 继续跑完（产生积分扣费）。此外，出厂的 `codebuddy-basic` 模型组在 `hy4flash-free` 之后仍排着付费的 `hy4flash` 与 `deepseek-v4.1-flash`（`codebuddy-capable` 本身即付费模型）。如果你想**彻底只用免费额度、绝不扣积分**，必须同时做两件事：
> 1. 在 `user-data\model_catalog.toml` 里关闭 CLI 自动转付费：
>    ```toml
>    [models.local-codebuddy-hy4flash-free]
>    fallback_model = ""
>    ```
> 2. 在 `config.toml` 里把所有绑了 CodeBuddy 付费模型或 `codebuddy-*` 模型组的格子（含 `research`）都**直接改绑单模型 `local-codebuddy-hy4flash-free`**（不要绑 `codebuddy-basic` 组，也不要在自定义组里排入付费候选）。没绑的格子（如 `knowledge`）会回落到 `default` 预设的 Gemini，不扣积分；没配 Gemini Key 时就别开 `--knowledge update`。`hy4flash-free` 能力档偏低，绑上去后启动时提示一行能力档告警属正常。
>
> 设完后，免费额用满会停用 2 小时并报错，绝不偷偷扣积分。注意 `hy4flash-free` 的免费活动截至 **2026-12-31**，到期后若账号不再提供该模型，请改绑 `local-codebuddy-hy4flash`。

### 4. 使用 dsh（DeepSeek Harness）

运行 `npm install -g @deepseek-ai/dsh`（需 Node ≥ 24.9），将 `DEEPSEEK_API_KEY` 设为环境变量或写进 `~/.dsh/.env`（注意 FineSub **不读 `~/.dsh/.credentials.yaml`**），然后在自定义预设里绑 `dsh-capable` / `dsh-basic` 并配 `media = "text"`。搜索扣费与自定义网关写法见 [各工具补充边界、探测与现场清理](../reference/agent-and-runtime.md#各工具补充边界探测与现场清理)。

### 5. 使用 OpenCode 的免费模型

装好 [OpenCode](https://opencode.ai)（需 `≥ 2.3.2`，Windows 上要官网的独立版 exe，npm 装的不认），不用登录，在命令行点名模型：

```powershell
finesub input.wav --stage final-srt --llm-media text --llm-model local-opencode-muse-ember-1_1-free
```

模型是 Muse Ember 1.1。免费是限时的，官方没给截止日期和限额，只说部分地区可用、数据保留 30 天、不用于训练（[官方说明](https://opencode.ai/docs/zen/)，2026-12-22）。
出厂模型组里都没有它，不点名就不会用到；FineSub 也不读你的 OpenCode 登录，所以不会花到你的余额。

被拒时报 `Free usage limit reached`，FineSub 会停用它 2 小时，只点名它的任务报错停下，已完成的窗口续跑时照用。免费额度不大，实测一天里二十来次调用后就开始被拒，长素材别只靠它。这个报错也不一定是额度真的用完，
可以用 `finesub quota` 看到停用项、`finesub quota thaw agent` 提前放回再试。

## 排查、查额度与清理现场

```powershell
finesub agent-ping                      # 逐个发一句极短探测（耗微量额度）
finesub agent-ping --tier LOCAL_AGY     # 只探 agy（也可写额度池名如 AGY_ANTHROPIC）
finesub agent-clean                     # 清空失败排查现场（最多保留最近 20 份）
```

> 并发/超时（`local_agent_*`）、会话档位（`agent_session`）、对话式接手（`conversational`）、客户端会话隐私清理以及各家 CLI 的补充边界，见 [本机 Agent 后端高级配置与工具边界](../reference/agent-and-runtime.md#本机-agent-后端高级配置与工具边界)。底层工具协议见开发者文档 [docs/llm_local_agent.md](../../llm_local_agent.md)。
