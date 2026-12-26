# 模型路由与自定义端点参考

本页汇总出厂模型 ID、4 层路由引擎与覆盖优先级、进度作废条件、`efficiency` 续跑与媒体回退边界、`thinking` 与弹幕任务组，以及 `model_catalog.toml` 常用配置键、Decisions 服务、打补丁与窗口硬门槛。常用配方、5 个预设与代理入门见 [模型路由与代理](../guide/model-routing.md)；最小 OpenAI 兼容接入示例见 [接入自定义模型与端点](../guide/custom-models.md)。

## 出厂模型 ID 与自定义模型组

命令行 `--llm-model` 或在 `config.toml` 自定义预设/模型组时可直接使用以下出厂模型名：

- **Gemini API**：
  - 免费档：`gemini-free-4-hydrogen`、`gemini-free-4-helium`、`gemini-free-3_8-flash`、`gemini-free-3_6-flash`、`gemini-free-3_5-flash-lite`
  - 付费档：`gemini-paid-3_8-flash`、`gemini-paid-3_5-flash-lite`（挑弹幕 Decisions 专用另见 `gemini-paid-decision-2`）
- **Antigravity（agy）**：`local-agy-gemini-4-hydrogen`、`local-agy-gemini-helium`、`local-agy-gemini-3_8-flash`、`local-agy-sonnet-5_5`、`local-agy-opus-5_5`
- **Codex CLI**：`local-codex-gpt-6_3-astra`（能收音频、视频）、`local-codex-gpt-6_2-sol`、`local-codex-gpt-6_1-terra`、`local-codex-gpt-6-luna`
- **Claude Code**：`local-claude-sonnet`、`local-claude-opus`、`local-claude-haiku`
- **CodeBuddy**：`local-codebuddy-deepseek-v4_1-flash`、`local-codebuddy-hy4flash-free`、`local-codebuddy-hy4flash`
- **OpenCode**：`local-opencode-muse-ember-1_1-free`

将多个候选排成有序回退列表，在 `config.toml` 定义模型组并绑到预设格子：

```toml
[llm.model_groups.my-group]
targets = ["gemini-free-4-hydrogen", "local-agy-gemini-4-hydrogen"]
```

## 什么会作废已完成的进度

- **通常复用已完成窗口**：换预设、模型、模型组、思考档、`difficulty`、`continuity`、`agent_session`、知识库、风格或 prompt 升版都不会作废已提交窗口。
- **切小窗口不合大**：换成上下文更小的模型组、调小窗口上限或改 `--llm-media` / `--output-scale` / `token_scale` 时，已完成窗口照常复用，未完成窗口按新上限拆小。续跑**只会拆小、不会合大**——换成更大模型后想要更少的大窗，须删掉 `<名字>.llm-artifacts/correction-window-plan.json`（代价是已完成窗口全部重做）。
- **何时重做**：
  - 改 `--extra-info`（或同时改 `retrieval`）只重做准备任务，保留已完成窗口。
  - `*-stable.json` 内容变了、切换 `--test-profile`、传 `--no-resume` 或删产物都会重做。
  - JSON 产物损坏或格式不兼容时该层重做（旧文件先备份为 `*.invalid[.N]`）。

## 路由引擎、覆盖顺序与边界

### 一次调用是怎么选出模型的

FineSub 路由分四层：
1. **任务组**：纠错音视频 `correction-mm`、纠错纯文本 `correction-text`、准备任务 `research`、知识更新 `knowledge`、弹幕浓缩 `chat-condense-decisions` / `chat-condense-llm`。
2. **难度档**：`quality` / `intermediate` / `efficiency`。
3. **预设绑定的模型组**：有序候选列表，前一个限流或失败自动退到下一个（格子直接写单个模型名则固定用它、不做回退）。
4. **能力过滤**：跳过缺 Key、额度已满或不支持音视频的候选。全部候选被筛掉时会明确报错并说明原因，绝不静默降质。

补充规则：
- **未绑定格子的回落规则**：本预设内先沿难度往高档找（`efficiency → intermediate → quality`），**本预设内往高档找不到绑定，就回落到 `default` 预设**（`quality` 档只查 `quality` 自己，所以自定义预设常直接绑 `/quality`，`intermediate` 和 `efficiency` 自动沿用）。
- **同名规则**：一个名字既是模型组又是模型名时优先用模型组（仅在优先模型里同时撞上出厂 `gemini-*` 或 `conversational-agent` 时报歧义错）。
- **总闸门 `execution_policy`**：在 `[llm]` 下设置，只限制 **LLM 路由后端**（只能屏蔽、不能新增成员）——默认 `agent-text-preferred` 不限制；`api-only` 禁止调本机 Agent；`agent-only` 禁止调 LLM 外部 API 并关闭 Gemma 4 检索（**云端转写 `--asr`、Exa、Parallel、Nimble、Tavily 仍可发请求**；搭配出厂 `default` 预设会因无可用 LLM 候选而直接报错）。

### 开关、预设与优先模型的覆盖顺序

- **核心开关优先级**：按 **`命令行 > 激活预设 defaults > default 预设 defaults > 内置默认`** 逐项解析（键名 `media` / `retrieval` / `difficulty` / `continuity` / `knowledge` 与整数键 `parallel_windows`；实际生效值记在 `<名字>.llm-artifacts/resolved-switches.json`）。
- **`parallel_windows` 限制**：仅在最终 `continuity` 为 `parallel` 时生效；同一预设里同时写 `parallel_windows` 与 `continuity = "serial"` 启动即报错。
- **`fast` / `agy-fast` 补充**：在它们下面用命令行改 `--llm-difficulty quality` 仍不会打开搜索（预设里其他默认值依然生效）；4 窗并行是上限，实际并发受 `[llm] local_agent_max_parallel` 或 API 限速约束。
- **优先模型覆盖顺序**：**`命令行[任务组] > 命令行[default] > 配置[任务组] > 配置[default]`**。`--llm-model`（主命令与 `knowledge-update` / `knowledge repair/verify/ingest` 均支持）和 `[llm.preferred_targets]` 都是整体换绑、不保留原回退链。裸写 `--llm-model X` 会盖过配置里按任务组的绑定（挑弹幕的两组除外）；只写 `--llm-model research=X` 只换该组，配置里其余组照常生效。

### 额度用尽切 `efficiency` 续跑、媒体回退与检索差异

- **切 `--llm-difficulty efficiency` 续跑的边界**：
  - 免费强模型日额用尽且没配付费 Key 时会停下，不静默降级。
  - 出厂预设下，切 `efficiency` 续跑**只把纠错换成 lite 模型**，准备任务与知识更新仍用强模型组——如果额度在准备任务就用完、或开了 `--knowledge update`，切过去也接不住，只能等额度恢复或配付费 Key。
  - 如果原命令在命令行点名了 `--style`（含 `auto`）或 `--style-mode update`，切 `efficiency` 续跑会被直接拒绝，须先去掉（已开工的任务去掉 `--style` 续跑仍会沿用原风格）。
  - 切 `efficiency` 不会顺带切成纯文本或关搜索。
  - 已记下说话人裁判的任务照旧沿用原裁判；若在准备任务阶段就中断（尚未记下纠错方式），续跑时须先去掉 `--diarize judge-text/judge-audio`。
- **媒体回退与纯文本绑定**：
  - 本地纯音频输入传 `--llm-media video`（且未给 `--llm-video`）会自动降为 `audio` 并提示。
  - **URL 输入只下载了音频**（如加了 `--no-download-video`）或从源码单独跑 LLM 层缺对应媒体文件时，会**直接报错**而不降级。
  - 默认 `audio` 走 `correction-mm` 格：纯文本模型（含所有自定义端点）只绑在 `correction-text` 时会回落到 `default` 预设的 Gemini（用不上你的模型）；钉单模型或在 `agent-only` 下无媒体候选会直接报错；在模型组里则会被跳过。纯文本预设务必在 `defaults` 里写 `media = "text"`。
- **检索选 `native` 还是 `local`**：
  - 追求覆盖面优先 `native`，需要控制搜索预算或限定搜索引擎用 `local`（`local` 有硬次数上限，`native` 只能事后记账）。
  - 出处可核对性：`local` 以及 Codex / Claude Code / dsh / CodeBuddy 的 `native` 均记录真实来源网址，唯独 **agy 在 `native` 下只报搜索词、不报来源网址**（出处会被标成未核实）。

### 网络代理（`[api] proxy`）高级行为

基础写法见 [网络代理：`[api] proxy`](../guide/model-routing.md#网络代理api-proxy)。补充行为与边界：

- **动态生效与不可达熔断**：运行中途修改下一条请求即生效；某 API 地址连续 30 秒连不上会被判不可达——token 计数退回本地估算、联网检索跳过该家、生成与上传每次只试一次即换候选或报错。代理或网络恢复后无需重启，生成调用下一次即恢复，计数与检索最迟 10 分钟内恢复。
- **不涵盖的范围**：模型/软件下载走独立路由（见 [下载镜像与手动覆盖](agent-and-runtime.md#下载镜像与手动覆盖)）；本机 Agent CLI 走各自代理配置。

### 按任务组设思考档位（`thinking`）

思考深度（`low` / `medium` / `high`）可在自定义预设下按 `"任务组/难度"` 单独指定：

```toml
[llm.presets.my.thinking]
"correction-text/quality" = "high"
```

未填格子先在本预设内**往高档找**（`efficiency → intermediate → quality`），本预设内往高档找不到再回落到 `default` 预设，最终回退 `medium`（若上一档是 `high`、低档想保持 `medium` 需显式写出；出厂设置下 `efficiency` 一律 `low`，`research` 与 `knowledge` 的 `quality` / `intermediate` 均为 `high`）。

### 挑弹幕的两个任务组

给旁轨弹幕浓缩单独指定模型时，只认显式点名任务组的写法，不受全局 `default` 影响：

```powershell
finesub ep01.mp4 --stage final-srt --llm-difficulty quality --side-track tracks.json `
  --llm-model chat-condense-llm=local-codex-gpt-6-luna
```

- **出厂候选组**：
  - `chat-condense-decisions` 默认绑 `decisions-default`（`gemini-free-decision-2` → `gemini-paid-decision-2` → `openai-decision-gpt-6-luna` → `typesafe-jev-1_14` → `literal`）。
  - `chat-condense-llm` 默认绑 `condense-llm-default`（`gemini-free-3_5-flash-lite` → `gemini-paid-3_5-flash-lite` → `literal`）。
- **哪些预设默认绑了它们**：`default`、`agy-hybrid`、`fast` 默认绑这两组；`agy` 与 `agy-fast` 未绑（也不回落到 `default`，`auto` 自动走字面匹配）。
- **末尾的 `literal`**：`literal` 是字面匹配而非模型，只能写在模型组 `targets` 最后一项（前面至少一个模型）且仅限这两个任务组。
- **失败行为与补救**：末尾带 `literal` 时，模型答不了的那一分钟退回字面匹配；没有 `literal`（或单绑单模型）则停下报错。因为续跑始终问开工时记在 `<名字>-chat-condensed.json` 里的模型组，停下修不好时可在原模型组末尾补上 `literal` 再续跑；单模型开工的只能删掉 `<名字>-chat-condensed.json` 重做。

## `model_catalog.toml` 配置键与高级自定义

### 常用配置键速查

| 键 | 必填 | 说明 |
| --- | :---: | --- |
| `provider_tier` | ✅ | 服务商标识；本地 Agent 用 `LOCAL_AGY` / `LOCAL_CODEX` / `LOCAL_CLAUDE` / `LOCAL_DSH` / `LOCAL_CODEBUDDY` / `LOCAL_OPENCODE` |
| `api_model_id` | ✅ | 发给服务端的真实模型 ID |
| `max_input_tokens` | ✅ | 接口允许的最大输入 token 数（没有乐观默认，需如实填写） |
| `provider_kind` | | `openai_compat`（默认）/ `anthropic` / `gemini` / `local_agent` / Decisions 三种接口 |
| `base_url` | 视接口 | `openai_compat`、`anthropic` 及非 Gemini Decisions 接口必填 |
| `max_output_tokens` | | 默认 `65536` |
| `context_window` | | **输入与输出共享总预算的模型务必填写**（如 Anthropic / OpenAI）；不填视为输入输出各自独立 |
| `thinking` | | `true`（默认，原样发 `high`/`medium`/`low`）、`false`（完全不发思考参数，**优先于全局覆盖**）、三元映射数组 `["max", "default", "minimal"]` 或三元整数预算 `[24576, 16384, 8192]` |
| `supports_native_search` / `search_request` | | 是否支持 `--llm-retrieval native`（Gemini、本地 Agent、`anthropic` 默认 `true`；`openai_compat` 配了 `search_request` 才为 `true`） |
| `rpm` / `tpm` / `rpd` / `tpd` | | 限速：本地 Agent 的 `rpm`/`tpm` 默认不限，其余默认 `100` / `4M`；`rpd`/`tpd` 默认 `-1`（不限） |
| `capability` / `avoid` | | 能力档（`very-low`/`low`/`medium`/`high` 或 0–100 整数，不写按高算）与不推荐任务组（如 `avoid = { knowledge = "原因" }`）；均不参与路由：用于启动告警，另外 `high`（含不写）的模型回答时没思考也不会自动重问一次 |
| `quota_pool` | | 仅本地 Agent 用：决定哪些模型共用同一份额度（`per-model` 表示独享；agy 与 CodeBuddy 必填） |
| `fallback_model` | | 仅免费/付费孪生模型用：免费额满后自动转付费的目标名，留空 `""` 禁用自动转付费 |
| `token_scale` | | 默认 `1.0`，分词差异修正系数（组内取最大且不低于 `1.0`，只收紧窗口、不影响 API 计费；可参考 `task-report.md` 里的校准建议） |
| `prepare_chunk_tokens` / `window_subtitle_tokens` / `knowledge_chunk_tokens` | | 三道质量规划上限（默认 `50000` / `10000` / `110000`，旧键名 `knowledge_csv_tokens` 已废弃） |

### 自定义端点联网搜索细节

- **Anthropic 接口**：默认 `supports_native_search = true`，但服务端 `web_search` **只在 `--llm-retrieval native` 时发出**（默认检索档 `local` 不走它）。启用时每次调用最多搜 5 次，官方按次收费且搜到内容另计输入 token；遇 `pause_turn` 不续接，直接换组内下一模型；不支持该工具的第三方 Anthropic 兼容端点会失败并提示写 `supports_native_search = false`。
- **OpenAI 兼容接口**：加 `search_request` 内联表（如 `search_request = { enable_search = true }`，不可覆盖 `model` / `messages` / `stream` / `max_tokens` 等保留字段）即开启 `native` 检索；检索记录只记「开了搜索」，**看不到搜到了什么网页**。各家请求体写法与参考价格见 [docs/provider-adapters.md](../../provider-adapters.md)。
- **OpenAI 官方推理模型（o 系列 / GPT-5 等）**：无需特殊配置，遇 `max_tokens` 被拒会自动切为 `max_completion_tokens` 重发并记住。

### 接一个 Decisions 服务（弹幕浓缩用）

出厂已在 `decisions-default` 组内置四条 Decisions 模型（配对应 Key 即启用）：`gemini-free-decision-2` / `gemini-paid-decision-2`（`GEMINI_FREE` / `GEMINI_PAID`）、`openai-decision-gpt-6-luna`（`FINESUB_KEY_OPENAI`）、`typesafe-jev-1_14`（`FINESUB_KEY_TYPESAFE`）。

接入自定义 Decisions 服务时，在 `model_catalog.toml` 登记（`provider_kind` 选 `decision_gemini` / `decision_systemone` / `decision_openai`，按需设 `base_url`、`auth_header` 为 `bearer` / `api-key` / `x-api-key` 与 `max_questions`，Key 按 `FINESUB_KEY_<大写服务名>` 放 `.env`），再在 `config.toml` 建组并绑给 `chat-condense-decisions`：

```toml
# model_catalog.toml
[models.my-decisions]
provider_tier = "my_decisions"
provider_kind = "decision_openai"
base_url = "https://api.example.com/v1/decisions"
api_model_id = "my-decision-model"
max_input_tokens = 64000
max_questions = 400
```

```toml
# config.toml
[llm.model_groups.my-decisions-group]
targets = ["my-decisions", "literal"]

[llm.preferred_targets]
chat-condense-decisions = "my-decisions-group"
```

Decisions 模型与普通模型**不能混在同一个模型组**（读配置即报错），也不能声明音视频或搜索；非 Gemini 模型的保留字数门槛未经标定，每分钟留下的字数可能偏离 150 字（开跑会提示）。

### 给打包模型打补丁、同名覆盖与旧版迁移

- **给打包出厂模型打补丁**：在 `model_catalog.toml` 写同名的 `[models.<出厂名>]`，只写要改的键，其余沿用出厂值（写 `""` 取默认值；模型名含 `.` 时须加引号，如 `[models."my-model-1.5"]`）：
  ```toml
  [models.local-codebuddy-hy4flash-free]
  fallback_model = ""
  ```
- **同名模型组或预设整块覆盖**：在 `config.toml` 里写与出厂同名的模型组或预设，会**整个替换**打包版本（非逐键合并），启动打 `Note:` 列出被覆盖项。
- **旧版 `model_catalog.psv` 迁移**：旧版 `.psv` 已停用；源码环境跑 `python -m finesub.llm.routing.migrate_catalog` 可自动转换为 `model_catalog.toml` 并保留旧文件备份。

### 窗口规划上限、硬门槛与启动告警

- **组内按最小值规划**：三道质量上限（`prepare_chunk_tokens` / `window_subtitle_tokens` / `knowledge_chunk_tokens`）和窗口包络均按**模型组内最小值**规划——混进小窗口或低上限成员会把整组拖小并触发告警，调大须给组内每个成员都写上。
- **`[chunking]` 全局覆盖**：`research_transcript_max_tokens` 与 `max_window_subtitle_tokens`（写 `0` 关闭纠错字幕上限），见 [命令行选项与配置全表](cli-options.md#分块上限覆盖与窗口失败边界)。
- **窗口硬门槛**：启动时只检查**当前 preset 用得到**的模型组（Decisions 组不受此限），直接比 `max_input_tokens` 与 `max_output_tokens`：
  - 最大输入 `< 192,000` 或最大输出 `< 64,000`：打告警提醒。
  - 低于 **`96,000 / 32,000`**：在转写开始前**直接拦下**。
- **媒体开关硬门槛**：这次的 `--llm-media`（默认 `audio`）在绑定的模型里没有一个能接时，在转写开始前**直接报错**（URL 输入在下载前），并提示能用的档，例如 `--llm-media text`；LLM 结果已经跑完的任务不受影响。用 `text` 跑时，没有绑定能听音频的模型不会告警。
- **其他常见启动告警**：「能力档低于下限」（只查 `quality` 格，提醒不拦截）。

> 出厂全部模型原值见 [`model_catalog.toml`](https://github.com/caca2331/finesub/blob/main/src/finesub/llm/routing/model_catalog.toml)；路由引擎与适配器底层契约见 [docs/llm_harness_routing.md](../../llm_harness_routing.md) 与 [docs/provider-adapters.md](../../provider-adapters.md)。
