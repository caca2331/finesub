# 窗口规划、预算与音视频剪辑

- **职责**：`stable.json` 段加载、窗口拆分与质量护栏、边界与重叠规则、三级 token 计数与截断、音视频剪辑与 `video->audio` 安全网、全部 prompt 注入上限与 `OutputCutOff`；不涉及窗口续跑计划 refit 规则或输出 CSV 校验。
- **改这里时还要看**：续跑计划重建与 pre-split 见 [`resume-and-invalidation.md`](resume-and-invalidation.md)，`countTokens` 连不上时见 [`transport-and-timeouts.md#连不上的-host-与代理隧道`](transport-and-timeouts.md#连不上的-host-与代理隧道)，旁轨 1/3 护栏见 [`side-tracks.md`](side-tracks.md)，双层行模型见 [`speaker-judge.md#开关窗口与分层模型`](speaker-judge.md#开关窗口与分层模型)。
- **主代码入口**：`src/finesub/llm/chunking.py::plan_correction_windows`、`src/finesub/llm/injection_budget.py::render_knowledge_entries_block`、`src/finesub/llm/token_truncate.py::truncate_to_token_window`、`src/finesub/llm/clip_prefetch.py::WindowClipPrefetcher`。
- **关键搜索词**：`max_window_subtitle_tokens` `prompt_input_limit` `output_limit` `WINDOW_PLANNING_CONTEXT_RESERVE_TOKENS` `FAST_FILL_INPUT_RESERVE_TOKENS` `injection_block_token_limit` `tokcount` `HeuristicTokenCounter` `token-count-heuristic` `GEMINI_TOKEN_COUNTER_EXE` `FINESUB_KB_SLIM` `GAME_GLOSSARY_BLOCK_TOKENS` `OutputCutOff` `media_downgrade` `window_plan_report` `forced_even_boundary` `parted`
- **待瘦身**：本文超过 20 KiB（子文件目标 5–15 KiB）。改本文时，顺手把改到的那几节按[写文档的规矩](../README.md#写文档的规矩)「开发文档以提升 agent 的工作效率为目标」一条瘦身（代码看得见的换成 `src/` 指针，读数挪进 `experiments/`）；整份降到 15 KiB 以下后删掉这一行。

---

## 输入段序列与窗口规划

### 纯加载段序列与双层边界

- `src/finesub/llm/chunking.py::load_segments_from_stable_json` 是纯加载，读裁判层行序列（`stable_rows.read_rows`），源序号按位置顺次编号。旧确定性预合并（`premerge.py` / stabilize profile 3）已随全局 DP 分句器删除，决策台账见 [`../ledgers/decisions.md#确定性预合并与切点锚定的决策记录2026-07`](../ledgers/decisions.md#确定性预合并与切点锚定的决策记录2026-07)。
- 窗口规划始终在裁判层完成，**不随说话人标签变化**（规划估算用不含 `turn` 列的纯 CSV）。纠错期消费的成品层行模型见 [`speaker-judge.md#开关窗口与分层模型`](speaker-judge.md#开关窗口与分层模型)。

### 规划包络与输出估算

- **输入与输出包络不是常量**：`src/finesub/llm/routing/config.py::planning_limits_for` 与 `src/finesub/llm/routing/capabilities.py::correction_planning_limits` 从绑定模型组的 catalog 行动态计算：
  - `prompt_input_limit`：组内最小 `min(max_input_tokens, context_window - output_reserve)` 再除以组 `token_scale`（`token_scale` 下限钳在 `1.0`，绝不因本地偏估而放松安全上界）。纠错格的 `output_reserve` 为预计输出 `output_scale * output_coefficient * cap`（不再按声明输出上限扣减，owner 2026-09-04）。
  - `output_limit`：组内最小 `max_output_tokens`。
  - **已删独立上下文上限检查**：因输入包络已扣除输出，`输入 + 预期输出 <= context_window` 按构造成立（`src/finesub/llm/token_budget.py::validate_correction_budget`）。
- **预期输出估算**：`src/finesub/llm/routing/profiles.py::expected_output_tokens` 按 `output_scale * output_coefficient * csv_tokens` 计算（替代旧启发式）。常规窗口要求估算 `<= window_output_budget(limits, fast=False)`（由 `WINDOW_OUTPUT_FILL_RATIO` 与 `WINDOW_OUTPUT_SLACK_TOKENS` 算出）；快速模式收紧为 `window_output_budget(limits, fast=True)`（`FAST_OUTPUT_FILL_RATIO` 与 `FAST_OUTPUT_SLACK_TOKENS`）。真实 API 请求仍发 `output_limit`（`src/finesub/llm/token_budget.py::requested_output_limit`）。
- **媒体 token 速率**：`src/finesub/llm/chunking.py::media_tokens_per_second` 按剪辑时长（含 padding）计——音频取 `ModelLimits.audio_tokens_per_second`，`media=video` 叠加 `video_tokens_per_second`（`VIDEO_TOKENS_PER_FRAME_LOW` 或 `VIDEO_TOKENS_PER_FRAME_HIGH` × `VIDEO_SAMPLE_FPS`；若该格存在仅支持高分视频的候选如 agy，则 `video_high_resolution=True`）。

- **一次调用装得下的音频（`ModelLimits.max_audio_seconds`）**：有的模型按秒数而不是 token 限制音频（现在只有 Codex 的 GPT-6.3 Astra，catalog 的 `max_audio_seconds`）。取绑定组里写了它的成员的最小值，没人写就不限；带音频或视频的窗，剪辑（含 padding）超过它就多分一窗，快速模式放不下就回到多窗，续跑复用旧计划时超过它的窗发车前预拆；带音频的说话人裁判超过它就把这一窗对半切（只切一层：纯文本纠错的窗不受它限制，长过它两倍的窗两半仍放不下，裁判记失败、留声学标签）。

### 均匀拆分算法与质量护栏 `max_window_subtitle_tokens`

`src/finesub/llm/chunking.py::plan_correction_windows` 采用「先估窗数、再均匀放切点、最后实测校验重排」流程：

1. **段质量与前缀和**：对全量 CSV 做一次 `countTokens` 按字符占比折算每段文本 token，加该段到下一段起点的媒体 token（有旁轨时按起始时间把旁轨项全额压到对应段 mass）。
2. **估算初值 `k0`**：取输出约束、质量护栏与输入约束的最大值。输入容量扣除 `WINDOW_PLANNING_CONTEXT_RESERVE_TOKENS`（`src/finesub/llm/routing/config.py`，覆盖静态 prompt、context pack、advice 台账、请求笔记、搜索块与词条块的最坏总和）、重叠与两端 padding。**不变式**：research 与 correction 两侧必须传入相同 reserve、护栏与旁轨参数，以保窗口 id 一致。
3. **放切点与 `k+1` 重排**：在均匀 mass 目标点半径 `0.4 * n / k` 内由近及远 snap 到合理边界，每窗再用真实 `countTokens` 校验，并在此再硬查一次质量护栏；任一超限即 `k+1` 全局重排（保持均匀），至多试到 `k0 + 16` 后报错；单段放不下直接抛 `ValueError`。发生过重排时写 `window_plan_report` artifact（分 `research`/`correction` 两阶段）。
4. **质量护栏 `max_window_subtitle_tokens`**：单窗 `<asr_result>`（核心 + 重叠；旁轨按 1/3 计入 `CorrectionBudget.guard_tokens`，详见 [`side-tracks.md`](side-tracks.md)）的独立质量上限——防止窗口虽装得下输出但过长导致翻译质量退化（设计依据见 [`../ledgers/llm_design_notes.md#纠错窗口字幕上限的决策记录2026-11-0708`](../ledgers/llm_design_notes.md#纠错窗口字幕上限的决策记录2026-11-0708)）。
   - 解析顺序：显式传参 / `config.toml [chunking] max_window_subtitle_tokens`（`0` 关闭，负值硬报错）压过组值；未指定时取纠错格绑定组各 catalog 行 `window_subtitle_tokens` 的最小值（未声明行按 `ModelLimits.max_window_subtitle_tokens` 计）。注意：输出预留按组值算，显式配置不进预留。
   - **风险提示**：旧硬编码输入上限已删除，大窗口模型组唯一还在限制每窗字幕量的就是这道护栏；设 `0` 后窗口尺寸仅随输出上限与系数走，质量风险不再受控。
5. **几何解耦**：research 与 correction 允许不同窗口几何；research 笔记按 source-id 区间重映射，`research-context.json` 的 `planning` 字段只作审计。

### 窗口结构、重叠与边界规则

- **物理重叠（`overlap_segments`）**：`src/finesub/llm/chunking.py::overlap_count_for_boundary` 取边界前 `OVERLAP_WINDOW_SECONDS`（`src/finesub/llm/routing/config.py`）内开始的段数，纯内容驱动、**无下限**，并 clamp 到上一窗长度以内。边界落在大空白后重叠为 0 是预期行为（拼接不跨大空白，连续性由只读前文承担）。重叠区拼接时保留上一窗输出，见 [`validation-retry-and-merge.md#核心区拼接与覆盖核对`](validation-retry-and-merge.md#核心区拼接与覆盖核对)。
- **只读前文（`preceding_segments`）**：`src/finesub/llm/chunking.py::preceding_context_for_boundary` 取窗口（含重叠）前最多 `PRECEDING_CONTEXT_MAX_SEGMENTS` 条 raw ASR。**故意不设 gap-stop**：大空档后冷启动风险最高，负时间戳让模型自行权衡远近。首窗为空；`-a` 半窗继承父窗，`-b` 半窗回看父窗尾部。纯输入、不翻译、不影响 clip 区间。
- **合理边界（`is_reasonable_boundary`）**：`src/finesub/llm/chunking.py::is_reasonable_boundary` 优先自然句末标点或静音（`even_sentence_or_gap_boundary`）；半径内无合适点则强切并标记 `forced_even_boundary`。
- **禁止切开同时说话的行**：`is_reasonable_boundary(..., parted=line_groups.parted(segments))`（`src/finesub/subtitles/line_groups.py::parted`）禁止在会拆散不同 `group_key`（云端 `line_speaker` 或本地 `overlap_lane`）时间重叠行的位置切窗，即使上一行以句末标点结尾也不行；全被排除时才强切。该规则由纠错窗规划、`split_window_in_half` 与说话人裁判半窗三处共用。无 `group_key` 的任务不受影响。

---

## Token 计数与截断

### 三级 Fallback 计数链 `default_token_counter`

`src/finesub/llm/token_budget.py::default_token_counter` 按 **本地 `tokcount` → `countTokens` API → `HeuristicTokenCounter`** 顺序回落，逐文本 sha256 缓存；`FallbackTokenCounter.source` 必须记录实际应答层级而非静态链名，以区分启发式估算导致的边界差异。

- **1. 本地 `tokcount`（`LocalGeminiTokenCounter`）**：
  - Go 二进制内嵌 Gemma 3 SentencePiece 词表，离线、免配额、首次运行不联网（源码在 `tools/tokcount/`）。进程内按 binary 路径共享懒启动 stdio server，空闲自动退出并在下次计数透明重启；连续重启失败进入指数退避冷却（`LOCAL_COUNTER_RETRY_SECONDS` 起翻倍，封顶 `LOCAL_COUNTER_RETRY_MAX_SECONDS`）。
  - 自动加 `LOCAL_COUNTER_API_OFFSET` 对齐 Gemini API 的 `contents` 外壳，使本地与 `countTokens` 逐字一致。本地在位时**默认 dry-run 无需联网与 API key**。
  - **二进制来源**：源码 checkout 读未跟踪的 `bin/` 目录；发布版由 `runtime-manifest.json` 下载到托管目录，启动器经 `GEMINI_TOKEN_COUNTER_EXE` 注入（`src/finesub_bootstrap/environment.py::token_counter_overrides`，优先级：显式环境变量 → 系统已有 → 托管）。**唯一装不上也照跑的托管工具**，失败仅警告不阻断。
- **2. `countTokens` API（`GeminiCountTokensCounter`）**：
  - 完全免费、不消耗生成配额（key 仅鉴权）。时限见 `COUNT_TOKENS_TIMEOUT`，仅连接阶段失败隔 `COUNT_TOKENS_RETRY_PAUSE_SECONDS` 重试一次，其余失败不重试。
  - `execution_policy=agent-only` 时从链中明确移除（遵守「不调 provider API」的端到端承诺）；调用方显式注入 client 时以其 `execution_settings` 为准，不被全局配置覆盖。
  - host 判定连不上后走可选分支直接跳过并落到启发式，详见 [`transport-and-timeouts.md#连不上的-host-与代理隧道`](transport-and-timeouts.md#连不上的-host-与代理隧道)。
- **3. 启发式上界（`HeuristicTokenCounter`）**：
  - 按字符类别权重 `HEURISTIC_CHAR_WEIGHTS` + `HEURISTIC_STABILITY_CONSTANT` + `LOCAL_COUNTER_API_OFFSET` 拟合为经验**上界**（对字幕 CSV 偏高约 1–8%；旧版对 CJK 低估 25–40% 已弃用）。
  - 回落到启发式时每进程打一次 `token-count-heuristic` Warning，列出前序失败原因（缺绑定 reporter 时打到 stderr，不静默）。

### 文本截断 `truncate_to_token_window`

`src/finesub/llm/token_truncate.py::truncate_to_token_window`（及包装 `cap_tokens`）用插值 + 二分搜索（按切片长度缓存）在个位数次计数内找到安全切片，支持 `keep="head"|"tail"` 与可选自然边界回退：

- **本地精确优先**：本地 `tokcount` 可执行时，截断与注入预算跳过启发式预检，直接用常驻 server 精确计数。
- **`lazy` 短路**（默认开，仅无本地 `tokcount` 时生效）：先用启发式上界估算，若 `估算 * LAZY_SAFETY_FACTOR <= limit` 则原样返回、零 API 计数。
- **`quick` 放宽**（默认开）：命中窗口放宽至 `QUICK_GOLD_RATIO` / `QUICK_ABS_SLACK` 以减少计数次数；显式传 `gold_ratio` / `abs_slack` 时 `quick` 不覆盖。

---

## 音视频剪辑与安全网

### 按窗剪辑与后台预切 `WindowClipPrefetcher`

- **原始音频源与编码**：传给多模态模型的音频取**原始音频**（绝非人声分离后的 `*-vocal.ogg` / `*-vocal.flac`），经 `src/finesub/media/ffmpeg.py::extract_audio_clip` 裁为 mono-16k AAC（`AUDIO_CODEC_ARGS`）。
- **区间与 padding**：`src/finesub/media/clips.py::compute_clip_range` 取首条字幕头到末条字幕尾（`src/finesub/subtitles/line_groups.py::run_end`，覆盖不同说话人更晚结束的行），常规两端加 `CLIP_PAD_SECONDS`，含全局首/末条字幕的窗口对应边加 `CLIP_EDGE_PAD_SECONDS`（起止分别 clamp 到 0 与音频末尾，但末点不低于 `run_end`；按段 id 判定故 `-a`/`-b` 半窗继承）。
- **落盘与复用**：剪辑写到 `<artifact_dir>/clips/<chunk_id>.aac`（或 `.mp4`，每次覆盖、随 artifact 清理）。只切 `correction_media` 所需的那一种；每个执行窗口（含 `-a`/`-b`）单独上传一次，在请求回合、交付轮与同窗重试间复用（fast 单窗同）。
- **后台预切与跳过缓存**：`src/finesub/llm/clip_prefetch.py::WindowClipPrefetcher` 在后台线程并发切剪辑并上传（串行 `max_workers=1`，并行 `max_workers=2`）。**顺序约束**：进入窗口 `i` 时先查续跑账本，确认非缓存命中才预切 `i+1`（窗口 0 同样跳过已缓存项），防止纯回放空跑 ffmpeg 与上传额度。主循环仅在取当前窗 ref 时阻塞等待。

### 视频剪辑与 `video->audio` 一级安全网

- **视频剪辑（`--media video`）**：`src/finesub/media/ffmpeg.py::extract_video_clip` 产出低清 `.mp4`（`-hwaccel auto` 失败退 CPU，libx264 + AAC，按 `VIDEO_SAMPLE_FPS` 采样以同时满足 agy 与 REST）。当 `--video` 与被转写的 `--audio` **不是同一文件**时，用 `-map 1:a:0` 替换成 `--audio` 同段音轨，保证模型听到被转写的那份；同一文件则沿用视频原音轨（owner 2026-12-01）。
- **Codex 的 GPT-6.3 Astra**：`.mp4` 的声音整段送，画面由模型指定时间从原视频取帧，见 [`../llm_local_agent.md`](../llm_local_agent.md)「带音频、视频的调用走 `codex app-server`」。规划仍按每帧高分辨率档留预算，那也是它取帧的上限。
- **REST 参数**：mp4 以 `detail=low` + `video_metadata.fps=VIDEO_SAMPLE_FPS` 直传，计费口径与规划一致。
- **`video->audio` 一级安全网（client 层）**：带视频剪辑的调用落到「能听不能看」的候选 target 时，不跳过该候选，而是按需现切并换发同窗 `.aac`、按 target 去重告警一次，并在 route decision trace 记 `media_downgrade: "video->audio"`。**这是兜底安全网而非路由机制**：正常配置应保证视频格仅绑定支持视频的模型；`audio` 绝不降 `text`，`native search` 绝不降级。

---

## 注入上限与预算公式

全部注入上限均以任务 token counter 计数、运行时强制执行；超 prompt 侧上限时截断或丢弃，超输入硬上限时直接报错（无 map/reduce）。

### 统一预算公式与块内分配

搜索结果、URL 提取与知识库词条共用 `src/finesub/llm/routing/config.py::injection_block_token_limit`：`整块 <= unit_cap * INJECTION_BLOCK_PER_UNIT_TOKENS + INJECTION_BLOCK_BASE_TOKENS`。发生截断或丢弃时块尾追加注入预算说明，`RenderedBlock.report()` 全量记入 artifact。

- **搜索 / 提取结果（FIFO 先到先得）**：`src/finesub/llm/injection_budget.py::render_budgeted_block` 对单 section（单 query 或单 URL）限 `INJECTION_SECTION_MAX_TOKENS`，按优先序装填，装不下时截断或连同其后全部丢弃（保留顺序以供检索侧判优先级，**故意不改**）。
- **知识库词条（最长先让 + 按行裁切）**：`src/finesub/llm/injection_budget.py::render_knowledge_entries_block`：
  1. 单词条先按类别 `max_entry_tokens` 封顶（`entry_injection_cap`）。
  2. `pinned` 条目（知识更新中本次更新的 style 与超软阈值待压缩条目；待压缩条目不受单条封顶，因看不全无法压缩）先分配，每条整条进或退回共享，合计最多占半块；装不下者退回共享并撤除压缩提示（见 [`../knowledge.md`](../knowledge.md)「条目的长度」）。
  3. 其余条目按水位线「最长先让」（短条整条进，仅削最长几条）。
  4. **按行截断与硬不变量**：条目头（H1、简介、`档案`）与 `元数据` 必留，其余各节按顺序逐行装，装不下的该行及其后不进；连条目头之和都装不下时按优先序从尾整条丢弃。**不变式：渲染块永不超整块上限**。块末说明写明各条目缺了哪节几行，report 记原因（`cap` / `block`）。被截行在知识更新中经 `retain_injected_handles` 解绑句柄，曝光仅记实际注入行。style 块按同上限逐套截断（`fit_entry_text`）。
- **词条瘦身（`FINESUB_KB_SLIM=on`，默认关）**：`src/finesub/llm/kb_phonetic_hints.py`（中文只纠错任务自动关闭）。serial 透传词条整块渲染超过 `GATE_TOKENS` 时，改为「条目头 + 术语名索引 + 本窗原样命中的整行 + 音近提示块」再走预算渲染；batched 请求回合可把瘦身过的透传条目要回全文；parallel 永不瘦身。细则与读数见 [`../knowledge.md#精修字幕怎么读`](../knowledge.md#精修字幕怎么读)。
- **游戏专名列表块（独立预算）**：上限为 `src/finesub/llm/routing/config.py::GAME_GLOSSARY_BLOCK_TOKENS`，**不走词条注入预算**；超出时只丢候选（音近优先、背景误碰率高者先丢），常驻名单与本片高频名单**不裁**（二者自身超限时整块允许超出）。规则见 [`../knowledge.md#游戏专名列表glossary`](../knowledge.md#游戏专名列表glossary)。

### 关键上限与无上限输出契约

所有具体数值以源码常量为准，以下仅列契约与代码指针（均在 `src/finesub/llm/routing/config.py` 或注明模块）：

| 类别 | 常量 / 函数指针 | 契约与例外 |
| --- | --- | --- |
| 窗口规划预留 | `WINDOW_PLANNING_CONTEXT_RESERVE_TOKENS` | research 与 correction 两侧必须同值，保障窗口 id 一致。 |
| 准备 / 窗口搜索 query | `research_search_query_limit` / `MAX_WINDOW_SEARCH_QUERIES` | 本地执行硬上限，模型多出部分直接丢弃。 |
| 搜索排版软上限 | `src/finesub/llm/web_search.py::SEARCH_SNIPPET_MAX_TOKENS`、`EXTRACT_CONTENT_MAX_TOKENS` | section 内部排版控制；硬契约仍是 section 与整块预算。 |
| 知识库词条条数 | `KB_TRANSFER_MAX_ENTRIES`、`KB_WINDOW_NEW_REQUEST_MAX_ENTRIES`、`KB_WINDOW_TOTAL_ENTRIES` | keep-first；下游无请求能力时准备请求与透传上限均提至 `KB_WINDOW_TOTAL_ENTRIES`（见 [`switches-and-task-graph.md#准备任务与请求通道`](switches-and-task-graph.md#准备任务与请求通道)）。 |
| 备注预注入与 URL 预提取 | `KB_PREINJECT_MAX_ENTRIES`、`src/finesub/llm/web_search.py::EXTRA_INFO_URL_EXTRACT_LIMIT` | 仅知识开启时、仅注入准备任务首条消息（旧 text 直注纠错窗已删）；URL 预提取仅 `retrieval=local` 触发。 |
| 笔记与建议台账 | `ANALYSIS_NOTES_MAX_TOKENS`、`WINDOW_NOTES_MAX_TOKENS`、`NEXT_ADVICE_MAX_TOKENS`、`ADVICE_LEDGER_MAX_TOKENS` | `analysis_notes` 不进纠错窗；`next_advice` 仅 `serial` 累积前截断，`parallel` 撤除。 |
| Prompt 输入硬上限 | `ModelLimits.prompt_input_limit`（动态包络） | **不是常量**；准备任务与纠错窗发 API 前走 `countTokens`，超限直接硬报错。 |
| 快速模式回填预留 | `src/finesub/llm/routing/profiles.py::FAST_FILL_INPUT_RESERVE_TOKENS` | 绝对值，刻意不为小上下文模型收缩（owner 2026-09-30）；包络不足时按名拒绝。 |
| 纠错窗输出上限 | `ModelLimits.output_limit` | 请求回合与交付轮共用（Gemini 3.x 上思考与可见输出共享此预算）。 |
| 准备任务 / 知识维护输出 | **无 harness 输出上限**；`SESSION_OUTPUT_MAX_TOKENS` 仅作上下文预留（owner 2026-09-04） | 请求打满答题模型自身 `max_output_tokens`（受 `_clamp_request_to_context` 钳在剩余上下文内）。 |

### 维护命令 `OutputCutOff` 整份拒收

知识维护命令（`knowledge repair` / `ingest` / `verify`、`knowledge.share conflicts --repair` / `review`）整份读回复且无更小重试单位。REST 路径下，一旦回复撞到其请求的上限（`src/finesub/llm/client.py::reply_cut_off`：输出 + 思考距 `requested_output_tokens` 不足 `margin`），立即抛 `src/finesub/llm/client.py::OutputCutOff` **整份拒收、不解析也不写库**：

- `repair` / `conflicts --repair` 批处理多个条目时，前序已处理条目照常生效，列出已生效项后报错退出；
- `ingest` / `verify` 直接报错退出；
- `review` 将该条判为不可用、释放 lease 后继续下一条；
- **本地 agent 路径例外**：不发输出上限，不做 `OutputCutOff` 判定。
