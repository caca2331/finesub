# 产物文件、Artifact、报告与 SRT 后处理

- **职责**：任务级中间/最终输出文件与 `-annotated.csv`、`<stem>.llm-artifacts` 下的 `task-artifacts.jsonl` 与 `exchanges/` 规范、`<stem>-metadata.json`、`task-report.md` 三本 token 账，以及最终 SRT 后处理 profile（`-1, 0..4`）。
- **改这里时还要看**：各阶段续跑与失效总表见 [`resume-and-invalidation.md`](resume-and-invalidation.md)，窗内校对流程见 [`passes-and-proofread.md#窗内校对`](passes-and-proofread.md#窗内校对)，内容过滤阶梯见 [`validation-retry-and-merge.md`](validation-retry-and-merge.md)，注入上限与思考档位静态定义见 [`windowing-and-budgets.md#注入上限与预算公式`](windowing-and-budgets.md#注入上限与预算公式) 与 [`../llm_harness_routing.md`](../llm_harness_routing.md)，知识库更新行为见 [`../knowledge.md`](../knowledge.md)。
- **主代码入口**：`src/finesub/llm/task_report.py::write_task_report`、`src/finesub/llm/token_books.py::book`、`src/finesub/llm/exchange_metadata.py::llm_exchange_metadata`、`src/finesub/llm/exchange_log.py::ExchangeLogger`、`src/finesub/subtitles/postprocess.py::postprocess_srt_file`。
- **关键搜索词**：`--task-artifact-dir` `task-artifacts.jsonl` `exchanges/` `task-report.md` `-metadata.json` `-annotated.csv` `-raw.srt` `-corrected.srt` `-translated.srt` `KIND_INSERT` `token_distribution_report` `index_block_tokens` `final_srt` `--postprocess-profile` `TIMELINE_POSTPROCESS_PROFILES` `overlaps_fixed` `duration_extended` `tail-cues-squeezed`

---

## 中间与最终产物

输入字幕源为 `*-stable.json`。纠错独立 CLI、管线 `translated-srt` / `final-srt` 阶段与 reference ingest 均走统一入口 `src/finesub/llm/correction_translation.py::run_correction_task`：按存在性跳过已有的 `-translated.srt` 或最终 `*.srt`（欠着的后处理、`--knowledge update` 与补跑说话人裁判仍会执行），需要重跑须手动删除对应产物。

### 任务输出文件清单

- **`*-raw.srt`**：从 `stable.json` 渲染的完整 ASR 原文 SRT；当最终 postprocess profile 含时间轴步骤（0 或 1）时，同步应用 `TIMELINE_POSTPROCESS_PROFILES`（`4 → 1`），文字保持 ASR 原样。
- **`*-corrected.srt`**：由模型输出 `corrected_text` 列渲染（中文只纠错任务下为忠实转写，见 [`correct-only.md`](correct-only.md)），不经过最终 SRT 后处理。
- **`*-translated.srt`**：模型直出的中文译文 SRT（中文只纠错任务下为 `polished` 基础润色版），尚未执行最终后处理。
- **`*.srt`**：最终交付中文字幕；默认由 `*-translated.srt` 经 profile `0` 后处理生成。
- **`*-research-context.json`**：准备任务产物（context pack、请求/交付回复含 `analysis_notes`、`planning` 元数据、`token_report`），规范位置在 `<task-artifact-dir>/` 下（`src/finesub/llm/knowledge/update.py::ensure_research_context_path`）；旧 run 若仍在 SRT 同级，首次触达时自动迁入 artifact 目录。
- **清理分类**：哪些后缀属于成功清理可删、哪些作为记录永久保留，单一定义在 `src/finesub_bootstrap/artifacts.py::REMOVABLE_SUFFIXES` 与 `RECORD_SUFFIXES`（`-stable.json`、`-annotated.csv`、`-side-tracks.json`、`-chat-condensed.json` 与说话人文件均保留）。

### `<stem>-annotated.csv` 布局与兼容约束

- **列布局与位置不变式**（`src/finesub/llm/output_protocol.py::ANNOTATED_CSV_HEADER`、`_ANNOTATED_ROW_COLUMNS`、`render_annotated_csv`）：固定 10 列，严格按位置切分（`split_annotated_row`）。
  - `duration`、`gap`、`char_count` 在落盘时本地计算，模型从不输出；`gap` 与输入同向（上一条结束到本条开始，首条空，重叠记 `0.0`）。
  - `spk` 列无 diarization 时留空但**保留列位**，确保单套解析器通用；`spk` 故意排在 `note` 之前，使切分在最后一列停止，避免 `note` 中的原始 `|` 挤移前面各列。
  - 时间轴按源序号从 `*-stable.json` 回填；知识更新另叠加最终 SRT 时间轴生成 `<window_csv>`（见 [`../knowledge.md`](../knowledge.md)「输入材料」）。
- **兼容常量 `KIND_INSERT`**：模型输出的 `insert` 行判结构错误，但常量必须保留，理由见 [各变体输出契约](window-io-and-thresholds.md#各变体输出契约)。

---

## 任务 Artifact 与 exchanges

显式传入 `--task-artifact-dir` 时，`task-artifacts.jsonl`（`src/finesub/llm/knowledge/base.py::TASK_ARTIFACT_FILENAME`）、`exchanges/`、`task-report.md` 及 pipeline LLM round 汇总全部落于该目录，绝不回退读写默认 `<stem>.llm-artifacts`。

### `task-artifacts.jsonl` 核心记录与易错点

- **`fast_decision` / `task_graph`**：前者记快速模式判定与两侧估算/预算；后者（`src/finesub/llm/stages/task_graph.py::task_graph_metadata`）紧随其后，记执行策略、来源（`correction_chain`/`test_profile`/`override`/`env_pin`）、能力授权与任务列表。它是审计面，不是 resume 依据。
  - ⚠ **顶层 `strategy` 仅代表纠错链**：当研究链与纠错链策略不同（如研究钉 agent、纠错混 API）时，须读 `tasks` 内各 `TaskSpec.strategy`（配套 `prepare_strategy_source`）或 `research-context.json` 的 `rounds.task_flow`，勿把顶层 `strategy` 当成准备任务的实际策略。
- **`prepare_task_request` / `prepare_task_response`**：准备任务请求回复与交付回复（直接交付时仅后者），token 账计入 `prepare`（`token_distribution_report` 记 `phase: research`）。
- **`research_search_results` / `correction_search_results`**：本地搜索 query、provider/条数/URL/错误及 `render_report`；词条注入类记录同样带 `render_report`，本地预注入记 `knowledge_preinjection`。
- **`correction_query_response` / `correction_query_call_error` / `correction_query_format_retry`**：纠错窗请求回合的响应、best-effort 调用异常与格式重试（沿用旧名以兼容既有 bench 与 run 解析）。
  - ⚠ **`delivered=true` 的 `correction_query_response` 不是独立调用**：同一回复直接进入本窗 attempt 0 并由 `correction_window_response` 记录，因此 `src/finesub/llm/exchange_metadata.py::is_session_response_record` 将其排除在会话统计、token 账与重复 exchange 之外，仅作「请求通道开着但未用」的审计面。
- **窗口交付记录**：`correction_window_response` 内含 `window`、`request`（无本地 token 估算，以 provider usage 与分布报告为准）、`provider`、`response`（保留完整 `response_content` 供排错与知识更新）；失败重试与对半拆分另记 `correction_window_retry`。
- **`validation_error_codes`**：payload 里（任何一层）凡有 `validation_errors` 列表，写入时（`src/finesub/llm/knowledge/base.py::append_task_artifact`）都在旁边补一份同序的机器代码列表（`repeat_id`、`empty_text`…，由产生错误的校验处用 `src/finesub/llm/validation_codes.py::coded` 带上；没带代码的记 `uncoded`）。代码不设登记表，遥测只收代码不收原文；守卫在 `test/test_llm_validation_codes.py`。
- **`correction_window_proofread` / `correction_proofread_response`**：窗内校对的状态、改动与调用记录（仅问过的窗写前者，API/capsule 写后者；语义见 [`passes-and-proofread.md#窗内校对`](passes-and-proofread.md#窗内校对)）。
- **`content_filter_ladder` / `content_filter_blacklist` / `content_filter_model_switch`**：Gemini 内容过滤阶梯恢复、按 `content_hash` 持久化的毒块黑名单（resume 加载）及阶梯耗尽换模型记录（机制见 [`validation-retry-and-merge.md`](validation-retry-and-merge.md)）。
- **`window_plan_report`**：仅在输入超预算触发 `k+1` 重排时写入，渲染为报告的 "Window Planning" 小节。
- **`token_distribution_report`**：分阶段记录（`research` 写入准备产物 `token_report`，`correction` 在最终 SRT 写出后记录），含 Gemini `promptTokensDetails` 模态拆分与 `thoughtsTokenCount`。注意：**它不再是 `task-report.md` token 账的数据源**。
- **`api_call`**：非 LLM API 调用计数（如 `gemini_file_upload`、`web_extract`）。

### `exchanges/` 可读日志规范（`ExchangeLogger` / `llm_exchange_metadata`）

⚠ exchanges 文件被下游直接解析（知识库更新、prompt 迭代、bench 打分与诊断脚本），改标题、表格或 token 行格式前先 `git grep exchanges -- tools src`。

- **确定性编号**（`src/finesub/llm/exchange_log.py::ExchangeLogger`、`ExchangeBlock`）：
  - 串行阶段（准备任务、知识更新）按调用顺序编为 `NNN-<call>.md`（进程内加锁单调递增，避免并发 `glob` 撞号覆盖）。
  - 纠错窗编为 `NNN-MM-<call>.md`：`NNN` 在**调度时**按窗口顺序预领（`reserve_block`），`MM` 为窗内顺序号，保证并行模式下两次相同 run 产出完全一致的文件名（完成顺序不影响编号；缓存回放窗不占号）。
- **文件内容结构**（`ExchangeLogger._write`、`src/finesub/llm/exchange_metadata.py::llm_exchange_metadata`）：
  - `## API Calls` 表：本 logical attempt 内所有底层 `completion()` 调用（含失败的 fallback/同 key 重试；备份请求双向标注，未发出的备份也占 call #；含响应头/首字耗时与 `api-partial/` 半截正文文件名）。
  - `## Execution Attempts` 表：本地 agent 的 `driver`、`session_id`、`capsule_id` 与 agy `transcript_recovery` 说明（capsule 清理后定位厂商会话记录的唯一句柄）。
  - 元数据头：含 `prompt_version`、`thinking_level`、合并 token 行（`uncached / cached / total`，有缓存写入时后缀 `cache write N`，避免破坏前三个数字解析；`visible / thinking / total`）、以及由 `research_input_components` / `correction_input_components` 计算的逐块输入 token（0 值省略；读这次调用发出的全部用户消息，新的在前：请求之后的交付轮重发开场消息，它的块也计入，补料里的块以补料为准；`correction_input_components` 按实际附带的 `file_ref` 估媒体 token，防止降级纯文本却误算音视频）。
  - ⚠ **索引块键名随可匹配类别动态派生**：`src/finesub/llm/exchange_metadata.py::index_block_tokens` 按 `MATCHABLE_CATEGORIES` 生成 `<category>_index_tokens`，**读日志代码绝不能假设只有 `streamer_index_tokens` / `common_index_tokens` 两个键**。
  - `## Validation` 节：纠错校验失败时按错误/告警分列，单组上限 `src/finesub/llm/exchange_log.py::_VALIDATION_RENDER_LIMIT`（完整列表在 `task-artifacts.jsonl`）；`validation_locations` 虽写入元数据字典，但被 `_SECTION_RENDERED_KEYS` 过滤不重复渲染为顶栏列表。
  - 随后是逐 message 请求全文（附件渲染为 `[附件文件: ...]`）与完整响应原文。

---

## 元数据与任务报告

### `../<stem>-metadata.json`（`run_metadata.py`）

- 与主产物同级，由 `src/finesub/run_metadata.py::update_run_metadata` 原子写入（Windows 文件占用时按 `REPLACE_RETRY_DELAYS_SEC` 重试，超时抛 `RunMetadataLocked`）。
- 记录 `timing.stages`（覆盖 `download`、`vocal_separation`、`asr`、`stabilize`、`raw_srt`、`llm_harness`，含 `elapsed_sec`/`cpu_sec`/`wall_cpu_ratio` 诊断遥测；最终 SRT 后处理归于 `llm_harness` 不单列）、`timing.total_sec`、`workers`、`tools.ffmpeg`、`scratch_files`、`asr_context`、云端转写这次运行的请求计数 `cloud_asr`（见 [`joint-asr.md`](../joint-asr.md) 缓存那一行）与 `llm_rounds`（`summarize_llm_rounds`，单轮跨度覆盖全部失败 attempt、fallback 与重试）。
- **合并契约**（`src/finesub/run_metadata.py::_merge_dict`、`src/finesub/stages.py::_stage_record_for_current_run`）：同一 batch logical run 后续 pass 保留前 pass 已执行的 stage；`timing.stages.<name>` 整条快照替换，绝不递归合并（防止 `reused` 携带旧执行耗时）。

### `task-report.md` 与三本 token 账（`task_report.py` / `token_books.py`）

任务完成（且会话关闭写出 `agent-session-usage.json`）后由 `src/finesub/llm/task_report.py::write_task_report` 生成运行时摘要：输出路径、阶段耗时与 worker、LLM 轮次耗时、API 调用计数、三本 token 账、`Token Estimate Calibration`（仅建议、**故意不自动写回 `token_scale`**，因该值改变窗口几何与路由身份，阈值见 `_CALIBRATION_MIN_SAMPLES`/`_CALIBRATION_MIN_DRIFT`）、Fallbacks & Warnings（**逐条列出全部 `*_call_error`**，不只列 IP 风控与 Gemini File 403，避免 agent 未 submit 等失败静默）、Window Planning、Postprocess、Knowledge（含中文定名核查）、Speaker Judge 与 Passes 摘要。静态预算与思考档位说明不在此文件重复，见 [`windowing-and-budgets.md#注入上限与预算公式`](windowing-and-budgets.md#注入上限与预算公式) 与 [`../llm_harness_routing.md`](../llm_harness_routing.md)。

- **三本账同源不变量**（`src/finesub/llm/token_books.py::book`）：分阶段（`_PHASES`：`chat condense`、`prepare`、`speaker judge`、`correction`、`proofread`、`knowledge update`，外加 `agent sessions`）、分会话、按 `(provider_tier, model)` 三种视图来自同一份逐调用记账，三者合计严格一致。
  - 未答成但已花 token 的 attempt（fallback 前目标、重建对话、失败调用）以及 Anthropic 缓存保活请求（`_keepalive_tokens`）均入账；`pseudo-conversational` 会话按整条 CLI 会话记在 `agent-session-usage.json` 并单列会话行。
  - 成本视图分列 `total_input`、`cached`、`cache write`（三者计价不同）；不单列思考的 CLI 在思考列写 `n/a`（可见输出已包含思考）；`provider_tier` 从 `route_decision` 答题候选反查（`answering_target`），区分同模型免费/付费档及订阅制本地 agent。
  - **零值 `unknown / unknown` 剔除规则**（`provider_lines`）：既反查不出答题者、又全部 token 数值为 0 的调用**不进成本视图**（判的是数值而非键存在性，因 `usage` 恒为补零全键 dict；它实为上报前即失败的调用），但会话表照留其行。
- **已知记账盲区**：provider 未回报用量的花费无法入账——中途断流、被替下的备份请求、超时/卡死被杀的 agent 调用、写记录前直接抛出的 `src/finesub/llm/client.py::GeminiPromptBlockedError`（无 attempt），以及 `pseudo-conversational` CLI 抛错时该会话的用量。

---

## 最终 SRT 后处理

入口 `src/finesub/subtitles/postprocess.py::postprocess_srt_file`（纯文本核心 `postprocess_srt_text`），合法 profile 定义在 `SUPPORTED_POSTPROCESS_PROFILES`（`-1, 0..4`），非法值直接报错。

### Profile 语义与顺序不变量

- **`-1`（`NO_POSTPROCESS_PROFILE`）**：不做时间轴或文本修改，但仍会解析并重新渲染 SRT（语义不变，**不保证字节级原样复制**）。
- **`1`（`DURATION_POSTPROCESS_PROFILE`，时长）**：先按 `audio_end`（若提供）把越界尾字幕约束在音频内，再将每条末端后延 `TimelineParams.end_extend_seconds`（不越过下一条开始或 `audio_end`），然后把仍短于 `postprocess.min_display_duration` 的字幕拉到这个时长：`min(1.2, weighted_char_count(text) × 0.1)`，至少 `TimelineParams.min_display_seconds`（`0` 关闭这一步）；在末端延长之后算，所以已经够长的不再多加；最后将小于 `TimelineParams.flash_gap_seconds` 的剩余短闪轴空隙闭合到下一条开始（排在最短显示之后，才合得上最短显示留下的空隙）。这就是 2026-07 之前时长步骤的按字数规则（当时直接取代末端延长、且受任何下一条开始限制），现在排在末端延长之后、只受同组限制。三项时长默认来自 `config.toml` 的 `[postprocess]`（`src/finesub/settings.py::END_EXTEND`、`FLASH_GAP`、`MIN_DISPLAY`），经 `TimelineParams` 校验非负。
  - 带说话人键（`line_groups`）时，末端延长与合空隙的上界是「同组下一条开始」与「任何组里不早于本条结束的最早开始」，**不新造跨组重叠**；最短显示只受同组下一条开始与 `audio_end` 限制，**有意跨组重叠**（只有云端一体转写写 `line_speaker`，所以只在它们上发生）：云端转写的时间线首尾相接，夹在别人两句之间的附和在末端延长里没有余地、只剩零点几秒，最短显示让它与别人的行同时显示。叠拉道（`overlap_lane`，裁判跨插话合并的行）与没有键的行各自成组，所以同一个人的短行被拉长时，可能盖到他自己那条在叠拉道上或没有键的下一行（至多 1.2 秒，罕见，不处理）。没有键（本地任务一组）时最短显示也被下一条开始挡住，只往空隙里长。逐词的 `-raw.srt`（`--word`）不做最短显示（`stages._write_raw_srt` 传 `min_display_seconds=0`）：词时间是那份文件的用处。报告里各记 `duration_extended`、`flash_extended`、`min_display_extended`。
  - ⚠ **`audio_end` 是上限而非禁止延长尾条**：有余量的最后一条仍照常后延。若字幕起点已超过 `audio_end`，`_bound_cues_to_audio_end` 将其逆向压至结尾前约 1 ms 并记入 `squeezed_cues`；由交付写侧调用 `warn_squeezed_tail` 告警 `tail-cues-squeezed`（纠错阶段只在独立跑纠错模块、且 `-raw.srt` 不存在时才写它（`run._write_missing_raw_srt`），写时不告警，所以那种情况会漏报该提示；管线里 `-raw.srt` 由 raw-srt 阶段写、由它告警。`postprocess_srt_file` 本身不告警，因为它也写 pass 2 中间产物，告警归交付写侧）。
- **`2`（`PUNCTUATION_POSTPROCESS_PROFILE`，标点）**：将中文逗号、句号、全角空格替换为英文空格，并 trim 每行首尾空白；不改时间轴。
- **`3`（`T2S_POSTPROCESS_PROFILE`，繁简）**：整篇 opencc `t2s` 试转，字符差异率 ≥ `T2S_DIFF_THRESHOLD` 才判定为繁体并整体转简。
- **`4`（`OVERLAP_POSTPROCESS_PROFILE`，重叠）**：检测相邻字幕重叠并将前条结束提前到后条开始，同时告警 `overlapping-cues-trimmed`（重叠是上游时间轴缺陷而非渲染选择，必须可见）。乱序输入压成零时长而不倒置。
- **`0`（`DEFAULT_POSTPROCESS_PROFILE`，默认）**：按 `3 → 4 → 1 → 2` 顺序执行。
  - **强制顺序不变量**：`4` 必须先于 `1`。否则 `1` 的「不越过下一条开始」会把重叠字幕截短并错误计入 `duration_extended`；先解重叠后该截断才退化为 no-op。
- **多说话人分组键（`keys`）**：云端重叠语音传入 `line_groups` 分组键时，`4` 与 `1` 均在同组内防重叠，同时 `_end_caps` 确保后延不会制造原本不存在的跨组重叠。
- **与 `*-raw.srt` 共用单一来源**：`*-raw.srt`（见[中间与最终产物](#中间与最终产物)）复用 `src/finesub/subtitles/postprocess.py::TIMELINE_POSTPROCESS_PROFILES`（`4 → 1`），与 profile `0` 共享同一常量，禁止各写各的。
- **记录**：`final_srt` artifact 与 `task-report.md` 记 `profile`、`applied_profiles`、`overlaps_fixed`、`duration_extended`、`flash_extended`、`min_display_extended`、`punctuation_replacements`、`trimmed_lines`（及 `SrtPostprocessReport` 的 `squeezed_cues`/时长参数）。

---

## 知识库更新行为

知识库结构、任务反馈采集与统一知识更新的完整契约见 [`../knowledge.md`](../knowledge.md)。
