# 输出校验、修复重试与窗口拼接

- **职责**：本地 CSV 校验（数格、`KEPT_FLOOR`、`capableC` 绝对门槛、跨换人提示、`serial_shift`/`translation_shift`/占位答案）、修复轮与补丁修复、两档重试与单层拆窗、退化重做、`thought\n` 剥离、内容过滤阶梯、采样参数与核心区拼接。
- **改这里时还要看**：HTTP 流式两段超时与上传重试见 [`transport-and-timeouts.md`](transport-and-timeouts.md)，并行三链熔断见 [`concurrency-and-slots.md`](concurrency-and-slots.md#并行纠错与三链熔断)，窗内校对完整契约见 [`passes-and-proofread.md#窗内校对`](passes-and-proofread.md#窗内校对)，`media_check` 见 [`side-tracks.md#背景媒体台词检查`](side-tracks.md#背景媒体台词检查)，输入列与长度比例门槛见 [`window-io-and-thresholds.md`](window-io-and-thresholds.md)。
- **主代码入口**：`src/finesub/llm/output_protocol.py::validate_correction_window_output`、`src/finesub/llm/stages/correction/attempts.py::run_window_attempts`、`src/finesub/llm/correction_patch.py::apply_patch`、`src/finesub/llm/degeneration.py::pick_after_retry`。
- **关键搜索词**：`KEPT_FLOOR` `turn_violation_rows` `correction-turn-merge` `split_guidance` `serial_shift` `translation_shift` `correction-translation-shift` `with_placeholder` `PATCH_MIN_COVERAGE` `repair_session_key` `MAX_SPLITS` `--max-retries-per-window` `--max-replacements-per-window` `zero_thinking` `unmerged` `media_suspect` `thought_stripped` `content_filter_ladder` `MODEL_DECLINED_CATEGORIES` `merge_translated_csv_windows` `window_merge_gaps`
- **待瘦身**：本文超过 20 KiB（子文件目标 5–15 KiB）。改本文时，顺手把改到的那几节按[写文档的规矩](../README.md#写文档的规矩)「开发文档以提升 agent 的工作效率为目标」一条瘦身（代码看得见的换成 `src/` 指针，读数挪进 `experiments/`）；整份降到 15 KiB 以下后删掉这一行。

## 本地输出校验

统一入口为 `src/finesub/llm/output_protocol.py::validate_correction_window_output`（先按变体校验窗口局部 CSV，再将有效 `position`/`discard`/`turn_violation_rows`/`shifted_sources`/`failed_sources`/`translation_shift` 映射回稳定源序号）。

### 结构校验与严格数格

- **前置传输拒收**：解析前先跑 `src/finesub/llm/output_protocol.py::_refused_reply`；若整份回复是纯 ASCII 却含解码为非 ASCII 的字面转义（如 `\uXXXX`），直接判失败（兜底工具参数转义事故，防坏文本写入字幕与缓存）。
- **块与表头**：必须有且仅有一个顶级 `<translated>...</translated>` 块，首条非空行必须逐字匹配当前变体的 CSV header（`src/finesub/llm/output_protocol.py::output_csv_header`）。非空窗口交空 `<translated>` 或全 `discard` 均判失败（缺表头、未覆盖与「无有效行」；仅 `expected_ids` 为空时短路放行）。
- **按位置严格数格（owner 2026-10-23）**：所有无辅助列契约（`basicA` 7 列、`capableC`/`capableC-grouped` 6 列、`capableC-tracked` 7 列）要求每条 `sub`/`media` 行格数与表头完全一致，**不做启发式重排，不豁免 `note` 内半角 `|` 或行尾多余 `|`**（历史 1442 份回答 `note` 正文零半角 `|`，见 [`../experiments/llm-harness-calibrations.md#数格子校验与半角竖线排查`](../experiments/llm-harness-calibrations.md#数格子校验与半角竖线排查)）。不豁免行尾 `|` 的理由：capable 一族 `position` 之后没有必须是数字的格，整行错开一格也照样能过数字检查；豁免行尾 `|` 正好放过 `note` 留空的错位行，而 `note` 留空最常见。早年的 3/5/7 列容忍已删：启发式重排曾把没翻译的原文静默写进 `translation`。`discard|` 行不数格子。多写已删辅助列（`duration|gap|char_count`）或意外 `start` 列时，逐行报错点名多余列（`_cell_count_error`）。
- **宽松项 vs 阻塞项**：
  - 宽松：`type`/`note` 宽松，非法 `conf` 仅告警不失败，遗留 `#` 注释行与 `plan|` 行静默跳过。
  - 阻塞：列数不符；未知/重复/乱序/非相邻源序号（含 `discard` 与 `sub` 冲突）；未覆盖任何源（静默漏源）；`insert` 行；空 `corrected_text` 或空 `translation`（`*-polish` 空垫词行 `polished` 允许留空）；无有效字幕行；`capableC-tracked` 缺失或非法 `spk`。
  - ⚠ **严禁再加「译文行数 = 输入条数」断言**：多源合并是合法输出，且行数相等同样抓不到语义串行——此处守护的是**结构覆盖**（每个源都被交代）。
- **合并源数软上限**：超过 `CorrectionVariant.max_merged_sources`（`capableC` 与分组版是 `fused_max_sources` 即 4，分组版按它看到的分组后行数；其余默认 `src/finesub/llm/output_protocol.py::TRANSLATED_MAX_MERGED_SOURCES`）仅告警不拒收（prompt 不向模型暴露此放宽）；合并源仍须连续且保序。三 pass 的 `over_cap_rows` 另按展开后的原始行数统计。

### 保留数下限 `KEPT_FLOOR`

- **规则（owner 2026-09-30）**：`src/finesub/llm/output_protocol.py::_too_few_kept_error` 检查窗口未被 `discard` 的源数，若 `kept <= min(KEPT_FLOOR, total * 0.5 - KEPT_FLOOR)` 即判失败进修复轮（`KEPT_FLOOR` 见 `src/finesub/llm/output_protocol.py::KEPT_FLOOR`）。它是**错误探测器，不是质量旋钮**：正确输出里丢得最多的整窗也远在下限之上，别拿它调丢弃多少；coverage 只问每个源序号有没有被交代，不问窗口产出了多少字幕。
- **适用范围**：**整窗与拆分半窗一律适用**，且同样约束 `agent-task lint`（小窗自动退化到仅拦「全丢弃」，避免早年 50% 丢弃比误伤短片或正常高歌半窗，标定见 [`../experiments/bench-baselines.md#二十五纠错窗口的丢弃比例05-的标定以及为什么它不能用在拆分叶子上`](../experiments/bench-baselines.md#二十五纠错窗口的丢弃比例05-的标定以及为什么它不能用在拆分叶子上)）。
- **⚠ 已知缺口**：没读窗口正文但留下高于下限条数的回复仍能通过；根治需要独立信号证明模型收到了正文（登记在 [`../ledgers/llm_followups.md`](../ledgers/llm_followups.md)）。

### 单 pass `capableC` 绝对门槛与 `split_guidance`

- **触发条件（owner Q13 2026-10-30）**：仅当变体 `CorrectionVariant.rejects_long_merges=True`（单 pass `capableC` 与 2026-12-18 起的 pass 2 分组版 `capableC-grouped`；`basicA` 不查）且合并 ≥2 源时，跨度（首源起至 `line_groups.run_end`，0.1s 口径）或本地加权译文字数超过 `Thresholds.at(window.length_scale)` 的绝对门槛即判该行失败、进修复轮（单源行本身超限照收）。
- **`split_guidance` 传递契约**：本轮命中长合并时，在 `CsvValidationResult.split_guidance` 附一段按当前比例缩放的拆分指导（`fragment_repair_long_merge_split_v1.md`；**只纠错派生不加**，因其 `polished` 不跨行挪字）。它**不是 error**，不进 `validation_errors`、不计入补丁归行错误数；由 `CsvValidationResult.repair_messages()` 置于错误与换人说明之后（补丁轮写进补丁指令，避免在 capsule/工具会话旁重复展示）。

### 跨换人合并（非阻塞告警）

- **规则（owner 2026-10-16）**：合并行相继两源之间（含后源自身）若标了 `Seam.separates`（单 pass：`换人`/`同时`/`换回`）或未标 `Seam.MAY`（三 pass 的 pass 2：`可并`），记录进 `CsvValidationResult.turn_violation_rows`（`src/finesub/llm/output_protocol.py::_turn_violation_rows`）。**不进 `errors`、不影响 `ok`、不单独发修复轮**：照收并告警 `correction-turn-merge`，窗口记录存 `turn_violations`（源序号）。
  - 例外：`capableC-tracked`（`variant.tracked=True`）按自身 `spk` 合并，把声学 `turn` 当线索，不记录 `turn_violation_rows`。
- **被插话隔开的同一个人的两行不在这里合**：合并源仍须相邻、`换回` 仍不能合；云端任务三个 pass 的 pass 1 裁判已在成品层把该合的两行合成一行（[`speaker-judge-cloud.md#跨插话合并与规则-cue-的拆回`](speaker-judge-cloud.md#跨插话合并与规则-cue-的拆回)），纠错拿到的就是合好的一行。
- **修复轮顺带修改**：若本窗因其他结构错本就要走修复轮，`CsvValidationResult.turn_notes`（模型局部序号，写明标了哪个接缝值）附在错误列表后一并送回，让模型同轮拆开（agent `correction-window` 校验器同此）。缓存回放只看 `ok`，不重发告警。

### 内容错位与占位答案检测

三项检查均仅检查 `KIND_SUB` 行（`media` 行文字照旁轨写，故意排除）。

- **整窗错位（`serial_shift`，阻塞）**：`src/finesub/llm/serial_shift.py::find_shifts` 逐行比对规范化后的 `corrected_text` 与全窗源文本；行更像他源（满足 `SHIFT_FLOOR` 与 `SHIFT_MARGIN`）计为跑偏，连续跑偏段中同一位移达到 `SHIFT_SAME_OFFSET` 即判错位（自身源与他源本就相似 `SHIFT_ALIKE` 时留在段内但不计入位移，防副歌/口播误报）。每段错位只把自身涉及源记入 `CsvValidationResult.shifted_sources` 送回补丁修复，其余正确行不动；修不好用尽重试则抛 `RuntimeError` 停窗。
  - **标定结论**：真实回答与人造错位检出 >99%，3.5 Flash Lite 修复链几乎全过（读数见 [`../experiments/llm-harness-calibrations.md#serial_shift-整窗错位检测标定`](../experiments/llm-harness-calibrations.md#serial_shift-整窗错位检测标定)）。
  - **已知盲区**：纠错文与源不同语种、错进高度雷同行串、合并 3–4 源成串错开、仅译文错开（由下条告警）。
  - **已知误报**：重复口播里有一次听坏得很厉害、模型照另一次改对了 ≥2 行时会误判，多走一轮修复；模型坚持改对的写法就会用尽重试，运行停在这一窗（`RuntimeError`）。
- **译文错位（`translation_shift`，非阻塞告警，owner 2026-11-11）**：`src/finesub/llm/translation_shift.py::find_translation_shift` 在所有带译文列的变体（含 `basicA`，不含只纠错）上，利用共有汉字、相对长度比、标点与数字/拉丁词计算位移 `DELTAS` 增益；连续段满足 `THRESHOLD` / `MIN_GAINING` / `ROW_GAIN` 且窗内 ≥ `MIN_ROWS` 有效行时，照收并仅在新回答提交时告警 `correction-translation-shift`（写进窗口记录 `translation_shift`，续跑回放不重报；升级前答的窗续跑时**故意不补查**，一次性过渡，不为它加兼容处理）。标定在千余份干净回答上零误报（读数见 [`../experiments/llm-harness-calibrations.md#translation_shift-译文错位检测标定`](../experiments/llm-harness-calibrations.md#translation_shift-译文错位检测标定)）；盲区为 ≤5 行短错位与无共有汉字语对。
- **占位答案（`with_placeholder`，阻塞）**：`src/finesub/llm/output_protocol.py::with_placeholder` 拦截结构全过却非字幕的试探回复——≥ `UNIFORM_ROWS_MIN` 条 `sub` 行 `corrected_text` 与 `translation`/`polished` 全部完全一致且源不全相同，或过半 `sub` 行任一格命中 `PLACEHOLDER_CELLS`。该错不归属具体行，强制走整窗重写（不走补丁），续跑回放同样生效。2409 份真实回答零误拒（读数见 [`../experiments/llm-harness-calibrations.md#占位答案检测标定`](../experiments/llm-harness-calibrations.md#占位答案检测标定)）。

## 修复轮与补丁修复

### 同窗修复与补丁协议（`<patch>`）

- **非盲重试**：`reason=validation_same_window` 的下一次 attempt 带上轮输出与逐条错误（不额外占预算）。无状态 API 追加 `assistant`（上轮输出）+ `user`（错误/说明）；capsule 传 `input/previous-output.txt` + `input/repair-instruction.txt`（自带说明已列全错，不另附 `input/validation-errors.txt`，owner 2026-12-06；无说明才传清单）；工具会话 `submit` 回复同只带说明。
- **补丁准入条件**（`src/finesub/llm/correction_patch.py::repair_base` & `src/finesub/llm/stages/correction/attempts.py::_patch_allowed`）：同时满足以下条件才改要 `<patch>`（`fragment_repair_patch_v1.md`），否则要整份重写（`fragment_repair_round_v1.md`）：
  1. 上一份有且仅有一个 `<translated>` 块；
  2. 每条 error 均可归属到行错误、缺源（已由出错行覆盖的源不另报缺源，与校验器共用 `CsvValidationResult.failed_sources`）或 `serial_shift`（错位段整段送回），且有待修源（含 `turn_violation_rows`）；
  3. 通过校验的底稿行覆盖窗口至少 `PATCH_MIN_COVERAGE`；
  4. 纠错格无 `variant_overrides`（防下次落到列格式不同的候选）。
- **叠加与容错**（`src/finesub/llm/correction_patch.py::apply_patch`）：按补丁出现的源序号整单元替换底稿（连同其上 `#` 注释），拼出整份再走同一 validator，下游永远只见整份。补丁不可用（缺 `<patch>`、与 `<translated>` 同现、无源或源越界、字面转义）时下轮仍修同一份底稿、补丁错误置顶；模型直接回整份 `<translated>` 照整份收；拼出仍不过则以拼出的整份作新底稿。
  - **实测结论**：补丁修过率不低于整份重写，大幅降低输出 token 与耗时且不误改原正确行（读数见 [`../experiments/llm-harness-calibrations.md#修复轮与补丁修复实测`](../experiments/llm-harness-calibrations.md#修复轮与补丁修复实测)）。
  - **工具会话正文兜底（owner 2026-12-06）**：未调 `submit` 但正文留答案且错小到补丁可修时，正文直接记作被退回底稿进补丁轮；要整份重写的照旧当作没交、追问一次（[`../llm_agent_tool_protocol.md#4-完成与终止契约`](../llm_agent_tool_protocol.md#4-完成与终止契约)）。说话人裁判补丁差异见 [`speaker-judge.md#调用修复与串行接力`](speaker-judge.md#调用修复与串行接力)，窗内校对补丁差异见 [`passes-and-proofread.md#窗内校对`](passes-and-proofread.md#窗内校对)。

### 盲重试回退、agy 会话规则与 `repair_session_key`

- **三种情况退回盲重试**：① 窗口已变（拆半窗或截断重试）；② 附加上下文超候选 `max_input_tokens` 时逐候选丢弃（`repair_context: dropped_input_limit`，丢辅助优于丢尝试）；③ agy 且无会话复用。
- **⚠ 审计陷阱**：exchange 渲染的 message 列表是**基础 prompt**（修复轮在 client 内部按后端追加，exchange 头仅写 `repair_round` 指向前一次 exchange，回复记模型原样补丁）；`correction_window_response.repair_round=true` 只说明调用方发了修复上下文，审计须同时核对 `execution_attempts[0].repair_context`（`declined_by_driver` 即实为盲重试）。
- **agy 同会话硬规则（owner 2026-08-15）**：仅 `session_scope=assignment` 且持有 conversation handle 时才接修复上下文，否则保持盲重试（`declined_by_driver`）。理由：新开会话得把整窗连同上一轮输出重发一遍，在 agy 最贵的媒体窗上代价最大；而且换了会话，模型眼里那份答案就成了「别人给的一段文本」，不再是它刚写的，修复效果变差。所以别把这里的盲重试当缺陷改成「新会话带修复上下文」。复用会话时整份修复任务份末尾只接错误（`@@ harness validation errors`），补丁修复因会话里只有补丁、底稿是拼出整份，末尾依次接 `@@ your previous answer` 与 `@@ harness repair instruction`。
- **窗口内会话复用（`per-window` 默认档）**：一窗重试链共用 `repair_session_key=f"correction-{chunk_id}"`（`attempts.py` 传入），新窗必开新会话（跨窗复用在 agy 实测净亏，见 [`../experiments/llm_local_agent_experiments.md#31-agy-上的-ab复用是净亏2026-08-14`](../experiments/llm_local_agent_experiments.md#31-agy-上的-ab复用是净亏2026-08-14)）。探不到 `supports_session_reuse` 或会话变冷（TTL/compact/被杀）时回落一次全重放；**额度耗尽与策略拒绝绝不走此回落**（重发补不回额度，还会干扰配额账本冻结判定）。会话缓存按 `(provider_tier, model, chain)` 索引。

## 两档重试与单层拆窗

### 两档重试预算

- **配置与乘积语义**（`src/finesub/settings.py::MAX_RETRIES_PER_WINDOW` / `MAX_REPLACEMENTS_PER_WINDOW`；CLI `--max-retries-per-window` / `--max-replacements-per-window` 优先）：
  - **第一档**：同一会话链内修复次数（默认 3；pass 3 校对只有第一档）。
  - **第二档**：第一档链用尽后，丢弃修复上下文、以 `fresh_session=True` 换全新会话（agent 新开会话、无状态端点盲重掷、照常重路由）的次数（默认 2，记录 `correction_window_retry.replacement`）。
  - **总调用上界**：`(档1 + 1) × (档2 + 1)`。保持两个独立旋钮而非单个总预算（owner 2026-08-19），因两档单价差一个量级；默认值由 5/1 改为 3/2 源于第一档多轮后极易死循环（读数见 [`../experiments/llm-harness-calibrations.md#两档重试各轮通过率`](../experiments/llm-harness-calibrations.md#两档重试各轮通过率)）。
  - ⚠ **前端同步约束**：任何新前端暴露此配置时，**两档必须同批添加**，不可只加一档。
- **`single-judged` 兜底照收**：最后一次尝试耗尽、仅 `spk` 列有错且其余校验（含风格选择）均通过时，`src/finesub/llm/stages/correction/attempts.py::_accept_unfixed_speakers` 照收该窗（不看 `--accept-flawed`）、告警 `speaker-judge`、记 `spk_unchecked=True`，坏格留声学标签（并跳过窗内校对）。

### 重试用尽之后照收

`--accept-flawed`（`[run] accept_flawed`，默认关）开着时，凡是要为一窗停任务的地方都改走 `src/finesub/llm/stages/correction/attempts.py::_accept_flawed`：两档预算用尽、拆过一次仍装不下、截断又不可拆、内容过滤阶梯走完仍被拦。网络、额度、鉴权类异常照抛；本地联网搜索没搜成是例外，走另一条路，见 [`llm_harness_research.md`「有搜索没搜成时」](../llm_harness_research.md#有搜索没搜成时)。

- **留哪一份**：同一个窗（拆半之后重新算）各次没过的回答逐份补全（`src/finesub/llm/stages/correction/flawed.py::salvage`），留补原文最少的一份，并列取后一份。
- **补全**：过了校验的行（含合法的 `discard`）照收，没着落的源各补一行原文（`conf` 为 `low`，`note` 写明没有纠错）。占位答案、几乎全丢弃、没有可读的 `<translated>` 时整窗补原文；被拦死且一份回答都没有时也是。
- **放宽的校验**（`validate_correction_window_output(flawed=True)`）：不查 `serial_shift`（有已知误报）；合并过长只在同时超过变体的合并条数上限时才算错；不查 `spk` 列。补全后的回答必须过这一套，所以每个源仍恰好有一个交代。
- **记录**：窗口记录带 `flawed`（原因码、补原文的源、起止时间），另写 `correction_window_flawed`（任务报告「Accepted With Flaws」）。不写任务反馈，不记词条曝光，不跑窗内校对。
- **回放**：只在开关开着时回放，每次运行打一条汇总告警（`correction-flawed-kept`；[`resume-and-invalidation.md`「账本记录与回放校验」](resume-and-invalidation.md#账本记录与回放校验)）。
- **系统性失败仍停**（`CorrectionRun.note_accepted`）：本次运行放行的窗 ≥ `BATCH_LEAST` 且超过本次新跑完的窗的一半，抛 `FlawedBatchError`（`retryable=False`，批量调度器不自动重跑）。回放的窗、被内容过滤拦死的窗（`blocked`）两边都不算：后者多半是素材的原因，说明不了模型或设置有问题（owner 2026-12-22）；代价是整份都被拦时不会自动停，只有每窗的告警。
- **选风格**：请求轮或 agentic 交付选不出风格时按没有选风格继续（请求轮没有回填消息时，出厂默认风格写进交付那一轮的开场，也不再要求先选；只纠错任务没有默认风格，只是不再要求选），不写 `style_selection`，别的半窗或以后的运行仍可选。

### 输出上限判定与单层对半拆分

- **不做多轮续写**。触发对半拆分的**唯一两类信号**（格式错与 Gemini `503 high demand` 均不拆窗；`503` 只做同请求退避，失败记 `correction_window_call_error` 并停止）：
  1. **主信号（usage 计数）**：`src/finesub/llm/stages/correction/metadata.py::_output_limit_check` 判定 `output_tokens + thinking_tokens >= output_limit - OUTPUT_LIMIT_TOKEN_MARGIN`。`finish_reason` 仅记录不参与判定（flash 曾在完整输出时误报 `length` 导致白拆）。
  2. **兜底信号（内容截断）**：仅当主信号为假（usage 缺失或低报）**且已到最后一次重试**，同时存在 `<translated>` 开标签无闭标签（`src/finesub/llm/output_protocol.py::looks_truncated_translated`）时触发，避免可修复窗被提前拆开。
- **⚠ agent 传输的 usage 严禁参与截断判定**：CLI `result` 事件的 usage 是跨工具轮的会话累计值，与单轮上限不可比（记录 `basis: agent_session_cumulative_usage_not_comparable`）；该路径截断只认显式错误或校验失败。agy 撞单次上限时在同调用内自动续写并取回完整答案（[`../llm_local_agent_agy.md#8-轮内重试之后的答案撞输出上限断流空回复2026-10-13`](../llm_local_agent_agy.md#8-轮内重试之后的答案撞输出上限断流空回复2026-10-13)）。
- **⚠ 单层拆分硬上限（owner 2026-09-03）**：`src/finesub/llm/stages/correction/context.py::WindowGeometry.MAX_SPLITS`（当前为 1）；深度由 `chunk_id` 里的 `-` 数得出（`SubtitleWindow.split_depth`，绝不另维护易漂移的计数器）。超限仍失败即抛 `RuntimeError` 停任务（半窗仍不成已非尺寸问题）；生产不会再产生 `0001-a-a`（历史深层叶回放不受阻，见 [`resume-and-invalidation.md#窗口计划持久化与-refit-预拆`](resume-and-invalidation.md#窗口计划持久化与-refit-预拆)）。
- **拆分队列语义**：中点附近选自然边界拆为 `父id-a` / `父id-b`（同正常窗口动态重叠，`-a` 继承父只读前文，`-b` 回看父尾，各自独立剪辑上传，共享父 `RequestTurnProduct` 与 window context；serial 下 `-a` 的 advice 传 `-b`）。预算内触发拆窗时，`-a` 续用剩余预算、`-b` 入队作新单元；**最后一次重试**触发拆窗时，两半均作全新单元（完整预算）重新入队。单段不可拆时同窗重试，末次失败报错。

## 退化重做与思考泄漏

### 回答退化整窗重做（`degeneration.py`）

- **触发与预算（owner 2026-10-17 / 2026-11-21）**：一份**已通过校验且未截断**的回答带任一退化迹象时暂不提交，开**全新会话**（`fresh_session=True`，不带修复上下文、工具会话内也不跑修复）整窗重问**一次**，在两档预算之外（末次尝试通过的窗也享有），每窗最多一次；`resume` 档下此问同时作为会话链轮换点。故意不走修复轮（例如「没并」不是结构错，修复说明会推着模型过度合并）。capable 模型几乎不触发（读数见 [`../experiments/llm-harness-calibrations.md#退化重做触发率`](../experiments/llm-harness-calibrations.md#退化重做触发率)）。
- **三种迹象**（`src/finesub/llm/degeneration.py::Draw.held_for`）：
  1. **`zero_thinking`**（纠错窗、说话人裁判、pass 3 校对）：调用要求了思考（看模型目录映射后实际送出值，不属于 `LOW_THINKING`）却报 0（`thinking_of`）。**补丁拼出的答案不判**（owner 2026-10-24：补丁仅几行，不想正常）。路由必须会报思考（`reports_thinking`）：Gemini API 恒报；Anthropic API、Claude Code 及别的 CLI 跑的 `claude*` 不触发（思考是自适应的，想不想由模型自己定，重问也不变）；其余本地 agent 看 driver 标记 `thinking_reported`（Codex 报、agy 仅 Gemini 报、CodeBuddy/dsh 不报）；其余 API 看 `reasoning_tokens`；用量全空属缺账不触发。作答模型的能力档（模型目录的 `capability`）是 `high` 时不要求（owner 2026-12-22）：报 0 当「不知道」，不触发；没写能力档的按 `high` 算，所以自定义模型想要这道重问得写上 `medium` 或更低。续会话优先读减除后的本轮思考（`turn_reasoning_output_tokens`），不可减时用会话累计（累计为 0 则本轮必 0）。
  2. **`unmerged`**（仅三 pass 分组窗，`Pass2Signals.unmerged`）：本窗核心行标 `可并` 接缝数 ≥ `UNMERGED_MIN_SEAMS`、合并率 ≤ `UNMERGED_MAX_PERCENT`，且当紧接缝（停顿 ≤ `TIGHT_MAX_GAP`、合并跨度 ≤ `TIGHT_MAX_SPAN`）≥ `UNMERGED_MIN_TIGHT` 时紧接缝合并率 ≤ `UNMERGED_MAX_TIGHT_PERCENT`，紧接缝不足 `UNMERGED_MIN_TIGHT` 处时，要可并接缝**一处都没并**（`may_merged == 0`）才判。补丁拼出答案同样检查。
  3. **`media_suspect`**（仅读旁轨的说话人裁判）：详见 [`side-tracks.md#背景媒体台词检查`](side-tracks.md#背景媒体台词检查)；共用同一重做名额，熔断后不再单为它拦下，但其他迹象拦下时仍计为一个迹象。
- **二选一规则**（`src/finesub/llm/degeneration.py::pick_after_retry`）：重做未过校验、调用报错、批次熔断或额度中止均留原稿（不报错）；都通过时**迹象少者胜** → 同迹象数时 **`media_check` 违规行数少者胜**（有意偏向 `sub` 安全侧）→ 再平留原稿。唯一特例：原稿因 `zero_thinking` 被拦、重做要了思考却无法确认想过（报 0/缺账/路由不报）时，重做也记 `zero_thinking` 从而留原稿。非阻塞告警（`translation_shift`、跨换人合并）不计迹象。结果记入记录的 `redo` 字段，任务反馈仅跟留下的那份落盘。
- **与窗内校对的交互**：API/capsule 在退化重做**之后**对留下的那份跑窗内校对（重做出错留原稿时记 `skipped`）；工具会话在 `submit` 内先跑校对、返回 `attempts` 再判退化；若校对补丁引发译文错位则直接回落第一份（完整契约见 [`passes-and-proofread.md#窗内校对`](passes-and-proofread.md#窗内校对)）。

### `thought\n` 思考泄漏剥离

- 回答以 `src/finesub/llm/output_protocol.py::LEAKED_THOUGHT_PREFIX`（`thought\n`）开头时，纠错窗、补丁轮与相关任务均先经 `src/finesub/llm/output_protocol.py::strip_leaked_thought`（调用 `output_tags.last_complete_answer`）剥离前置推理、取末尾最后一个完整必需块再走正常校验（owner 2026-10-17）；校验不过才进修复轮，并在错因首位附 `LEAKED_THOUGHT_ERROR`。exchange 保留原样回复，窗口记录记 `thought_stripped`。

## 内容过滤阶梯与采样参数

- **采样参数**（`src/finesub/llm/client.py::validation_retry_sampling_kwargs`）：默认显式传 `temperature = VALIDATION_BASE_TEMPERATURE`，第 N 次逻辑校验/解析重试降为 `max(0, VALIDATION_BASE_TEMPERATURE - VALIDATION_TEMPERATURE_STEP * N)`；`top_p`/`top_k` 不设，保持 provider 默认。仅**原样重问**（N ≥ 1 且非修复轮：解析失败重问、替换轮）在末条 user 消息追加 `(seed=N)` 文本提示——首轮与修复轮**不带**，避免破坏首条 user 的前缀缓存（[`../provider-adapters.md#缓存`](../provider-adapters.md#缓存)）。下一独立窗口重置为 attempt 0。
- **Content filter 阶梯**（`src/finesub/llm/content_filter.py::run_injection_ladder`，独立于校验重试）：
  - **触发**：回答为空且 `src/finesub/llm/client.py::is_prompt_blocked` 为真（Gemini `promptFeedback.blockReason` 或 `SAFETY`/`PROHIBITED_CONTENT`/`BLOCKLIST`；OpenAI `content_filter`；Anthropic `refusal`）。Gemini 无正文时返回空串不自动换候选，交由此处与输出上限/解析接手。
  - **阶梯**：① 对 URL 提取 unit 逐一 leave-one-out（定位出的有毒 unit 加入任务级黑名单 `content_filter_blacklist` 跨窗生效）→ ② 丢弃全部 URL 提取 → ③ 丢弃全部注入 unit（含 query 结果）；无注入 unit 可丢时仅原样重试一次（`plain_retry=True`）。
  - **跨模型换路与会话边界（owner 2026-11-19）**：全部丢弃仍被拦，将该模型记入本会话的 `avoided_models`（同模型他档一并跳过），在组内下一模型上从**完整 prompt** 重走阶梯；全组耗尽抛 `ContentFilterExhaustedError`（疑似源文本触发）。「会话」范围：纠错为单窗（请求回合→交付→修复→窗内校对→拆分子窗），准备任务为单块 t1/t2，知识更新为单块含提案修复；下一会话与 resume 重开均从组首模型重新开始。
- **Anthropic 请求类拒答豁免阶梯**：`stop_details.category` 命中 `src/finesub/llm/client.py::MODEL_DECLINED_CATEGORIES`（当前为 `reasoning_extraction`）时，丢注入无效，**不走阶梯**（拒答前已吐出半截正文亦作废）：`client.complete` 直接抛 `ModelRefusedError`（`route_failure_kind="unavailable"`，说明里带 abuse 等字眼也**绝不当 IP 风险**整组停下），打告警 `model-refused` 并切组内下一模型；全组拒答则调用失败。注：经 agy 调 Claude 被拒时，agy 内部转述成内容拦截并自试 4 次，FineSub 管不到。

## 核心区拼接与覆盖核对

入口为 `src/finesub/llm/output_protocol.py::merge_translated_csv_windows` 与 `window_merge_gaps`，在 `src/finesub/llm/stages/correction/context.py::CorrectionRun.commit_window` 中逐窗调用（设计理由见 [`../ledgers/llm_design_notes.md#纠错窗口拼接改成-core-归属的决策记录2026-11-08`](../ledgers/llm_design_notes.md#纠错窗口拼接改成-core-归属的决策记录2026-11-08)）。

- **核心区归属**：窗口 = 重叠前缀（`overlap_segments`）+ 核心区；pass 2 分组窗先经 `src/finesub/llm/grouping.py::expand_sources` 展开回原始行再拼。重叠区默认保留上一窗口的行，新窗对重叠区的回答（含 `discard`）忽略，接缝落在规划器对齐的切点上；新窗核心区的行替换旧结果对应序号，核心区有意丢弃的序号保持丢弃。
- **跨切点合并闭包（行永不切开）**：新窗把重叠区末行与核心区首行并成一行时，该行整行采用新窗的，带走的重叠序号改归新窗；随后做闭包扩展——凡与改归序号相交且整行落在新窗内的旧行与新行，其序号一并改归，直至窗内无行被切开。
- **跨窗起点旧行保护**：若闭包碰到伸出新窗起点之外的旧行（上窗跨重叠起点合并所致），**整行保留该旧行**，宁可共有序号重复一次也绝不切行丢字。
- **每窗覆盖核对（`window_merge_gaps`）**：核对有过输出的每个序号恰好覆盖一次（仅放行新窗未回答的序号及仅新窗在重叠区回答、上窗已丢弃的序号）。漏覆或新增重复打告警 `correction-merge-coverage`（点名窗号与源段），**绝不中止任务**（窗口已付费，手补便宜；先前已报重复不重报；上述跨起点保护产生的重复会在此浮现）。拼接后按原始时间轴排序重编号。
