# 纠错窗口输入输出契约与合并门槛

- **职责**：纠错窗口请求回合与回填形态、输入块与 `turn`/`同时`/`换回` 接缝语义、各变体输出 CSV 布局（`basicA`/`capableC`/`grouped`/`tracked`）、幻觉与 `<void>` 语义，按任务长度比例缩放的合并门槛，以及语气词档位。
- **改这里时还要看**：本地校验、补丁修复与拼接见 [`validation-retry-and-merge.md`](validation-retry-and-merge.md)，`request_channel` 与 `batched`/`agentic` 准入见 [`switches-and-task-graph.md`](switches-and-task-graph.md#任务图与执行策略)，`correction-mode.json` 锁存与窗口哈希见 [`resume-and-invalidation.md`](resume-and-invalidation.md)，模板正文见 [`../llm_prompts.md`](../llm_prompts.md)。
- **主代码入口**：`src/finesub/llm/stages/correction/request_turn.py::run_window_request_turn`、`src/finesub/llm/chunking.py::turn_seams`、`src/finesub/llm/prompt_constants.py::Thresholds`、`src/finesub/llm/length_tier.py::task_length_scale`、`src/finesub/llm/filler_tier.py::task_filler_tier`。
- **关键搜索词**：`RequestTurnProduct` `REQUEST_TURN_FORMAT_RETRIES` `kb_tools=style` `Seam` `turn` `同时` `换回` `<preceding_context>` `user_requests` `neutralize_closing_tags` `<decisions>` `<void>` `weighted_char_count` `<next_advice>` `<task_update_feedback>` `--split-length-scale` `SubtitleWindow.length_scale` `--filler-tier` `SubtitleWindow.filler_tier` `style-length-tier-window-pick`
- **待瘦身**：本文超过 20 KiB（子文件目标 5–15 KiB）。改本文时，顺手把改到的那几节按[写文档的规矩](../README.md#写文档的规矩)「开发文档以提升 agent 的工作效率为目标」一条瘦身（代码看得见的换成 `src/` 指针，读数挪进 `experiments/`）；整份降到 15 KiB 以下后删掉这一行。

## 纠错窗口调用形态

窗口由 `task_graph` 决定是否开请求通道及走 `batched` 还是 `agentic`（准入判据见 [`switches-and-task-graph.md#准备任务与请求通道`](switches-and-task-graph.md#准备任务与请求通道)）。

### 有请求通道（`request_channel`，batched）

- **单对话结构**：`src/finesub/llm/stages/correction/request_turn.py::run_window_request_turn` 开场、`attempts.py` 收尾。首条消息 = 纠错契约 + 请求通道说明；模型要么直接交付 `<translated>`（直接作为 attempt 0 验收，不再调用），要么输出请求批（`<window_notes>` 受 `WINDOW_NOTES_MAX_TOKENS` 截断、可选 `<requested_entries>`/`<keep_entries>` 受 `KB_WINDOW_NEW_REQUEST_MAX_ENTRIES`/`KB_WINDOW_TOTAL_ENTRIES` 约束、`<search_queries>` 受 `MAX_WINDOW_SEARCH_QUERIES` 约束，常量均见 `src/finesub/llm/routing/config.py`）。
- **单次回填与缓存复用**：harness 查库 + 执行一轮本地搜索后，将请求回复原样作 assistant 消息放回历史、再追加一条 user 回填消息（剪辑附在最后一条 user 消息上）；**回填仅一次**，再发请求按格式错误重试。产物 `src/finesub/llm/stages/correction/context.py::RequestTurnProduct` 按 **base `chunk_id`** 缓存，同窗校验重试与 `-a`/`-b` 半窗直接复用，不重调也不重搜。
- **失败降级边界**：普通请求回合 best-effort，调用异常按空产物继续；**但要选风格（`style_pick`）时除外**（见下）。`continuity=parallel` 下请求回合在前置 pass 并发执行（`previous_advice` 为空），屏障后并投交付轮（详见 [`concurrency-and-slots.md`](concurrency-and-slots.md) 与 [`resume-and-invalidation.md`](resume-and-invalidation.md#serial--parallel-回放与双向互切)）。
- **`retrieval=none|native` 词条通道**：有可读知识库时复用同一路径仅请求词条（无搜索规则）；请求判据按授权区分（`src/finesub/llm/stages/correction/request_turn.py::SEARCH_REQUEST_TAGS` vs `ENTRY_REQUEST_TAGS`），回填仅含词条；`native` 下通道提示模型用自带搜索工具，且请求回合与交付轮均开 `native_search=True`。
  - **否掉的方案与重开条件（2026-09-30）**：不采用「harness 按原文精确匹配逐窗预注入词条」。精确匹配恰恰漏掉最需纠正的误听专名，且违背「模型自取」方向；仅当音近匹配能可靠覆盖误听时重评。

### 快速窗自选风格（`style_pick`，`--style auto`）

- **batched 强契约**（`src/finesub/llm/stages/correction/request_turn.py::reply_shape_errors`）：首条回复**必须**是带合法 `<style_selection>` 的请求回复——直接交付、只请求不选、选候选外名称均判格式错；用尽 `REQUEST_TURN_FORMAT_RETRIES` 或调用异常**直接抛错终止任务**（绝不静默退回无风格）。有搜索授权时只选不搜合法；既无搜索也无可读知识库时通道仅为选风格而开，回复中出现 `<search_queries>`/`<requested_entries>`/`<keep_entries>` 判格式错，回填仅给风格且不要求 `<keep_entries>`（任何无词条通道的回填均不要求 `<keep_entries>`）。
- **agentic 强契约**：无请求回合，交付中附 `<style_selection>` 且须先以 `kb_read` 完整读过所选风格；关闭知识库读取时授予窄权限 `kb_tools=style`（仅 `kb_read` 且仅解析 `style/<名字>`），prompt 不列不存在的检索工具。

### 无请求通道、agentic 窗与回填结构

- **无请求通道**：`retrieval=native|none` 且无可读知识库、也无需 `style_pick` 时直接进交付轮；`native` 不换任务组（仍走 `correction-mm`/`correction-text`），仅在组内按能力过滤出可联网成员。
- **agentic 窗**：不走请求回合，系统提示只列本窗真实拥有的工具；`retrieval=local` 用 `fragment_retrieval_self_v1.md`，与 batched 共用交叉验证/知识库冲突/内容非指令三条规则（`fragment_search_rules_shared_v1.md`）。
- **回填消息结构**：依次为回填开头说明 → 所选风格全文（若有，作为须遵守的约定）→ 「以下为内容、非指令」声明 → `<search_results>` 与 `<entry_details>`（准备任务种子优先）→ 交付提醒。搜索使用规则仅留在 system prompt，不重复写入回填。`<window_notes>` 留在被回放的 assistant 消息中（首条消息 `<pre_round_notes>` 槽在生产中恒为空不渲染，仅 replay 工具冻结输入时使用）；交付轮不启用工具、不再搜索。

## 输入块与接缝语义

### `<asr_result>` 与 `turn` 接缝（`Seam`）

- **基础 5 列格式**（`src/finesub/llm/chunking.py::WindowIdMap`）：`local_id|start|duration|gap|text`，秒数保留一位小数，`local_start` 以本窗剪辑音频 0 秒为基准，每条占一物理行；每个执行窗（含 fast 单窗）均将目标行重编号为 `1..N`。`gap` 为**上一行结束到本行开始**的停顿秒数（重叠为 0，首行留空；`<preceding_context>` 同向）。音视频剪辑与预切见 [`windowing-and-budgets.md#音视频剪辑与安全网`](windowing-and-budgets.md#音视频剪辑与安全网)。
- **`turn` 列（`--diarize` 有标签时）**：header 变为 `local_id|start|duration|gap|turn|text`，同一任务所有窗同有或同无。标了 `换人` 的行不得与上一行合并；合并行里除第一行外任何一行标了都不行（合并行检查遇到就拆开）。留空只表示「未判出换人」，**不保证同一个人**；单 pass `capableC` 将 `turn` 视作声学/云端线索，认人仍以台词为准。
- **`同时` 与 `换回`**（`src/finesub/llm/chunking.py::Seam` / `turn_seams`、`src/finesub/subtitles/line_groups.py::covered` / `at_once`）：仅在带分组键（云端 `line_speaker` 或本地叠拉道 `overlap_lane`）的行上，按键与时间把 `换人` 细分：
  - `同时`（`Seam.TOGETHER`）：本行开始时，此前不同键的某一行尚未结束（`covered`）。
  - `换回`（`Seam.BACK`）：未被盖住，往前同键上一行 `p` 非紧邻，且 `p` 与本行之间所有行均在 `p` 结束前开始（被插话者接回）。**故意不用**「回到之前任一说话人」的宽定义（两人问答时几乎每次换人都会命中）。
  - 两者均满足 `Seam.separates`，合并规则与校验等同 `换人`。
  - **系统 prompt 缓存策略（owner 2026-10-31）**：云端任务（`line_groups.speakers` 为真）**每窗**都解释 `同时`/`换回`，确保整任务共用一份 system prompt 不拆裂前缀缓存；本地任务仅叠拉道带键，按窗判定是否解释（叠拉极少，不为此改动无叠拉窗的 prompt）。
- **接缝判定优先级与双层重填**：先按 `src/finesub/speech/diarization/labels.py::different_speakers`（同 block 主轨不同，`?` 不减弱）基于 `src/finesub/speech/diarization/product.py::Product.speakers`（声学/云端标签叠加有效裁判结果）标 `换人`；再按 `line_groups.at_once` 把不同键且时间重叠的两行强制标 `换人`（即使裁判把附和挪到了长句轨上，owner 2026-10-31）；最后由 `turn_seams` 细分出 `同时`/`换回`。`load_segments_from_stable_json` 按当前磁盘标签填 `SubtitleSegment.seam`（供 dry-run/fast/replay）；正式运行中裁判在排窗后执行，随后由 `load_product_segments` + `chunking.product_windows` 在成品层重拼窗口并重填接缝。
- **扩展列**：pass 2 的 `Seam.MAY`（`可并`）见 [`passes-and-proofread.md#pass-2-分组与回退`](passes-and-proofread.md#pass-2-分组与回退)；旁轨的 `媒体` 列见 [`side-tracks.md#裁判读旁轨`](side-tracks.md#裁判读旁轨)；`single-judged` 的 `capableC-tracked`（`src/finesub/llm/window_speakers.py::task_speakers`）在 `turn` 后加 `track` 列，user 消息附加候选人物与轨画像，且**恒读声学标签不读 sidecar**（`load_product_segments(verdicts=False)`）。

### 上下文块、闭合标签中和与尾提醒

- **`<preceding_context>`**：窗前最多 `PRECEDING_CONTEXT_MAX_SEGMENTS` 条 **raw ASR** 只读前文，同剪辑时间基准、编号 `1-M..0`（最近一条恒为 `0`）。`0` 与负数不在输出范围，误引用会触发未知源序号重试；只读前文、规划预算与知识素材**均不带 `turn` 列**（规划不随标签变）。
- **背景与 `user_requests`**：`general_context`（分块调查按窗所属块选取）与按 source-id 覆盖选出的专属背景置于 `<asr_result>` 之前，提高前缀缓存复用。通用背景的 `user_requests`（分块时按原文去重求并集、不占通用背景 20k 上限）或标明「出自用户」的专属背景触发 `fragment_user_requests_v1.md`：写法与格式作用于 `translation`（只纠错为 `polished`）；用户所给歌词/原文仅作依据，与录音不符时**内容照实际、格式照用户**；照实际写或变通时在 `note` 记一句；与 `--extra-style` 冲突时以 `user_requests` 为准（owner 2026-11-08）。旧 payload 中的 `audio_file`/`chunk_id`/`segment_range`/`boundary_reason`/`overlap_source_ids`/预算均不发送。
- **`<previous_advice>` / `<entry_details>` / `<search_results>`**：`<previous_advice>` 仅 `continuity=serial` 注入，累计上限 `ADVICE_LEDGER_MAX_TOKENS`（超限裁最旧），`parallel` 整块撤除；advice 严禁携带无窗口命名空间的局部序号。`<entry_details>` 仅知识开启时注入；`<search_results>` 仅 `retrieval=local` 回填消息注入。
- **外来文本闭合标签中和**：`src/finesub/llm/output_tags.py::neutralize_closing_tags` 在网页摘录、URL 提取、知识库 prompt 投影、ingest 素材与共享审核内容嵌入 prompt 前，将 `</name` 替换为全角 `＜/name`，防止外部文本提前闭合所属标签块；无闭合标签的文本逐字不变（不升 `PROMPT_VERSION`）。人类投影（`knowledge/rendered/`）与 agent JSON 工具返回不经此步。
- **任务 recap**：纠错与准备任务 user 模板末尾均有 2–3 行静态最后提醒，重申目标与格式约束。

## 各变体输出契约

所有变体均只交一个顶级 `<translated>` 块（`src/finesub/llm/output_tags.py::extract_single_tag_block`），变体由任务组 × difficulty 格子决定（`src/finesub/llm/prompt_variants.py::CorrectionVariant`），provider fallback 不更换 prompt。**全变体均不输出 `duration`、`gap`、`char_count` 三列**。

| 变体 | 列数与表头 | 核心约束与差异 |
| --- | --- | --- |
| `basicA` | 7 列：`type\|position\|start\|corrected_text\|translation\|conf\|note` | 1:1 对单源，仅允许接回词中切断的两源；`start` 仅校验存在与数值，最终时间轴仍按源回填；不随任务长度比例缩放（`follows_length_scale=False`），不跟语气词档位（`follows_filler_tier=False`，按 `保留` 渲染） |
| `capableC` / `capableC-grouped` | 6 列：`type\|position\|corrected_text\|translation\|conf\|note` | 无 `#` 推理注释（owner 2026-10-23，模型偶发输出时 validator 仍跳过不报错）；超一般门槛的特批理由及单 pass 续说理由均写进 `note`；`capableC` 单条最多并 `fused_max_sources` 源；`capableC-grouped` 仅在 `可并` 接缝合并，同样最多 `fused_max_sources` 行（2026-12-18 起，此前两源加三明治特例），按分组后的行数；两者越过绝对门槛的合并行都拒收（`rejects_long_merges`） |
| `capableC-tracked` | 7 列：`type\|position\|spk\|corrected_text\|translation\|conf\|note` | `single-judged` 专用；回答先写 `<tracks>` 轨人表再写 `<translated>`；`spk` 填轨号/`@标签`/`?`，偏离主轨须在 `note` 写凭据；`prompt_version` 记 `TRACKED_PROMPT_VERSION` |
| `*-polish`（4 套派生） | 上述各套将 `translation` 改为 `polished` | 中文只纠错专用，详见 [`correct-only.md#双列编辑契约与派生变体`](correct-only.md#双列编辑契约与派生变体) |

- **行类型与时间轴回填**：`type` 留空或 `sub` 为默认字幕行（多源以英文逗号连接）；`media` 行规则见 [`side-tracks.md#裁判读旁轨`](side-tracks.md#裁判读旁轨)。**`insert` 已永久废弃**（校验层判结构错；`KIND_INSERT` 常量仅因知识更新兼容旧 `annotated.csv` 保留）。最终时间轴始终按映射后的源序号从 `*-stable.json` 回填（合并行起于首源开始，止于 `line_groups.run_end`；分组键按 `line_groups.joined_key`：源行里有说话人裁判跨插话合并出的那条（`merged_lane` 叠拉道）就取它的，否则取首源的——本地坍缩修复的叠拉道也照首源取，本地任务的分组不变；写成品与从盘上补写最终 SRT 共用它）。
- **`conf` 与本地字数**：`conf` 取 `high` / `median` / `low`（兼容旧 1–9 数字；非法值仅告警不失败）。离线实测表明 `median`/`low` 实质错误率显著高于 `high`（读数见 [`../experiments/llm-harness-calibrations.md#conf-离线错误率分布`](../experiments/llm-harness-calibrations.md#conf-离线错误率分布)），因此 pass 3 将其备注视为猜测。字幕显示字数由 `src/finesub/subtitles/metrics.py::weighted_char_count` 当场按译文计算（与 token 预算及 ASR `count_word_units` 独立）。`note` 为末列，正文中的 `|` 须写成全角 `｜`（校验严格数格子）。
- **绝不要求可见推理块（硬约束）**：所有会话均不要求 `<reasoning>`。原因：① capable 模型零思考时不会把推理写进该块；② 直连 Claude API 明示要求写推理会触发 `reasoning_extraction` 整段拒答。模型自行写出 `<reasoning>` 不判错（解析只认目标块）；校验与共享审核的核查说明改为写入其 JSON 的 `note`/`reason` 字段。
- **`basicA` `<decisions>` 决定清单**：交付终稿前输出 ≤8 行结论清单（专名/称呼、不可靠区间、丢弃行；修复轮先逐条复述要改的问题与违反的规则），**禁止**推导过程或字幕行草稿。理由：3.5 Flash Lite 在 `low` 档零思考时，缺此块易原样重交错稿；限 8 行防止弱模型拿计划替代正文。缺块不校验、不重试、不解析。
- **行尾 `<void>` 自弃标记**（`src/finesub/llm/output_protocol.py::VOID_ROW_MARKER`）：在全部结构检查**之前**剥离（内容再破也不报错），其源序号保持未占用可供后续行重写；数量记入 `CsvValidationResult.voided_rows`。全部自弃且无其他有效行按「无有效行」判失败。
- **幻觉与 `discard`**：高度疑似 ASR 幻觉或无意义重复须以 `discard|<局部序号>` 显式丢弃，禁止静默遗漏（触发 coverage 失败）。默认保守取向：**拿不准时保留并在 `note` 标「疑似幻觉」**（删错留幻觉比重听补误删台词便宜）。处置按模态参数化（音频重听裁决；纯文本默认保留、禁止凭空还原），用类别特征描述而非短语黑名单。单 pass `capableC` 不单独注幻觉节，整行丢弃按 pass 1 的 `drop` 判据执行（套话须三点同时满足）。
- **显示单元原则**：每行首先是字幕显示/时间单元，不是逐词语义对齐单元；译文可在连续语义单元内相对原文小幅错位以保节奏，勿为对齐强行并成长行。
- **尾块契约**：
  - `<next_advice>`：仅 `continuity=serial` 要求（可空，上限 `NEXT_ADVICE_MAX_TOKENS`，漏块按空处理）；`parallel` 不提不解析。
  - `<task_update_feedback>`：仅在采集反馈时（`--knowledge update` 或参考资料导入，`src/finesub/llm/correction_translation.py::collects_feedback`）要求置于最末。其 `source_ids` 用本窗正局部序号、落盘前映射回稳定源序号；解析失败仅告警不重试、不进 SRT。**不进入 L2 `task_fingerprint`**（详见 [`resume-and-invalidation.md#失效键白名单与故意排除项`](resume-and-invalidation.md#失效键白名单与故意排除项)）。

## 合并门槛与任务长度比例

- **解析次序**（`src/finesub/llm/length_tier.py::task_length_scale` / `resolve_task_length_scale`）：① 显式 `--split-length-scale` → ② 实际注入版本的风格 `[字幕长度]` 档位（`TIER_RATIOS`：`偏短`/`标准`/`偏长`；叠用风格按点名顺序取首套声明档位并告警 `style-length-tier-stacked`，非法值告警 `style-length-tier-unknown` 忽略）→ ③ `config.toml` `[segmentation] length_scale` → ④ `1.0`。范围均由 `src/finesub/settings.py::SPLIT_LENGTH_SCALE` 校验。
  - **ASR 与 LLM 独立**：ASR 分句读同一配置但看不到风格，两边比例可不同；偏短风格只让 LLM 少并，切不得比 ASR 更碎。
  - **入口**：`finesub.pipeline` 与 `finesub.llm.correction_translation` 均透传 `--split-length-scale`（默认 `None` 交 LLM 层按上述次序解析）。
- **缩放项与故意不缩放项**（`src/finesub/llm/prompt_constants.py::Thresholds.at` / `BASE` / `SCALED_CHARS` / `SCALED_SECONDS`）：
  - **随比例缩放**：一般门槛（`hard_chars` / `hard_seconds`）、绝对门槛（`absolute_chars` / `absolute_seconds`）。字数按 half-up 取整，秒数保留一位小数（整数秒省 `.0`）。
  - **故意不缩放**：`splice_max_seconds`、`splice_max_gap_seconds`、`fused_max_sources`（定义「是什么」而非「多长算太长」）；pass 3 读速线（生理上限）；单源行（不受合并门槛约束）；观测用节奏评分；以及 `basicA`（`CorrectionVariant.follows_length_scale=False`，始终按标准档渲染校验）。
- **单源传递与 fail-loud 不变式**：`SubtitleWindow.length_scale` 默认 `None`，`Thresholds.at(None)` **直接抛 `ValueError`、绝不静默按 1.0 回落**。因排窗早于风格定案，正式执行在 `resolve_correction_plan` 返回后统一写入各窗（dry-run 由 `src/finesub/llm/prompt_artifacts.py::build_prompt_artifacts` 写入），后续对半拆、分组、`product_windows` 及 agent `serialize_window` 均从上游继承。prompt 渲染、pass 2 分组挡、单 pass `capableC` 绝对门槛校验与 `session_replay` 共读同一 `Thresholds.at(window.length_scale)`（`tools/session_replay` 对没记比例的旧任务由调用方显式按 1.0 传入，不是回落）；该比例同时写入 `input_hash_core`（`scale=`），不同比例永不互放。
- **示例缩放**（`src/finesub/llm/example_builder.py::scaled_rows` / `_scaled_example`）：示例输入行时长按比例缩放、行间停顿不缩放，前文锚定末行结束、各块锚定首行开始以保持衔接；判语数字由 `{calc}`/`{thr:}` 动态计算。示例合并行按偏短档编写（测试在三档下逐条核对）。
- **pass 1 三档通用**：pass 1 prompt 固定使用标准档（`src/finesub/llm/prompt_constants.py::PASS1`），跨比例逐字不变，`-speaker-judge.json` 换档照常复用；仅 pass 2 之前的两道脚本挡按任务比例生效（见 [`passes-and-proofread.md#pass-2-分组与回退`](passes-and-proofread.md#pass-2-分组与回退)）。
- **锁存、dry-run 与 fast 自选**：
  - 锁存于 `correction-mode.json`（`length_scale` / `length_scale_source`），续跑压过一切，详见 [`resume-and-invalidation.md#任务级模式锁存-correction-mode`](resume-and-invalidation.md#任务级模式锁存-correction-mode)。
  - **dry-run**：风格已定（点名或仅默认风格）时计入档位；`auto` 未定时按其余层级解析并在 `plan.json` 注明 `STYLE_UNDECIDED`。
  - **fast 窗自选风格**：窗口挑出的风格档位**不改变**任务比例（prompt 已写死数字），比例不符时告警 `style-length-tier-window-pick`（`src/finesub/llm/length_tier.py::warn_window_pick`）。

## 语气词档位

翻译任务整行的垫词、附和、感叹删多少（`filler_tier`：`保留` / `标准` / `精简`，owner 2026-12-18；各档写什么见 [`../llm_prompts.md`「语气词档位与合并源数」](../llm_prompts.md#语气词档位与合并源数)）。

- **解析次序**（`src/finesub/llm/filler_tier.py::task_filler_tier` / `resolve_task_filler_tier`）：① 显式 `--filler-tier` → ② 实际注入版本的风格档案节 `[语气词]`（与字幕长度档位同一套读法：`style_tiers.first_style_tier`，叠用告警 `style-filler-tier-stacked`，非法值告警 `style-filler-tier-unknown` 忽略）→ ③ `config.toml` `[llm] filler_tier`（`settings.FILLER_TIER`）→ ④ `标准`。与长度比例在同一处解析（`correction_translation._with_style_tiers`），时机相同：风格定下之后、pass 1 之前。
- **锁存**：记在 `correction-mode.json` 的 `filler_tier` / `filler_tier_source`，续跑压过一切，显式传不同值只告警 `filler-tier-recorded`；没记这个字段的旧任务重新解析。不进窗口身份哈希：档位锁着，同一任务的窗不会换档。
- **传递**：同 `length_scale` 挂在窗口上（`SubtitleWindow.filler_tier`，拆半、分组、agent `serialize_window` 继承）；`None` 渲染 `保留`，即不跟档位的写法。pass 1（说话人裁判的形状一节）、单 pass 与 pass 2 都按窗口的档位渲染；pass 3 不看它。与长度比例不同，pass 1 的 prompt 随档位变，而 `-speaker-judge.json` 按存在性复用、不记档位：换档重跑要连它一起删（manual 写了；没做成自动失效，按「参数不同不是失效理由」）。
- **不跟档位的**：`basicA`（`efficiency` 档）与只纠错任务（中文源：`PassChoice.filler_tier` 为 `None`，给了 `--filler-tier` 告警 `filler-tier-correct-only`）。
- **dry-run 与 fast 自选**：同长度比例：风格未定时不计风格档位、`plan.json` 的 `filler_tier` 带 `note`；fast 窗自选的风格不改任务档位。

