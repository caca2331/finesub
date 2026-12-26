# 续跑、缓存与失效规则

- **职责**：全 harness 续跑与失效的单一事实源——L1 `session-checkpoints.jsonl`、L2 `correction-windows.jsonl` 与 `correction-window-plan.json`、L3 `research_reuse_key`、`correction-mode.json` 任务级锁存，以及全部 sidecar 的续跑失效总表。
- **改这里时还要看**：新增任务开关或输入字段时同步对照对应特性页（[`passes-and-proofread.md`](passes-and-proofread.md)、[`speaker-judge.md`](speaker-judge.md)、[`side-tracks.md`](side-tracks.md)、[`chat-condense.md`](chat-condense.md)、[`correct-only.md`](correct-only.md)）；窗口拆分与预算公式见 [`windowing-and-budgets.md`](windowing-and-budgets.md)。
- **主代码入口**：`src/finesub/llm/session_checkpoint.py::SessionCheckpointStore`、`src/finesub/llm/stages/correction/commit.py::_task_fingerprint`、`src/finesub/llm/stages/correction/context.py::ResumeLedger`、`src/finesub/llm/correction_mode.py::PassChoice`、`src/finesub/llm/research.py::research_reuse_key`。
- **关键搜索词**：`session-checkpoints.jsonl` `correction-windows.jsonl` `correction-window-plan.json` `correction-mode.json` `WINDOW_INVALIDATION_INPUTS` `input_hash_core` `RESEARCH_REUSE_GATES` `RESEARCH_REUSE_AUDIT_ONLY` `parallel_entry_set` `resumable=False` `correction-older-prompt-windows` `correction-advice-missing` `length-scale-recorded` `window_refit_report` `may_split` `--no-resume` `*.invalid`
- **待瘦身**：本文超过 20 KiB（子文件目标 5–15 KiB）。改本文时，顺手把改到的那几节按[写文档的规矩](../README.md#写文档的规矩)「开发文档以提升 agent 的工作效率为目标」一条瘦身（代码看得见的换成 `src/` 指针，读数挪进 `experiments/`）；整份降到 15 KiB 以下后删掉这一行。

> **总口径**：一个 harness LLM session 跑完且校验通过就是一个 checkpoint，重跑直接复用；L1/L2/L3 回答的是「改了什么之后这个 checkpoint 就不算数」，不是复用单位。术语边界：**窗口** = 字幕切出的一段，纠错链上一窗即一次 **session**；**stage** = 流水线一大步（调查 / 纠错 / …），内含若干各自存档的 session。

## L1 会话级续跑

- **适用范围与落盘**：传入 `--task-artifact-dir` 且 `resume=True`（默认开启）时，经当前 parser/contract 验证通过的原始响应追加写入 `<artifact_dir>/session-checkpoints.jsonl`（`src/finesub/llm/session_checkpoint.py::SessionCheckpointStore`），覆盖准备任务的请求/交付回复（`prepare-t1` / `prepare-t2`，超长素材按块 key）与纠错窗口请求回合（session `request`，key 为 `chunk_id`；请求回合直接交付的回复同样入账，回放时作 attempt 0 再过 validator）。纠错交付轮归 L2 `correction-windows.jsonl`，知识更新另有 `knowledge-update-chunks.jsonl`。
- **JSONL 容错与原子性**：所有 append-only 账本统一走 `src/finesub/jsonl.py::iter_records` / `append`——仅按 `\n` 切行（`dumps` 转义 U+2028/U+2029，防 `splitlines` 撕裂记录），追加前自动补齐崩溃留下的未换行半行；加载时忽略截断末行、坏 JSON、未知 schema/status 或 `content_hash` 不符的记录，非末行坏行报一次 `Warning:`。
- **严禁放松 `input_hash`**：`src/finesub/llm/session_checkpoint.py::session_input_hash` 覆盖精确组装后的 `messages`、`PROMPT_VERSION`、`call_config`、`extra_identity` 与 `execution_identity`。**绝不放松其中任何字段**：它是工具会话 `submit()` 的 compare-and-swap 令牌（[`llm_local_agent.md`「统一任务协议与状态机」](../llm_local_agent.md#4-统一任务协议与状态机)）与统一 task runtime 的提交口径（同一份「[模块边界与分阶段实施](../llm_local_agent.md#12-模块边界与分阶段实施)」）。
  - **边界**：精确匹配只管单次调用，不要求整条任务保持同一模型或 prompt。L1 仅服务「外层 stage/window 尚未提交」时的单次调用恢复；重跑命中后仍须再过**当前** parser/contract，复验失败则 live 重打。它绝不向上推翻已提交的 L2 窗口或 L3 research context。
  - **请求回合命中仅省模型调用**：关联的本地搜索仍会重新执行。
- **⚠ 例外：`resumable=False` 不入账**：`agent_session_mode=resume` 下跨窗继承隐含 provider conversation handle 的调用，由 `src/finesub/llm/client.py::LLMCallResult.resumable` 标为 `False`，**不写入 L1 账本**（准入门 D 的 C 案，[`../llm_local_agent.md`](../llm_local_agent.md) §7）。原因：hash 无法覆盖仅厂商知晓的历史，入账会把不同输入误判为同一次；代价仅是中断后该次调用重发，不影响已提交窗口/stage。
- **`--no-resume` 语义**：使 L1 与 L2 两种账本均不读不写，但**不删除旧文件**，也**不关闭** pipeline 对完整 `*-research-context.json` / 成品 SRT 的 stage 级存在性复用。

## L2 纠错窗口续跑与窗口计划

### 账本记录与回放校验

- **写入门槛**：仅缓存「校验通过且非 `output_limited`」的叶窗口原始响应，追加写入 `<artifact_dir>/correction-windows.jsonl`（`src/finesub/llm/stages/correction/context.py::ResumeLedger`）。拆分父窗写 `split_into`，恢复时重建完整 `-a/-b` 拆分树，使首次拆出的前半窗可复用。
- **统一回放入口**：串行、并行、复用计划的 refit 与三 pass 规划共用 `src/finesub/llm/stages/correction/context.py::ResumeLedger.replay`：
  1. 匹配 `task_fingerprint` 与不含词条签名的 `input_hash_core`（完整 `input_hash`、注入词条 keys、`knowledge_version` 仅作审计，不门控回放）。
  2. 将原始响应按记录里实际保存的 `variant`（旧记录缺 `variant` 时才用 `capability_tier` 兼容回落）重过**当前** `validate_correction_window_output`。记录中点名的 `variant` 或档位已删除（如旧 `capableB`）时视为校验不过、重做，不报错。
  3. 回放一律传入 `spk_any_track=True`（只验 `spk` 形式，不验当时串行接力可见的轨集：续跑 refit 或并行续跑时看不到当时接力过来的轨）；`single-judged` 窗若当时因 `spk` 修复用尽被照收，按记录的 `spk_unchecked=True` 照样回放。
  4. 带 `flawed` 的记录（`--accept-flawed` 放行的窗）只在本次也开着时回放，按放行时的放宽校验；关着就重问（补的原文只是用户同意之后的占位）。带 `unsearched: "window"` 的（窗口自己的搜索有没搜成的）同样如此；`"preparation"` 的照常回放，它要重做的是准备任务。
- **窗口级 `input_hash_core` 覆盖项**（`src/finesub/llm/stages/correction/commit.py::_window_input_hash`）：渲染后的只读前文 CSV + 本窗输入 CSV（含列布局、`gap` 方向、局部编号、`turn` 接缝、`capableC-tracked` 的 `track` 列）+ 分组固定标记（`window.grouped` 时，使同块分组窗与回退单 pass 窗永不互放）+ 窗口长度比例（`scale=<Thresholds.at(window.length_scale).scale>`）+ 渲染后的旁轨块（启用旁轨的任务即使切片为空也带，未启用旁轨的任务哈希不变）。

### 失效键白名单与故意排除项

- **显式 include 白名单** `src/finesub/llm/stages/correction/commit.py::WINDOW_INVALIDATION_INPUTS`：仅含 `test_profile`、`source_fingerprint`（`*-stable.json` 解析后的 id/时间/文本序列，排版或无关字段改动不算变化）与 `media_identity`（源媒体 `path` + `size`，**故意不含 `mtime`**，避免重下载或 `touch` 同一音频作废已提交窗）。`_task_fingerprint` 断言 payload 与该列表完全一致；新增字段必须显式归类并有测试钉住，漏分类的失败方向是「多跑一窗」而非「静默错用」。
- **⚠ 翻译风格不在失效键内**（owner 2026-09-02）：中途改 `extra_style` 或 `--style` 均不作废已完成窗口；前半段与后半段口吻不同由 owner 判定可接受，不值得重跑整批（风格条目有界、形状固定，与词条正文同档）。
- **⚠ Prompt 版本不在失效键内**（owner 2026-11-08）：升级 `PROMPT_VERSION`、`GROUPED_PROMPT_VERSION` 或 `TRACKED_PROMPT_VERSION`（`src/finesub/llm/stages/correction/commit.py::window_prompt_version` 逐窗按类型记录）不作废已提交窗口，窗口计划与 `parallel_entry_set` 照用。
  - 阶段结束时仅对**真正回放了**的旧版窗按版本分开计数告警一次 `correction-older-prompt-windows`（`src/finesub/llm/stages/correction/run.py::_warn_older_prompt_windows`）；要全部重做须删 `correction-windows.jsonl`（新版窗也会一并重做）。
  - 仅两种旧窗会被重做：① **渲染输入变化**（如 `csv-v111` 换 `gap` 方向改变 `input_hash_core`）；② **当前校验器收紧不再放行**（含 `KEPT_FLOOR`、`serial_shift`、按比例缩放的绝对门槛等）。
  - **硬规则（owner 2026-11-08）**：输出列语义变化时**必须更换 header 列名**（回放逐字校验 header，改名即自动重做旧窗）；同名换义会被按旧义复用，故意不设手工兼容常量。
- **其余故意排除项**：`execution_identity`（模型、预设、模型组、thinking、execution policy、agent driver/effort/超时，支撑「切组续跑」，见 [`../llm_local_agent.md`](../llm_local_agent.md) §11）、`difficulty`/`variant`（逐窗记录，按实况校验）、知识库词条与常见错误正文（词条库会自动提交，只记 `knowledge_version` 作审计）、`task_update_feedback`（仅增尾块）、`context_pack`（按 source-id 区间寻址），以及全部几何旋钮（`correction_media`、`retrieval`、`continuity`、`--output-scale`、窗口上限、组包络）。

### 窗口计划持久化与 refit 预拆

- **边界持久化**：非 fast 且 `resume=True` 时，规划结果写入 `<artifact_dir>/correction-window-plan.json`（schema v2，`src/finesub/llm/chunking.py::window_plan_payload` / `rebuild_windows_from_plan`），仅复用门控 L2 `task_fingerprint`。文件**只存边界身份**（`chunk_id` / `segment_ids` / `overlap_ids` / `boundary_reason`），clip 区间、token 预算与只读前文恢复时按当前 profile、组包络与媒体时长现算，杜绝旧包络混入新一轮。
- **单次解析不变式**：单次运行只调用一次 `src/finesub/llm/stages/correction/run.py::resolve_correction_plan`，所有需要边界的步骤（含说话人裁判）共用其返回值；二次调用会把刚写盘的新计划误判为 `reused`，导致错读旧账本。已完成任务补跑裁判时传 `persist=False`（取存盘边界不看指纹、不写回）。
- **refit 预拆流程**（`src/finesub/llm/stages/correction/run.py::_RefitEnvelope`）：复用计划先展开既有 `split_into` 树，跳过可回放叶，再对 pending 叶逐项核对当前输入包络、输出 CSV 上限、raw 输出上限、音频秒数与质量护栏（旁轨按 1/3 计入 `guard_tokens`，与规划器同一 `effective_window_subtitle_cap` 口径）。超限叶在发车前递归对半预拆并写入 `reason: "resume_refit"` 的 `split_into` 记录，打告警 `correction-windows-refit` 并写 `window_refit_report` artifact；单段仍放不下时带 source ids、估算值、限额与失败面硬报错终止。
  - **计划只细不粗**：换大模型想合并成更少窗口，须显式删除 `correction-window-plan.json`（同时放弃原 `chunk_id` 缓存寻址）。
- **⚠ 预拆与重试拆分共享同一份预算**：refit 同样经过 `src/finesub/llm/stages/correction/context.py::WindowGeometry.may_split`（受 `WindowGeometry.MAX_SPLITS` 限制），深度到顶即报错终止，防止每次续跑多拆一层。
- **⚠ 上限只管「能不能新拆」，不管「能不能回放」**：早年上限较高时已提交的深层叶（如 `0001-a-a`）仍由 `ResumeLedger.expand_cached_splits` 完整重建并回放，仅拒绝从它继续新拆。

### `serial` / `parallel` 回放与双向互切

- **serial 回放**：按窗口顺序回放，并在 `src/finesub/llm/stages/correction/serial.py::_commit_replay` 重做 `commit_window → advice / keep_entries` 演化，使后续 live 窗看到的台账与首次运行一致。
- **parallel 回放**：允许任意窗口子集命中；屏障优先读取同一 JSONL、同源指纹下首次持久化好的 `parallel_entry_set`（`src/finesub/llm/stages/correction/commit.py::_load_parallel_entry_set`），**不**用剩余 pending 窗的请求重算而缩小固定集（key 固定，正文从当前 KB 重渲染）。调度与三链熔断细节见 [`concurrency-and-slots.md`](concurrency-and-slots.md#并行纠错与三链熔断)。
- **双向互切规则**（以 `ResumeLedger.replay` 与 `_commit_replay` 源码为准）：`serial` 与 `parallel` **双向均允许复用**已完成窗口，同一任务产物可合法混合两种执行方式。但 `parallel -> serial` 触发每窗一次告警 `correction-advice-missing`：parallel 窗从不写 `<next_advice>`，恢复后的 serial 台账缺这一段，后续 live 窗所见上下文不同——允许，但不静默。

## L3 准备任务复用

- **门控与审计分组**：`<artifact_dir>/<stem>-research-context.json` 的 `planning` 字段全部落盘，复用比较只看 `src/finesub/llm/research.py::research_reuse_key` 抽取的 `RESEARCH_REUSE_GATES` 白名单：
  - `stable_json_hash`（解析后字幕序列哈希）
  - `extra_info_hash`
  - `test_profile`（防 smoke 与生产混用）
  - `research_semantics_id`（当前为 `retrieval` + 只纠错时附加 `,correct_only`；翻译任务 id 不变，见 `src/finesub/llm/research.py::research_semantics_id`）
- **显式二分断言**：`planning_metadata` 的每个字段必须归入 `RESEARCH_REUSE_GATES` 或 `RESEARCH_REUSE_AUDIT_ONLY` 之一（测试断言二者之并等于全部字段），防止新增字段静默漏审。
- **审计项不作废**：`prompt_version`（记的是纠错的 `PROMPT_VERSION`，非准备任务自身，不告警；超长素材分块调查同此）、`execution_identity`、知识库内容/开关、`collect_task_feedback`、媒体/窗口几何、difficulty、continuity 均不作废已提交调查。`side_tracks_hash` 亦为审计项：增删改媒体旁轨后续跑不重跑准备任务，但告警 `research-side-tracks-changed` 提示删除产物及 `-cNN` 分块文件以重读。
- **损坏备份策略**：读盘失败、结构不兼容或含无 source-id 区间笔记（`load_research_context` 拒收）时，覆盖前通过 `src/finesub/llm/research.py::backup_unrecoverable_json` 复制为同目录 `*.invalid[.N]` 并告警 `research-context-unrecoverable`；**备份失败则拒绝覆盖**。fast context 规则不变。

- **放行过的背景资料**（`src/finesub/llm/research.py::_prepared`）：准备任务失败或有搜索没搜成、而 `--accept-flawed` 开着时，落盘的背景（或分块）标 `flawed`，同样只在开着时复用，关着就重做；已提交的纠错窗不跟着重做。

## 任务级模式锁存 correction-mode

- **生命周期与原子落盘**：`src/finesub/llm/correction_mode.py::PassChoice` 在准备任务完成（及风格定下）后、纠错窗口开跑前原子写入 `<artifact_dir>/correction-mode.json`（`record_choice`，`MODE_VERSION = 1`）。dry-run 与 `--research-only` 不写此文件。
  - ⚠ **准备阶段中断尚未落盘**：若额度在准备任务里就耗尽，该文件尚未写出，续跑按新任务做准入校验（如换 `--difficulty efficiency` 续跑时命令仍带 `--diarize judge-*` 会被拒，须去掉后再续）。
- **核心原则**：续跑一律延续记录的选择，后续改默认档、预设或 `config.toml` 不重推；`--no-resume` 重新判定（但不跳过「成品已在」的捷径）。
- **字段锁存与旧任务兼容总表**（全字段以 `PassChoice.to_metadata()` 为准，增补可选字段不升 `MODE_VERSION`）：

| 字段 | 新任务来源 / 特性页 | 续跑行为与冲突处理 | 缺字段 / 无文件旧任务回落 |
| --- | --- | --- | --- |
| `mode` (`single` / `single-judged` / `three-pass`) | [`passes-and-proofread.md`](passes-and-proofread.md#三个-pass-选择与流转) | 照记录走；开关若指向另一种裁判走法（`single-judged` ↔ `three-pass`）告警一次 `three-pass` 仍照记录；三 pass 续跑换到无分组版格子时已提交分组窗照放、余窗回退单 pass 并告警 | 有窗口计划/缓存但无此文件 → `single` |
| `proofread` (`bool`) | [`passes-and-proofread.md`](passes-and-proofread.md#pass-3-整片校对) | 照记录走；若为真且 `proofread.json` 欠账，续跑不走成品捷径 | 无文件 → 仅显式 `on` 跑，否则不跑 |
| `speaker_judge` (`off` / `text` / `audio`) | [`speaker-judge.md`](speaker-judge.md#开关窗口与分层模型) | 由语音流水线 `src/finesub/stages.py::task_diarize` 直接读回（`correction_mode.py` 故意不 import 纠错层），续跑照走；显式指定与记录不同的裁判值按新任务准入校验 | 缺字段且窗口或成品已在（`started()`）→ `off`，防突增 `turn` 列作废已交付窗 |
| `length_scale` / `length_scale_source` | [`window-io-and-thresholds.md`](window-io-and-thresholds.md#合并门槛与任务长度比例) | 记下即压过一切（含 `config.toml` 与风格档位）；显式值不同只告警 `length-scale-recorded` | 缺字段 → 重新解析（比例进入窗口哈希 `scale=`，旧窗本就重做） |
| `filler_tier` / `filler_tier_source` | [`window-io-and-thresholds.md`](window-io-and-thresholds.md#语气词档位) | 同上，显式值不同只告警 `filler-tier-recorded`；只纠错记 `null` | 缺字段 → 重新解析（不进窗口哈希） |
| `correct_only` / `source_language` | [`correct-only.md`](correct-only.md#语言判定与模式记录) | 照记录走，即使素材后来重转成别语 | 缺字段或已开工无文件 → `False`（按翻译续跑） |
| `inline_proofread` (`bool`) | [`passes-and-proofread.md`](passes-and-proofread.md#窗内校对) | 照记录走；若续跑时纠错格不再只答 capableC，单窗记 `skipped` | 缺字段 → `False` |
| `side_tracks` (`bool`) | [`side-tracks.md`](side-tracks.md#旁轨格式预算与-media-行) | 照记录决定「允许与否」，实际使用 = 记录允许 ∧ 文件在；文件每次现读，增删改按窗口哈希重做受影响窗 | 缺字段 → `False` |

锁住 `length_scale`：续跑时 pass 2 分组按 pass 1 的结果加门槛重算，比例一变，已交付的窗被重做或混着两种比例；要换只能删 LLM 产物重跑（成品已在时 `--no-resume` 不起作用）。

## Sidecar 续跑与失效总表

以下 sidecar 独立于 L1/L2/L3 维护各自的细粒度续跑，均在单单元完成后立即落盘，**升级各自 prompt 版本均不作废已通过单元**：

| Sidecar（位置） | 事实源实现 | 单元级复用键与重做条件 | Prompt 升版 / 模式切换 | `--no-resume` 与成品捷径 |
| --- | --- | --- | --- | --- |
| `proofread.json`（`<artifact_dir>/`） | `src/finesub/llm/stages/proofread/run.py::run_proofread` / `proofread_owed` | 按窗比 `_input_digest`（本窗与前后只读行（带标记的行连标记）、标题、通用背景、用户要求、专属背景、风格、各窗纠错时注入的 KB 词条；开 `FINESUB_PROOFREAD_SIDE_TRACKS=1` 且有旁轨时含媒体轨）。状态非 `success` 或哈希变才重问；照用回答不按现行 `parse_changes` 重验 | 沿用旧版 `proofread-v*` 照用，汇总告警 `proofread-older-prompt-windows`；删此文件可全量重跑 | 记有 `proofread=true` 且状态为 `failed` 或中断留空时，续跑跳过成品捷径、窗口全从 L2 回放后只补欠账窗；`--no-resume` 不绕过成品捷径，但重跑 pass 3 时忽略旧记录全量重问 |
| `<stem>-speaker-judge.json`（`-stable.json` 同级） | `src/finesub/speech/diarization/judgments.py::read_judgments`（`holds` / `covers`） | 全文件比 `rows_hash`（不合整份丢弃）；每单元比行、完整 `speaker` 对象、画像用轨；结果缺 `results` 或形状非法重判；三 pass 另要求 `acts`；有 `present`/`partial` 媒体轨另要求 `cats` 且媒体轨指纹 `side_tracks` 匹配（增减弹幕轨不重判） | 升级 `speaker-judge-v*` 不重判；换模态（text ↔ audio）续跑沿用已判单元并告警；删 sidecar 重判 | 成品在但未覆盖全窗时，非 `single-judged` 任务走补判只重渲 `-annotated.csv` 的 `spk` 列（`covers` 不查媒体轨指纹）；`single-judged` 永不补判 |
| `<stem>-chat-condensed.json`（`-stable.json` 同级） | `src/finesub/llm/side_tracks/condense.py::condensed` | 按 60s 桶比弹幕 `digest`（时间、文字、作者、条数、金额，不含整轨编号）；仅重做缺失或哈希不符的桶（已退回 `literal` 的桶不重试）；记录未打完成标记时读侧临时按字面匹配现算 | 续跑锁用记录的路线与模型组，传不同 `--chat-condense` 仅提示 `chat-condense-recorded`；prompt 升版不作废，提示一行；文件损坏告警 `chat-condensed-unreadable` 当无记录 | 续跑全量完成时不查组内可用性；未完且原组无可用行时，组尾带 `literal` 自动全退字面匹配，否则（或这个组已不在路由里）开工前硬报错 |
