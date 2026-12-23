# 开关轴、会话选模与任务图

- **职责**：任务级四开关轴、`resolved-switches.json`、CLI 统一入口、4 类会话选模、`task_graph` 能力授权（`batched`/`agentic`）与 `--fast` 判定；不涉及单窗内部 CSV 契约、路由池实现或续跑失效细则。
- **改这里时还要看**：路由与模型组/thinking 表见 [`../llm_harness_routing.md`](../llm_harness_routing.md)，准备任务对话细节见 [`../llm_harness_research.md`](../llm_harness_research.md)，窗口与注入预算见 [`windowing-and-budgets.md`](windowing-and-budgets.md)，续跑与锁存见 [`resume-and-invalidation.md`](resume-and-invalidation.md)，窗口 I/O 与请求回合细节见 [`window-io-and-thresholds.md`](window-io-and-thresholds.md)。
- **主代码入口**：`src/finesub/llm/routing/profiles.py::TranslationProfile`、`src/finesub/llm/stages/task_graph.py::plan_task_graph`、`src/finesub/llm/correction_translation.py::run_correction_task`、`src/finesub/llm/stages/plan.py::decide_fast_mode`。
- **关键搜索词**：`--media` `--retrieval` `--difficulty` `--continuity` `--fast` `--research-only` `resolved-switches.json` `window_requests` `style_pick` `window_flow` `request_channel` `agent_fetches` `emits_keep` `resolve_execution_strategy` `chain_serves_tool_session` `FINESUB_TASK_STRATEGY` `fast_decision` `fast_mode_for_research_only`
- **待瘦身**：本文超过 20 KiB（子文件目标 5–15 KiB）。改本文时，顺手把改到的那几节按[写文档的规矩](../README.md#写文档的规矩)「开发文档以提升 agent 的工作效率为目标」一条瘦身（代码看得见的换成 `src/` 指针，读数挪进 `experiments/`）；整份降到 15 KiB 以下后删掉这一行。

---

## 四开关轴与输出系数

正交四轴（`src/finesub/llm/routing/profiles.py::TranslationProfile`）取代了旧 6 档 preset（`--route`/`--level` 已退役）。媒体只有单一开关 `--media`（代码字段仍保留旧名 `correction_media`，因仅纠错窗读媒体）。

| 轴 | 取值 | 契约与影响面 |
| --- | --- | --- |
| `--media` | `text` / `audio` / `video` | 阶梯语义（`video` 蕴含 `audio`）；决定纠错窗携带的媒体、窗口媒体 token 规划与 prompt 媒体措辞；**不进输出系数**。 |
| `--retrieval` | `none` / `local` / `native` | `local` = 整套 harness 外部注入（准备任务回填 + 每窗请求回合 + 本地搜索代理）；`native` = 模型自带搜索工具；`none` = 无检索。三者互斥。 |
| `--difficulty` | `quality` / `intermediate` / `efficiency` | 定位旋钮，不从应答模型反推能力档位，也不钉其他开关；默认 `intermediate`（owner 2026-11-08）。决定格子的 prompt 变体与思考旋钮，预设可按档位绑不同模型组；前两档可走三 pass（`quality` 默认开裁判、`auto` 跑 pass 3，`intermediate` 两样都不），`efficiency` 限单 pass、仅出厂默认风格、禁开说话人裁判（owner 2026-10-30），详见 [`passes-and-proofread.md#三个-pass-选择与流转`](passes-and-proofread.md#三个-pass-选择与流转)。 |
| `--continuity` | `serial` / `parallel` | `serial`（默认）保留窗口间 advice 台账与词条透传链；`parallel` 撤除链式上下文并走两阶段一屏障并发纠错窗。并发调度与三链熔断见 [`concurrency-and-slots.md#并行纠错与三链熔断`](concurrency-and-slots.md#并行纠错与三链熔断)，`serial`/`parallel` 双向复用与告警见 [`resume-and-invalidation.md#l2-纠错窗口续跑与窗口计划`](resume-and-invalidation.md#l2-纠错窗口续跑与窗口计划)，key 用法与 serial 同构见 [`../llm_harness_routing.md`](../llm_harness_routing.md)。 |

### 开关解析与 `resolved-switches.json`

- **解析顺序**：四轴加独立的 `--knowledge {none,read,update}`（控制知识库读写与任务后更新，见 [`../knowledge.md`](../knowledge.md)）未在命令行显式传入时，按「激活预设 `defaults` → `default` 预设 `defaults` → `CODE_DEFAULTS`」落定，实现见 `src/finesub/llm/correction_request.py::resolve_switches`。`parallel_windows` 走同一优先级链，但预设值仅在最终 `continuity=parallel` 时生效。
- **落盘与审计**：每次纠错任务进入执行边界时在产物目录写 `resolved-switches.json`（`src/finesub/llm/correction_translation.py::_record_switches`），记最终值、各开关来源（`explicit` / `preset:<id>` / `default`）与 `active_preset`；`--verbose` 下打印取自预设的项。`finesub` 任务记录里五个开关只存命令行显式值（源与产物路径例外），并挂 `resolved_switches` 指针。
- **`reference_ingest` 例外**：参考资料导入**不读**路由预设的 `defaults`，其 `index.csv` 每行自带导入预设决定媒体与检索，路由预设仅管选模型。

### 输出系数 `output_coefficient` 与能力硬校验

- **输出系数公式**：`src/finesub/llm/routing/profiles.py::output_coefficient` 按 `BASE_COEFF + THINKING_COEFF + (RETRIEVAL_COEFF if retrieval != "none" else 0)` 合成。
  - **刻意排除项**：媒体不进系数（剪辑只占输入，owner 2026-09-30）；`difficulty` 不再进系数（取消了 `efficiency` 减免，其 `text/none/efficiency` 窗口容量降至原先约 57%）。系数不按开关组合逐格标定，运行时也不弹提示（owner 2026-09-30）。
- **任务组与 `native` 能力过滤**：纠错窗按 `correction_media` 归 `correction-mm` 或 `correction-text`（`src/finesub/llm/routing/capabilities.py::correction_task_group`；`LLMRole` 仅剩产物标签）。`retrieval=native` 是 per-call 能力而非独立链：在当前绑定模型组内按 `supports_native_search` 且 target 声明了 `native_search_tool` 过滤（`src/finesub/llm/routing/capabilities.py::endpoint_supports`）。
- **无静默降级红线**：开关高于输入媒体（缺 `--audio`/`--video`）在入口硬报错；能力过滤后无可用 endpoint 由 `src/finesub/llm/routing/capabilities.py::refuse_unmet_capabilities` 直接抛 `CapabilityUnavailableError`，绝不静默降级；降一级媒体就能跑时，报错写出该用的 `--llm-media`；能接的模型都在等 Codex 单独登录时同样拒绝（带音频的说话人裁判一并问，见 [`llm_local_agent.md`](../llm_local_agent.md)）。它问两次：转写之前（`correction_translation.refuse_unservable`，LLM 结果已在的任务放行；命令行与批量在 `pipeline._build_item` 建任务时问，URL 在下载前；直接调 `run_pipeline` 在分离前；参考资料导入在 `reference_ingest.stage_download` 里、下载前）与第一次模型调用之前（`validate_profile_capabilities`，连同启动告警）。纯免费 Gemini 3.x 不能联网，跑 `--retrieval native` 须启用付费档或显式绑定打包的 `gemini-native-search` 组（内含低于纠错/知识下限的 2.5 Flash）。运行期唯一保留的一级安全网是 `video->audio`，见 [`windowing-and-budgets.md#音视频剪辑与安全网`](windowing-and-budgets.md#音视频剪辑与安全网)。
- **Thinking 旋钮**：纠错调用的 thinking 档位来自预设级思考旋钮，出厂配置见 [`../llm_harness_routing.md`](../llm_harness_routing.md)。
- **退役 preset 兼容**：`src/finesub/llm/routing/profiles.py::LEGACY_PRESET_VECTORS` 与 `parse_profile_id` 仅保留旧 `text-low..mm-high` 名称解析以读取历史产物/回放夹具，不接受为 CLI 输入。

---

## 会话清单与选模规则

一次纠错 run 最多存在 **4 类** LLM 会话（旧的研究两轮、搜索 loop、每窗查询轮与 fast 融合轮已全部删除）。输出标签契约见 `src/finesub/llm/session_contract.py::SESSION_CONTRACTS`。

| 会话 | 真实触发谓词 | 任务组 | 媒体 | 调用形态与输出校验 |
| --- | --- | --- | --- | --- |
| 准备任务 | 非 fast 恒跑（`src/finesub/llm/correction_translation.py::_prepare_stage_runs`） | `research`（`native` 按能力过滤） | 纯文本 | 每 run（或超长素材每块）1 条对话（1–2 轮 + 解析重试）；按是否含 `<context_pack>` 分流走 `prepare_task_request` / `prepare_task_delivery`。 |
| 纠错窗 | 恒跑 | `correction-mm` / `correction-text` | 按 `correction_media` 附本窗剪辑 | 每窗 1 条对话：`request_channel` 为真时首条带请求通道（直交即 attempt 0，否则回填后交付），其余直进交付轮；请求走 `correction_request`，交付走 `output_protocol`（不进 `SESSION_CONTRACTS`）。 |
| fast 单窗 | fast 启用 | 同「纠错窗」 | 同上（整段剪辑） | 唯一 1 条对话（不跑准备任务），通道与校验同「纠错窗」。 |
| 统一知识更新 | `--knowledge update` 且 `--execute` | `knowledge` | 纯文本 | 每 chunk 1 次（`knowledge-update-chunk<NN>`）；自有 parser（只纠错任务仅跑 `name_checks`，见 [`correct-only.md`](correct-only.md)）。 |

### 选模四条规则

1. **格子绑模型组，不按角色分链**：任务组由会话与 `media` 定，模型组由激活预设的「任务组 × difficulty」格子绑定（未绑格按 difficulty 回落，见 [`../llm_harness_routing.md#模型事实池与路由链`](../llm_harness_routing.md#模型事实池与路由链)）。`retrieval=native` 在组内按能力过滤，空即报错。
2. **native 检索出处记录与后端不对称**：Gemini `groundingMetadata` 解析为 `{tool, query, queries, urls}` 挂在 attempt 的 `search_events` 上，**仅落 task artifacts，不进 exchange 固定列**（与本地 agent 一致）。每次调用记一行、**故意不按 query 拆**（Gemini 未说明哪条 URL 回答哪个 query，拆分属伪造归属）。本地 agent 中 Codex/Claude 有逐次完整 URL provenance，**agy 只报 query 不报 URL**；`src/finesub/llm/research.py::_mark_unverified_sources` 对零 URL 后端标 `verified: false`，做 native/local 对照时须计入此不对称。
3. **prompt 变体来自格子，禁止链内静默降质**：`correction-*` 的 `quality`/`intermediate` 格为 `capableC`，`efficiency` 格为 `basicA`（可被模型组 `variant_overrides` 覆盖）。旧的按应答模型推导 `effective_tier` 已删：组内退让绝不换 prompt；`native + quality` 同样拿 `capableC`。逐窗缓存记录实际变体名。
4. **agent 靠进组参与，policy 只是否决闸门**：execution policy 只能否掉组内已列出的 backend，**永远不能往组里塞入未列出的 agent**。带媒体剪辑的纠错窗（含 fast 单窗）在能力过滤阶段跳过纯文本 agent 候选（如 Codex 与 agy 的 Claude）。

---

## 准备任务与请求通道

准备阶段是**一条逻辑对话**（`src/finesub/llm/stages/prepare_task.py::run_prepare_task`）：首条消息含完整任务与交付契约；模型可直接交付 `<context_pack>`，或提一批请求由 harness 执行并作为下一条 user 消息回填（模型请求回复作 assistant 放回历史以保 REST 历史合法）。第二轮**必须交付**——再提请求按解析失败走同预算重试，**绝无第二次回填**。

能力只改请求通道，不删准备任务。下表「有索引」指 `src/finesub/llm/research.py::knowledge_index_available`（`--knowledge read|update` 且索引非空）：

| `retrieval` | 有索引 | 准备任务请求通道 | harness 回填 | 交付特性 |
| --- | --- | --- | --- | --- |
| `local` | 是 | `search_queries` + `requested_entries`/`keep_entries` | 本地搜索 + 查 KB | `<context_pack>` |
| `local` | 否 | 仅 `search_queries` | 本地搜索 | `<context_pack>` |
| `native` | 是 | 仅 `requested_entries`/`keep_entries` | 查 KB | `<context_pack>`（交付开原生搜索） |
| `native` | 否 | 无 | — | 一次交付（开原生搜索） |
| `none` | 是 | 仅 `requested_entries`/`keep_entries` | 查 KB | `<context_pack>` |
| `none` | 否 | 无 | — | 一次交付（prompt 要求 `sources=[]`，推断译名标「未核实」，疑点进 `uncertainties`） |

- **首轮预处理**：`<analysis_notes>` 仅在请求回复中要求（上限见 `src/finesub/llm/routing/config.py::ANALYSIS_NOTES_MAX_TOKENS`），作为回填后交付起点，**不注入纠错窗**。`--extra-info` 中的 URL（`local` 下上限 `src/finesub/llm/web_search.py::EXTRA_INFO_URL_EXTRACT_LIMIT`）预提取为 `<note_url_extracts>`；备注命中的索引词条（上限 `src/finesub/llm/routing/config.py::KB_PREINJECT_MAX_ENTRIES`）预注入并可被 `keep_entries` 保留，直接交付时同样进入种子。

### 窗口能力授权（`window_requests` / `style_pick` / `window_flow` / `emits_keep`）

窗口如何获取缺失输入由 `src/finesub/llm/stages/task_graph.py` 单点回答，其他模块禁止自行拼接半条布尔表达式：

- `window_requests`（`src/finesub/llm/stages/task_graph.py::window_requests`）：`retrieval=local` **或** 知识可读，与执行策略无关；语义即「丢掉的词条能不能再要回来」。`CorrectionRun.window_requests` 与准备任务下游额度（`src/finesub/llm/prompts.py::r1_request_cap`）直接读它，**绝不从 `request_channel` 反推**——只为选风格开的通道要不回词条。
- `style_pick`：fast 窗口需要执行 `--style auto` 选风格（fast + `auto` + 目录含 `default_style` 之外候选且尚未落盘记录）。它由编排层（`src/finesub/llm/stages/correction/run.py`）算好传入 `window_flow`，不在 `task_graph.py` 里判：只有编排层知道是否 fast、风格设置与是否已有记录的选择。
- `WindowFlow`（`src/finesub/llm/stages/task_graph.py::window_flow`）：派生 `request_channel = (strategy == "batched") and (window_requests or style_pick)` 与 `agent_fetches = (strategy == "agentic") and (window_requests or style_pick)`。运行与 dry-run 统一读 `window_flow`；fast 闸门刻意读 `window_requests or 有风格目录` 以避免把路由拉进 planner。
- **无请求能力时强制保留词条**：`window_requests` 为假时，准备任务与纠错窗 prompt 不含 `<keep_entries>` 块，harness 直接透传当前全集，透传与准备请求上限由 `KB_TRANSFER_MAX_ENTRIES` 提至 `KB_WINDOW_TOTAL_ENTRIES`（`src/finesub/llm/routing/config.py`），且从不修剪：这条路线要不回丢掉的词条，透传链是唯一副本，给「下一窗再补」留的余量纯属白丢。两档上限不一致是故意的，别统一。`none`/`native` 在有可读知识库时开放词条请求通道（owner 2026-09-30），故与 `local` 同走 `KB_TRANSFER_MAX_ENTRIES` + `<keep_entries>`。
- ⚠ **agentic 例外（所有档位均须 `<keep_entries>`）**：agentic 模式下 harness 未注入过任何正文可透传（执行者自行调 `kb_read`），若不由它点名，后续窗口将拿到空集。前提仍是索引可读（`--knowledge none` 下不输出也不解析，严守「KB 关闭不读正文」）。因此准备任务 `emits_keep = (window_requests or 准备任务自身 agentic) and 索引可读`（`src/finesub/llm/stages/prepare_task.py::run_prepare_task`）。

### 准入判据四条红线

⚠ **改动 `window_requests` / `request_channel` / `agent_fetches` / `emits_keep` 及可见集判据前必守**：

1. **复用判据就复用整条**：禁止往既有布尔条件里随手加 `or agentic` / `or run.agent_fetches`——这会抹掉原判据为假所依赖的隐含前提（如「KB 关闭即无可见集」）。扩条件前先确认「今天它为假靠谁兜底」；挪动判断与早退（如 fast 分支）的先后顺序同样危险。
2. **通则不能替代例外条款**：驳回一条引用了某节计划或某条款的复审意见之前，先去读那一节。
3. **修复本身易生新缺陷**：此族逻辑耦合度高，任何补丁都应配一条针对性的回归测试。
4. **按矩阵补洞而非按症状打补丁**：单格报错往往在没被点名的其余格存在同源漏洞，须通查「检索 × 知识可读 × 执行策略」的全部组合，不只修被点名的一格。

### 纠错窗任务概要

`request_channel` 为真时，纠错窗首条消息即纠错契约叠加「获取缺失输入」节，模型可直交终稿（作 attempt 0）或提一批请求；harness 查库（`local` 加一轮搜索）回填一次，交付与修复均在同一对话内完成。请求回合跑在纠错 cell 上（同模型组、同媒体）；`native` 下请求与交付两轮均开 `native_search=True`（owner 2026-09-30）。请求回合缓存、回填结构与 `style_pick` 契约见 [`window-io-and-thresholds.md#纠错窗口调用形态`](window-io-and-thresholds.md#纠错窗口调用形态)。

---

## 任务图与执行策略

### 会话图 `plan_task_graph`

`src/finesub/llm/stages/task_graph.py::plan_task_graph` 是纯函数，**不接受知识库路径与索引**（空库只是空工具结果，不改变任务图形状）。会话集合仅由 `fast` 与 `--knowledge update` 决定：

- **常规模式**：`prepare(global)` → `translate(window)`；`--knowledge update` 追加 `knowledge_update(global)`。
- **快速模式**：单个 `translate(whole)`；`--knowledge update` 同样追加 `knowledge_update(global)`（绝不塞进翻译任务）。
- `retrieval=none` + `--knowledge none` 下 `prepare` 照跑（整理素材与备注，`sources=[]`）；`media`/`difficulty`/`continuity` 均不增删会话。

### 执行策略 `resolve_execution_strategy`（`batched` vs `agentic`）

执行策略按任务组（`correction` 与 `research`）**分别解析**（`src/finesub/llm/stages/task_graph.py::resolve_execution_strategy`）——例如 `agy` + `--media audio` 时，纯文本 `prepare` 可走 `agentic`，带音频的 `translate` 走 `batched`。

解析为 `agentic` 须**同时满足两条件**：

1. 该任务组可用候选链的**全部**成员都是 `local_agent`（含任何 API 成员即落 `batched`）；
2. `src/finesub/llm/routing/capabilities.py::chain_serves_tool_session` 为真——链上**每个**可能应答的 agent 在本次调用下都真的能拿到 harness MCP 工具（回退到链尾时也会读到同一句「自己取」）。

⚠ **第二个条件不可省略**：传输方式由「会话档位 × 是否带媒体 × driver 是否认 MCP」决定（见 [`../llm_agent_tool_protocol.md#1-档位与形态`](../llm_agent_tool_protocol.md#1-档位与形态)），任一不满足会落到无工具的 capsule；若只看 backend 就判 `agentic`，harness 会收起请求回合却叫无工具的模型自己去搜，导致 `retrieval=local` 静默退化为 `none`。因此以下情形必为 `batched`：

- `correction_media != "text"` 的窗口任务（工具协议纯文本）；
- 会话档位为 `api` 或 `resume`；
- 开发者变量 `FINESUB_AGENT_TRANSPORT=capsule` 钉住的 `per-window`；
- `per-window` 下链上任一 agent target 的 `supports_mcp_config` 为假（探一次 `--help` 按 target 记忆化，探失败按不支持处理）。

**覆盖与记录**：优先级为调用方传入的 `override` 参数 > `FINESUB_TASK_STRATEGY=batched|agentic`（`TASK_STRATEGY_ENV`，开发/A-B 用；若强钉 `agentic` 到拿不到工具的链且有可请求输入，发 `task-strategy-pin-without-tools` 告警）> `--test-profile`（固定 `batched`）> 按链判定。窗口与准备任务各自的策略及来源（`override` / `env_pin` / `test_profile` / `<task_group>_chain`）记入 `task_graph` artifact。

---

## 快速模式

短输入走单窗形态（`--fast auto|on|off`，默认 `auto`）：跳过准备任务、不写 `*-research-context.json`，整段作单个 `translate(whole)` 窗口处理；`--extra-info` 经 `src/finesub/llm/stages/plan.py::fast_context_pack` 作为 `general_context.user_notes` 直接注入；`--context-file` 传入的现成上下文照常注入。

### `decide_fast_mode` 判定闸门

`src/finesub/llm/stages/plan.py::decide_fast_mode` 使用纠错格绑定组的规划包络（`correction_planning_limits`，绝不省略以防静默回落 `DEFAULT_LIMITS`），结果与读数写入 `fast_decision` artifact：

- **前置包络检查**：若绑定组 `prompt_input_limit <= FAST_FILL_INPUT_RESERVE_TOKENS`（`src/finesub/llm/routing/profiles.py`），直接按名拒绝进入 fast——该预留是回填块绝对上限之和，刻意不为小上下文模型等比缩放（owner 2026-09-30）。
- **四项全部通过才启用**：
  1. **输出**：全量 `expected_output_tokens <= window_output_budget(limits, fast=True)`（公式与常量指针见 [`windowing-and-budgets.md#输入段序列与窗口规划`](windowing-and-budgets.md#输入段序列与窗口规划)）。
  2. **输入**：首条消息（`countTokens`）+ 整段剪辑媒体 token `<= prompt_input_limit - FAST_FILL_INPUT_RESERVE_TOKENS`（`--style auto` 的候选目录随首条消息一起称重）。
  3. **质量护栏**：`window.budget.guard_tokens`（整段 `<asr_result>` + 旁轨按 1/3 计）`<= max_window_subtitle_tokens`（`0` 关闭）。
  4. **Pass 3 包络**（仅当任务会跑 pass 3）：`system_prompt() + extra_info + PROOFREAD_SUBTITLE_FACTOR * subtitle_input <= proofread_limits.prompt_input_limit`（fast 任务的 pass 3 也是一整窗，见 `src/finesub/llm/stages/plan.py::PROOFREAD_SUBTITLE_FACTOR`）。
- **失败语义**：`--fast on` 任一项不过即抛 `CorrectionRequestError` 退出；`--fast auto` 回落常规多窗并记录原因；`--fast off` 直接跳过判定。

⚠ **输入闸门一律按 batched 形态组装首条消息**：agentic 纯文本链实际不带知识库索引与请求通道说明，因此被略微多算（偏保守、安全回落多窗；实测多算量见 [`../experiments/llm-harness-calibrations.md#fast-模式-agentic-首条消息多算量`](../experiments/llm-harness-calibrations.md#fast-模式-agentic-首条消息多算量)）。刻意不把路由与 driver 探测拉进 planner（owner 2026-09-30 结案）；仅在全 agent + 纯文本 + `--fast on` 且输入卡线时可能报错。

---

## CLI 入口与参数

- **默认 dry-run，真实调用须 `--execute`**：`python -m finesub.llm.correction_translation <stable.json>` 默认只出计划与 prompt（`--prompt-dir` 落盘，否则 stdout 打印不含消息正文的 JSON）。带音频/视频的 `--execute` 必须传 `--audio`（`--media video` 另须 `--video`）；旧 `--audio-file-id` / `--upload-audio` 已移除。
- **统一任务边界**：模块 CLI、管线 `translated-srt`/`final-srt` 阶段与 `reference_ingest` 全部经 `CorrectionRequest` 进入 `src/finesub/llm/correction_translation.py::run_correction_task`——统一按产物存在性跳过已完成的 `-translated.srt`/最终 SRT（欠着的后处理、成品补判与 `--knowledge update` 照常补完；重跑须删产物），统一持有 agent 槽位/会话域/知识库 pin，并在会话域关闭后写 `llm_harness` 计时与任务报告。
- **参数全集**：完整开关与默认值声明见 `src/finesub/llm/correction_translation.py::parse_args` 与 `src/finesub/llm/correction_request.py::CorrectionRequest`；以下是易踩坑的跨参数契约：
  - **管线媒体降级**：管线 CLI 的 `--llm-media video` 遇到纯音频输入时自动降为 `audio` 并提示（模块 CLI 缺 `--video` 硬报错）。
  - **`difficulty=efficiency` 风格硬约束**：只用出厂默认风格 `FACTORY_STYLE_NAME`（`src/finesub/llm/knowledge/style.py::FACTORY_STYLE_NAME`）；配置里的 `style` 与库内 `default_style` 不生效；命令行点名风格（含 `auto`）或 `--style-mode update` 均硬报错；续跑沿用任务已记录风格。例外：`reference_ingest` 传 `style_efficiency_cap=False` 以允许各档位选学风格。生产 CLI **故意不提供 `--variant`**（按名覆盖仅存在于 `tools/session_replay`）。
  - **`--research-only` 冲突**：只跑准备任务写出 `research-context.json`，同样需 `--execute` 才调模型；与 `--context-file` 冲突；因快速模式无准备任务，`src/finesub/llm/correction_request.py::fast_mode_for_research_only` 将 `--fast auto` 落为 `off`、`--fast on` 直接报错退出。
  - **`--parallel-windows`**：仅 `continuity=parallel` 生效，串行模式忽略；未传时取预设 `parallel_windows`，否则 1（任务级并行优先于窗级并行，见 [`concurrency-and-slots.md`](concurrency-and-slots.md)）。
  - **`--extra-style`**：注入纠错 system prompt 的附加风格段落；中文只纠错任务忽略它并发一次告警（见 [`correct-only.md`](correct-only.md)）。
