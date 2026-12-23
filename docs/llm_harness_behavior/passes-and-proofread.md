# 三个 pass、Pass 2 分组与校对

- **职责**：`single` / `single-judged` / `three-pass` 模式选择与拒斥、pass 2 行分组与回退、pass 3 整片校对（`--llm-proofread`）与单 pass 窗内校对（`--llm-proofread-inline`）。
- **改这里时还要看**：pass 1 裁判与 `SpeakerBook` 见 [`speaker-judge.md`](speaker-judge.md)，锁存与续跑总表见 [`resume-and-invalidation.md`](resume-and-invalidation.md)，长度比例门槛见 [`window-io-and-thresholds.md`](window-io-and-thresholds.md)，退化重做与补丁修复协议见 [`validation-retry-and-merge.md`](validation-retry-and-merge.md)。
- **主代码入口**：`src/finesub/llm/stages/three_pass.py::choose`、`src/finesub/llm/grouping.py::pass2_windows`、`src/finesub/llm/stages/proofread/run.py::run_proofread`、`src/finesub/llm/inline_proofread.py::next_step`。
- **关键搜索词**：`three-pass` `single-judged` `refuse_judge` `foreign_sidecar` `Seam.MAY` `可并` `capableC-grouped` `--llm-proofread` `proofread.json` `proofread-input.json` `proofread-older-prompt-windows` `FINESUB_PROOFREAD_SIDE_TRACKS` `parse_changes` `--llm-proofread-inline` `inline_proofread` `correction_window_proofread` `CPS_LIMIT`

---

## 三个 pass 选择与流转

开说话人裁判走三个 pass；例外是 `intermediate` 并进单 pass（`single-judged`，owner 2026-11-11）。不开裁判一律 `single`（有无声学标签皆同）。默认档 `intermediate` 不开裁判；跑到 LLM 阶段的 `quality` 默认开裁判走三 pass。决策记录见 [`../ledgers/llm_design_notes.md`](../ledgers/llm_design_notes.md#三个-pass-的决策记录2026-10-1517) 与 [`../ledgers/llm_design_notes.md#intermediate-单-pass-兼认人与窗内校对的决策记录2026-11-1011`](../ledgers/llm_design_notes.md#intermediate-单-pass-兼认人与窗内校对的决策记录2026-11-1011)；价格加权花费对比见 [`../experiments/llm-harness-calibrations.md#三个-pass-与窗内校对花费倍数`](../experiments/llm-harness-calibrations.md#三个-pass-与窗内校对花费倍数)（三 pass 高于「裁判+单 pass」，`single-judged` 加窗内校对仍低于三 pass 前两步）。

### 模式判定（`choose` / `folds_judge`）

入口：`src/finesub/llm/stages/three_pass.py::choose`、`task_choice`、`folds_judge`；档位集定义在 `src/finesub/llm/correction_mode.py`。

- **`single`**：`speaker_judge == "off"`，理由 `speaker judge off`。有声学标签时单 pass `capableC` 自行认人定形（[`../llm_prompts.md#单-pass-的拼法`](../llm_prompts.md#单-pass-的拼法)）。
- **`single-judged`**：满足 `folds_judge`（开裁判、`ONE_PASS_JUDGE_DIFFICULTIES`、纠错格全候选具备 `src/finesub/llm/prompt_variants.py::has_tracked_variant`）且行数据满足 `src/finesub/llm/window_speakers.py::tracked_rows`（单 block 声学标签、非云端）。
  - **模态以 `--llm-media` 为准**（owner 2026-11-11）：`judge-audio` 配 `--llm-media text` 按纯文本认人；纠错带音频时不论 `judge-text`/`judge-audio` 均带音频认人；两类偏差及只纠错走本路（中文验收认人不如三 pass）均在开跑与续跑各告警一次（`three_pass._say_single_judged`）。
  - **故意不做**：`judge-audio` 的拆行/补字/插行只在 `quality` 的 pass 1，这里不做。缺任一条件转入 `three-pass` 判定。细则见 [`speaker-judge.md#并进单-pass`](speaker-judge.md#并进单-pass) 与 [`window-io-and-thresholds.md#各变体输出契约`](window-io-and-thresholds.md#各变体输出契约)。
- **`three-pass`**：开裁判且不走 `single-judged` 时走；要求 `THREE_PASS_DIFFICULTIES` 且纠错格全候选具备 `src/finesub/llm/prompt_variants.py::has_grouped_variant`。声学分离失败或无标签时仍记 `three-pass`，裁判跳过、各窗回退单 pass prompt，pass 3 照档位跑。历史仅声学标签记为 `three-pass` 的旧任务续跑无裁判时，`three_pass.pass1_shape` 返回 `None`、告警 `three-pass`，未完成窗按单 pass 跑。

### 启动拒斥（`refuse_judge` / `foreign_sidecar`）

入口：`src/finesub/llm/stages/three_pass.py::refuse_judge`、`src/finesub/llm/stages/correction/speaker_book.py::foreign_sidecar`。

- **禁「裁判 + 单 pass」两步混跑**（owner 2026-10-30）：`efficiency` 或纠错格既走不了 `single-judged` 又无分组版时开裁判，启动报 `CorrectionRequestError`。
- **禁覆盖他人 sidecar**（owner 2026-11-10）：将走 `single-judged` 且旁有非 `single-pass` 写的 `-speaker-judge.json` 时硬报错，提示删除或换 `quality` 复用，防覆写已花额度的判决。
- **检查时机**：pipeline 仅在目标阶段 ≥ `translated-srt` 时于说话人分离前检查（`src/finesub/stages.py::_refuse_judge_without_split`），停在 `raw-srt` 不查且不加载纠错路由层；纠错入口 `src/finesub/llm/correction_translation.py::run_correction_task` 在成品捷径与准备任务前查一次，`task_choice` 再查一次。
- **续跑放行与陷阱**：放行只看记录：本次的裁判与 `correction-mode.json` 记的相同才放行（没写 `--diarize` 时由 `task_diarize` 交回记录值，也算相同；支持切 `efficiency` 续跑）；`--no-resume` 按新任务查，与记录相同也会被拒。但模式到准备任务后、窗口前才落盘，若额度在准备任务就耗尽，无记录可循，切 `efficiency` 续跑须去掉 `--diarize judge-*`。`--diarize off` 不增请求枚举，标签存在性由行数据推断。

### 锁存、快速模式、dry-run 与边角理念

- **锁存与续跑**：写入 `correction-mode.json` 的 `mode`/`proofread`/`reason`/`speaker_judge`/`inline_proofread`（通用锁存与 `--no-resume` 见 [`resume-and-invalidation.md#任务级模式锁存-correction-mode`](resume-and-invalidation.md#任务级模式锁存-correction-mode)）。续跑换开关致带裁判模式互切（`single-judged` ↔ `three-pass`）告警一次照记录走；三 pass 续跑换格无分组版时不报错，已提交分组窗回放、其余窗按单 pass 纠错并告警（`three_pass.pass2_plan`）。成品补判见 [`speaker-judge.md#续跑与成品补判`](speaker-judge.md#续跑与成品补判)。
- **快速模式（owner D3）**：三 pass 下 pass 1/2/3 各整段单窗；`single-judged` 整段单窗。开 pass 3 时多一条输入闸门（`src/finesub/llm/stages/plan.py::decide_fast_mode`）：system + 素材说明 + `PROOFREAD_SUBTITLE_FACTOR` × 字幕 token ≤ pass 3 组输入上限，超则退多窗（`--fast on` 报错），记进 `fast_decision`。
- **dry-run**：三 pass 预览分组版套原始行（无 `可并`），不出 basic 预览；无可用标签（`three_pass.pass1_groups`）预览单 pass；`single-judged` 预览带轨号版、不出裁判预览。
- **边角理念（owner 2026-10-17）**：罕见且后果轻的组合不写特判，仅专门防丢数据、坏续跑或常见路径静默烧钱；遵循四条通则：① 产物在就读（`--diarize off` 仍读盘上 `-diar-rows.json`/`-speaker-judge.json`）；② 续跑从记录、显式开关优先，输入变重做属正常花费；③ 可选步骤失败仅告警、续跑再试；④ 不丢不可复现产物（只欠 pass 3 不重调裁判）。
- **记录与回放输入**：`correction_mode` / `proofread` / `speaker_judge_report` 供 `task-report.md` 读（`single-judged` 的裁判报告由纠错收尾写 `route: single-pass` 与 `spk_unchecked`）。说话人裁判（三个 pass 的 pass 1 也算；`single-judged` 没有这一步、不写）与 pass 3 开跑时各写 `speaker-judge-input.json` / `proofread-input.json` 供 [`../session_replay.md`](../session_replay.md) 重建 prompt，运行本身不读。

---

## Pass 2 分组与回退

入口：`src/finesub/llm/grouping.py::line_acts`、`group_lines`、`pass2_windows`、`expand_sources`、`over_cap`；编排 `src/finesub/llm/stages/three_pass.py::pass2_plan`。

- **裁判层 → 成品层映射（`line_acts`）**：整行与切行前半沿用原行 pass 1 判决；后半与补出行无判决、独立成条。`join`/`may_join` 接向上一条保留行（跳过 `drop`）：跨越补出行，或跨越异人 `deferred` 未落位补行时，这一行的 `join`/`may_join` 作废、独立成条，`drop` 照旧（防合并藏换人）；同人或无法区分的 `deferred` 照 pass 1 判。
- **脚本的挡（`group_lines`）**：pass 1 对每条接缝判 `join`（并）、`may_join`（可并）或不判；同一个「可并」在分组行里是 `可并` 列、在代码里是 `Seam.MAY`。`join` 由脚本直接并成一条分组行交给 pass 2；`可并` 接缝由 pass 2 自己定并不并；两样都没有的接缝 pass 2 不该并：prompt 里写明，并了照收、告警 `correction-turn-merge`，不单独发修复轮（[跨换人合并（非阻塞告警）](validation-retry-and-merge.md#跨换人合并非阻塞告警)）。接缝在相邻两条保留行之间（被 `drop` 的行不算）；一侧已是几行并成的分组行时，比的是紧贴接缝的那一行。仅靠 prompt 挡不住过长与跨人的合并，脚本按下面几条改判，长度门槛按任务长度比例取 `Thresholds.at`（[`window-io-and-thresholds.md#合并门槛与任务长度比例`](window-io-and-thresholds.md#合并门槛与任务长度比例)），pass 1 prompt 在 `偏短` / `标准` / `偏长` 三个长度档里是同一份：
  - **一定不并**（`join` 拒绝、也不标 `可并`；`_refusal` 按这个顺序查，记第一个理由）：接缝后是窗口首核心行（`window`；首行被丢由下条保留行顶上）；两侧是不同的人（`speaker`，`three_pass._different`：裁判改判后的说话人，裁判不定人时用声学标签，另含不同键时间重叠与媒体行隔离；这条接缝记为换人）。两侧连同各自所在的分组合起来超 `absolute_seconds` 的，也不标 `可并`；
  - **降成可并**：`join` 并后（从组首行到这一行）超 `hard_seconds`，或超过合并源上限（`fused_max_sources`，按原始行数，与单 pass 相同的 4 行；2026-12-18 之前是 2 行加一个三明治特例），改标 `可并`，由 pass 2 定。pass 2 加上可并的接缝，prompt 里写明一条最多并这么多行，按它看得到的分组后的行数；还原成原始行超过这个数的只由 `over_cap` 记账、校验器告警，不退回；并完越过绝对上限的行照单 pass 退回重拆；
  - 所以脚本硬挡的只是 pass 1 的 `join`；pass 2 那一侧，没标 `可并` 的接缝只靠 prompt 不并（跨了只告警），行数与 `hard_seconds` 只是降级，只有绝对上限由校验器退回重拆；
- **分组窗形态与展开**：`SubtitleWindow.grouped = True` 切 `capableC-grouped`（6 列、无 `#`、首行 `可并` 空、独立 `GROUPED_PROMPT_VERSION`），拆半与 agent 校验器继承；只读前文同步分组，`turn` 不进只读前文/规划/知识库（规划不随标签变）。全丢窗跳过不计进度。提交时即由 `expand_sources` 展开回原始行写账本与产物，确保后接回退窗按原始行顶替重叠行。
- **云端接缝与近似**：`join`/`可并` 不跨不同 `line_speaker` 时间重叠行；分组后重跑 `turn_seams`，组尾取 `run_end`。**已知近似**：`expand_sources` 不重算行时间，仅「pass 1 跨键成组 → 首键后续行落次键未完时 → pass 2 跨换人再并」的罕见组合会让合并行尾略短，刻意不修。
- **缺窗整窗回退（`pass2_windows`）**：裁判可选，任一核心行缺 pass 1（或无可用 sidecar/分组异常）则**整窗回退单 pass prompt**、弃用该窗全部 pass 1 判决（防半分组比单 pass 更碎），任务仍记 `three-pass`。续跑裁判沿用旧窗致 `join` 跨本次窗边界时在边界断开并告警一次（`three-pass`），不重判。
- **缓存与退化**：分组窗输入哈希带固定分组标记，同块分组窗与回退窗**永不互放**（版本不进哈希，见 [`resume-and-invalidation.md#l2-纠错窗口续跑与窗口计划`](resume-and-invalidation.md#l2-纠错窗口续跑与窗口计划)）；分组行文含分组与 `可并`，pass 1 补/重判后自动重做。账本另记 `pass1: "missing"`、`over_cap_rows`（按原始行数超软上限）与 `degeneration`（`src/finesub/llm/degeneration.py::pass2_signals`）；`unmerged` 退化重做见 [`validation-retry-and-merge.md#退化重做与思考泄漏`](validation-retry-and-merge.md#退化重做与思考泄漏)，保留仍触发则在摘要列「可并几乎没并 N 窗」（提示，非 Warning）。

---

## Pass 3 整片校对

入口：`src/finesub/llm/stages/correction/run.py::_proofread_rows`、`src/finesub/llm/stages/proofread/run.py::run_proofread`、`src/finesub/llm/stages/proofread/answers.py::parse_changes`、`src/finesub/llm/stages/proofread/marks.py::break_marks`。

- **开关与位置**：`--llm-proofread auto|on|off`（模块 `--proofread`）；`auto` 仅开 `PROOFREAD_DIFFICULTIES`（`quality`，owner D2，不论几 pass；中文只纠错 `auto` 不跑，见 [`correct-only.md#风格知识库与下游适配`](correct-only.md#风格知识库与下游适配)）。开发开关 `SIDE_TRACKS_ENV`（`FINESUB_PROOFREAD_SIDE_TRACKS=1`）喂媒体旁轨（不含弹幕）并加 `MEDIA_NOTE` 前缀：2026-12-01 的测试看不出读旁轨的收益，pass 3 默认照旧不读；这个开发开关按 owner 的决定留着，别当死代码删。窗口拼接后先写 `-pass2-*` 中间文件再校对，最终产物带校对改动并重做 SRT 后处理。
- **切窗与输入**：在屏时长取后处理补尾后的 `-pass2.srt`（行数对不上则整步失败留 pass 2）；归第一个含首源的纠错窗（补出行跟上行），前后各带 `src/finesub/llm/stages/proofread/prompt.py::NEIGHBOUR_ROWS` 只读邻行。读速线（Netflix 简体中文成人读速 9 字/秒，只管 10 字以上的行）写在 prompt 模板 `proofread_criteria_v1.md`「改什么」第 2 条；`src/finesub/llm/inline_proofread.py::CPS_LIMIT` / `CPS_MIN_CHARS` 是窗内校对点名用的镜像，改一处要同改另一处。每窗注入通用/专属背景、`user_requests`（照要求改可超读速线）及纠错时 `injected_entries` 专名/术语（半窗合并、按纠错当时知识库修订号读、读不到告警）。
- **标记（提醒校对多看一眼的行）**：只有走了 pass 1 的任务有。`break_marks` 给后一行标它与上一行之间的断点：pass 1 判为同一个人接着说（`Grouping.carries_on`）、pass 2 没并、两行之间没有别的行、都是 `sub`、停顿不到 `BREAK_PAUSE`（0.5 秒）。并完守得住本窗长度档位的绝对门槛标 `可并`，守不住标 `可挪`（只许在两行译文间挪词）。读得通的模型不动。窗里有标记才多出 `标记` 一列、「改什么」第 7 条与类别 7，出现哪种才写哪种的说明；没有标记的窗 prompt 一字不差。窗的第一行不标、说话人没把握的接缝不标。为什么放在这里、什么没做见 [`../ledgers/llm_design_notes.md#字幕断点放进校对的决策记录2026-12-23`](../ledgers/llm_design_notes.md#字幕断点放进校对的决策记录2026-12-23)。
- **调用、输出契约与不变式**：每窗一调，走 `src/finesub/llm/stages/proofread/run.py::TASK_GROUP`（`correction-text`）与纠错思考档；`serial` 串行否则按窗口并行度；agent 注册同套校验器 `proofread-window`。
  - `parse_changes` 仅收改动行，严格 5 列 `序号|类别|纠错文|译文|理由`：序号窗内不重、类别在 `CATEGORIES`、两文字非空且不同为 `=`（单格未改可写 `=`，决策见 [`../ledgers/llm_design_notes.md#校对输出没改的格可以写--的决策记录2026-11-20`](../ledgers/llm_design_notes.md#校对输出没改的格可以写--的决策记录2026-11-20)，写回由 `restored` 还原）。有标记的窗多收类别 7，序号可以写连着的几行（`12,13`）并成一条：除第一行外都要标着 `可并`、并完不越绝对门槛、译文写出整句（`MergeRules.refusal`）；校验器从 `validator.params.rules` 拿到同一份规则。
  - **严格拒收**：任一列多半角 `|`（防列挪位静默污染成品）或块内再现 `<proofread>`（分不清草稿边界）整份拒收；换行 `\n` 往返。
  - **写回不变式**：只改 `corrected_text`、`translation` 与重算字数；源、类型、时间轴、`conf`、`note` 绝不动。例外只有并成一条的几行：源与起止取全体，`conf` 取最没把握的一档，`note` 接起来；被并掉的行在 `ProofreadResult.segments` 里是 `None`，成品写出前去掉。
- **重试、失败降级与续跑（`proofread.json`）**：解析失败带原因重问（空答盲重问），与 agent 修复轮、临时错误共用 `src/finesub/settings.py::MAX_RETRIES_PER_WINDOW`；`zero_thinking` 另享 1 次新会话重答；额度/限速中止整个 pass 3。没有任务目录时 `proofread.json` 等写进由输出名推出的 `.llm-artifacts`。单窗失败保留 pass 2 行、整体记 `failed`、其余窗照用；整步失败时最终产物留 pass 2 且 `mark_failed` 覆盖为 `failed`（绝不留旧 `done`）。
  - `proofread.json` 按 `_input_digest` 复用（不含 prompt 措辞，总表见 [`resume-and-invalidation.md`](resume-and-invalidation.md)）；升 `src/finesub/llm/stages/proofread/run.py::PROMPT_VERSION` 照用旧答不重验（含孤立 `=` 还原），告警 `proofread-older-prompt-windows`。
  - **欠校对绕过成品捷径**：记录开 pass 3 且 `proofread_owed` 为真时，续跑不走 `_finished_output`，跳过裁判、纠错窗全缓存回放、pass 3 仅问失败/变更窗；`--no-resume` 成品在仍复用，一旦重跑 pass 3 则全窗重问；`off` 不写 `proofread.json`。

---

## 窗内校对

入口：`src/finesub/llm/inline_proofread.py::next_step`、`apply`、`flagged_rows`、`text_only_errors`；调用 `src/finesub/llm/stages/correction/attempts.py::_proofread`、`src/finesub/llm/stages/three_pass.py::inline_proofread_choice`。

- **触发与跳过**：`--llm-proofread-inline auto|on|off`（模块 `--proofread-inline`），与 pass 3 正交、锁存 `inline_proofread`。`auto` 仅开 `INLINE_PROOFREAD_DIFFICULTIES`（`intermediate`，owner 2026-11-11）且满足 `inline_proofread_cell`；`on` 仅单 pass（含 `single-judged`）且纠错格全候选为 `capableC`（不含只纠错），三 pass / 只纠错 / 非 `capableC` 格告警一次不跑。单窗 `skipped`：续跑格不再纯 `capableC`、`spk` 放宽照收窗、退化重做出错窗、多任务会话（`pseudo-conversational`/`conversational`）。
- **校验与收稿契约**：沿用 `src/finesub/llm/stages/proofread/prompt.py::criteria` 附脚本点名（拼接补尾前超 `CPS_LIMIT` 或缺资料专名译法；**提示非范围，无点名也问**）。回复单个 `<patch>` 仅改 `corrected_text`/`translation`/`note`，`spk`/`conf` 照抄，禁合并/拆/`discard`（仅 header 或原样交回算 `no_change`）。借 `correction_patch.apply_patch` 叠回底稿且**只取 `<patch>`**（`<next_advice>`/`<keep_entries>`/`<task_update_feedback>` 沿用初稿），`text_only_errors` 与纠错校验双检。
- **失败降级（永不让窗口失败）**：叠不上或校验不过给 **1 轮修复**（`next_step(round_=0)` 重交整份补丁，owner 2026-11-11），再不过回落初稿。**引入 `translation_shift` 立即回落初稿、不给修复轮**（owner 2026-11-11，记明源段与位移）。调用报错直接回落初稿。
- **顺序、传输与记录**：不占两档重试；初稿与校对间中断则整窗重做。API/capsule 先退化重做再校对（延续初稿对话 `followup_turns`，Anthropic 读开场缓存、超 4 分钟保活见 [`../provider-adapters.md#缓存`](../provider-adapters.md#缓存)）；单任务工具会话在 `submit` 内先校对（[`../llm_agent_tool_protocol.md#2-生产工具表唯一真相`](../llm_agent_tool_protocol.md#2-生产工具表唯一真相)「窗内校对」）再判退化。窗口账本记 `inline_proofread`，artifact 记 `correction_window_proofread`；`correction_proofread_response`、`correction-<窗>-proofread<n>` exchange 与 `call: correction_proofread` **仅 API/capsule 产生**（工具会话仅留收稿 exchange，初稿与补丁在审计包）。
