# 说话人裁判（核心流程、Pass 1 与并进单 pass）

- **职责**：`--diarize judge-text|judge-audio` 开关与模态、裁判层与成品层映射、裁判窗口与拆半、人物候选、音频短行闸门、修复与串行接力、pass 1 形状与音频 `split`/`fill`/`insert`、并进单 pass（`SpeakerBook`）与成品补判。
- **改这里时还要看**：云端人物表、整份合并与跨插话合并见 [`speaker-judge-cloud.md`](speaker-judge-cloud.md)，裁判读旁轨与 `media_check` 见 [`side-tracks.md`](side-tracks.md)，三 pass 选择与拒斥见 [`passes-and-proofread.md`](passes-and-proofread.md)，锁存与 sidecar 续跑总表见 [`resume-and-invalidation.md`](resume-and-invalidation.md)。
- **主代码入口**：`src/finesub/llm/stages/speaker_judge/task.py::judge_task`、`src/finesub/llm/stages/speaker_judge/run.py::run_speaker_judge`、`src/finesub/llm/stages/correction/speaker_book.py::SpeakerBook`、`src/finesub/speech/diarization/product.py::read_product`。
- **关键搜索词**：`--diarize` `--speaker-judge` `default_diarize` `task_diarize` `audio_route_usable` `AUDIO_JUDGE_NOTE` `read_rows` `product_windows` `SHORT_ROW_SECONDS` `MAX_ATTEMPTS` `carried` `judgments.placed` `deferred` `spk_unchecked` `refresh_annotated_speakers` `speaker-judge-input.json` `FINESUB_SPEAKER_JUDGE_MARKS` `read_judgments`

---

## 开关、窗口与分层模型

实验结论见 [`../diarization-findings.md`](../diarization-findings.md)「裁判放在哪」「生产裁判的验收」，用户说明见 [`../manual/reference/asr-and-diarization.md`](../manual/reference/asr-and-diarization.md)「三个 pass」。

### 开关、默认档与独立模态

- **开关与默认档**：pipeline `--diarize` 四档（`src/finesub/stages.py::DIARIZE_LEVELS`），`judge-text|judge-audio` 映射为纠错模块 `--speaker-judge text|audio`。未传时由 `src/finesub/stages.py::default_diarize` 定（owner 2026-10-17 / 2026-11-15）：到达 LLM 阶段的 `DEFAULT_JUDGE_DIFFICULTIES`（`quality`）默认 `judge-text`（**不看纠错模态**，[`../ledgers/llm_design_notes.md#说话人裁判默认纯文本的决策记录2026-11-15`](../ledgers/llm_design_notes.md#说话人裁判默认纯文本的决策记录2026-11-15)），其余 `off`。**故意不做单人自动降档**（声学层常把单人拆多轨）。
- **续跑与批处理**：`src/finesub/stages.py::task_diarize` 从 `correction-mode.json` 读回 `PassChoice.speaker_judge`（`correction_mode.py` 故意不 import LLM 纠错层；锁存与老任务回落见 [`resume-and-invalidation.md#任务级模式锁存-correction-mode`](resume-and-invalidation.md#任务级模式锁存-correction-mode)）；批处理经 `run_pipeline(_diarize_default=...)` 按整项最终目标阶段定默认档。
- **独立模态路由**：独立裁判只看 `speaker_judge`（`src/finesub/llm/stages/speaker_judge/run.py::judge_group`：`audio` 走 `correction-mm`、`text` 走 `correction-text`）。开跑前由 `src/finesub/llm/stages/speaker_judge/task.py::audio_route_usable` 预检（选路失败不自动降文本）：无可用音频模型则整次降 `text` 并告警；带音频则打 `AUDIO_JUDGE_NOTE` 提示。音频优先分离人声轨（`task.judge_audio`），缺则降源音频并告警。
- **未执行告警与分流**：目标阶段 < `translated-srt` 由 `src/finesub/stages.py::warn_if_the_judge_cannot_run`（`pipeline` 按项调用）告警；说话人分离因 `DiarizationUnavailable` 跳过时在 `src/finesub/stages.py::_run_diarization_stage` 直接提示裁判跳过。`quality`/云端/非单 block 走三 pass，`intermediate` 本地声学走 [并进单 pass](#并进单-pass)，不可走组合启动拒斥见 [`passes-and-proofread.md#三个-pass-选择与流转`](passes-and-proofread.md#三个-pass-选择与流转)。

### 编排位置与双层行模型

- **位置**：`src/finesub/llm/correction_translation.py::_run_task` 中准备任务之后、纠错窗之前（`judge_task`）；路线一裁判与纠错不互读，仅共窗界；`mode == "research"` 不跑。
- **⚠ 裁判与纠错共用同一次 `resolve_correction_plan` 的结果**，绝不再调第二次：见 [单次解析不变式](resume-and-invalidation.md#窗口计划持久化与-refit-预拆)。
- **双层行模型**：
  - **裁判层（`src/finesub/subtitles/stable_rows.py::read_rows`）**：`-stable.json` + `-diar-rows.json`（含声学拆行）。裁判、纠错规划、sidecar `rows_hash` 与判决 id 及 `-raw.srt` 均在本层。
  - **成品层（`src/finesub/speech/diarization/product.py::read_product`）**：叠加裁判判决与带音频 pass 1 切/补行——后半 `<id>b`（`SECOND_SUFFIX`，owner 2026-10-16）、补行 `<id>i`（`INSERTED_SUFFIX`），每行显式带 `id`；云端任务 pass 1 的跨插话合并（被合进去的行不再是成品行，`Product.absorbed`）与规则 cue 拆回（`<id>b`、`<id>b2`…）也在这一层（[`speaker-judge-cloud.md#跨插话合并与规则-cue-的拆回`](speaker-judge-cloud.md#跨插话合并与规则-cue-的拆回)）。pass 2、`-annotated.csv`、`spk`、知识库收割与分轨导出读本层。
  - **规划不随说话人变**：规划在裁判层完成，裁判后由 `src/finesub/llm/chunking.py::product_windows` 展开到成品层（切/补行紧跟原行留原窗、绝不作首核心行、剪辑自动放宽）；同份 sidecar 确定性重建，判决失效退回裁判层。

### 裁判窗口、拆半、候选与短行闸门

- **裁判窗口（`src/finesub/llm/stages/speaker_judge/windows.py::split_windows` / `JudgeWindow.shown`）**：一纠错窗核心行 = 一裁判窗（owner 2026-10-09），前后各带 `OVERLAP_WINDOW_SECONDS` 只读上下文（不取纠错的 `preceding_context_for_boundary`；**有意带后文**，因裁判只判一次，见 [`../ledgers/llm_design_notes.md#纠错窗口拼接改成-core-归属的决策记录2026-11-08`](../ledgers/llm_design_notes.md#纠错窗口拼接改成-core-归属的决策记录2026-11-08)）。首次窗列表落盘进 `-speaker-judge.json` 后固定，纠错重规划不重切；仅 sidecar 缺失、非 `SIDECAR_VERSION` 或 `rows_hash` 变化才重切。
- **单层对半拆（`windows.halves`）**：裁判单行输出远低于纠错（读数见 [`../experiments/llm-harness-calibrations.md#说话人裁判单行输出-token-读数`](../experiments/llm-harness-calibrations.md#说话人裁判单行输出-token-读数)），不另估输出，仅在三类兜底无重叠对半拆：① API 用量贴近输出上限（`is_likely_output_limited`，不重试验立刻拆，agent 累计 usage 不比）；② 重试用尽且末答 `<judge>` 未闭合（`answers.cut_off`）；③ 发送前估输入超 `INPUT_SHARE × prompt_input_limit`（`run._too_long`，防 `judge-audio`）。拆半写入原项 `parts`（`-a`/`-b`），窗列表从不增项：并行写入靠下标定位；各有完整重试；**只拆一层**，半窗再失败即标 `failed` 回退声学标签（可选步不拖垮纠错），不影响下窗整窗发。
- **人物候选（`prompt.candidates`）**：开裁判时准备任务产 `general_context.speakers`（不进纠错窗，不含插播角色）；按 `speakers` → 知识库主播（`roster.roster_entries`）→ `entities` 去重，上限 `prompt.MAX_CANDIDATES`，允许写名单外（owner 2026-10-09）。准备复用不检裁判开关，旧包缺 `speakers` 仅用后两类。
- **带音频短行闸门（`run._short_row_gate`，owner 2026-11-02）**：仅 `judge-audio`；时长 < `run.SHORT_ROW_SECONDS` 的行挪到格子（`prompt.cell_tracks`）外已有轨时改 `keep` 并记 `gated`。不挡新轨/`carried`/切补插，但被挡行切开后半段写被挡轨则切行进 `ignored`（同人检查按挡后判决比）。**故意只看时长不看字数**；续跑旧单元不补挡。

---

## 调用、修复与串行接力

入口：`src/finesub/llm/stages/speaker_judge/run.py::_judge_unit`、`_Session`、`src/finesub/llm/stages/speaker_judge/patch.py::apply_patch`。

- **调用与旁轨检查**：每窗一调（沿用纠错思考档与窗口并行度）；读旁轨的裁判窗校验通过后跑 `media_check`（见 [`side-tracks.md#背景媒体台词检查`](side-tracks.md#背景媒体台词检查)）。
- **修复与补丁（相对 [`validation-retry-and-merge.md#修复轮与补丁修复`](validation-retry-and-merge.md#修复轮与补丁修复) 的差异）**：`answers.survey` 一次列全同类合并（每类最多点 `answers.LISTED` 个）。`<judge>` 闭合且「既有待修/缺失 id，又有可读行」即走 `<patch>`（**无 50% 覆盖门槛**），按 id 叠回并合并补丁外 `<tracks>`；闭合但无可读行或仅剩窗外/无 id 坏行用裁判专用 `WHOLE_TEMPLATE`；无闭合 `<judge>` 盲重试（云端带人物表用 `*_PEOPLE_TEMPLATE`）。三传输同纠错（capsule `repair_session_key="speaker_judge-<单元id>"`，工具会话注册 `speaker-judge`）。
- **预算与熔断**：每单元含修复轮（含工具会话内修复轮）最多 `run.MAX_ATTEMPTS` 次，用尽记 `failed` 退声学标签、续跑再判；补丁拼出**不做** `zero_thinking` 重答；不合法 `split`/`fill`/`insert` 仅记 `ignored`。路由判 `QUOTA`/`RATE_LIMIT` 或跨 ≥2 单元连续 `EMPTY_REPLIES_TO_STOP` 次零输出空答（含 prompt block，裁判无 content-filter 阶梯）触发 `JudgeStopped` 停整次裁判，未判留 `pending` 让额度给纠错；额度、限速以外的错误只让那一个单元记失败、退回声学标签，续跑再判，不停整次裁判。
- **串行接力（`run.carried_tracks`，owner 2026-10-09）**：仅 `serial` 将上单元新建/续用轨传入下单元画像；sidecar 记 `carried: {window, label, of}`（**不记轨号**，读侧按单元序确定性编号；源单元失效或改判致 `verdict_of` 不符则该条作废回声学标签，接力单元不重判）。`parallel` 不接力。同一个 `@甲` 在两个半窗里也是两条轨（云端任务可能由整份合并并起来），别按同名合并。云端改用人物表接力（[`speaker-judge-cloud.md#云端人物表与切轨`](speaker-judge-cloud.md#云端人物表与切轨)）。

---

## 三个 pass 的 Pass 1 与音频补行

入口：`src/finesub/llm/stages/speaker_judge/answers.py::parse_acts`、`parse_splits`、`parse_fills`、`parse_inserts`、`split_at`、`fill_ends`；放位 `src/finesub/speech/diarization/judgments.py::placed`。

- **云端任务的合并步**：pass 1 另写 `<merges>` / `<splits>`，读不出不拒收、不进修复轮，见 [`speaker-judge-cloud.md#跨插话合并与规则-cue-的拆回`](speaker-judge-cloud.md#跨插话合并与规则-cue-的拆回)。
- **形状判决（`SHAPE_TRACKED`）**：每行带 `时长|gap`（重叠钳 0），答 `join`/`may_join`/`drop`（首行 `join`/`may_join` 或单行多 act 记 `ignored`）。`drop` 里整行垫词、附和那一种随任务的语气词档位渲染（[`window-io-and-thresholds.md#语气词档位`](window-io-and-thresholds.md#语气词档位)）。
- **带音频三编辑**（`fill`/`insert` 默认开：owner 2026-10-16，第一期开着收数据）：`split`（`split_at` 落最近词边界，须匹配行首留余字且非 `drop`/同人/缺词时间）；`fill`（`fill_ends` 须保原字完整且增字，**`drop` 或已 `split` 行不补**）；`insert`（源时间落本行首至下行尾，末行容差 `run.INSERT_REACH`，缺合理结束秒按 `CHARS_PER_SECOND` 估并夹在 `answers.INSERT_SECONDS`）。任一条不合法仅进 `ignored`，不拒收整答。
- **全文件时间放位（`judgments.placed`）**：`fill` 按增字数与 `CHARS_PER_SECOND` 向邻静音延展（不压邻行，成品去 `words`）；`insert` 放入剩余空当（≥ `MIN_INSERT_SECONDS`），成品暂不支持重叠故不足者标 `deferred`（`shown=None`，留 `heard` 待用）。原行不挪不缩，`drop` 行算邻行。
- **sidecar 与兼容**：单元存 `acts`/`ignored` 及带音频的 `splits`/`fills`/`inserts`、云端任务的 `line_merges`/`cue_splits`（详见 `judgments.py` 头部说明；后半与 `inserts` 新标签排本单元 `results` 后编号并随串行接力）。旧 `trackless` 单元读侧跳过、裁判视作待判；读 `shape` 缺 `acts` 视作待判，单 pass 可复用带 `acts` 单元。报告统计见 `src/finesub/llm/stages/speaker_judge/task.py::judge_task`。

---

## 并进单 pass

触发见 [`passes-and-proofread.md#三个-pass-选择与流转`](passes-and-proofread.md#三个-pass-选择与流转)（`single-judged`，owner 2026-11-11）。入口：`src/finesub/llm/window_speakers.py::task_speakers`、`src/finesub/llm/stages/correction/speaker_book.py::SpeakerBook`、`src/finesub/llm/stages/correction/attempts.py::_accept_unfixed_speakers`。

- **无独立裁判步**：裁判位置/窗口/拆半/每窗一调/短行闸门均不适用；候选与画像经 `window_speakers` 直接进纠错窗。
- **不读 sidecar 不变式**：强制 `load_product_segments(verdicts=False)` 读裁判层声学标签，**绝不读 `-speaker-judge.json`**（无切补行，保续跑一致）。
- **写同构 sidecar（`SpeakerBook.record`）**：与裁判写的同形，`-annotated.csv` 的 `spk` 列、分轨导出与知识更新照读裁判结果的方式读它；半窗的 `<tracks>` 名字补进父窗那一格，串行时下一窗由此看到接力轨的名字。每次提交（含账本回放）即写 `-speaker-judge.json`（`route`/`source: "single-pass"`、`media` 按 `--llm-media`）：合并行 `spk` 赋各核心源、`note` 作 `why`（诊断用）；`discard`/重叠/非法轨不写；整窗无一行写成记 `failed`；`<tracks>` 容错写 `names`。纠错拆半窗写入父窗单元不记 `parts`；`serial` 下 `SpeakerBook.with_carried` 按父窗格接力，`parallel` 不接力。
- **换格、回放与 `spk_unchecked`**：续跑换格无带轨号版时用 `prompt_variants.fallback_tracked`（只纠错用 `capableC-tracked-polish`）并告警。`ResumeLedger.replay` 仅查 `spk` 形式（`spk_any_track=True`），写 sidecar 按本次窗允许轨过滤，故串改并回放丢接力轨格子（owner 2026-11-11 接受不修）。修复用尽仅 `spk` 错时 `_accept_unfixed_speakers` 照收、告警并记 `spk_unchecked: true`（回放同放宽；owner 2026-11-10 事后不补判）。不写 `speaker-judge-input.json`，dry-run 无裁判预览；盘上有他人 sidecar 时启动硬报错（`foreign_sidecar`）。

---

## 续跑与成品补判

- **单元续跑**：每单元完成即原子写 sidecar。重判仅限失败、待判、`judgments.window_key` 不符或 `judgments.holds` 不过（三 pass 须含 `acts`，读旁轨须含 `cats` 与媒体轨指纹；总表见 [`resume-and-invalidation.md`](resume-and-invalidation.md)）。升级 `run.PROMPT_VERSION` **不重判**仍对得上的单元（owner 2026-10-09：可复用的窗不因 prompt 升级丢掉；v28 之前的云端单元因此不做跨插话合并，整次告警一次）；换模态续跑也沿用已判单元，只告警；重判须删 sidecar。
- **成品补判（`correction_translation._judge_finished_task` / `_judge_owed`）**：成品在且 `judgments.covers` 全覆盖走 `reused` 捷径；未覆盖则复准备上下文、按已存纠错计划边界（不核指纹；缺则临时排不落盘）补跑裁判，再由 `src/finesub/llm/stages/correction/run.py::refresh_annotated_speakers` 仅重渲 `-annotated.csv` 的 `spk` 列（不碰 SRT 与纠错）。三 pass 按 pass 1 判且**只重渲 `spk`**、不重分组与重跑 pass 2/3；云端任务的补判**不做跨插话合并这一步**（`merge_step=False`，owner 2026-12-15）：成品是按已有的行写的，补判出的单元不合不拆、和加入这一步之前判的单元一样，已有成品的行结构不变（`spk` 列与分轨导出对得上）。例外很少见：原先合过或拆过行的单元因底下的说话人标签变了要重判时，它的合拆随之清掉、补判也不重做，分轨按回到规则的行结构重建，可能与已写的成品对不上；这时告警一次（`speaker-judge-reshape-dropped`，点名这些窗），要一致就删成品 `.srt` 与 `-translated.srt` 再原样重跑（纠错按现在的行重做），要这些窗重新判合拆再连 sidecar 一起删；`--no-resume` 不行，成品在就走 `_finished_output` 复用。不为它建延续机制（owner 2026-12-15）。手动只删 sidecar 重判也会落到同样的结果，但旧的合拆记录已不在，不会告警，用户向的说法在重跑清理表「只重做说话人裁判」那一行。覆盖与否不看 sidecar 的 prompt 版本；排窗失败、`-annotated.csv` 不在都只告警，不让任务失败。**`single-judged` 永不补判**（`_judge_owed` 恒假，owner 2026-11-10；重判须 `--no-resume`，单删 sidecar 无效）。
- **dry-run、唯一读口与开发开关**：dry-run（`task.preview_task` 调 `run.unit_prompt`）出 `speaker-judge-0001.txt`（仅知识库候选）与 `plan.json` 估算，不写计划。`src/finesub/speech/diarization/judgments.py::read_judgments` 为唯一读口；分轨导出在 `raw-srt` 与 LLM 后各跑一次并先清旧文件。`run.MARKS_SWITCH`（`FINESUB_SPEAKER_JUDGE_MARKS=0`）隐藏置信标。
