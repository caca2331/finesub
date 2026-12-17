# 旁轨、媒体行与背景媒体台词检查

- **职责**：`<stem>-side-tracks.json`（schema、`reliability`/`audio`）、`quality` 翻译准入、准备任务读媒体轨、`media` 行与 `[背景媒体台词]` 显示开关、裁判读旁轨（`cat`/`媒体` 列）以及 `media_check` 检查与熔断；不涉及弹幕转换与浓缩管线。
- **改这里时还要看**：弹幕轨转换与浓缩见 [`chat-condense.md`](chat-condense.md)，窗口规划与预算公式见 [`windowing-and-budgets.md#输入段序列与窗口规划`](windowing-and-budgets.md#输入段序列与窗口规划)，`correction-mode.json` 锁存与 sidecar 续跑总表见 [`resume-and-invalidation.md#任务级模式锁存-correction-mode`](resume-and-invalidation.md#任务级模式锁存-correction-mode)，退化重做共用槽位见 [`validation-retry-and-merge.md#退化重做与思考泄漏`](validation-retry-and-merge.md#退化重做与思考泄漏)，prompt 文本见 [`../llm_prompts.md#旁轨`](../llm_prompts.md#旁轨)，用户向说明见 [`../manual/guide/side-tracks.md`](../manual/guide/side-tracks.md)。
- **主代码入口**：`src/finesub/llm/side_tracks/tracks.py::SideTracks`、`src/finesub/llm/side_tracks/media_check.py::Fuse`、`src/finesub/llm/chunking.py::judges_media`、`src/finesub/llm/research.py::research_side_tracks`。
- **关键搜索词**：`-side-tracks.json` `--side-track` `HEARD_AUDIOS` `reliability` `side-tracks-unused` `research_side_tracks` `side_tracks_hash` `research-side-tracks-changed` `KIND_MEDIA` `media_lines_hidden` `subtitle_rows_on_disk` `cats` `cat2` `media_check` `side-tracks-media-suspect` `side-tracks-media-check-fused`
- **待瘦身**：本文超过 20 KiB（子文件目标 5–15 KiB）。改本文时，顺手把改到的那几节按[写文档的规矩](../README.md#写文档的规矩)「开发文档以提升 agent 的工作效率为目标」一条瘦身（代码看得见的换成 `src/` 指针，读数挪进 `experiments/`）；整份降到 15 KiB 以下后删掉这一行。

---

## 旁轨格式、预算与 media 行

主播同步观看作品（动画、电影、官方节目）时，录音里混着作品声音。旁轨是与任务同一时间轴的只读材料，分为作品字幕（`kind = media`）与直播弹幕（`kind = chat`，见 [`chat-condense.md`](chat-condense.md)）。

### 文件契约与导入（`-side-tracks.json` / `SideTracks`）

- **单文件与落盘**：每任务一份 `<stem>-side-tracks.json`（`src/finesub/llm/side_tracks/tracks.py::FILE_SUFFIX`），置于 `-stable.json` 旁，按存在性读取；列于 `src/finesub_bootstrap/artifacts.py::RECORD_SUFFIXES`，清理不删。
- **`--side-track FILE` 行为**：纠错 CLI 与 `finesub.pipeline`（逐源 / manifest 行）经 `src/finesub/llm/side_tracks/tracks.py::install` 校验后复制到任务目录。若目标处已存在且内容不同则直接报错（须人工删掉旧文件才能更换）；dry-run 直接读原路径、不复制。
- **格式与必填字段**（`src/finesub/llm/side_tracks/tracks.py::SCHEMA_VERSION`、`parse`）：
  - 旧版 `schema_version = 1` 硬报错并提示补齐 `reliability` 与升级版本。
  - **媒体轨必填 `reliability`**（自由文本，无默认值）：由用户或上游工具说明来源与可信度。**故意不设固定枚举档位**（owner 2026-12-01：固定几档太死、列不全）；各处 prompt 共用 `fragment_side_tracks_trust_v1.md` 按自由文本裁决用法。弹幕轨禁止写 `reliability`。
  - **媒体轨必填 `audio`**（无默认值）：`present`（录音含声音）、`absent`（确认去净或未外放）、`partial`（经去重音等处理、可能有残留）。`partial` 与 `present` 统一归入 `src/finesub/llm/side_tracks/tracks.py::HEARD_AUDIOS`，走同一套链路（必开说话人裁判、允许 `media` 行、执行 `media_check`；owner 2026-12-01：残留被转写即作品原台词，判据与 `present` 一致，仅在抬头与 prompt 多一句提示）。弹幕轨禁止写 `audio`。
- **字幕导入入口**：`finesub side-tracks add`（checkout 内为 `python -m finesub.llm.side_tracks add`，命令名按运行形态由 `src/finesub/llm/side_tracks/tracks.py::command` 决定）支持 `.srt` / `.vtt` / `.ass`（`.ssa`），经 `add_track` 用 `--offset` 将字幕 0 秒平移到任务时间轴；ASS 读入时剥离特效块与矢量绘图模式（`_ass_text`）。

### 任务准入与窗口切片（`usable` / `render_window_side_tracks`）

- **准入条件**（`src/finesub/llm/side_tracks/tracks.py::usable`）：仅 `DIFFICULTIES`（`quality`）档的翻译任务启用；中文只纠错任务不用（见 [`correct-only.md`](correct-only.md)）。
- **锁存与续跑**：新任务开工时写入 `correction-mode.json` 的 `PassChoice.side_tracks`（`src/finesub/llm/correction_mode.py::PassChoice`；可选字段，`MODE_VERSION` 不升）；锁存与 `--no-resume` 重判规则见 [`resume-and-invalidation.md#任务级模式锁存-correction-mode`](resume-and-invalidation.md#任务级模式锁存-correction-mode)。
  - 实际启用 = 记录允许 ∧ 文件存在（文件每次运行重读）。
  - 记录不允许时，`--side-track` 不复制到任务目录；命令行传入或任务目录已有旁轨文件时告警 `side-tracks-unused`（`src/finesub/llm/correction_translation.py::_task_side_tracks`）。
- **窗口切片与哈希**：`SubtitleWindow.side_tracks` 持有整份旁轨；渲染时由 `src/finesub/llm/chunking.py::render_window_side_tracks` 按剪辑范围 `clip_start`–`clip_end`（含两端填充）切出相交条目，时间相对剪辑 0 秒（弹幕轨另有外扩，见 [`chat-condense.md#浓缩续跑与窗口切片`](chat-condense.md#浓缩续跑与窗口切片)）。切片为空的轨仍输出抬头并标明无条目。
  - 窗口输入哈希携带渲染后的旁轨文本；有旁轨的任务连空切片窗也携带（因 prompt 带旁轨规则），无旁轨的任务哈希不变。开工后增删换文件仅重做受影响窗（续跑哈希全表见 [`resume-and-invalidation.md#l2-纠错窗口续跑与窗口计划`](resume-and-invalidation.md#l2-纠错窗口续跑与窗口计划)）。

### 准备任务读媒体轨（`research_side_tracks` / `side_tracks_hash`）

- **仅读媒体轨，不读弹幕**（owner 2026-12-01：弹幕随机性大、有注入风险，且纠错窗已能直接看到）。
- **分块归属与时间基准**：启用旁轨的任务在准备任务转写后附 `<side_tracks>`（`src/finesub/llm/research.py::research_side_tracks`），时间用任务时间轴秒数（转写行本身不带时间）。条目按开始时间归入各研究窗口的独占区间 `src/finesub/llm/research.py::side_track_stretches`（自本窗首条新行起至下一窗止，首尾各外扩 `SIDE_TRACK_MARGIN_SECONDS`），保证每条只进一个分块；区间内无条目的轨省略。Round 2 沿用同一对话，不重复给。dry-run 的 `research-prepare.txt` 按不分块附同一块。
- **分块预算**：`src/finesub/llm/research.py::plan_research_chunks` 将每窗对应旁轨按 `1 / GUARD_SHARE`（`src/finesub/llm/side_tracks/tracks.py::GUARD_SHARE`）计入分块上限，与纠错窗质量护栏同口径。
- **审计而非失效键**：读入的媒体轨指纹记在 `planning.side_tracks_hash`（`src/finesub/llm/research.py::research_side_tracks_hash`），归入 `RESEARCH_REUSE_AUDIT_ONLY` 且不进分块输入哈希。后续增删换旁轨**不重跑**准备任务（笔记不进纠错窗失效键），续跑时告警 `research-side-tracks-changed` 并提示须手动删除 `research-context.json` 及分块文件才会重读（见 [`resume-and-invalidation.md#l3-准备任务复用`](resume-and-invalidation.md#l3-准备任务复用)）。

### 窗口预算口径（`guard_tokens`）

- **三项记账规则**（owner 2026-11-10）：旁轨**不进输出估计**；**全额计入输入预算**；对字幕质量护栏（`max_window_subtitle_tokens`）按 `1 / GUARD_SHARE` 向上取整（`src/finesub/llm/side_tracks/tracks.py::guard_tokens`、`src/finesub/llm/token_budget.py::CorrectionBudget.guard_tokens`）。
- 规划时每条旁轨的 token 归到包含其 `start` 的段区间 `[start_i, start_{i+1})` 上（`src/finesub/llm/chunking.py::_segment_masses`）；四处规划/检查（`plan_correction_windows`、存盘计划重建、快速模式单窗、refit 质量上限）统一沿用该口径，`_estimate_window_count` 将输出约束与质量护栏分开取整（详见 [`windowing-and-budgets.md#输入段序列与窗口规划`](windowing-and-budgets.md#输入段序列与窗口规划)）。

### `media` 行与 `[背景媒体台词]` 显示开关（`KIND_MEDIA` / `media_lines_hidden`）

- **唯一准入判据**（`src/finesub/llm/chunking.py::judges_media`）：仅当窗口同时具备说话人标签且任务存在 `HEARD_AUDIOS`（`present`/`partial`）轨时，输出校验（`src/finesub/llm/output_protocol.py::validate_correction_window_output`）才接受 `type = media`（`KIND_MEDIA`）。此外，该行的全部源行须均被说话人裁判标为媒体，否则降级按 `sub` 收并告警（`_unmarked_media_as_sub`）。
- **下游语义**：`media` 与 `sub` 同属 `src/finesub/llm/output_protocol.py::SUBTITLE_KINDS`——列格式相同、计入 `KEPT_FLOOR`、进 `product_keys`；但**整窗错位（`serial_shift`）与占位答案检查故意排除 `media` 行**（其文本照旁轨写，离 ASR 源文可很远）。
- **显示开关**（owner 2026-11-10）：风格条目 `档案` 节的 `[背景媒体台词] 显示|不显示`（`src/finesub/llm/side_tracks/tracks.py::MEDIA_LINES_LABEL`；`model_hidden`，知识更新不可改，见 [`../knowledge.md#style-类别2026-09-02`](../knowledge.md#style-类别2026-09-02)）。
  - 设为 `不显示` 时，`media` 行不写入最终 `-translated.srt` 与成品 `*.srt`，但**保留**在 `-annotated.csv`、`-corrected.srt` 及 pass 2 的 `-pass2-*`（pass 3 读不过滤版本）。
  - 写成品时按风格现状读取（`src/finesub/llm/side_tracks/tracks.py::media_lines_hidden`）：多套叠用按点名顺序取第一套显式声明者，口径冲突告警 `style-media-lines-stacked`，非法值告警 `style-media-lines-unknown`；快速模式由窗口自选的风格从其持久化记录读（`src/finesub/llm/correction_translation.py::_media_switch`）。
  - **盘上反推不变式**：`src/finesub/llm/correction_translation.py::_finished_keys`（通过 `src/finesub/llm/output_protocol.py::subtitle_rows_on_disk`）与知识更新 `src/finesub/llm/knowledge/materials.py::build_final_rows` **故意不读风格现状**，而是对比「含 `media` / 藏 `media`」两种行数与盘上 SRT 条数反推当时是否隐藏（避免事后改风格导致对齐错位）。被藏的 `media` 行仍留在知识更新 `<window_csv>`，时间回退取源 stable 行。
- **知识更新注记**：`<window_csv>` 保留 `media` 行；若块内含 `media` 行或 note 带 `NOTE_MARK`（`据旁轨`，`src/finesub/llm/side_tracks/tracks.py::NOTE_MARK`），prompt 附 `fragment_knowledge_update_side_track_v1.md`，声明其与 `raw` 的差异来自作品字幕而非 ASR 听错。旁轨正文不进知识更新。

### `present`/`partial` 轨必开说话人裁判（方案 L vs K 决策）

- **启动前硬拒**：有 `HEARD_AUDIOS` 轨但无说话人标签或未开裁判的任务在开工前直接报错：
  - 流水线：`--diarize off` / `acoustics` 时报错（`src/finesub/pipeline.py::_refuse_a_heard_side_track_without_the_judge`，不限 ASR 后端；`quality` 档跑到 LLM 阶段默认已开裁判）。
  - 纠错独立 CLI：无说话人标签或 `--speaker-judge off` 时报错（`src/finesub/llm/correction_translation.py::_task_side_tracks`）。
- **设计理由与已否方案**（owner 2026-11-11、2026-11-13）：纯文本下仅凭时间无法区分主播同步口译与节目台词；已否掉让纠错窗自己看声学标签判 `media` 的方案 K（带音频的一路同配置跑两次结果差异极大、主播口译大面积误判；L 大幅减少主播行被错标成 media，读者读不出两者成稿的高低，所以定 L 不以成稿质量为代价，别把 K 当「省一次裁判调用」的优化重开），定案交给读旁轨的说话人裁判逐行标媒体（方案 L，删除 K；对照读数见 [`../experiments/llm-harness-calibrations.md#旁轨媒体行判定方案-k-vs-l-对比`](../experiments/llm-harness-calibrations.md#旁轨媒体行判定方案-k-vs-l-对比)）。L 的代价是纯文本下对被 ASR 听成素材语言的弱媒体行偏保守（标 `无法区分` 留作 `sub`），错在安全一侧。
- **开工不拦、运行期安全降级为全 `sub` 的两类情况**（故意不另加代码）：声学标签分属多个 block（裁判只认单 block，跳过并告警）、裁判整窗失败（该窗无类别）。两者均错在安全一侧。

---

## 裁判读旁轨

有 `HEARD_AUDIOS`（`present`/`partial`）轨的任务由说话人裁判承担认人与认媒体（仅传入媒体轨，见 `src/finesub/llm/stages/speaker_judge/task.py::_media_tracks`），纠错照标写入。无 `HEARD_AUDIOS` 轨时，裁判与纠错 prompt 均不含旁轨媒体规则。

### 裁判输入、输出与容错（`cat` / `cat2` / `cat_of`）

- **输入**：裁判 prompt 追加「旁轨与类别」规则（`speaker_judge_side_tracks_v1.md`），用户消息按裁判窗显示行的时间范围切入 `<side_tracks>`（时间基准与行一致：纯文本为任务秒，带音频为音频文件秒）。
- **输出与容错**：每个 `▶` 行的 JSON 必填 `cat`（`主要` / `次要·现场` / `次要·媒体` / `无法区分`，取值定义于 `phrases_v1.toml` 的 `speaker_judge_side`）；带音频 pass 1 的拆行后半段写 `cat2`，补行对象写 `cat`。
  - 读取侧 `src/finesub/llm/stages/speaker_judge/answers.py::cat_of` 宽松归一化（兼容不同间隔点写法、仅写后词 `媒体`/`现场` 及内部英文名）；缺失或无法识别时按 `CAT_UNCLEAR` 读入并计入 `cats_unread`，**不拒收整窗**。
- **判别边界**：标媒体只凭该行自身证据（旁轨语言、几乎逐字、同时开始；若轨说明标明为译文则改凭原声语言对应句）。带音频时声音仅作否决；纯文本下若整行是素材语言而旁轨非该语言（如 ASR 将节目译写为素材语言），一律标 `无法区分`（原声本为素材语言的译文轨同样落此，错在安全一侧）。

### sidecar 持久化与失效语义（`cats` / `holds`）

- **记录字段**：裁判 sidecar 单元新增 `cats`（行 id → `src/finesub/speech/diarization/judgments.py::CATS`）、`cats_unread`，以及媒体轨指纹 `side_tracks`（`src/finesub/llm/side_tracks/tracks.py::digest`）；拆行后半段与补行各自携带 `cat`。`speaker_judge_report` 汇总各类行数。
- **重判条件**（`src/finesub/speech/diarization/judgments.py::holds`）：有 `HEARD_AUDIOS` 轨的任务要求单元同时具备合法 `cats` 且 `side_tracks == 当前媒体轨指纹`，缺项或指纹不符则判为未判、重新裁判（防止沿用加轨前或旧 `--offset` 的结果）。**仅看媒体轨**，增删弹幕轨不触发重判。
- **故意不做的边界**：
  - 成品完成后决定是否补跑裁判的 `src/finesub/speech/diarization/judgments.py::covers` **不检查** `side_tracks` 指纹。
  - 若更换媒体轨后本次裁判未跑成（出错，或续跑仅欠 pass 3 不再跑裁判），读取成品层时仍沿用旧类别，**不在读类别侧二次核对指纹**（极罕见场景，需要按新轨重判须以 `--no-resume` 重开任务）。

### 成品层、分组与纠错联动（`Product.cats` / `媒体` 列）

- **类别跟行不跟轨**（`src/finesub/speech/diarization/product.py::Product.cats`）：同一声学轨常混主播与媒体，拆行后半段与补行各持独立类别；`CAT_MEDIA` 的行置 `SubtitleSegment.media = True`。
- **pass 1 分组隔离**：`src/finesub/llm/stages/three_pass.py::_different` 在 `media=True` 时将「媒体行 vs 非媒体行」视为不同说话人，既不自动合并，也不标 `可并`。裁判失败的窗无类别、不产生媒体行。
- **纠错列与校验**：满足 `judges_media` 时，纠错输入 CSV 在 `turn` 后增 `媒体` 列（标媒体行填 `MEDIA_CELL` 即 `是`，其余空；`src/finesub/llm/chunking.py::ASR_RESULT_CSV_HEADER_WITH_MEDIA`），注入 `fragment_side_tracks_present_v1.md`（带 `是` 写 `media`、其余写 `sub`，若带 `是` 却明显为主播话可改写 `sub`，带不带音频同规则）。校验侧由 `src/finesub/llm/output_protocol.py::_unmarked_media_as_sub` 强制源行全带 `是` 才收 `media`，否则降为 `sub` 并告警（agent 侧校验器同步携带行的 `media` 标记）。

---

## 背景媒体台词检查

本节是 `media_check`（owner 2026-11-12）的单一事实源。任务存在 `HEARD_AUDIOS` 轨时，挂在说话人裁判窗校验通过后执行（`src/finesub/llm/stages/speaker_judge/run.py::_Side`）；**纠错窗不运行此检查**（纠错照裁判标记写）。

### 防护目标与判据（`src/finesub/llm/side_tracks/media_check.py`）

- **防护目标**：防止主播自己的话（尤其是同步口译）被误标为 `次要·媒体`——当风格隐藏媒体台词时会被静默藏掉，且纠错文已改写为作品台词，无法事后机械改回 `sub`（动机案例见 [`../experiments/llm-harness-calibrations.md#背景媒体台词检查动机案例`](../experiments/llm-harness-calibrations.md#背景媒体台词检查动机案例)）。
- **自算前提（不依赖 prompt 口径）**：仅从任务输入重建规则前提，避免与模型同源误判：
  1. **像旁轨**（`TaskView.like_track`）：与 `HEARD_AUDIOS` 轨某条目的开始时间差 ≤ `SLACK` 且文本相似度（`similar`：NFKC + 繁转简 + 去标点空白后的 `difflib` 比值；较短侧 ≥ `MIN_CONTAINED` 字符时包含即达标）≥ `SAME`。
  2. **写成旁轨语言**（`script_test`）：仅当任务语言与旁轨语言可按文字系统区分（当前支持 `ja` 假名、`ko` 谚文、`zh` 纯汉字）且行文本属于旁轨文字而非任务文字时成立。
  3. **主播认定**（`task_streamer`）：开工时全任务计算一次——剔除上述两类行后，按行自带的**裁判前声学标签**（`own_voices`，每条标签均计）累计总时长最长者为主播。
  4. **违规定义**（`check_window`）：本单元内被标为 `CAT_MEDIA` 的行，若其裁判前声学标签含主播编号、且既不像旁轨又非旁轨语言，计为 1 行违规。拆行后半段与补行不在检查范围内。

### 触发、重做共用槽位与熔断（`Fuse` / `media_check`）

- **触发条件**（`WindowCheck.triggered`）：单单元违规行数 ≥ `TRIGGER_LINES` **且** ≥ 本单元标成媒体行数的 `TRIGGER_SHARE` 时，挂出 `media_suspect` 迹象。
- **重做与择优**：与退化重做（`zero_thinking`）共用每单元至多 1 次的整窗新会话重做槽位（`src/finesub/llm/stages/speaker_judge/run.py::_Held`），按 [`validation-retry-and-merge.md#退化重做与思考泄漏`](validation-retry-and-merge.md#退化重做与思考泄漏) 的 `pick_after_retry` 择优（同迹象数时违规少者胜）。重问后仍触发则告警 `side-tracks-media-suspect` 并列出违规行号。
- **任务级熔断**（`Fuse`）：整次裁判中累计已有 `FUSE_WINDOWS` 个单元因此重问但违规数未减少（或重问出错；因外部中止 `stopped: …` 打断的重问不计入，`media_retry_failed`），熔断闭合：后续单元仅检查与记录、不再为此重问，并告警 `side-tracks-media-check-fused` 一次；这些单元若仍触发，照样告警 `side-tracks-media-suspect`（文案注明重问已停）。续跑时从 sidecar 已提交且 `side_tracks` 指纹匹配的单元重数失败次数；熔断不影响其他退化迹象的重做。
- **记录字段**：sidecar 每单元除 `redo` 外另记 `media_check`（`media_record`：主播编号、标媒体数、违规行列表、`triggered`；若重问过另含 `retried`、`chosen`、`original`、`retry`、`retry_error`）。

### 已知盲区（故意不兜底，靠熔断控成本）

- **译文旁轨**：旁轨语言非作品原声语言（如日语动画配中文字幕或说明写译文）时，两条放过条件均失效；若某角色整场台词多于主播可能被误认为主播、正确媒体行全判违规，靠 `Fuse` 限制额外调用成本。
- **同号混声**：作品与主播在声学标签里是同一编号时，检查无法区分。
- **同步逐字复述**：主播逐字复述作品台词且起始时间差 ≤ `SLACK` 时，按「像旁轨」放过。
- **主播被拆多号**：主播被转写拆成多个声学编号时（一体转写任务在裁判后才合并），`task_streamer` 仅认总时长最长的那一号，其余编号上的误标不计违规。
