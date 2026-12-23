# 中文只纠错模式

- **职责**：中文素材（`zh`，不含 `yue`）的自动判定、四套 `*-polish` 派生变体、`corrected_text` vs `polished` 双列编辑边界、交付前 opencc t2s、中文专用风格与知识库只读/`name_checks` 适配。
- **改这里时还要看**：锁存与 `research_semantics_id` 见 [`resume-and-invalidation.md`](resume-and-invalidation.md)，只纠错读库与核查见 [`../knowledge.md`](../knowledge.md)，prompt 示范与词句见 [`../llm_prompts.md#只纠错`](../llm_prompts.md#只纠错)。两列分工、「照抄再局部编辑」、不跑知识更新提案、出厂风格不注入等取舍的理由在 [`../ledgers/llm_design_notes.md`「中文只纠错的决策记录」](../ledgers/llm_design_notes.md#中文只纠错的决策记录2026-11-0507)，改之前先读。
- **主代码入口**：`src/finesub/llm/stages/three_pass.py::task_correct_only`、`src/finesub/llm/prompt_variants.py::correct_only_name`、`src/finesub/llm/correction_translation.py::_with_task_mode`、`src/finesub/llm/correction_translation.py::_correct_only_style`。
- **关键搜索词**：`correct_only` `source_language` `capableC-polish` `basicA-polish` `capableC-grouped-polish` `capableC-tracked-polish` `polished` `CORRECT_ONLY_TASK` `name_checks` `t2s_converter` `correct-only` `skipped: correct_only`

---

## 语言判定与模式记录

中文素材进入 LLM 阶段自动只纠错、不翻译（owner 2026-11-05；目标语言固定简体中文，**无手动开关**）。粤语（`yue`）仍走翻译（口语转书面中文属翻译）。

- **判定时机与来源**：`src/finesub/llm/correction_translation.py::_with_task_mode` 在任务开工第一步调 `src/finesub/llm/stages/three_pass.py::task_correct_only`（知识库、风格、成品捷径与计划均随它定）。语言取 `asr_align.language`，缺省按段 `lang` 以内容字数加权投票（`src/finesub/speech/postprocessing/recall_repair.py::episode_language`），为 `"zh"` 启用。
- **失败降级**：判不出语言按翻译处理并告警 `correct-only`（提示转写加 `--language zh`）；读不了 `-stable.json` 按翻译不告警，由后续读文件步骤报错。
- **锁存与缓存隔离**：写入 `correction-mode.json` 的 `correct_only`/`source_language`（不升 `MODE_VERSION`，通用锁存与老任务回落见 [`resume-and-invalidation.md#任务级模式锁存-correction-mode`](resume-and-invalidation.md#任务级模式锁存-correction-mode)）。`TranslationProfile.correct_only` 为真时 `profile_id` 附 `,correct_only=true`，`research_semantics_id` 附 `,correct_only`（翻译键不变，[`resume-and-invalidation.md#l3-准备任务复用`](resume-and-invalidation.md#l3-准备任务复用)）。`--no-resume` 改判只纠错时，旧翻译 `auto` 风格记录未标 `[任务] 中文纠错` 则丢弃并告警（`_drop_untagged_record`）。dry-run 不落盘但 `plan.json` 的 `correction_mode` 带两字段并预览只纠错 prompt。

---

## 双列编辑契约与派生变体

- **四套派生变体（`src/finesub/llm/prompt_variants.py::correct_only_variant` / `CORRECT_ONLY_SUFFIX`）**：`capableC-polish`、`basicA-polish`、`capableC-grouped-polish`、`capableC-tracked-polish`。`RoleClient.complete(correct_only=True)` 映射全部候选（含 target 覆盖），账本、缓存、agent 元数据与补丁修复轮全按派生名解析，窗口缓存天然隔离模式；翻译 prompt 逐字不变（快照锁死）。
- **列映射与空垫词行**：模型第二列表头 `polished`（不出现「翻译」），解析存内部 `translation`，下游规范化/渲染/`-annotated.csv` 同形。整行纯垫词行允许 `polished` 留空（字数与长合并按 `corrected_text` 算）：进 `-corrected.srt` 与 `-annotated.csv`，**不进 `-translated.srt` 与最终 `*.srt`**（`src/finesub/llm/stages/correction/run.py::_write_products`；`_finished_keys` 与 pass 3 读行同步跳过）。`discard` 仅给套话幻觉，pass 1 不再丢纯垫词行。
- **`corrected_text` vs `polished` 编辑边界（成品用 `polished`，owner 2026-11-06）**：实测漂移与改坏读数见 [`../experiments/llm-harness-calibrations.md#中文只纠错双列边界与繁简漂移实测`](../experiments/llm-harness-calibrations.md#中文只纠错双列边界与繁简漂移实测)。
  - **为什么拆两列**：要忠实原文的人在 `corrected_text` 里拿得到，模型也不容易在 `corrected_text` 里顺手润色。分不清时看改法：换成同音、近音的字是纠错；为通顺加字、删字、调语序是局部编辑，只在 `polished` 做。
- **`corrected_text`（忠实转写）**：只改听错字（同/近音、专名）并补标点，垫词与口吃照录。**不可删去具体禁令缩成「照录」**——说对的字不顺语法、不补删虚词（有音频听得出的漏字照补）、不改量词语序、不换同义词、夹杂外语照写；仅繁体转简体字形，**不换语气词用字**（「喔/欸/捏」不改「哦/诶/呢」）与台湾腔/方言说法（「空白/掰掰」不改「空格/拜拜」）。
  - **`polished`（禁止写成「基础润色版 + 禁令」）**：长输出里「基础润色版」会诱发后半段书面/文学腔漂移；必须写成「先照抄 `corrected_text`，再仅做三种局部编辑」：① 删垫词（拿不准是应答/语气的留着）；② 口吃重复压一次（实词/应答重复不留空）；③ 修明显不通的口语病句（量词、语序、多漏字）。无问题则两列相同，不换同义词、不另写整句、不删实义词、方言与台湾腔照留。
- **交付前机械转简（owner 2026-11-06）**：`_write_products` 写产物前对两列过 `src/finesub/text.py::t2s_converter`（opencc `t2s`），防模型照抄资料繁体；只换字形不换说法。

---

## 风格、知识库与下游适配

- **风格白名单（`_correct_only_style`，owner 2026-11-05）**：仅 `档案` 含 `[任务] 中文纠错`（`src/finesub/llm/knowledge/style.py::CORRECT_ONLY_TASK`）的风格整份注入（要求只作用于 `polished` 且优先于对它的限制，`corrected_text` 照录）；`--style auto` 仅从中挑。未标该标记的风格：命令行点名**只读 `[字幕长度]`**（`StyleSelection.tier_names`）、不注入正文，`config.toml` 点名一概不读，均告警 `correct-only`。无出厂默认风格（`render_style_block` 返回空串）；`--style-mode update` 降 `read`、`--extra-style` 忽略（均告警）；`efficiency` 照旧不用用户风格。
- **知识库只读与 `name_checks`**：`--knowledge read` 照常全链路读库，由 `src/finesub/llm/knowledge/base.py::KnowledgeRun.correct_only` 统一承载（只给条目头/`档案`/术语行、按中文定名匹配、`（未核）`/`（未核，查不到）` 标记、`entry_signals_enabled` 为假不记条目信号、词条瘦身不生效，见 [`../knowledge.md#只纠错的任务读到什么`](../knowledge.md#只纠错的任务读到什么)）。
  - **不做知识更新提案（owner 2026-11-06），`update` 下仅跑 `name_checks` 定名核查（owner 2026-11-20）**：`--refined-srt` 忽略并告警；联网步骤采（未核）名前先搜，仅在 `update` 交 `name_checks` 反馈、由核查以 harness 修订改术语行（[`../knowledge.md#任务里的核查`](../knowledge.md#任务里的核查)）；单独更新与参考字幕收录同只跑核查（`skipped: correct_only`）。早期未读库任务续跑时，已提交窗回放、新窗读库、准备复用，前后窗专名可能不一致。
- **下游与周边适配**：pass 3 `--llm-proofread auto` 不跑、`on` 告警照跑翻译校对 prompt（跳过 `polished` 空行；三个 pass 时同样给断点加标记）；窗内校对不支持只纠错（[`passes-and-proofread.md#窗内校对`](passes-and-proofread.md#窗内校对)）。规则示例、中文 Whisper 套话、纠错目标与示范按模式切换（owner 2026-11-06，[`../llm_prompts.md#只纠错`](../llm_prompts.md#只纠错)）。准备任务替换涉翻译词句（`zh` 填字幕应写形式，外语照原样）；pass 1 定形仅换举例，其余裁判不变；`intermediate` 开裁判走 `single-judged`（`capableC-tracked-polish`，告警中文验收不如三 pass），`quality` 照走三 pass。识别侧 `asr-stabilize` 末尾已把 Whisper `zh` 普通话段转简（[`../asr-stabilize.md#繁简`](../asr-stabilize.md#繁简)）。
