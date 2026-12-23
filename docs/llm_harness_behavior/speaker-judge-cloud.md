# 说话人裁判：云端任务人物表与整份合并

- **职责**：带 `line_speaker` 的云端转写任务在裁判里的专用逻辑——标签来历与声音相似度档位、`moss-diarization-aligner` 的声纹置信标、整份共用人物表（`<tracks>`/`<people>`、切轨与声音护栏）、基于投票与声纹/重叠闸门的整份合并，以及三个 pass 的 pass 1 顺带做的跨插话合并与规则 cue 拆回。
- **改这里时还要看**：裁判通用流程、窗口边界与 pass 1 形状见 [`speaker-judge.md`](speaker-judge.md)，云端 `同时`/`换回` 接缝见 [`window-io-and-thresholds.md#输入块与接缝语义`](window-io-and-thresholds.md#输入块与接缝语义)，pass 2 云端分组近似见 [`passes-and-proofread.md#pass-2-分组与回退`](passes-and-proofread.md#pass-2-分组与回退)，后端声纹预合并与转写一侧的重叠 cue 规则见 [`../joint-asr.md`](../joint-asr.md)。
- **主代码入口**：`src/finesub/speech/diarization/track_people.py::replay`、`src/finesub/llm/stages/speaker_judge/people_io.py::read_people`、`src/finesub/speech/diarization/judgments.py::merges`、`src/finesub/speech/joint/voices.py::ensure`、`src/finesub/llm/stages/speaker_judge/merge_step.py`。
- **关键搜索词**：`line_speaker` `track_people` `people_io` `MERGING_PROMPT` `voice_split` `voice_guards` `cuts_seen` `people_table_over` `people_ignored` `merge_refused` `voices.FLOOR` `relink.MERGE_OVERLAP` `-joint-voices.json` `w<k>:` `c<k>:` `unknown` `line_merges` `cue_splits` `merges_unread` `cue_pieces` `／` `speaker_voice` `voice_marks` `VOICE_NOTE_TEMPLATE` `moss-diar-voice-marks`

---

## 云端标签与声音相似度

入口：`src/finesub/llm/stages/speaker_judge/prompt.py::label_source`、`origin`、`voice_pairs`；声纹 `src/finesub/speech/joint/voices.py::ensure`、`TIERS`。

- **触发与语境（`label_source` / `SOURCE_WORDS["people"]`）**：行带 `line_speaker` 判为 `"cloud"`（**本地叠拉道 `overlap_lane` 不算**），始终走人物表路线，本地措辞逐字不变。轨号来源改述云端转写特征（错误一段并列拆人、混人 / 先后两人同号与个别行挂错，错多在换人前后，不说哪种多（`speaker-judge-v30`：哪种多随后端而变）；无 `??`/`s5+s4`），形状节同轨异人理由同步替换。
- **来历与画像差异（`prompt.origin`）**：`w<k>:` 为分段第 k+1 块未连标签；`c<k>:` 为补转片段未连标签；`unknown`（`no_one`）标「**不是一个人**」，行按内容改判他轨或 `@新轨`（判不了 `keep`），**禁别的行答成它或在 `<tracks>` 写入它**。画像仅列本段挂行轨且**不给例句**，改列占比、首末秒、来历、前/本/后段行数、认作/挪行去向与声音提示。
- **声音相似度档位（`prompt.voice_pairs` / `VOICES_PEOPLE_TEMPLATE`）**：按后端切点 `voices.TIERS`（随 `-joint-voices.json` 落盘，续跑沿用当时档位）列高/中两档；没有「中」档的后端（MOSS 两家、aligner、Scribe）说明与空表那句只说「高」：
  - 同时说话超较短轨 `src/finesub/speech/joint/relink.py::MERGE_OVERLAP` 的轨对**不列**；
  - 人物表内不在本段但声近本段的轨一并列出；切轨按最新截比，旧截只与本段轨比且仅列 `high`；
  - 写明未列不等于异人、列高也可能异人、以台词为主，并点名不足 `relink.MIN_LABEL` 干净秒未比声纹的轨。
- **声纹置信标（`moss-diarization-aligner`；`prompt.cell` / `VOICE_NOTE_TEMPLATE`）**：行的 `extras["voice"]`（`src/finesub/speech/joint/moss_local/voice_marks.py::marks` 算，见 [`../joint-asr.md`「给别家的行配说话人」](../joint-asr.md#给别家的行配说话人--asr-moss-diarization-aligner)）在轨号后写「（声纹置信度低，像 sN）」，`sN` 也算这一行可答的轨（`cell_tracks`，进 `stage_tracks`：画像里列出）；带标的行不作这条轨的声音样本；这一窗显示的行里有它时，system 的 `$marks` 槽加 `speaker_judge_voice_marks_note_v3.md`（约七成挂错、挂错时「像」约九成指对人；台词稍有倾向「像」的那个人就改，看不出倾向保留原轨）。只有「低」一档；`run.MARKS_SWITCH` 关掉时一并隐藏。
- **样本与边界**：声音样本排 `line_groups.overlapping`（防单样本混人声）；整段录音终点按 `line_groups.run_end`；半窗切点不落被盖住行前（[`windowing-and-budgets.md#输入段序列与窗口规划`](windowing-and-budgets.md#输入段序列与窗口规划)）。

---

## 云端人物表与切轨

入口：`src/finesub/speech/diarization/track_people.py::Table`、`replay`、`src/finesub/llm/stages/speaker_judge/people_io.py::read_people`、`answers_with_people`、`src/finesub/llm/stages/speaker_judge/run.py::voice_split`、`voice_guards`、`cuts_before`、`cuts_seen`。

- **整份共用人物表**：替代候选名单与例句。候选在前（`pN` 含别名；准备任务有 `speakers[].note` 时附 `〔准备任务〕` 并切 `PREPARED_SYSTEM_TEMPLATE`，否则 `PEOPLE_SYSTEM_TEMPLATE`），下挂已认作轨；未认出但有线索/连轨/声近轨单列。每条转写轨、`@` 轨、`pN` 轨均独立人节点。
- **三块回答（`<judge>` / `<tracks>` / `<people>`）**：
  - `<judge>`：可答 `pN`（`answers_with_people` 转为 `@pN` 直指该候选）；禁答旧截号（如 `s3-1`，`answers.OLD_PIECE` 报错）。
  - `<tracks>`：只写本段变化 `左 = 右（凭据）`（保留上限 `track_people.WHY_CHARS`）：右侧为 `pM`（仅凭名字证据）、连轨（续话或声音高+台词）或 `?`（撤回）；认作与连轨缺凭据拒收。左侧 `sK 自qN` 从本段 ▶ 行 `qN` 切轨：`sK` 指新截，旧截固名 `sK-1`…（带音频时 `qN` 起切行后半与补行写 `sK` 亦归新截，`run.cut_results`）。
  - `<people>`：`轨 被称为：叫法`（prompt 限 20 字，harness 截断 `track_people.ALIAS_CHARS`）或 `轨 补：描述`（prompt 限 60 字，harness 截断 `track_people.NOTE_CHARS`）；候选仅在本段无轨落其身时记在 `pN`。
- **容错与修复边界**：`<tracks>`/`<people>` 写人物错误**绝不进修复轮**（收 `people_ignored`）。`<judge>` 错用 `patch.PATCH_PEOPLE_TEMPLATE` / `WHOLE_PEOPLE_TEMPLATE`：补丁轮保留原 `<tracks>`/`<people>` 只另写新 `<tracks>`；不再成立交整份。
- **声音变化护栏与强切**：轨声纹余弦低于 `run.VOICE_CHANGE`（整段）或 `run.VOICE_SPLIT`（段内）时画像提示起变行与相似旧截；若模型既未切也未挪走，`run.voice_guards` 重测留轨行仍低则脚本强切（`voice_guard: true`），新截未认出并**丢弃本单元写到该轨最新截的 `<tracks>`/`<people>`**（旧截 `sK-1` 保留）。前段已挪行给某候选、本段又整条认作他时，`cuts_before` 的 `guard` 强读为首条 ▶ 行切开（`forced: true`）。
- **重放、可见性与预算**：sidecar 只存 `people_io.read_people` 解析后的写入与审计字段（表不落盘，由 `run.people_before` → `track_people.replay` 按序重放；开轨单元重判按 `people_of` 自动作废指向写入）。仅 `serial` 接力人物表，`parallel` 只见候选。切轨后未挪行归新截，**仅覆盖见过本次切轨的单元**（切轨单元自身及 `cuts_seen` 与其 `people_of` 一致的后续单元，owner 2026-11-25；未见单元按原判留原轨，无成立单元行照归新截）。每人线索限展示最近 `people_io.NOTES_SHOWN` 字（不计 `〔准备任务〕`）；整表超 `people_io.TABLE_CHARS`（owner 预算约 8000 token）**故意不截断**，仅记 `people_table_over`。

---

## 云端整份合并

入口：`src/finesub/speech/diarization/judgments.py::merges`、`MERGING_PROMPT`、`talk_spans`、`src/finesub/speech/joint/voices.py::ensure`、`piece`。

- **按需推导与版本门槛**：`read_judgments` 重放人物表产出 `Judgments.merged`，`product` 替换全部成品行轨号（保 `spk`/分轨/pass 2 分组一致）；合并结果不写 sidecar，由 sidecar 与 `-joint-voices.json` 推出。仅版本号 ≥ `judgments.MERGING_PROMPT` 的单元投票与重放（`merging_unit`）；早期旧单元照旧挪行不投票、`single-judged` 不投票、`names` 不当依据。
- **投票与三道硬闸门（`merges`）**：落同候选投 `name` 同票、落同未认出人（连自身轨）投 `link` 同票、同单元认两不同候选投异票；历史认过两不同候选或 `?` 撤回的轨视为混人，**拒投名字票**（`merge_refused` 理由 `names`，连轨照算）；`unknown` 不参与。同票 > 异票按票差降序合并，两组间**任一对**触发以下任一闸门则拒并：
  1. 声纹（`voice`）：双轨有声纹且余弦 < `voices.FLOOR`；
  2. 重叠（`overlap`）：合并前成品行（`talk_spans`）同时说话超较短轨 `relink.MERGE_OVERLAP`；
  3. 争议（`disputed`）：组间存在异票 > 同票轨对。
  - 未切转写轨用标签声纹，新开轨与被切轨按合并前成品整行算 `voices.piece`（不足 `relink.MIN_LABEL` 跳过声纹闸门）。每组留合并前说话最长轨（等长取小号）。
- **成品显示的名字（`Merged.names` → `Judgments.names` → `product.Product.track_labels`）**：合并后的每一组，组内各轨认作的候选合起来只有一个时，名字记在该组留下的轨上；认过两个候选（含历史混人轨）的组不带名字，连轨不提供名字。`track_labels` 按出场先后（成品轨在前，其中小轨——主说话人的行不到 20 秒且不到 5%，`subtitles.speaker_styles.is_small`——排在其余成品轨之后；只在声学侧出现的轨最后）把内部轨号重编成 `s1`、`s2`…，带名字的写 `s1-名字`（名字经 `labels.cell_name` 转义，形如 `s<数字>` 或 `s<数字>-…` 的名字转成全角免得与轨号混淆）；只用于给人看的产物（`-annotated.csv` 的 `spk` 列、`--speaker-tracks` 的文件名与 ASS 样式；字幕文件另把小轨变灰、没名字的并进 `其他N`，见 `speaker_styles`），prompt、sidecar 与 `-diar-rows.json` 仍用内部轨号。准确度读数与决定见 [`../ledgers/llm_design_notes.md`「云端任务说话人裁判带人物表的决策记录」](../ledgers/llm_design_notes.md#云端任务说话人裁判带人物表的决策记录2026-11-25)。
- **`-joint-voices.json` 懒算与降级（`voices.ensure`）**：云端裁判首次需要时 CPU 算声纹并按 `voices.identity`（`rows_hash` + `line_speaker` 摘要）落盘复用、登记任务记录（防换硬件翻转门槛附近轨对）。无音频/模型不可用/计算出错仍落盘含重叠与 `unavailable` 并告警一次——无相似度提示、合并不走声纹闸门（仍走重叠闸门），裁判照跑。`speaker_judge_report` 记 `merged` 与 `merge_refused`。

---

## 跨插话合并与规则 cue 的拆回

入口：`src/finesub/llm/stages/speaker_judge/merge_step.py`（读两块与结构检查）、`src/finesub/llm/stages/speaker_judge/run.py::folds_merges`、`src/finesub/llm/stages/speaker_judge/prompt.py::MERGE_SECTION_TEMPLATE`；成品层 `src/finesub/speech/diarization/product.py::product`（`cut_id`、`Product.absorbed`）；拆回 `src/finesub/subtitles/stable_rows.py::cue_parts`。

- **何时做（`run.folds_merges`）**：云端任务（`label_source == "cloud"`）三个 pass 的 pass 1，`judge-text` 与 `judge-audio` 都做；单 pass、并进单 pass、本地任务都不做，已出成品之后的补判也不做（[`speaker-judge.md`「续跑与成品补判」](speaker-judge.md#续跑与成品补判)），它们的 prompt 逐字同未加这一步时。prompt 取自实验的 Fa 臂：系统 prompt 末尾加「跨插话合并」一节（`speaker_judge_merge_section_v1.md`），任务数、输出块与 user 末尾的提醒走 `phrases_v1.toml` 的 `speaker_judge_merge`；规则 cue（转写一侧按重叠规则合成一条、带 `cue_pieces` 的行）的文字在接缝处显示 `／`（`prompt.Row.pieces`，各段文字由各自的词拼出）。读数与取舍见 [`../ledgers/llm_design_notes.md`「跨插话合并交给 pass 1 裁判的决策记录」](../ledgers/llm_design_notes.md#跨插话合并交给-pass-1-裁判的决策记录2026-12-15)。
- **两块回答**：`<merges>` 一行 `X|Y|理由`（同一个人被别人插话隔开的两行合成一条）；`<splits>` 一行 `行|第几个／|右段的轨|理由`，右段写法同 `<judge>` 的 `track`（`sN`、候选 `pN`、`@新轨`），与本行同人写 `keep`。id 带不带 `q` 都收。两块只认回答顶层的（`output_tags.find_top_level_tag_spans`：`<judge>` 某行理由里提到的 `<merges>` 不算块）。**两块都不进修复轮**：读不了的行、检查不过的行只记进单元的 `ignored`（`act` 为 `merge` / `cue_split`）；回答整个没有 `<merges>` 块（实验的 344 份回答里有几份 `</judge>` 后是一串乱码）记 `merges_unread: true`，`<judge>` 照收，不合也不拆（规则合的照旧合着）；只缺 `<splits>` 读作没有要拆的。修复轮只改 `<judge>`（`merge_step.source`）：一轮修复开始时固定原答案的这两块，直到这一轮修复结束；修复答复自己写的两块（空块也算）不覆盖它们，连续两次整份重写也照读原答案的；原答案没有 `<merges>` 就记 `merges_unread`。Agent 工具会话在一次调用里自己 `submit` 修复，外层只看到收下的那份：它的补丁合并钩子（`agent_validators._merge_judge_patch`）给被拒之后交来的整份答复换上被拒那份的两块（`merge_step.pinned`），与外层修复轮读法相同。
- **结构检查（照实验的 `probe.accepted`）**：X、Y 都是本单元的 ▶ 行、X 在前、中间隔 1–`MAX_BETWEEN`（3）行；Y 开始距 X 结束不超过 `MAX_HOLE`（3 秒）；一行至多当一次 X、一次 Y，冲突时先写的赢；连环合（`X|Y`、`Y|Z`）整条一起查，加权字数不超过 `MERGE_CHARS`（28，同转写一侧规则 cue 的上限；按成品写出的文字数，`product.merged_text` 在两个拉丁词之间补的空格也算）、从 X 开始到各行里最晚的结束不超过 `MERGE_SECONDS`（`dur_ok_hi`，8 秒），两者都乘任务的长度比（`SubtitleWindow.length_scale`，没有时按 1.0），不过则整条都不收。拆回必须指向规则真有的接缝（`1 ≤ k < 段数`），同一处只收一次。不查 X、Y 是不是同一个人（那是 prompt 交给模型的判断）；合成的行沿用 X 的说话人。
- **与 pass 1 别的回答的先后**：`drop` 的行不拆不合；被 `／` 拆回的行，`judge-audio` 的 `split` / `fill` 不收（`run.SEAMED`：规则记下的接缝比按耳朵切的点准）；合并碰到被拆回、被 `split` 或被 `fill` 的行则不收（保守：合错比漏合代价大）。读了旁轨的窗里，一行判成媒体台词、另一行没有的合并也不收（`media and live`）：pass 2 从不把这两种行合在一起（`three_pass._different`），合了的话合出的那条只带 X 的类别，「背景媒体台词不显示」时会连现场的话一起藏掉，或把媒体台词留在成品里。
- **sidecar**：做这一步的单元总带 `line_merges`（`[{"x","y","why"}]`）与 `cue_splits`（`[{"row","seam","from","why"}]` 加右段的 `track`/`label`/`carried`，`keep` 不带）；没找到就是空表。右段开的新轨排在本单元 `results`、`splits` 之后编号，人物表的标签随它入表；`verdict_of` 计入 `cue_splits`。缺这两个字段的单元是加入这一步之前判的：照旧沿用、不合不拆，续跑整次告警一次（续跑延续任务当时的结果）。要它们也做这一步就删 sidecar 重判，这只对还没出成品、下游会重新生成的任务有效：成品还在时删 sidecar 只会走[成品补判](speaker-judge.md#续跑与成品补判)，补判不做这一步；要连成品一起按新的合拆重做，连成品 `.srt` 与 `-translated.srt` 一起删再重跑（`--no-resume` 不行：成品在就复用）。`speaker_judge_report` 记 `line_merges`、`cue_splits` 条数、`merges_unread` 窗数与 `merges_refused`（读不了或检查不过的合并按理由计数，遥测把理由映成固定代码）。
- **成品层**：拆回的行变回规则合之前的几行：第一段留原 id、`FIRST`，后面依次 `<id>b`、`<id>b2`…（`SECOND`），文字由各段的词拼、时间取各段原来的起止；右段 `keep` 随本行判决。合并的行从 X 开始，到这条链里各行最晚的结束（通常就是最后一行的结束；后接的行比前一行早结束时取前一行的，合出的那条不比其中任何一段早结束，owner 2026-12-15），文字依次接上（两个拉丁词之间补空格，同规则 cue），词表连着；被合进去的行不再是成品行（`Product.absorbed`），挂在它后面的补行照旧跟着它，`product_windows` 把它展开成空（合成的行留在 X 的窗里）。中间的插话行不动，和合成的那条同时显示：合成的那条走自己的叠拉道（分组键取 `line_groups.merged_lane`，叠拉道优先于 `line_speaker`），所以插话行即使与它是同一个转写说话人（裁判把插话改给了别人），后处理也不按同键把它截到插话开始；pass 2 再把它并到同一个人的前一句时，并出的那条仍取它的叠拉道（`line_groups.joined_key`，只认这类叠拉道；本地坍缩修复的叠拉道并进来时照旧取首行的键），不随首行回到那个人的键。拆出的后几段与 `split` 的后半一样排在本行之后（时间上可能晚于中间的插话行），输出时按时间排。整份合并的重叠闸门（`talk_spans`）按没合时的行算，免得把插话的时间算成那个人在说话。
