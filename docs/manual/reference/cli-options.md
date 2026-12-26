# 命令行选项与配置全表

本页列出 FineSub 识别侧与 LLM 侧的全部常用命令行选项、对应 `config.toml` 键名、默认值以及窗口/长度锁定边界。入门级调优（调整字幕长短、停留时间、URL 输入与耗时参考）见 [参数调优参考](../guide/tuning.md)；重跑某一步前须先按 [重跑与产物清理规则](rerun-and-batch.md#重跑与产物清理规则) 删掉受影响的阶段产物。

## 字幕长短与停留时间的锁定规则

- **`--split-length-scale`（`[segmentation] length_scale`，范围 `0.6–1.6`，默认 `1.0`）**：
  - 同时缩放「识别分句」与「LLM 合并」的字数/时长上限（例如默认 `1.0` 时 LLM 合并上限约 20 字 / 4 秒，绝对不超过 36 字 / 7 秒；调到 `0.8` 同步缩小为八成）。最短时长下限与读速不随它缩放；**LLM 只合并、不拆长句**，原本就长的单句切不得比识别更碎（想更碎须调小该参数重跑识别对齐）。
  - **优先级**：LLM 合并依次看命令行 `--split-length-scale` → 点名或选中风格条目的 `[字幕长度]`（`偏短` 0.8 / `标准` 1.0 / `偏长` 1.25；多套叠用取点名顺序里第一套写了档位的，见 [风格条目规则](knowledge-and-sidetracks.md#风格条目的优先级自动选择与写回条件)）→ `config.toml` 的 `[segmentation] length_scale` → `1.0`。识别对齐不看风格，只看命令行与 `config.toml`。**快速模式（`--llm-fast`）自动选风格时档位不参与**，需显式 `--style` 点名或传 `--split-length-scale`。
  - **续跑锁定与重跑**：识别对齐阶段须删 `-vad.json`、`-vad-energy.npz`、`-aligned.json` 及下游才会重算；LLM 阶段的比例在纠错开工时记入 `<名字>.llm-artifacts/correction-mode.json`，续跑固定沿用（命令行换值只提示不换，改配置或风格也不换），想换须删 LLM 产物（含 `.llm-artifacts/`）或在未出成品前加 `--no-resume`。
- **`[postprocess]` 停留时间（`end_extend_seconds` 默认 `0.3`，`flash_gap_seconds` 默认 `0.3`，`min_display_seconds` 默认 `0.6`）**：都须 `≥ 0`，无上限；顺序是停留、最短时长、合上短空隙；停留与合空隙永远不会越过下一条字幕开始或音频末尾；最短时长一步把仍短于按字数算的时长（每加权字 `0.1` 秒，至多 `1.2` 秒，至少 `min_display_seconds`）的字幕拉到这个时长，只受同一说话人的下一条与音频末尾限制，云端一体转写带说话人时可与别人的字幕同时显示，本地任务不分人、只长进空隙（`0` 关闭；逐词的 `-raw.srt`（`--word`）不做这一步）；修改后重导规则见 [完整重跑清理表](rerun-and-batch.md#完整重跑清理表)。

## 识别侧常用选项

| 选项 | 默认 | 什么时候改它 |
| --- | --- | --- |
| `--asr` | `local` | 切换转写后端（本机 Whisper、`moss-local`、云端 `mai2` / `qwen-asr` / `scribe` / `moss-pro` / `gemini-transcribe` 或 `moss-diarization-aligner`），详见 [转写后端选择](../guide/asr-backends.md) |
| `--asr-rows` | 无 | 仅配合 `moss-diarization-aligner`，指定文字来源（`mai2` / `scribe` / `gemini-transcribe`，对应 `[asr] rows`） |
| `--asr-transcript` | 无 | 仅配合 `moss-diarization-aligner`，喂入已有 `<名字>-cloud/` 目录或对应 JSON（不再调云端 API；批量写在 manifest 行的 `asr_transcript`） |
| `--asr-overlap-cue` / `--no-asr-overlap-cue` | 开 | 一体转写（`--asr` 不是 `local`）：将同一个人被插话切开的几句合成一条字幕，插话与它同时显示（`[asr] overlap_cue`） |
| `--asr-aligner` | `auto` | MOSS / Qwen 长段与 `gemini-transcribe` 每个字的本机强制对齐；想省时跳过写 `off`，不限语种且英语也修写 `on`（`[asr] aligner`） |
| `--asr-repair` | `on` | 云端转写自动补漏转、裁复读，`mai2` 还补回被打成星号的词；想关闭写 `off`（`gemini-transcribe` 不花额度的本地修补照做），`gemini-transcribe` 允许耗每日额度重问写 `quota`（`[asr] repair`） |
| `[asr] moss_pro_paid` / `gemini_transcribe_paid`（`config.toml`） | 开 / 关 | 云端转写免费额度用完后是否付费接着转：MOSS Pro 从池里最后一把 Key 的余额扣，Gemini 改用 `GEMINI_PAID` 的 Key；不想扣费把前者设为 `false`，想让 Gemini 付费接着转把后者设为 `true`，规则见 [云端转写限速、402 与缓存规则](asr-and-diarization.md#云端转写限速402-与缓存规则) |
| `--song-rescue` | `auto` | 一体转写遇 10 秒以上空档时启用唱歌检测（2.4 MB）尝试补回漏掉的歌；不需要补歌写 `off`（`[asr] song_rescue`） |
| `--asr-fallback` | 无 | 仅用于 `moss-pro` / `qwen-asr` 且传了 `--language` 时：重试后仍写成别的语言的那一段，改由 `mai2` / `scribe` / `gemini-transcribe` 转写（`[asr] fallback`），见 [重试用尽之后](rerun-and-batch.md#重试用尽之后) |
| `finesub --version` | 无 | 只打印装着的版本号，不处理素材（安装版） |
| `--accept-flawed` / `--no-accept-flawed` | 关 | 重试用尽仍有一小段不能用时，带着它继续而不是停下（`[run] accept_flawed`）；停下的任务也可以加上它重跑。管哪些失败见 [重试用尽之后](rerun-and-batch.md#重试用尽之后) |
| `--model` | `large-v3-turbo` | 换用其他 Whisper 模型（支持别名、HF 仓库 ID 或本地目录），见 [模型一览与选型](../guide/models.md) |
| `--asr-decode-batch` | `auto` | 使用 `large-v3` 级大模型时填 `8` 可提速约 1.4–1.6 倍；默认模型不用改 |
| `--qwen-verify` | `auto` | 第二模型二次校验；关闭（`off`）可略省时间，但会同时停用坍缩修复、漏句补全与漏字补全的 `auto` 模式 |
| `--asr-context` | `terms`（`--knowledge none` 时为 `off`） | 是否把命中的知识库专名喂给二次校验模型（`terms` / `full` / `off`）；未显式设置且 `--knowledge none` 时默认 `off` |
| `--lang-redecode` | `auto` | 混语素材局部判错语种时重解（`auto` 仅在未传 `--language` 时生效） |
| `--vad-silero-assist` | 开 | 分离后仍嘈杂时辅助判断语音；干声极干净时可用 `--no-vad-silero-assist`（`[vad] silero_assist`） |
| `--separate` | 开 | 输入已经是纯人声/录音棚干声时传 `--no-separate` 跳过人声分离（`[separator] enabled`）；注意若音频含 BGM 却跳过分离，程序不会报错但识别质量会明显下降 |
| `--asr-stabilize-profile` | `0` | `0` 标准清理；`1` 只去常见幻觉；`2` 只标嘈杂段；`-1` 不做稳定化 |
| `--squeeze-repair` | `auto` | 坍缩行修复：把挤进不足 1 秒的一闪而过行挪回原处（可能与下句重叠）。仅在 `--asr-stabilize-profile 0` 生效；缺依赖/人声轨或推理出错时 `auto` 跳过并告警、`on` 报错；`--qwen-verify off` 时 `auto` 不跑 |
| `--gap-fill` | `auto` | 空档漏句补全：对 ≥1 秒有人声但无字幕的空档由 Qwen 与 Whisper 双听补句（无逐词时间）。与 `--squeeze-repair` 合计长音频多耗约 15–20%（另加约 10 秒加载）；`auto`/`on`/profile 0 规则同上 |
| `--row-fill` | `off` | 行内漏字补全：重听每行补回漏字。`on` 约增 35% 耗时（每音频小时约 +1.4 分钟），`auto` 只重听高风险行（约 +18% 耗时，补回约四分之三），故默认关；`auto`/`on`/profile 0 及 `--qwen-verify off` 规则同上 |
| `--diarize` | 视档位 | 说话人分离（`off` / `acoustics` / `judge-text` / `judge-audio`），`quality` 档跑 LLM 时默认 `judge-text`，其余默认 `off`，见 [说话人分离](../guide/diarization.md) |
| `--diarize-max-speakers` | 不限 | 限制最多分出的说话人数（不建议设，实测多数素材会变差） |
| `--diarize-split` / `--no-diarize-split` | 开 | 开启 `--diarize` 时对日语行内明显换人处拆行；续跑锁定首次写 `-diar-rows.json` 时的选择 |
| `--speaker-tracks` | `off` | 按说话人导出识别原文分轨（`srt` / `ass` / `both`） |
| `--word` / `-w` | 关 | 将 `-raw.srt` 写成逐词时间轴（不影响成品中文字幕） |
| `--ass` / `--no-ass` | 开 | 在 `-raw.srt` 与成品 `.srt` 旁各写一份同名 `.ass`：同样的字幕，白字、按说话人描边，见 [ASS 字幕](../guide/outputs.md#ass-字幕)（`[postprocess] ass`） |
| `--small-track-lanes` / `--no-small-track-lanes` | 开 | 字幕文件（`.ass` 与 `--speaker-tracks` 分轨）里把没有名字的小轨（说话不到 20 秒且不到全片 5%）并成几组灰色的 `其他1`、`其他2`……，便于整组移到对的人；关掉时各自保留、只变灰。`spk` 列不受影响，见 [ASS 字幕](../guide/outputs.md#ass-字幕)（`[postprocess] small_track_lanes`） |
| `--empty-cues` / `--no-empty-cues` | 关 | 是否在 `-raw.srt` 与分轨 SRT 中保留空文字占位条（`[postprocess] empty_cues`） |
| `--gap` | `0.3` | 送入解码器的合成静音间隔秒数（核心标定参数，不建议修改） |

## LLM 侧常用选项

| 选项 | 默认 | 什么时候改它 |
| --- | --- | --- |
| `--llm-difficulty` | `intermediate` | `intermediate` 日常主力；`quality` 多人/陪看/高质量（更费额度）；`efficiency` 便宜档 |
| `--llm-media` | `audio` | `audio` 听音频纠错；`video` 再给画面；纯文本模型须传 `text` |
| `--llm-video` | 无 | 给 `--llm-media video` 另配画面用的视频文件（输入只是音频、或画面在另一份录像里时）；模型听的仍是被转写的那份音频。批处理里只能写在 manifest 行内 |
| `--llm-retrieval` | `local` | 联网检索方式：`local`（FineSub 自己搜，见 [联网搜索的顺序](../guide/env.md#联网搜索不填-key-也能用)）/ `native`（模型自带搜索）/ `none` |
| `--llm-proofread` | `auto` | 成品后整篇校对；`quality` 翻译任务默认开，其余关（含中文只纠错）；`on` / `off` 显式开关 |
| `--llm-proofread-inline` | `auto` | 每窗交卷前同对话自查（只改文字，失败保原稿不报错，每窗多 1–2 次调用）。`auto` 仅开在 `intermediate` 翻译；`on` 仅用于单 pass 的 `quality` / `intermediate`（含一步纠错兼认人），**三个 pass、中文只纠错与 `efficiency` 不做**；与 `--llm-proofread` 互不影响，可同开 |
| `--llm-continuity` | `serial` | 改为 `parallel` 并配 `--llm-parallel-windows`（并发上限默认取当前预设的 `parallel_windows`，否则为 `1`）并发跑窗口提速，代价是放弃窗间上下文衔接 |
| `--llm-fast` | `auto` | 短素材合并为单窗快速处理；传 `off` 强制按常规窗口切分 |
| `--llm-output-scale` | `1.0` | 调整对每窗输出长度的预估；模型频繁触及输出上限截断时调大它以切小窗口 |
| `--chat-condense` | `auto` | 旁轨弹幕浓缩策略（`auto` / `decisions` / `llm` / `literal`），见 [旁轨锁定、告警恢复与弹幕浓缩细节](knowledge-and-sidetracks.md#旁轨锁定告警恢复与弹幕浓缩细节) |
| `--max-retries-per-window` | `3` | 单窗格式校验失败的会话内修复次数（`[llm] max_retries_per_window`；校对与知识更新回答同样适用） |
| `--max-replacements-per-window` | `2` | 格式修复用尽后另起新会话重跑该窗的次数（`[llm] max_replacements_per_window`） |
| `--no-resume` | 关 | 尚未生成成品时忽略已提交窗口缓存，强制重跑 LLM 纠错阶段（已有成品仍直接复用） |
| `--postprocess-profile` | `0` | 成品后处理档位：`0` 全套；`1` 仅时长；`2` 仅标点；`3` 仅繁转简；`4` 仅修重叠；`-1` 原样输出 |
| `--extra-info-file` | 无 | 从文件读取较长的背景设定（等同 `--extra-info`） |
| `--task-summary` | 无 | 传给 `--knowledge update` 的任务说明（例如指示调整风格条目的字幕长度档位） |
| `--style-mode` | `read` | 本次对风格条目的读写方式（`read` / `update` / `none`，对应 `[llm] style_mode`） |
| `--filler-tier` | `标准` | 整行只有语气词、附和的字幕留多少（`保留` / `标准` / `精简`，对应 `[llm] filler_tier`，压过风格的 `[语气词]`）；只管翻译任务，`efficiency` 档始终按 `保留`，中文只纠错不受影响；任务开工时锁定，见 [风格条目规则](knowledge-and-sidetracks.md#风格条目的优先级自动选择与写回条件) |
| `--knowledge-root` | 共用目录 | 本次临时读写另一个知识库目录 |
| `--task-artifact-dir` / `--task-id` | 自动派生 | 分别覆盖 LLM 过程记录目录（`.llm-artifacts/`）与任务稳定 ID（批量时须写在 manifest 行内） |
| `[llm] api_timeout_overhead_seconds` / `api_timeout_floor_tokens_per_second` / `api_soft_timeout_fraction`（`config.toml`） | `180` / `25` / `0.5` | API 硬超时与静默软超时备份请求参数；慢模型频繁断开时调小第二项，思考久易误发备份时调大第三项 |
| `[llm] local_agent_keep_episodes` / `local_agent_exit_on_accept`（`config.toml`） | `false` / `auto` | 本机 Agent 排查保留全部现场 / 交稿后提前结束进程，见 [本机 Agent 后端高级配置与工具边界](agent-and-runtime.md#本机-agent-后端高级配置与工具边界) |

## 分块上限覆盖与窗口失败边界

- **`config.toml` 的 `[chunking]`**：支持 `max_window_subtitle_tokens`（纠错单窗字幕 token 上限）与 `research_transcript_max_tokens`（准备任务分块 token 上限），用于覆盖模型规划上限，写 `0` 表示关闭该上限（窗口随模型输出上限变大，可能让纠错变粗）。
- **重试与对半拆窗**：`--max-retries-per-window` 与 `--max-replacements-per-window` 针对**输出格式校验失败**；若单窗仍过长或无法完成回答，FineSub 会把该窗**对半拆分后重试（最多拆一次，不可配置）**，拆后仍失败就停止任务并指明窗口，避免无限空耗配额；带 `--accept-flawed` 则留下能用的行继续（见 [重试用尽之后](rerun-and-batch.md#重试用尽之后)）。
