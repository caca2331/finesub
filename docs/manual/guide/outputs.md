# 运行产物与阶段控制

跑完一次任务，输出目录里会有一堆文件。这页只讲清楚四件事：**成品在哪、每个文件能不能删、`--stage` 怎么选、怎么用 `-annotated.csv` 高效抽查。**

## 产物放在哪

- **安装版单个输入**：`<大文件目录>\tasks\<名字>-<时间>-<后缀>\`（默认在 `%LOCALAPPDATA%\FineSub\tasks\`，搬盘后随已登记的大文件目录走，跑完会在终端末尾打印；注意输入路径须写在选项参数之前才自动归档进 `tasks/`，否则落当前目录 `out/`）。
- **批量运行 / 源码运行**：当前目录下的 `out/<名字>/`。
- **显式指定了 `-o` / `--output <SRT 文件路径>`**：例如 `-o D:\字幕\试跑\input.srt`，成品与该任务的全部产物写入该文件所在目录。

## 任务目录里每个文件是干什么的

以输入名 `input` 为例，按用途分成三组：

### 1. 你直接用的字幕与核对表

| 文件 | 说明 | 建议做法 |
| --- | --- | --- |
| `input.srt` | **最终成品**（已纠错、翻译、后处理） | 直接挂播放器看，或压制进视频（FineSub 不负责压制） |
| `input-raw.srt` | 未经纠错的识别原文 | 留着和成品对照，确认模型改了什么 |
| `input-corrected.srt` | 纠错后的原文（未翻译） | 想知道「听错的到底是什么词」时看它 |
| `input-annotated.csv` | 逐行置信度、说话人与改动说明 | **人工抽查认准它**（用法见下文） |
| `input-translated.srt` | 翻译完、还没做后处理（繁转简/标点整理）的中文 | 一般不用管；只改后处理规则时留着它可免重跑 LLM |

### 2. 续跑与复用靠它们（不要随便删）

| 文件 | 说明 | 为什么别随便删 |
| --- | --- | --- |
| `input-vocal.ogg` | 分离出的人声轨 | 重跑识别或稳定化阶段时可直接跳过最耗时的人声分离 |
| `input-cloud/` | 云端转写原始回答缓存 | 续跑、切换线路或切回该后端时直接复用，不重复花钱；删了只能重花额度重转 |
| `input-vad.json` / `-vad-energy.npz` / `-aligned.json` / `-stable.json` | 语音检测、识别与稳定化中间数据 | 断点续跑靠存在性跳过；重做稳定化也需要 `-vad*` |
| `input-diar.json` / `-diar-rows.json` | 说话人时间线与逐行标签 | 重跑未必得到一模一样的分轨结果，保留可保证续跑一致 |
| `input-speaker-judge.json` | LLM 说话人裁判结果 | 重做纠错时留着它可复用裁判结论，不重复花额度 |
| `input-joint-voices.json` | 一体转写开裁判时的声纹相似度缓存 | 裁判合并同人分轨的依据，删掉重算可能造成边界漂移 |
| `input-side-tracks.json` / `-chat-condensed.json` | 旁轨与弹幕浓缩结果 | 删掉后续跑会丢失旁轨或重花额度重新浓缩 |
| `input.llm-artifacts/` | LLM 窗口记录与汇总报告 | 断点续跑的核心；`task-report.md` 适合人读，`resolved-switches.json` 记着最终生效的开关（预设像没生效时先查它） |

### 3. 辅助参考与可随时清理的文件

| 文件 | 说明 |
| --- | --- |
| `input-pass2-*` | 开启成品校对（`--llm-proofread`）时，校对前的中间版本（三个 pass 与一步纠错都会生成），方便对比校对改了什么，可删 |
| `input-diar-evidence.npz` | 说话人分离的声学证据缓存，跑完后可删（但之后若重建 `-diar-rows.json`，没它就没有置信标、也不拆行；要重算需连 `-diar.json` 一起删） |
| `input-speakers/` | 加了 `--speaker-tracks` 时按说话人导出的**识别原文**分轨；重新导出只清掉匹配的 `<名字>-speakers-*.srt` 与 `<名字>-speakers.ass`，自己的校对副本请避开这个前缀 |
| `input-moss-diar.json` | 仅 `moss-diarization-aligner` 产出的排查记录，可删 |
| `input-metadata.json` | 各阶段耗时与并发数，排查「慢在哪一步」时看它 |

## `--stage`：指定停在哪一步

流水线按顺序执行六个阶段。**不写 `--stage` 时默认停在 `raw-srt`**——`--asr` 为 `local` 或 `moss-local` 时跑到这里不调任何 API、不花额度（云端后端与 `moss-diarization-aligner` 在转写阶段就会调云端 API，已有缓存或 `--asr-transcript` 时不调）：

| `--stage` 取值 | 停在这一步会得到什么 |
| --- | --- |
| `vocal` | 只做人声分离，得到 `-vocal.ogg`（明确要人声轨时，一体转写任务也照样在本机跑人声分离） |
| `aligned` | 做到语音检测 + 语音识别对齐 |
| `stable` | 做到稳定化与分句 |
| `raw-srt` | **默认**。导出未经纠错的原文字幕 `-raw.srt` |
| `translated-srt` | 完成 LLM 纠错翻译，产出 `-translated.srt` / `-corrected.srt` / `-annotated.csv` |
| `final-srt` | **完整成品**。在 `translated-srt` 基础上完成繁转简、重叠修复、最短停留与标点整理，产出 `input.srt` |

## 用 `-annotated.csv` 抽查低置信行

SRT 放不下置信度和修改理由，所以 FineSub 额外输出一份竖线（`|`）分隔的 `-annotated.csv`：

```text
# type|position|duration|gap|corrected|translation|conf|char_count|spk|note
sub|1|2.9|1.2|このところよく出入りしてたから目立たないだろ|最近经常出入这里，所以不会引人注意吧|high|17.5||
sub|8|1.6|0.6|二人可愛いよねー|两个人好可爱啊|high|7|s1|「トゥガリン」按听感修正为「二人」
sub|21|1.2|0.6|あのお目付役が|那个负责监视的人？|median|8.5|s1+s2|「お目つき役」修正为「お目付役」
```

| 列名 | 含义 |
| --- | --- |
| `type` | 行类型：普通字幕为 `sub`；开启旁轨后识别出的背景作品台词为 `media` |
| `position` | 对应原文字幕的哪几句（`3,4` 表示两句合并成了一条） |
| `duration` / `gap` | 本行时长与距离上一行的停顿（秒） |
| `corrected` | 纠错后的原文，和 `-raw.srt` 对照就能看出修掉了什么误听 |
| `translation` | 翻译后的中文（中文只纠错素材里这一列是润色版） |
| `conf` | 模型自评置信度：`high` / `median` / `low` |
| `char_count` | 译文加权字数（西文与标点按半字算） |
| `spk` | 说话人轨号与标记，读法见 [说话人分离](diarization.md#读懂-spk-列) |
| `note` | 改了什么以及原因（未改动的行留空） |

**推荐抽查姿势**：在 Excel 里**新建空白工作簿 → 数据 → 从文本/CSV**，选中 `-annotated.csv`，文件原始格式选 **UTF-8**、分隔符选**自定义 `|`** 后加载（不要直接双击 `.csv`，Excel 默认按逗号分列且容易乱码）；WPS 表格打开时同样选 UTF-8 与 `|` 分隔。导入后直接筛选 `conf` 为 `median` 或 `low` 的行，顺着 `note` 核对一遍就能快速抓住大多数疑点。

> `conf` 是大模型对自己的自评，`high` 不代表绝对零错误，重要成片仍建议通读一遍。中文只纠错的纯垫词行或旁轨隐藏的 `media` 行会导致 CSV 与成品 `.srt` 行号错开，对齐方法与片尾尾部提示见 [导出边界与行号对齐注意](../reference/rerun-and-batch.md#导出边界与行号对齐注意)。

## 自己改字幕与精修回喂

- **一定要复制一份副本再改**：不要直接改任务目录里的原件，否则以后删产物重跑时改动会被覆盖。
- **改 `-raw.srt` 不会影响后续纠错**：LLM 阶段读的是 `-stable.json`，不是 `-raw.srt`。想让模型记住某个专名，写进 `--extra-info` 或 [知识库](knowledge.md)。
- **改好的副本可以回喂知识库**：跑 `finesub knowledge-update <任务目录>\<名字>.srt --refined-srt <改好的副本> --execute --apply`，FineSub 会自动学习这次你改了哪些误听和译名，以后自动用上。

## 想重跑某一步，该删什么

FineSub **只按文件存不存在决定是否跳过阶段**，改参数直接重跑不会重算已完成步骤。三个最常见场景：

- **只重做后处理（繁转简、标点、停留时间）**：只删成品 `input.srt`，留着 `-translated.srt`（不花额度）。
- **只重做 LLM 纠错翻译**：删 LLM 产物与 `.llm-artifacts/`（保留 `-vocal.ogg` 与识别产物，完整文件清单见下方链接的完整重跑清理表）。
- **重做语音识别或分句**：删 `-vad.json`、`-vad-energy.npz`、`-aligned.json` 及之后全部（留着 `-vocal.ogg` 与 `<名字>-cloud/`）。

> 完整的上下游清理表、重做说话人裁判的边界（含一体转写合拆行）以及「保留原结果另试一组参数」的做法，见 [重跑与产物清理规则](../reference/rerun-and-batch.md#重跑与产物清理规则)。

## 跑完想腾空间

| 之后还要做什么 | 留着 | 可以删 |
| --- | --- | --- |
| 只要字幕 | 成品 `<名字>.srt`（想对照原文再留 `-raw.srt`） | 其余全部 |
| 还要回喂精修字幕（`knowledge-update`） | 成品 `.srt`、`-stable.json`、`-annotated.csv`、`<名字>.llm-artifacts/`（留在原位置） | `-vocal.ogg`、`-vad*`、`-aligned.json`、`-pass2-*` |
| 还要续跑或调参重跑 | 全部（尤其是付费转写缓存 `<名字>-cloud/`） | `-pass2-*`、`-diar-evidence.npz`、`-moss-diar.json` |

> 如果想看任务目录和底层产物格式的完整工程契约，可参考开发者文档 [README_DEV.md](../../../README_DEV.md)。
