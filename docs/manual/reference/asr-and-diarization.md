# 转写后端与说话人分离细节

本页汇总云端/一体转写的限速、补漏转、强制对齐、`moss-diarization-aligner` 与导入 JSON 格式，以及说话人分离的续跑矩阵、三个 pass、一步纠错兼认人与手工标名。选型表、Key 申请与防扣费提醒见 [转写后端选择](../guide/asr-backends.md)；说话人快速上手与 `spk` 列速查见 [说话人分离](../guide/diarization.md)。

## 云端转写限速、402 与缓存规则

- **MAI2 限速与换线路**：
  - 遇 429 限速自动重试最多 3 次（按服务端 `Retry-After` 等，最长 5 分钟；未给则依次等 30 / 60 / 120 秒）。
  - 重试仍失败或 402 额度用尽时：主转写请求停下，已转好的部分保留在 `<名字>-cloud/` 缓存里，续跑不重花；若是补漏转重问被拒则只打 `Warning:`、字幕照常产出。
  - 不等下月改走 OpenRouter 或 Azure 时，在 `.env` 用 `#` 注释掉 `FINESUB_KEY_VERCEL_STT` 重跑即可，已转好的窗口照样复用。
- **阿里云 Qwen-Audio 3.1（`qwen-asr`）**：仅支持**北京地域**（新加坡等国际地域 Key 不可用），最多配 3 把；某把被拒时打 `Warning:` 并顺延用池中下一把。
- **ElevenLabs Scribe v3（`scribe`）**：API Key 权限勾选 **Speech to Text** 与 **User: Read**（不开也能用，只是上传前查不了余额，用完被拒一次再换下一把），最多配 3 把；前面 Key 剩余不足 5 分钟自动冻结到额度刷新时间（可用 `finesub quota` 查看或解冻）；**池里最后一把 Key 当作付费 Key**，余额预估不足也会直接上传。
- **MOSS Pro（`moss-pro`）**：免费额度用完默认从实际启用池里**最后一把 Key** 扣余额（`[pools] moss_pro` 点名时按点名顺序取最后一把；未点名取 `.env` 前 3 把里的最后一把）。关闭自动扣费写 `[asr] moss_pro_paid = false`。收到 HTTP 402 时：最后一把付费 Key 充值后当天重跑即可继续；前面的免费 Key 会记成当天用完，需等北京时间零点后重跑。
- **Gemini Transcribe 1（`gemini-transcribe`）**：复用 `GEMINI_FREE`，次数与 LLM 纠错分开算；补漏转走 Transcribe Live 1（不占每日请求数）。免费档**每个 Google Cloud 项目每天 300 次**（540 秒一窗，约 9.4 次 / 音频小时，按项目共用，同一项目建多把 Key 不翻倍，默认最多用前 2 把），太平洋时间零点刷新（北京时间夏令时 15:00、冬令时 16:00）。**默认不用付费 Key**：`[asr] gemini_transcribe_paid = true` 时，`GEMINI_FREE` 的 Key 当天都用完后接着用 `GEMINI_PAID` 池里的 Key（按池里的顺序，同样一把用到撞日上限才换），按 Google 的付费价计费（Google 的页面没写绑了结算的项目是否先有一份免费额度，请按每次请求都计费预估）；开始用付费 Key 时打一行 `Warning:`。走 Transcribe Live 的补漏转仍只用 `GEMINI_FREE`：只配了 `GEMINI_PAID` 时主转写照常，Live 补漏转会失败、打 `Warning:` 并保留原文；`--asr-repair quota` 的重问用的是主转写那一路，照付费开关接着用 `GEMINI_PAID`。Gemini 按项目区分免费与付费（项目绑了结算，它的 Key 就是付费 Key），所以不像 MOSS Pro 那样让免费池里的最后一把超出部分付费；绑了结算的项目的 Key 也别放进 `GEMINI_FREE`，否则即使没开付费开关也可能产生费用。付费 Key 回 HTTP 402（项目的预付额度用完）时，这次运行不再用它，不记成当天用完，充值后当天重跑即可。拿到回答后本机还会做几处不花请求数的修补（`--asr-repair off` 也照做）：去掉单次回答里写了两遍的段、去掉混进正文的 `spk:` 标记、把挤成一瞬的句子挪回后面空出的时间、按话轮重定每字时间、按声纹合并各窗同人轨。
- **本地 MOSS（`moss-local`）长音频与重跑**：超过 10 分钟按约 10 分钟一段识别，段间说话人偏碎，建议配 `quality` 档说话人裁判合并。本地 MOSS 不写云端缓存，删 `-aligned.json` 即重新解码；`--asr-repair` 对它不生效。

## 一体转写的说话人与重叠字幕

- **始终自带说话人标签**：所有一体转写（`--asr` 非 `local`）直接产出转写模型自己的说话人标签——不管 `--diarize` 是 `off` 还是 `acoustics` 结果都一样，没有声学层的逐行置信标，也不做声学的行内换人拆行（`moss-diarization-aligner` 有自己的拆法并另给裁判带声纹置信标，见下文）。
- **长素材分窗与同人合并**：
  - 长音频分窗转写时各窗各自编号；不开 LLM 说话人裁判时，同一个人会拆在多条带 `w1:` 前缀的轨上。
  - MOSS 两家、Qwen 与 `gemini-transcribe` 会先用约 26 MB 声纹模型（首次用时下载）在本地合并极相似的轨，补转回来的极短片段因声纹不足记为 `unknown`；MAI2 / Scribe 不在本地合并。
  - 开启 `judge-text` / `judge-audio` 裁判后，可跨窗合并同人分轨并归并 `unknown`。
- **两个人同时说话**：`moss-local`、`moss-pro`、`gemini-transcribe` 保留不同说话人重叠显示的时间轴（同一个人的行之间仍不重叠）；`mai2` 与 `scribe` 产出先后顺序的时间线。
- **被插话切开的句子（`--asr-overlap-cue` / `--no-asr-overlap-cue`，`[asr] overlap_cue`，默认开）**：同一个人的一句话被别人短短插一句切成两行时，合成一条字幕，插话单独一条、与它同时显示；合出的一条最多 28 字（随 `--split-length-scale` 缩放），前一段已以句号、问号收尾的不接。因此 `mai2` 与 `scribe` 的字幕也可能有同时显示的两条（在 MAI2、Scribe、35t 的行上验证过）。

## 补漏转、强制对齐与换后端续跑

### 换后端与续跑

- **任务记住用过的后端**：续跑时以 `-aligned.json` / `-stable.json` 记录的后端为准，忽略本次传入的不同 `--asr`。
- **云端缓存优先复用**：已转好的窗口保留在 `<名字>-cloud/`，重跑不重花钱；**只有换了另一段源音频**，对应缓存才会作废并告警重问。
- **换后端重转**：保留 `<名字>-cloud/`，只删 `-aligned.json`、`-stable.json` 及下游产物即可（完整清单见 [重跑与产物清理规则](rerun-and-batch.md#完整重跑清理表)）。

### 补漏转与去复读（`--asr-repair` / `[asr] repair`，默认 `on`）

- **做什么与额外费用**：自动补转云端漏掉的片段、裁掉失控复读；`scribe` 还会重转时间挤坏或粘成一词的长段（粘词重转失败时保留本地拆分但说话人不可信）。`mai2` 约多花 6% 费用，`qwen-asr` 约多花 3%。
- **`gemini-transcribe` 档位差异**：`on` 走 Transcribe Live 重听（**不占每天的请求数**）；传 `quota` 允许耗每日请求数重问漏段、复读或无说话人窗（每源最多 4 次）。
- **`mai2` 补回打成星号的词**：经 Vercel 转写时，被微软当成脏话的字会变成星号。有星号才把它们前后的音频（每段最长 3 分钟）经 Vercel 发给 Fish Audio（`fish-audio/transcribe-2-pro`，2026-12 标价 0）补字；只有前后文与字数都对得上才填，其余留星号并打一行 `Warning:`。Vercel 限每分钟 5 次，星号多的素材会多等一两分钟。回答缓存在 `<名字>-cloud/mai2-masks/`，续跑不重发。
- **`off` 关闭范围与例外**：`off` 关闭补漏转与补星号，但不适用于 `moss-pro` / `moss-local`。`gemini-transcribe` 的本地修补不花请求数，`off` 也照做。另外，Qwen 开说话人识别时服务端不看语种提示，混语素材偶尔出现误译段，本机会靠相邻窗重叠检测并单独付费重转——**即使设了 `--asr-repair off` 也会执行**（素材头尾几分钟及短于约 5 分钟的单窗素材没有重叠可比）。
- **失败后的续跑**：某处补转失败只打 `Warning:` 并照常交付字幕，普通续跑不再补；额度恢复后想补跑，保留 `<名字>-cloud/`，删掉 `-aligned.json` 及下游重跑。

### 本地强制对齐（`--asr-aligner` / `[asr] aligner`，默认 `auto`）

- **作用与适用范围**：给 `moss-pro` / `moss-local` / `qwen-asr` 的超长段对轴；`gemini-transcribe` 是每个话轮都重定每字时间（含挤成一瞬的句子与 Live 补回的字）。`auto` 覆盖 11 种语言（中/粤/英/日/韩/法/德/意/葡/俄/西），需要 `[asr]` 里的 `transformers`（仅装 `[cloud]` 时静默跳过，改用 Silero 定时）。
- **显卡与 CPU 差异**：
  - 有 CUDA 显卡时在卡上跑，且 MOSS / Qwen 会再借 Whisper（约 1.6 GB）精修存疑切点（`auto` 下传 `--language en` 不载 Whisper，`on` 不限语种且英语也修）。
  - Mac 上用它的 GPU，不跑 Whisper。
  - 无可用 GPU、Intel 卡或 `--device cpu` 时在 CPU 上跑，不跑 Whisper。
  - 每音频小时多花的时间：MOSS / Qwen 长段在 CPU 上约 3 分钟；`gemini-transcribe` 要对齐全部话轮，有卡约 1.5–2 分钟，CPU 上约 7 分钟（46 分钟一集在 CPU 上多花 5.3 分钟，含加载对齐模型）。
- **下载、降级与重跑**：首次使用自动下载约 1.8 GB 对齐模型，下载或加载失败会打 `Warning:` 并退回 Silero 定时；设为 `off`、或 `auto` 下语言不在上述 11 种里时直接用 Silero。重新对齐须删 `-aligned.json` 及下游重跑。

## 进阶组合：`moss-diarization-aligner` 与 `--asr-transcript`

用于「文字用云端一家，说话人交给本地 MOSS 判」或导入已有转写 JSON 补说话人：

```powershell
finesub input.mp4 --asr moss-diarization-aligner --asr-rows gemini-transcribe --language ja
```

- **显卡与来源顺序**：显卡要求与 `moss-local` 相同（RTX 30 系及以上且显存 ≥ 8 GB，或内存 ≥ 16 GB 的 Apple Silicon Mac；无 CPU 回退），开工前即校验（不合格不会先调云端 API 才报错）。文字来源按顺序取：`--asr-transcript` → 当前任务目录已有的该家云端缓存 → 调用 `--asr-rows`（`mai2` / `scribe` / `gemini-transcribe`，对应 `[asr] rows`）API。
- **`--asr-overlap-cue` / `--no-asr-overlap-cue`**（`[asr] overlap_cue`，默认开）：与别的一体转写相同，在换过说话人之后合。
- **拆开两个人粘成的一行**：云端把两人话写进同一行时，MOSS 在换人处听出另一人就拆成两行，后一行给那个人（无开关，`-raw.srt` 可见；拆开两半各至少 4 字；对齐略耗时；仅日语验证）。
- **插话行的说话人**：云端与 MOSS 对短插话归属意见不一时按两条固定规则改正（无开关，仅日语验证）：云端读「甲 乙 甲」、MOSS 把中间插话归给甲时，插话改 MOSS 次选；云端读「甲 甲 乙」、MOSS 把中间一行归给乙时，改回甲。
- **给说话人裁判的声纹置信标**：开裁判时，1 秒以上、声音明显更像另一人的行会向裁判标出并提示像谁，由裁判结合台词决定改不改（无开关；只给裁判看，不进字幕与 `spk` 列；只在一个裁判模型上验证过收益）。
- **配 `gemini-transcribe`**：本地修补照做，说话人由本地 MOSS 定，不按声纹合并各窗的轨。
- **选型提示**（日语小样本实测）：配 `scribe` 与其自带说话人大致持平；MAI-Transcribe-2.5 升级后自身说话人已足够好，通常不值得再套一层本地 MOSS。

### 导入已有转写（`--asr-transcript`）

每个源一份（批量写在 manifest 行 `asr_transcript`），原地只读、不复制也不修改，接以下两种输入：

- **之前任务的 `<名字>-cloud/` 目录**：同一段音频用对应后端转过的缓存目录。源音频不匹配或缺少某窗回答时直接报错停下，**不会**偷偷发起在线请求。
- **单份 JSON 文件**：对应 `--asr-rows` 后端的 API 原始返回（MAI2 / Gemini 长音频多窗结果请传上面的目录，不要手拼文件）。Gemini 回答读入后照做本地修补，不做补漏转。自备工具转写可按 Scribe 形状写并配 `--asr-rows scribe`（**必须带词级时间戳**，纯段级 SRT 接不进来）：

```json
{"words": [{"text": "はい", "start": 0.5, "end": 1.1}]}
```

## 说话人分离续跑矩阵与标名规则

### 编号、名字来源与置信标边界

- **编号与名字**：编号在写 `spk` 列与分轨时现编：裁判改判后行上出现的轨在前，其中小轨（当主说话人的行不到 20 秒且不到全片 5%）排在其余之后，各按出场先后；只在 `<` 右边出现的声学轨排最后。`-diar.json`、`-diar-rows.json` 与 `-speaker-judge.json` 里记的是内部编号，两者对不上；重跑裁判后同一人的编号也可能变。名字只接在裁判整份只认作一人的轨上（不同窗口被认成两人则只留编号；在三份一体转写素材、真值候选人物偏乐观条件下，整份逐窗判带名轨无错、带名行约 97% 对，单窗不接力时错名轨占 2.5%–13.8%，错的多是混了人的轨，仍建议抽查）。
- **字幕文件与 `spk` 列的差别**（agent 读产物时注意）：`.ass` 与 `--speaker-tracks` 分轨会把小轨变灰，并默认把没有名字的小轨并进 `其他1`、`其他2`……（样式名或文件名；ASS 里这些行的 Name 栏是原轨号），颜色同名同色、一分钟后回收；这些只是给人看的视觉整理，`--no-small-track-lanes` 关掉并组。`-annotated.csv` 的 `spk` 列始终是一条条轨，`其他N` 不是轨号；判断或改写说话人以 `spk` 列为准。
- **置信标边界与 Excel 筛选**：逐行置信标只在日语上拟合过，且原文去标点 ≤ 4 字的行不打 `?`（中文 4 字短句不拿低标）；无记号不代表零错误（相近声音被并轨时声学仍显得有把握）。Excel 查找/筛选 `?`、`*`、`~` 须写 `~?`、`~*`、`~~`。
- **手工在 `-diar-rows.json` 标真人名字**：目前没有整轨改名命令，可在 `-diar-rows.json` 里逐行给 `speaker.labels` 添加 `{"role": "streamer", "conf": "high", "src": "human", "name": "Aki"}`（`role` 取 `streamer/guest/other/unknown`，`conf` 取 `high/median/low`）。改完带 `--speaker-tracks` 重跑会立刻更新分轨文件，但**已生成的 `-annotated.csv` 不会随之改写**——最省的做法是带 `--diarize acoustics` 先跑到 `--stage raw-srt`，标名后再跑 `final-srt`。

### 续跑以什么为准

| 情况 | 续跑行为 | 想改怎么做 |
| --- | --- | --- |
| 续跑不写 `--diarize` | 沿用 `correction-mode.json` 记下的档位（例外：默认开裁判之前就已进入 LLM 阶段的任务按 `off` 处理） | 显式写出目标档位 |
| 显式换 `--diarize` 档 | 按新档跑，但**已判完的裁判窗照旧沿用**；纠错中途改档增减标签会重做已纠错窗 | 整份重判（如 `judge-text` 换 `judge-audio`）先删 `-speaker-judge.json`；一体转写任务已出成品时还要看 [完整重跑清理表「只重做说话人裁判」](rerun-and-batch.md#完整重跑清理表) |
| 写 `--diarize off`，但留有 `-diar-rows.json` / `-speaker-judge.json` | LLM 阶段照样读已有标签 | 连这两份一起删 |
| 改 `--diarize-split` | 沿用写 `-diar-rows.json` 时定下的版本（当时已有 `-raw.srt` 或纠错产物则按不拆记） | 删 `-diar-rows.json`、`-raw.srt` 和 LLM 产物（含 `.llm-artifacts/`）重跑；若已删 `-diar-evidence.npz`，重写后也不拆且无置信标 |
| 换 `--diarize-max-speakers` | 沿用已有 `-diar.json` | 按 [完整重跑清理表](rerun-and-batch.md#完整重跑清理表) 删 `-diar.json` 及下游 |
| 想改走三个 pass / 校对开关 | 沿用开工时记下的走法 | 最少删成品 `.srt`、`-translated.srt` 与 `.llm-artifacts/`（完整清单见 [完整重跑清理表「只重做 LLM 纠错翻译」](rerun-and-batch.md#完整重跑清理表)；改到或改出一步纠错兼认人时连旧 `-speaker-judge.json` 一起删；未出成品时也可只加 `--no-resume`；只删 `correction-mode.json` 不行） |
| 一体转写任务 | 读转写模型自带标签，忽略旧声学 `-diar.json` | — |

## 三个 pass 与一步纠错兼认人

### 三个 pass

开启 LLM 说话人裁判（`judge-text` / `judge-audio`）后，具体走法如下：

| 设置 | 实际走法 |
| --- | --- |
| 不开裁判（`off` / `acoustics`） | 普通一步纠错 |
| `quality` 档（自动开裁判），或一体转写（`--asr` 非 `local`）开裁判 | **三步走（三个 pass）** |
| `intermediate` 档本机识别 + 手动传 `--diarize judge-text` / `judge-audio` | **一步纠错兼认人**（自定义路由无兼认人 prompt 时退回三步走） |
| `efficiency` 档 + 裁判 | 不支持，显式开启直接报错 |

#### 三步走流程

1. **Pass 1 · 说话人裁判与定形状**：通读窗口，修正声学层挂错的说话人标签，决定合并与丢行（被丢掉的填充词/幻听行见 `.llm-artifacts/task-report.md` 的 Speaker Judge 一节）。选 `judge-audio` 时还能在换人处把一行拆成两行（CSV 行号加 `b`，如 `12b`）或补上漏掉的半句/整句（行号加 `i`，如 `12i`）。一体转写任务的这一步还会合并被插话隔开的同人两行（合进去的那行不再单独出现），或把自动合成的重叠字幕拆回（后几段行号加 `b`、`b2`…）；这两种改动 `-raw.srt` 看不到，纠错、`-annotated.csv` 与分轨导出都看得到。
2. **Pass 2 · 按人纠错与翻译**：带着确切的分轨与合并边界做纠错翻译。
3. **Pass 3 · 成品校对**：对译文通读润色，改措辞；同一个人紧接着说的两条如果断在词组中间等奇怪的地方，会尽量并成一条，太长并不下就在两条之间挪几个词。其余分行和时间轴不动（校对前版本保留在 `-pass2-*` 供对比）。

- **一体转写任务（`--asr` 非 `local`）**：`off` 与 `acoustics` 效果相同（见 [一体转写的说话人与重叠字幕](#一体转写的说话人与重叠字幕)）；开裁判后一律走三个 pass（即使 `intermediate` 档也走三个 pass）。裁判会结合声纹相似度把跨窗拆碎的同人轨合并，并在窗口间传递一张人物表——该表仅在按顺序判（`--llm-continuity serial`，默认）时往下传，并行跑窗口时无法跨窗接力。
- **`-speaker-judge.json` 字段说明**：`results` 只列挪过与判断不了（`abstain`）的行（`status` 非 `success` 的窗保留原轨，所以没出现 `<` 不代表裁判一定同意）；`names` 是裁判猜的人名，不写进 `spk` 列。

### 一步纠错兼认人

在 `intermediate` 档手动传 `--diarize judge-text` 或 `judge-audio`（本机识别且 prompt 支持）时，不单独跑裁判，由纠错窗口在同一次调用里顺带认人并写入 `-speaker-judge.json`（没有 `judge-audio` 的拆行/补句能力）：

- **听不听音频跟 `--llm-media` 走**：默认 `audio` 会边听音频边认人（除 GPT-6.3 Astra 外不一定比纯文本更准，会提示一行）；若想纠错听音频而认人走纯文本，改用 `--llm-difficulty quality --diarize judge-text`。
- **已有旧裁判文件会拒跑**：若目录里已有三个 pass 或单独裁判留下的 `-speaker-judge.json`，开工前会报错不覆盖——删掉它，或改用 `--llm-difficulty quality` 复用它。
- **重判需重做纠错**：不能只删 `-speaker-judge.json` 单独补判，须连纠错一起重做（最少删成品 `.srt`、`-translated.srt`、`.llm-artifacts/` 与旧 `-speaker-judge.json`，完整清单见 [完整重跑清理表「只重做 LLM 纠错翻译」](rerun-and-batch.md#完整重跑清理表)；未出成品时也可只加 `--no-resume`）。
