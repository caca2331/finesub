# Changelog

## [Unreleased]

## [0.10.0] - 2026-12-25

这一版的大头：联网搜索不填 Key 也能用，没搜成时任务会停下，不再悄悄继续；PyTorch 升到 2.14.1；没有能用的显卡时在开工前停下，不再自动改用 CPU；Apple Silicon Mac 上人声分离、说话人分离与本地 MOSS 都能用 GPU；安装版的 yt-dlp 自动保持最新。升级后第一次运行会重装一次运行环境。

### 升级前请注意

- **没有能用的显卡时，人声分离与本地识别不再自动改用 CPU**：没有显卡、驱动太旧或显卡太老时，要跑这两步的任务在开工前（URL 是下载之前）停下，说明原因。改用[云端转写](docs/manual/guide/asr-backends.md)，或加 `--device cpu`（`--gpu-tier cpu` 也行）照旧用 CPU 跑，约慢 10 倍。显卡能用、只有识别上不了卡的（Intel 卡，或 CTranslate2 装错了版本）照跑，开工前提示识别约为音频时长的 1–2 倍。Mac 上没装 MLX 或用不了 Metal 时同样停下。只跑云端转写的任务不受影响。
- **PyTorch 升到 2.14.1**：安装版第一次运行时会重装一次运行环境（PyTorch 约 2 GB），显卡驱动要求不变（580 以上）；N 卡的人声分离加速包也会重新编译一次，同一份素材的识别文字可能有少量差异，多人同时说话的录音更多一些。从源码安装的重跑一遍[安装步骤](docs/manual/guide/source-install.md)；其中 Linux + AMD 的 PyTorch 下载源改为 `rocm7.2`，Windows 上的 AMD 与 Intel 显卡版本不变。
- **联网搜索默认会问更多家公司，并且先用免 Key 的额度**：搜索词（可能带字幕里的人名、作品名）会从你的 IP 直接发给 Exa，它答不上时依次发给 Parallel、Nimble、Tavily，填没填 Key 都一样。填了 Exa Key 的，也先用免 Key 的快速搜索（约 1 秒，不带摘要；抽 15 条查询比过，没看出比原来的深度搜索差），额度用完才用你的 Key。不想用某一家，在 `config.toml` 的 `[providers]` 写 `<名字> = false`（`exa`、`parallel`、`nimble`、`tavily`）；全不联网用 `--llm-retrieval none`。
- **联网搜索没搜成时，任务会停下**：以前断网或搜索额度用完时不声不响地继续，字幕里的专名可能不准，还会写进知识库。现在只要有一条没搜成就停下并说明原因，已经做完的部分留着，原命令再跑一次就接着搜。没人守着的批量任务想照旧继续，加 `--accept-flawed`：缺了搜索结果的部分不写进知识库。搜了但没搜到东西不算，不会停。只管本地搜索（默认），不管模型自带的。见 [有搜索没搜成时](docs/manual/guide/env.md#有搜索没搜成时)。

### 新增功能

- **联网搜索不填 Key 也能用**：Exa、Tavily 和新接入的 Parallel、Nimble 都先用各自的免 Key 额度，用完再用你填的 Key，填了的 Key 因此更耐用；读 `--extra-info` 里给的网页也一样（Exa、Tavily）。Parallel 与 Nimble 也可以填 Key（`PARALLEL_KEYS`、`NIMBLE_KEYS`）。知识库的定名核对以前要有搜索 Key 才跑，现在没有也会跑。见 [联网搜索：不填 Key 也能用](docs/manual/guide/env.md#联网搜索不填-key-也能用)。
- **Gemma 4 联网搜索快了很多**：换成更快的 26B 模型，一次只搜一条、只列要点，一条通常 5–10 秒（以前常要一两分钟）；Google 那边过载时也会尽快放弃，不再拖住整个任务。搜索顺序现在是 Exa → Parallel → Nimble → Tavily → Gemma 4。
- **Apple Silicon Mac 也能跑本地 MOSS（实验支持）**：`--asr moss-local` 与 `--asr moss-diarization-aligner` 现在用 Mac 的 GPU 解码（内存 ≥ 16 GB），不经过慢的人声分离。权重与规则同 N 卡；长段的对齐不借 Whisper 精修。只在 48 GB 的 M5 Pro 上跑过，欢迎反馈。见 [本地 MOSS 要求](docs/manual/guide/asr-backends.md#本地-moss--asr-moss-local要求)。
- **Apple Silicon Mac 上的人声分离、说话人分离、强制对齐与 Qwen 校验也用 GPU（实验支持）**：以前这些都在 CPU 上，光人声分离就比音频本身还长。M5 Pro 上 20 分钟的素材用默认的 `--asr local` 从头跑到带说话人的字幕约 2 分半，其中分离 1 分半。除分离外，结果与 CPU 上跑的相同；分离换了写法，人声轨与 CPU 上的差别很小（两份素材的整段信噪比 67 与 70 dB），识别出的字可能有少量出入。想照旧用 CPU 加 `--device cpu`。

### 问题修复

- **下载 B 站、YouTube 链接的 yt-dlp 自动保持最新**（安装版）：以前版本随 FineSub 发布锁定，网站一改就下载报 403，要等下一版。现在给链接的任务每天最多查一次新版，有就换上；查不到或更新失败时用已装的版本继续。
- **准备任务里模型把「请求」和「交付」写在同一条回复时不再反复失败**（[#29](https://github.com/caca2331/finesub/issues/29)）：以前会报 `<keep_entries>` found 2，重试多少次都一样，本地小模型上容易碰到。
- **搜索服务的 Key 余额用完或失效时，立即换下一把或下一家**：以前 Exa 余额用完（HTTP 402）会先在原地重试 7 次（约 1 分钟）再切到较慢的 Gemma 4，本机 Agent（如 agy）等不到结果就超时。被拒的 Key 现在搁置 1 小时（以前 24 小时），充值或每月额度重置后很快就能用上；只是某条查询被拒（HTTP 403，例如触犯 Exa 的内容政策）时不再连累整把 Key。
- **从源码新装后人声分离启动就报 `No module named 'audioread'`**：依赖 `librosa` 从 1.0 起不再顺带装它，现在由 FineSub 自己装上。已经装好的环境重跑一次 `pip install -e ".[asr]"` 即可；安装版不受影响。
- **从源码新装的环境，语音检测模型（Silero）固定为 6.2.1**：以前没锁版本，新装会拿到 6.3，它在电话录音上漏掉的话更多，一体转写的切段与行时间也跟着变。安装版一直是 6.2.1。
- **打错一个选项不再先下载几 GB 才报错**：`finesub` 现在在碰数据目录、下载运行环境之前就检查选项名，认不出就报错并提示最接近的一个；只有开关、没给文件或网址的命令也当场指出。新增 `finesub --version`。
- **数据目录里建不出锁文件时给出说明，不再打一整段 Python 报错**：说明是哪个路径（同名文件、目标已经不在的链接、写不进去或磁盘不在）、该怎么处理。
- **装着 CUDA 12 工具包的机器，安装版的人声分离加速包又能用了**：0.8.0 起 PyTorch 换成 CUDA 13 之后，从微软商店装的 Python 会在加载加速包时报 `WinError 126`，分离退回较慢的方式（字幕照常产出）。
- **MOSS Pro 一次最多送 58 分钟音频**（以前 60 分钟）：有用户的每日免费额度有时只有 40 积分（60 分钟），整整 60 分钟的一段可能被拒，这把 Key 当天也就用不了了。58–60 分钟的素材因此会多切一刀。被拒（HTTP 402）时服务端返回的说明现在写进运行日志。

## [0.9.0] - 2026-12-23

这一版的大头：成品旁边默认多一份按说话人上色的 ASS 字幕；翻译任务默认删掉不带信息的整行附和，留多少可调；转写或纠错有一小段怎么重试都不行时，可以带着它继续，或只把那一段换一家转写；新接入 Gemini 4 Helium、能听音频看视频的 GPT-6.3 Astra（经 Codex）与 OpenCode 的免费模型；断在奇怪地方、一闪而过的字幕更少。升级不会重建运行环境。

### 升级前请注意

- **翻译任务默认少留整行的语气词、附和**：新的语气词档位默认 `标准`，不带信息的「うん」「へえ」这类整行附和会删掉，尤其是与别人同时说、夹在别人两句话中间的；回答别人问话的应答、带情绪的感叹、口癖与笑点照留。想要以前的行为（附和、应答都留），在 `config.toml` 的 `[llm]` 下写 `filler_tier = "保留"`，或给风格的档案节写 `[语气词] 保留`。`efficiency` 档与中文只纠错不受档位影响，行为不变。升级时还没纠错完的翻译任务，续跑时剩下的部分按新默认，前后会不一致；想保持一致，续跑时加 `--filler-tier 保留`。
- **已有风格里那行出厂的 `[语气词]` 约定会被自动删掉**：从出厂默认风格拷来、一字没改的那一行，第一次打开知识库时删掉（每套风格各新增一个版本，用 `finesub knowledge log` 查版本号、`finesub knowledge revert <版本号>` 撤回），这套风格按档位走；改写过的原样保留，但它与档位冲突的地方以档位为准，用到它的纠错会提示一次；`finesub knowledge migrate-style` 能让 AI 把它改成档位（不带旗标只预览，`--execute` 看改动，`--apply` 写入）。
- **`finesub knowledge adopt-base-style` 改名为 `migrate-style`**：旧名字不再可用。它把一套风格还没做的迁移依次做完，现在有补进出厂默认风格、语气词改成档位两项，选项不变。
- **说话人轨号改为先编主要的轨、再编小轨**（各按出场先后）：`-annotated.csv` 的 `spk` 列与 `--speaker-tracks` 的分轨文件里，`s1`、`s2`……就是主要的说话人；没有名字的小轨默认并成 `<名字>-speakers-其他1.srt` 等几份。按轨号或文件名读这些产物的脚本要跟着改。已经跑完的任务 `-annotated.csv` 里是旧编号，只带 `--speaker-tracks` 重导分轨会按新编号命名、对不上；要一致就连纠错一起重跑。
- **`--asr mai2` 经 Vercel 转写时，可能把一小段音频另发给 Fish Audio**：只在转写里有被打成星号的词时发，用来补回那些词，见下面「优化与改进」；不想发的用 `--asr-repair off`（补漏转也一起关掉）。
- **弹幕浓缩的 Decisions 接口换用 Gemini Decision 2**：出厂模型 `gemini-free-decision-1` / `gemini-paid-decision-1` 改名为 `gemini-free-decision-2` / `gemini-paid-decision-2`，调用 Google 新发布的第二代（价格、免费额度与第一代相同，输入 token 约少一成）。在 `config.toml` 的自定义预设、模型组或 `--llm-model` 里写了旧名的，改成新名；用旧名开工、弹幕还没浓缩完的任务续跑时会停下报错，删掉任务目录里的 `-chat-condensed.json` 再续跑即可。挑弹幕的门槛按第二代重新校准，留下的量平均仍约每分钟 150 字，但各场直播之间差得比以前大（弹幕帮得上忙的场留得多，反之少）；挑得准不准不比第一代差。

### 新增功能

- **默认多写一份按说话人上色的 ASS 字幕**：`-raw.srt` 与成品 `.srt` 旁边各有一份同名 `.ass`，字幕与时间相同，白字、描边用说话人的颜色，同一个名字的几条轨同色。说话不到 20 秒且不到全片 5% 的小轨是灰色；其中没有名字的默认几条并成一组「其他1」「其他2」……样式，在 Aegisub 之类的编辑器里可以整组选中、拖到正确的人那里（`--no-small-track-lanes` 关掉）。这些只在字幕文件里，`-annotated.csv` 的 `spk` 列仍是一条条轨；`--speaker-tracks` 的分轨 ASS 用同一套颜色。不要 ASS 的话加 `--no-ass`，或在 `config.toml` 的 `[postprocess]` 下写 `ass = false`。详见 [ASS 字幕](docs/manual/guide/outputs.md#ass-字幕)。
- **语气词档位**：整行只有语气词、附和的字幕留多少，分 `保留` / `标准` / `精简` 三档，可写在风格档案节（`[语气词] 精简`）、`config.toml` 的 `[llm] filler_tier` 或命令行 `--filler-tier`，命令行优先，其次风格、配置。任务开工时锁定，续跑沿用。详见 [风格条目（--style）：记住一套翻译习惯](docs/manual/guide/knowledge.md#风格条目--style记住一套翻译习惯)。
- **重试用尽也能继续（`--accept-flawed`）**：`moss-pro` / `qwen-asr` 把一小段写成别的语言时（传了 `--language` 才检查），以前整个任务报错停下，重跑也只会读回同样的坏回答。现在长的段先切成两半再问；仍不行才停下，报错写明时间与原文开头；重跑会对那一段真的再问一次，加 `--accept-flawed` 则照收那一段继续（也可以一开始就带上，或在 `config.toml` 写 `[run] accept_flawed = true`）。同一个开关也管 LLM 纠错：某个窗口重试用尽仍不过、或被模型的内容过滤拦死时，能用的行照用，其余的行用识别原文，不再为一窗停下整个任务；准备任务给不出能用的回答时，不带素材背景继续。
- **写错语言的那一段换一家转写（`--asr-fallback`）**：`moss-pro` / `qwen-asr` 重试后仍把一段写成别的语言时，只把这一段发给 `mai2`、`scribe` 或 `gemini-transcribe` 重转，其余的不动、不用整份重来（也可以写 `config.toml` 的 `[asr] fallback`）。见 [重试用尽之后](docs/manual/reference/rerun-and-batch.md#重试用尽之后)。
- **新模型 Gemini 4 Helium**：Google 新出的、与 Gemini 4 Hydrogen 同定位的模型，免费 API（`gemini-free-4-helium`）与 agy（`local-agy-gemini-helium`）都已接上。出厂模型组里凡有 Hydrogen 的地方都加了 Helium：agy 上与免费 API 的纠错里 Helium 在前、Hydrogen 当次选；免费 API 的准备任务与知识更新里 Hydrogen 在前、Helium 当次选，把有限的免费次数先留给更难的纠错。前一个额度用完、限速或出错时先换后一个，再往后走（agy 上两者算同一份额度，用完时一起跳过）。
- **新模型 GPT-6.3 Astra（经 Codex），能听音频、看视频**：`local-codex-gpt-6_3-astra`，带音频或视频的纠错与带音频的说话人裁判都能用；不在出厂预设里，用 `--llm-model` 点名，要先给 FineSub 单独登录 Codex（`finesub agent-codex-login`），没登录时在转写之前（URL 是下载之前）就停下并给出登录命令。`--llm-media video` 时录音整段都听，画面由它自己指定时间从原视频取帧，比整段送画面省。它一次最多听约 23 分钟，更长的窗口会自动分开。用它跑 `--diarize judge-audio` 不再提示「带音频不一定比纯文本好」。
- **可以用 OpenCode 的免费模型跑 LLM 层**：装好 OpenCode（≥ 2.3.2，不用登录），用 `--llm-model local-opencode-muse-ember-1_1-free` 点名即可，仅纯文本。限时免费，官方没给截止日期和限额；出厂模型组不含它，不点名不会用到。详见 [使用 OpenCode 的免费模型](docs/manual/guide/agent.md#5-使用-opencode-的免费模型)。

### 优化与改进

#### 转写

- **`--asr mai2` 经 Vercel 转写时，被打成星号的词会自动补回**：有星号时，把它们前后的一小段音频用同一把 Vercel Key 发给 Fish Audio 再听一遍（2026-12 标价 0），前后文与字数都对得上才填，时间与说话人不变。实测 53 处补回 36 处、没有补错，其余留着星号并提示几处。不想把音频发给 Fish，用 `--asr-repair off` 关掉（补漏转也一起关掉）。已转好的任务要补，保留 `<名字>-cloud/`，删掉 `-aligned.json` 及其下游产物重跑，不会重新转写。

#### 字幕

- **一闪而过的短字幕会按字数停留够时间**：多人对谈里夹在别人话中间的一声「嗯」「对」，以前因为下一句紧接着开始而只显示零点几秒。现在每条字幕加完 0.3 秒停留后，仍短于「每字 0.1 秒、至少 0.6 秒、至多 1.2 秒」的会延长到这个时长。云端一体转写带说话人的任务里，它与别人的那句同时显示（同一个人自己的字幕之间仍不重叠）；本地识别的任务这一步不分人（开了说话人分离也一样），只往下一句之前的空隙里长。下限可在 `config.toml` 的 `[postprocess] min_display_seconds` 调，写 `0` 关闭；只重导成品删成品 `.srt` 即可，见 [调整字幕停留时间](docs/manual/guide/tuning.md#调整字幕停留时间)。
- **短碎片更常并进同一个人的前后句**（`efficiency` 档不变；中文只纠错也跟着变，但没有单独量过效果）：一声应答后紧接着往下说、一句话后面拖的短尾巴，现在都能和同一个人相邻的那句并成一条。判断并完长不长时，一般的长度门槛只算那一句、不算这个碎片；并完的整条仍不能超过绝对上限（标准字幕长度下 36 字 / 7 秒，随风格的 `[字幕长度]` 缩放），模型并超了的由程序退回重拆。连着几行短的怎么分组由模型按说话节奏判。走 [三个 pass](docs/manual/reference/asr-and-diarization.md#三个-pass-与一步纠错兼认人) 的任务（开了说话人裁判的 `quality` 档与一体转写任务）一条一般最多并 4 行（以前 2 行，与一步纠错相同），并多了不退回。
- **三步走的任务里，字幕更少断在奇怪的地方**：同一个人一句话被切成两条、断在词组中间（「……相关角色的／声优老师」）时，成品校对这一步现在会尽量把它们并成一条，太长并不下就在两条之间挪几个词；读得通的一般不动，用量几乎不变。只在走三个 pass 且开着校对时有（`quality` 档翻译任务开了说话人裁判时默认如此），见 [三步走流程](docs/manual/reference/asr-and-diarization.md#三步走流程)。

#### LLM 纠错与本机 Agent

- **能力档 `high` 的模型没思考时不再重问**：要了思考却报没思考的回答，以前一律开新会话再问一次；现在模型目录里 `capability` 是 `high` 的（GPT-6.2 Sol、GPT-6.3 Astra 等）不再重问，其余照旧。自定义模型没写 `capability` 的按 `high` 算，想保留重问就写成 `medium` 或更低。

### 问题修复

- **只用纯文本模型时不再每次弹「组内没有成员支持音频」**：这条告警不看这次听不听音频，用 `--llm-media text` 跑也会连打三条，现已去掉。反过来，绑定的模型接不了这次的 `--llm-media`（默认 `audio`）或 `--llm-retrieval native` 时，以前要等转写跑完才报错，现在转写之前（URL 在下载之前）就停下，并提示该加的开关，例如 `--llm-media text`；LLM 结果已经跑完的任务照常续跑。
- **音视频纠错遇到持续过载时更快切换模型**：Gemini API 的模型与 Key 组合重试耗尽后，后续媒体窗口也遵守 20 分钟冷却，直接尝试下一候选。调试日志单独列出每次重试的等待时间和服务端建议值。感谢 [@mianmufy](https://github.com/mianmufy) 报告（[#27](https://github.com/caca2331/finesub/issues/27)）。
- **带视频的纠错，画面不再比声音早约 2 秒**：送给模型的画面每 4 秒一帧，以前每一帧取的是它所标时刻之后约 2 秒的画面，现在取的就是那一刻的。agy 把长窗切成几段送时，第二段起的画面也不再偏。
- **`--asr mai2` 经 OpenRouter 转约 82 分钟以上的素材不再报 `HTTP 413`**：OpenRouter 单次请求的大小有上限，现在经它按 50 分钟一窗切（Vercel 与 Azure 仍是 119 分钟）。换线路时已转好的窗照样复用。失败过的任务直接重跑即可。
- **`--asr mai2` 经 OpenRouter 与 Azure 转写时，不再把字打成星号**：微软默认过滤脏话，正常的词也会误伤，例如人名「ピエロ」变成`ピ**`，现已关掉，真正的脏话也会原样出现。Vercel 不支持关闭，经它转写的由另一个模型补（见「优化与改进」）。已转好的任务照用旧结果，要重转先删任务目录里的 `<名字>-cloud/` 与 `-aligned.json` 及其下游产物。
- **一体转写里被打成星号的词不再当成标点**：以前整句都是脏话时，这句没有自己的字幕，只在上一行末尾多出几个星号；夹在句中的，行尾会早收约 0.1 秒，英文里还会和前一个词粘在一起。现在它们和普通的词一样占自己的时间。
- **本地识别不再因为一段没有词级时间就整份不分句**：识别结果中只要有一段没有词级时间、起止又重合，以前整份的分句都会被跳过，长段原样进字幕；现在这种段也照常分句。
- **跑到 LLM 阶段的任务，`-raw.srt` 不再被纠错阶段改写**：以前它会用另一套渲染重写一遍，`--word` 的逐词原文变回逐句、`--empty-cues` 保留的空条与行内换人拆开的行都丢了。
- **重跑时被换掉的成品字幕留一份副本**：续跑把没跑完的校对一轮补完、或补跑说话人裁判让 `.ass` 重出时，被换掉的 `.srt` / `.ass` 与新写的不同（例如你手改过），旧的留成同目录下带时间的副本（`input.20261218-153012.srt`），终端提示存在哪里。以前补跑裁判会直接删掉成品 `.ass`，手改就丢了。详见 [ASS 字幕](docs/manual/guide/outputs.md#ass-字幕)。
- **预览的说话人裁判 prompt 与真跑一致**：不加 `--execute` 预览时，那份 prompt 以前没有按风格的 `[字幕长度]` 与语气词档位渲染（总按 `标准` 长度、附和全留）；真跑一直是对的。

## [0.8.0] - 2026-12-16

这一版的大头：显卡运行环境迁到 CUDA 13（NVIDIA 驱动须 580 或更新）；`--asr gemini-transcribe` 换成 Gemini Transcribe 1，免费额度大很多；新增云端转写后端阿里云 Qwen-Audio 3.1；`quality` 档翻译可以喂背景作品字幕与直播弹幕（旁轨）；一体转写的说话人裁判会合并被插话切开的同一个人的话；默认开启匿名用量数据（可一键关闭）；Apple Silicon 的源码安装多了实验性的 MLX 本地识别。

### 升级前请注意

- **NVIDIA 显卡驱动须升级至 580 或更新（切换至 CUDA 13.0）**：驱动停留在 570–579 的机器会退回 CPU，升级驱动即可（Volta 架构如 V100 / TITAN V 不再支持 GPU 识别，消费级显卡不受影响）。安装版升级后会自动重建一次运行环境，首次运行时分离器编译加速包也会重编一次（约 1–2 分钟）；源码安装请按 [从源码安装](docs/manual/guide/source-install.md) 从 `cu130` 索引重装 PyTorch 三件套，并替换为带 `cu130` 的补丁版 CTranslate2。
- **默认开启匿名用量数据**：升级后每次运行会记下一份去敏的用量统计，下次运行时在后台发送（不含字幕与转写文本、文件名、路径、网址和 key）。不想发送的，升级后先运行 `finesub telemetry off`（源码运行用 `python -m finesub.telemetry off`），或设环境变量 `FINESUB_NO_TELEMETRY=1`；收什么、怎么查看见下面「新增功能」的第一条。
- **`--asr gemini-35t` 改名为 `--asr gemini-transcribe`（短名 `gemini` 不变），底下的模型换成 Gemini Transcribe 1**：`config.toml` 的 `[asr] backend` / `rows` 或没跑完的 `--resume-batch` 队列里写着 `gemini-35t` 的，会报未知后端，改成新名字即可。用旧模型转过的任务目录不再续跑，开工就报错：删掉 `-aligned.json`、`-stable.json` 及其下游产物重跑（会重新调用新模型、花当天的请求数；旧的云端缓存不再读）。
- **说话人轨的名字改了**：`-annotated.csv` 的 `spk` 列与 `--speaker-tracks` 的分轨文件、ASS 样式改为每份产物从 `s1` 起按出场先后编号（分轨文件由 `<名字>-speakers-speaker4.srt` 改为 `<名字>-speakers-s1.srt`）；一体转写任务开了说话人裁判时，裁判认出是谁的轨写成 `s1-名字`。按旧文件名或旧编号读这些产物的脚本要跟着改，`-diar.json` 等内部文件里的编号不变、与新编号对不上。详见 [说话人分离](docs/manual/guide/diarization.md#读懂-spk-列)。
- **`finesub knowledge-update` 写入知识库需显式加 `--apply`**：现在与其他知识库维护命令统一为三步流（不加参数预览 → `--execute` 出建议不写库 → `--execute --apply` 才写入），移除了旧参数 `--no-apply`。主命令的 `--knowledge update` 不受影响。
- **Antigravity（agy）最低版本要求 1.5.20**：请先运行 `agy update`；旧版本留下的侧栏项目可用 `finesub agent-clean --all-domains` 清理。
- **研究用的说话人分离后端 `diarizen` 与 `sortformer` 已删除**：`--diarize-backend` 只剩默认的 `nemotron3`、不再出现在帮助与手册里，写另外两个会报错；用它们生成过的 `-diar.json` 照常续用。
- **Apple Silicon 的源码安装，本地识别默认改走 MLX**：只认默认的 `large-v3-turbo` 或 MLX 格式的模型，`--model large-v3` 这类 CTranslate2 模型会在开工前报错；要继续用它们，加 `--device cpu`（走补丁版 CTranslate2 CPU）。见下面「Apple Silicon 本地识别（实验）」。
- **`-diar.json` 不再记每条轨的试听片段（`hints.samples`）**：生产流程里没有环节读它；已有文件里的这一项会被忽略。
- **日语微调模型 `TransWithAI/whisper-ja-1.5B-ct2` 不再登记在模型清单里**：仍可用 `--model` 指定，但和 `large-v3` 等其他非默认模型一样由 faster-whisper 直接下载，不走镜像加速与校验。

### 新增功能

- **匿名用量数据（默认开启，可一键关闭）**：每次运行后记录所用模型、开关、各步耗时、token 用量、字幕长短分布与失败类别等数字和名称，下次运行时在后台发送，用来改进项目与校准用量估算；不收字幕与转写文本、文件名、路径、网址和 key。`finesub telemetry show` 查看待发内容，`finesub telemetry off`、`config.toml` 的 `[telemetry] enabled = false` 或环境变量 `FINESUB_NO_TELEMETRY=1` / `DO_NOT_TRACK=1` 关闭。详见 [匿名用量数据](docs/manual/guide/telemetry.md)。
- **背景媒体字幕与直播弹幕（旁轨）**：在 `quality` 档翻译任务中，可通过 `--side-track` 喂入同步观看的作品字幕（含 AOR 消声对齐后的字幕）与直播弹幕，辅助区分背景作品台词、核准专名与理解观众梗，并支持按风格隐藏背景作品台词。用 `finesub side-tracks add` 把字幕或弹幕文件打包成旁轨文件，再用 `--side-track` 交给任务；录音里听得到作品声音的轨（`audio` 为 `present` / `partial`）要配说话人裁判（`--diarize judge-text` / `judge-audio`，`quality` 档默认就开），写了 `--diarize off` 或 `acoustics` 时开工前报错。弹幕会在开工前自动去刷屏并按分钟浓缩（方式用 `--chat-condense` 选，默认 `auto`），模型表同步新增三种 Decisions 接口。详见 [背景媒体与直播弹幕](docs/manual/guide/side-tracks.md)。
- **新增云端转写后端：阿里云 Qwen-Audio 3.1（`--asr qwen-asr` / `qwen`）**：在 `.env` 配阿里云百炼（北京地域）的 `QWEN_ASR` 即可使用，按 2026-11 单价估算约 0.11 元/音频小时，在日语对照样本上行时间准确度处于第一梯队；支持长音频切窗、自动补漏转与混语误译段自动重转。详见 [转写后端选择](docs/manual/guide/asr-backends.md)。
- **一体转写支持补回漏掉的歌**：云端转写与本地 MOSS 遇到 10 秒以上空档时，会启用轻量唱歌检测模型（首次下载约 2.4 MB）识别歌声并尝试单独补转，`scribe` 也同步接入了空档补转；会带来少量额外转写耗时与费用，不需要补歌可加 `--song-rescue off` 关闭。详见 [命令行选项与配置全表](docs/manual/reference/cli-options.md#识别侧常用选项) 与 [docs/joint-asr.md](docs/joint-asr.md#退化的修补)。
- **Gemini 转写可在免费额度用完后改用付费 Key（默认关）**：`config.toml` 写 `[asr] gemini_transcribe_paid = true` 后，`--asr gemini-transcribe` 在 `GEMINI_FREE` 当天用完时接着用 `GEMINI_PAID` 的 Key 转写，开始计费时打一行提示；付费 Key 的预付额度用完（HTTP 402）时停用这把、充值后当天重跑即可。只配了 `GEMINI_PAID` 时打开它也能转写。详见 [转写后端选择](docs/manual/guide/asr-backends.md#gemini-transcribe-1gemini-transcribe)。
- **安装版拉取游戏专名列表自动安装日语读音库**：运行 `finesub knowledge glossary fetch <游戏>` 后会自动安装 `kb-phonetic` 附加包（下载约 105 MB，独立存放不受环境重建影响），让安装版日语纠错也能按读音匹配易错专名；未联网装不上时名单照常可用，联网后重跑原命令即可补装。详见 [知识库与翻译风格](docs/manual/guide/knowledge.md#游戏专名列表)。
- **安装版新增知识库只读报告命令**：支持直接运行 `finesub knowledge report`（`--subject` / `--rev` / `--min-exposures`），离线查看词条命中与风格遵守统计。

### 优化与改进

#### 转写

- **`--asr gemini-transcribe` 换成 Gemini Transcribe 1，额度大很多**：免费档每个 Google Cloud 项目每天 300 次请求（约 32 音频小时，以前每把 Key 25 次、约 2.7 小时）；在对照素材上字准略好、说话人分得更清，专名认出率中 / 日 / 英 68% / 46% / 71%。本机还会不花额度地修几处：去掉模型偶尔写了两遍的一段与混进正文的 `spk:`、把被挤成一瞬的句子挪回原位、按话轮重定每个字的时间（`--asr-aligner`，默认开，有卡每音频小时约多 2 分钟，无卡约 7 分钟，第一次用时下载约 1.8 GB 对齐模型）、按声纹把各窗里同一个人的轨并起来（第一次用时下载约 26 MB 声纹模型）；`--asr-repair off` 也照做。详见 [转写后端与说话人分离细节](docs/manual/reference/asr-and-diarization.md#云端转写限速402-与缓存规则)。
- **批处理里 `--asr gemini-transcribe` 的强制对齐与人声分离、本机 Whisper、说话人分离轮流使用显卡**：Gemini 每份都对齐全部话轮，混合批里与这些步骤同时占卡会成为常态，显存紧张的卡上可能让整个进程中止；现在它等其他显卡步骤下卡再上，用完即卸。代价是混合批里转写会多等一会儿，且每次对齐多约 2 秒载入模型（一份任务通常只对齐几次）；没有显卡时不受影响。
- **`--asr mai2` 升级至微软 MAI-Transcribe-2.5**：价格不变（限时优惠 0.10 美元/时至 2026-12-31），日语多人节目与游戏配音的说话人区分明显提升，已缓存的 MAI-2 续跑结果继续复用。见 [转写后端选择](docs/manual/guide/asr-backends.md)。
- **一体转写也把被插话切开的句子合成一条字幕**：`--asr mai2`、`scribe` 等一体转写现在与 `moss-diarization-aligner` 一样（`--asr-overlap-cue`，默认开，`--no-asr-overlap-cue` 关掉），同一个人的一句话被别人短短插一句切开时合成一条，插话单独一条、与它同时显示。
- **重叠 cue 合出的字幕最多 28 字**：一体转写把同一个人被插话隔开的几段合成一条字幕时，合出来的加权字数上限从分句的 36 收到 28（照样跟着 `--split-length-scale`），更长的保持拆开，免得一条字幕太长不好跟、到 LLM 阶段又难拆。日语电话上合出的字幕约少三成。
- **`moss-diarization-aligner` 拆开两个人粘成的一行**：云端那家把两个人的话写进同一行时，本地 MOSS 在换人处听出另一个人就拆成两行，后一行给那个人（`-raw.srt` 就看得到，没有开关）。日语多人节目上，读者判为两人粘连的行拆对约六成，单人行被误拆每小时约 3 行。对齐那一步会慢一些。
- **`moss-diarization-aligner` 的插话行更常归对人**：云端那家读「甲 乙 甲」、本地 MOSS 把中间的短插话也归给甲时，插话改成 MOSS 的次选；云端读「甲 甲 乙」、MOSS 把中间一行归给乙时，改回甲。日语多人节目上，这两类行里读者认得出是谁的，改前对 77 行、改后对 519 行（共 694 行）。
- **MOSS 与 Qwen 的 Silero 定时段尾不再早收 0.1 秒**：按 Silero 定时且语音一直说到段尾的片段（不含强制对齐超长段）保留原段尾。

#### 说话人裁判

- **一体转写任务的说话人裁判会合并被插话隔开的同一个人的两行**：开了说话人裁判、走三个 pass 的一体转写任务（`quality` 档默认如此），第一步裁判在改正说话人时，还会把被别人一句插话隔开的同一个人的前后两行合成一条（从前一行开始显示到后一行结束，插话照旧单独显示），并可把转写时按重叠规则自动合成一条的字幕在接缝处拆回、重新判右半条是谁说的。只影响纠错及之后的产物，`-raw.srt` 不变。升级前已判过的裁判窗续跑时照旧沿用、不做这一步（会提示一次），已出成品后再补判的窗也不做；少数原先合拆过的窗要重判时，会提示成品与重建的分轨可能对不上，要一致就删成品 `.srt` 与 `-translated.srt` 再重跑（手动删 `-speaker-judge.json` 重判时同理，见 [完整重跑清理表](docs/manual/reference/rerun-and-batch.md#完整重跑清理表)）。详见 [转写后端与说话人分离细节](docs/manual/reference/asr-and-diarization.md#三个-pass)。
- **说话人裁判不再预设转写模型更常把一个人拆到几条轨**：云端转写与本地 MOSS 任务的裁判 prompt 改为并列几种常见的说话人错误（一个人拆到几条轨、几个人并进一条轨、个别行挂错），由裁判按凭据自己判断是哪一种；原来的前提对 `moss-diarization-aligner` 这类多把两个人并成一条轨的后端不成立。已判过、行没变的窗口续跑照常复用。
- **`--asr moss-diarization-aligner` 的说话人裁判新增声纹置信标**：1 秒以上、声音明显更像同一段里另一个人的字幕行，会向裁判标出并提示更像谁，裁判结合台词决定改不改；在测试素材上，这些行约七成原本挂错，带标后裁判改对的明显变多（目前只在一个裁判模型上验证过）。只对开了说话人裁判的 `--asr moss-diarization-aligner` 任务生效，不用设置；已判的窗口续跑照旧复用，已转完的任务要删掉 `-aligned.json` 及下游重跑才有标。见 [转写后端与说话人分离细节](docs/manual/reference/asr-and-diarization.md#进阶组合moss-diarization-aligner-与---asr-transcript)。
- **理顺云端说话人裁判的声音相似度说明**：对只分「高」一档相似度的转写后端（MOSS 两家、`moss-diarization-aligner`、`scribe`），裁判提示不再提不存在的「中」档，几处说法与实际的连轨、并轨判法对齐。已判的窗口续跑照旧复用。
- **云端任务的说话人裁判规则更精简**：认人规则的提示文字缩短约四分之一，「名字只认当面被叫到的那几行」放到最前；读数与原规则持平，续跑的旧任务照常复用已判的单元。

#### LLM 纠错与本机 Agent

- **兼容 agy 用户全局 hook 且不再塞满侧栏**：用户自定义了全局 hook 时不再阻断调用（仅提醒一次），并修复了未装系统 Python 时只读边界 hook 失效、导致 agy 1.5.25+ 放行越界读文件的问题；agy 会话也统一归入内置 CLI Project，不再为每个任务注册新项目。感谢 [@Ricori](https://github.com/Ricori) 报告（[#23](https://github.com/caca2331/finesub/issues/23)）。
- **无可用模型时报错直接说明本地 Agent 被跳过的原因**：报错末尾附带 `[agent CLIs refused: ...]`，图形前端也能直接看到真实原因（如 agy hook 校验失败）。感谢 [@Ricori](https://github.com/Ricori) 报告（[#23](https://github.com/caca2331/finesub/issues/23)）。
- **本机 Agent 交互体验提升**：Codex 与 CodeBuddy 未按工具提交答案时改为接着原对话追问（会在客户端目录下留存会话记录，清理见 [用本机 AI 订阅跑](docs/manual/guide/agent.md#排查查额度与清理现场)）；纠错窗口与说话人裁判只错个别行时改为补丁修复，不再整窗重写。
- **联网检索会话自动注入当前日期**：纠错、准备任务、`knowledge verify`、共享审核与中文定名核查等联网会话现在附带本机当天日期，便于判断时效信息；同时关闭 Codex 自带的环境块以提升跨窗缓存命中率。
- **自动适配 OpenAI 官方推理模型**：自定义 `openai_compat` 接入 o 系列 / GPT-5 等模型时，遇到 `max_tokens` 被拒自动切换为 `max_completion_tokens` 重发并记住。
- **Claude Code 与 agy 的 Sonnet 思考档上调一级**：原本用 `medium` 的调用（`quality` 与 `intermediate` 的纠错、说话人裁判等）改用 `high`（此前 `medium` 下多数窗口不触发思考），`efficiency` 由 `low` 改为 `medium`；agy 的 Sonnet 做准备任务与知识更新时同样上调。单窗耗时与输出 token 会明显增加。
- **`--llm-video` 另配视频时保留输入音频**：模型现在听到的是被转写的那份音轨（如消声后的纯净录音），而非原视频自带音轨。

#### 其他

- **批处理与后处理提示更清晰**：URL 批处理只下到音频却开了 `--llm-media video` 时改为下载后立刻报错；识别尾部时间晚于音频末尾而被压短的字幕行现在会打印告警并标出条号。
- **用户手册重排成三级**：「快速上手 / 使用指南 / 参考」，选项表与续跑、清理规则这类细节集中在 [参考](docs/manual/reference/index.md)；旧版本报错里与外部帖子里指向手册旧路径的链接会失效，请从 [手册首页](docs/manual/index.md) 重新找。手册与示例也发布成了可全文搜索的文档站：<https://caca2331.github.io/finesub/>。

### 问题修复

- **识别中途中断后重跑，又能从断点接着转了**：0.7.0 起每次重跑都从头识别，长素材中断一次要重花全部识别时间；现在照旧从上次存下的进度接着转。升级前就中断了的任务接不上旧进度，要再从头转一次。
- **MOSS Pro 补空档的那次调用出错时不再让整个任务失败**：比如额度用完，或日语素材里的英文歌两次都被答成英文；现在放弃这一处空档、打一行告警，其余照常完成。同一处还改了：唱得快的副歌复读不再被当成死循环删掉，只删快过人能说的。
- **两处处理建议改对了**：任务报告遇到 Gemini File 403 时，现在建议直接重跑同一条命令（媒体会重新上传，已完成的窗口照用，不用删产物）；`side-tracks-media-suspect` 告警补上「已出成品时还要删成品 `.srt` 与 `-translated.srt`」，否则续跑不会重判。
- **批量 manifest 行可以写 `"name"` 了**：以前写了会以 `unknown manifest keys` 让整批起不来；现在和单个任务的 `--name` 一样，产物落在 `out/<名字>/`。同一行别和 `"output"` 一起写。
- **新装机下载 FFmpeg 不再因上游换小版本而 404**：0.7.3 把钉着的版本换成 9.1 止血，这一版改为动态获取当前 9.x 构建并校验官方 sha256，上游再换小版本也不受影响；已装过内置 FFmpeg 的机器升级后会重下一次（约 200 MB）并自动清理旧版，其余托管工具换版时也会一并清理旧版。
- **修复 Windows 分离器编译加速因并发冲突被永久禁用**：改为按进程隔离临时解压目录并自动清理残留，且禁用标记 14 天后自动失效重试。
- **修复 `FINESUB_PYPI_INDEX=""` 不一致问题**：设为空值时，安装版运行环境与 `kb-phonetic` 现在也会统一走官方 PyPI 源（设为具体地址时仍只换安装脚本入口，运行环境照旧）。
- **修复 `gemini-transcribe` 补长空档发送过快断连**：改为按 3 倍实时流式发送，并丢弃对齐严重失真的空档插字（受限于模型自身行为，长段漏转仍常只补回开头几句）。
- **修复 Claude `reasoning_extraction` 拒答处理**：遇到该类拒答不再徒劳去掉检索资料重试，而是直接切到组内下一个模型并告警。
- **修复中文只纠错任务误带日语游戏专名表**：中文素材不再注入面向日译中的游戏专名列表。
- **一体转写切行时不再拆开带变音的拉丁词、邮箱与网址**：`café` 这类词、`name@example.com` 与链接保持完整。
- **修复本地 MOSS 运行时多余的 PyTorch `UserWarning`**：复制 Silero 模型时关闭梯度记录，输出更干净。

### Apple Silicon 本地识别（实验）

源码安装在 Apple Silicon 上时，本地识别默认走实验性的 MLX refine 后端，只认默认的 `large-v3-turbo` 或 MLX 格式的模型；
`--device cpu` / `--gpu-tier cpu` 改走补丁版 CTranslate2 CPU。其余 torch 阶段仍在 CPU 上，`--gpu-tier auto` 落 `standard` 档。`--model` 写了 MLX 读不了的模型时在开工前（下载之前）报错。

这一节来自外部贡献者 [@chichengjerry](https://github.com/chichengjerry) 的 [PR #15](https://github.com/caca2331/finesub/pull/15)。感谢！

## [0.7.3] - 2026-12-05

### 修复：安装版首次安装时下载 ffmpeg 失败（404）

自动下载的 ffmpeg 钉的是 BtbN 构建的 9.0 版本线，上游升到 9.1 后把那个文件删了，新装的机器在下载 ffmpeg 那一步报 404、装不完。现在改用 9.1。已经装好的机器升级后，下一次准备运行环境时会重新下载一次 ffmpeg。

## [0.7.2] - 2026-11-25

这一版的大头：新的转写后端 `moss-diarization-aligner`（云端一家的文字与时间，配本机 MOSS 判的说话人）；本地 MOSS 改成 10 分钟一段转，补转、标点、日语断行与对时间一串修正；一体转写的长素材上，同一个人被拆成的几条轨交给说话人裁判并成一条；中文只纠错也读知识库，库里的中文定名有了核查；游戏专名列表加了崩坏：星穹铁道与绝区零；agy 出厂组里的 Gemini 4 Argon 换成 Gemini 4 Neon。

### 升级前要看的

- **托管安装升级到这一版会重建一次运行环境**：`[asr]` 与 `[cloud]` 多了日语切词的 `nagisa`（连带 `dynet38`），运行时的锁变了。第一次用到新功能时还会下载：MOSS 两家的行用的分句模型约 1.1 GB（与 MAI2、35t、Scribe 共用，用过就不再下）；有 GPU 时 MOSS 长段重对切点用的 Whisper 约 1.6 GB（本机转写用的同一个）；没有 GPU 时 `--asr-aligner auto` 在 CPU 上对齐用的对齐模型约 1.8 GB。
- **从源码运行的**：拉下新代码后按原来的装法重装一次依赖（`[asr]`、Windows 上 AMD / Intel 卡的 `[asr-win-rocm]` / `[asr-win-xpu]`，只用云端转写的 `[cloud]`；之后补丁版 CTranslate2 怎么确认见 [`docs/manual/guide/source-install.md`](docs/manual/guide/source-install.md)）；不重装时，MOSS 两家的日语任务到分行那一步会因为缺 `nagisa` 报错（`moss-pro` 那时已经调过 API）。
- **删掉与改名的**：`--asr-speaker-merge` 与 `config.toml` 的 `[asr] speaker_merge` 删了（还写着的只提示一行没人读的键）；target `local-agy-gemini-4-argon` 与额度池 `AGY_ARGON` 删了，写了的改成 `local-agy-gemini-4-neon` 与 `AGY_GEMINI`（target 旧名启动报错；自己 catalog 里的 `AGY_ARGON` 不报错，但会被当成单独一份额度、记账分开）；`model_catalog.toml` 的 `knowledge_csv_tokens` 改名 `knowledge_chunk_tokens`，旧键加载时报错。
- **默认行为变了的**：只出 `raw-srt`、不开说话人裁判的一体转写任务，长素材上同一个人会拆在几条轨上；`--asr moss-local` 长过 10 分钟的源一律分段转；中文只纠错默认读知识库（`--knowledge none` 关掉）；agy 的 Gemini 那份额度用完时，出厂 agy 组里的 Gemini 成员一起停（以前 Argon 单独一份额度，还能接着跑）；Claude Code 跑文字任务时，会在你自己的 Claude Code 会话记录里留下这些对话（见下面「本机 agent 把答案写成正文、没有提交时也能交付」）。
- **产物格式**：窗口记录与说话人裁判、校对 sidecar 里记重答的键 `thinking` 改名 `redo`；一体转写开了裁判的任务多了 `-joint-voices.json`（别删，见下面「一体转写的任务：说话人裁判把同一个人的几条轨并成一条，认人靠一张接力的人物表」），`moss-diarization-aligner` 的任务多了可删的 `<名字>-moss-diar.json`；`-speaker-judge.json` 一体转写任务的窗口多了 `writes` 与 `people`；`rendered/` 与 `knowledge show` 的术语行末尾多了核查进度的注释。
- **游戏专名列表**：0.7.1 取回的原神名单这一版读不了，选中它的任务告警、不用它跑；再 `finesub knowledge glossary fetch` 一次就换成新的。
- **没完成的任务**：一体转写已缓存了回答的，续跑照用原来的回答，不重新调用、不多花额度；说话人裁判按旧版 prompt 判完的窗不重判、也不参与合并；还没做完的中文只纠错任务，剩下的部分会读库；已经产出的字幕里有孤零零的「=」的，见下面「校对之后的字幕不再出现孤零零的「=」」。

### 新后端 `moss-diarization-aligner`：云端一家的文字配本地 MOSS 的说话人

`--asr moss-diarization-aligner --asr-rows mai2|scribe|gemini-35t`：文字、分行与时间用那一家，说话人由本机显卡上的开源 MOSS 判断每一行是谁说的。日语上 MAI2 的行配上它，说话人比 MAI2 自己的好（多人节目上好得多，两人电话上差不多）；对现在 10 分钟一段的 `moss-local` 没有再比。显卡要求与 `moss-local` 相同，开工前就检查，不合格时不会先调云端。行从哪来按顺序：`--asr-transcript` 给的转写文件（之前任务的 `<名字>-cloud/` 目录，或一份那家形状的 JSON；自己转写的按 Scribe 的形状写），任务目录里已有的回答，都没有才调 API。`--asr-overlap-cue`（默认开）把同一个人被插话切开的几行合成一条字幕，插话与它同时显示。哪一档 `--diarize` 都给说话人。多一个可删的记录文件 `<名字>-moss-diar.json`。别的后端显式给了 `--asr-rows` 或 `--asr-transcript` 会报错（`config.toml` 的 `[asr] rows` 不算）。

顺带：`--asr mai2` 的回答都已缓存时，不再要 key、也不再打估价提示；key 与估价提示到第一次真要发请求时才读、才打。

### 一体转写的说话人：分段与补转之间不再按重叠对人，补回的零星几句记成 `unknown`

长素材分段转写时（35t 约每 9 分钟一段，MAI2 每 119 分钟一窗，本地 MOSS 与 `moss-diarization-aligner` 每 10 分钟一段，MOSS Pro 与 Scribe 在素材长过一次调用时），每一段的说话人各自编号，不再按接缝重叠里一起说话的时长对上：量过之后对错的多、省下的少。同一个人的几条轨交给说话人裁判并成一条（见下一条）。MOSS 两家只把声音很像的标签先在本机并掉（门槛从 0.8 提到 0.9，其余交裁判）。**只出 `raw-srt`、不开说话人裁判的任务，长素材上同一个人会拆在几条轨上。**

补转回来的话（MAI2、Scribe 重问，35t 的 Live 与 `quota` 重问，MOSS Pro 与本地 MOSS 补问空档）只按声纹配说话人。补回的那个人总共说话不到约 5 s、声音太少认不准时记成 `unknown`（MOSS 两家以前把这样的人当成新的人，`c1:` 开头），开了说话人裁判时由裁判按台词把认得出的行挪给对的人；说得更多的照旧按声纹并回已有的人。35t 的 Live 补回的多半很短（量过的 178 处里 166 处有声不到 5 s），所以这些字基本都不再配说话人。本地 MOSS 补转时一并重转的前后文里，说话少、声纹认不准的那些，只要是原来那句话，就保留原来的说话人。Scribe 粘成一个词重问回来的人，声音够约 5 s 又配不上已有的人时记成新的人（`c1:` 开头）。

0.7.1 加的 `--asr-speaker-merge`（`config.toml` 的 `[asr] speaker_merge`）删掉了：MAI2 的标签常混着几个人，按声纹合并并错的太多，交给裁判；`config.toml` 里还写着这一项的，运行时提示一行没人读的键，删掉即可。见 [`docs/manual/reference/asr-and-diarization.md`](docs/manual/reference/asr-and-diarization.md)「进阶组合：`moss-diarization-aligner`」。

### 一体转写的任务：说话人裁判把同一个人的几条轨并成一条，认人靠一张接力的人物表

云端转写或本地 MOSS 的任务开了说话人裁判时，转写模型把一个人拆成的几条轨（长素材分段转写的接缝、补转回来的片段常这样），裁判认定是同一个人就在整份里并成一条：`-annotated.csv` 的 `spk` 列与分轨导出只剩一条。裁判这一步会从源音频算一次各条轨的声音相似度（CPU 上，每集几秒），告诉裁判哪些轨声音相近（分档的切点按转写后端各自定）；两条轨同时说过话、或声音差得太远时不并。相似度写在新的 `-joint-voices.json`，别删：换台机器重算时，门槛附近的一对轨可能落到另一边，已经并好的轨就对不上了。没有说话人的话（`unknown`）照旧是一条轨、从不和别的轨并。

认人靠裁判在窗口之间传的一张人物表：起点是候选人物与准备任务给他们写的认人描述，每个窗口凭台词记下哪条轨是谁（被叫到的名字、自我介绍）、哪两条轨是同一个人，交给下一个窗口核对、接着认；表只在窗口按顺序判（`--llm-continuity serial`，默认）时往下传，并行时每个窗口只看到候选人物。转写模型把先后两个人挂在同一条轨上时，裁判可以从换人的那一行起切开，切下的部分在 `spk` 列里是一条新编号的轨。每个窗口记下了什么写在 `-speaker-judge.json` 那个窗口的 `writes` 与 `people` 里。准备任务给每个说话人写的 `note` 也改成了不超过 80 字的认人描述（所有列说话人的任务都是）。

已经开始的任务续跑时，按旧版 prompt 判完的窗不重判、也不参与合并。见 [`docs/manual/reference/asr-and-diarization.md`](docs/manual/reference/asr-and-diarization.md)「三个 pass」。

### 本地 MOSS 补转漏掉的话：上下文更足，片头不再整段错开

`--asr moss-local` 一趟转完后单独补转留下的空档时，补转窗两边各带至少 10 s 已转出的话、停在句子之间，长空档补回来的话错得更少；素材开头的空档从第一句人声起转，片头音乐不再让补回来的那段字幕整段提前几秒；补转窗不再因为和已有的话对不上时间而整段丢掉；补转窗转出的话连同两边的上下文整段收下、替换原来那几句，空档头尾的半句话不再因为和旁边的句子连成一段而丢掉或重复出现。代价是长空档的补转多花一到三成时间。见 [`docs/joint-asr.md`](docs/joint-asr.md)「本地 MOSS 的救援」。

### 本地 MOSS 一律按 10 分钟一段转，补转少丢写对的话

`--asr moss-local` 以前一趟转到显卡放得下的最长（8 GB 卡约 33 分钟），现在长过 10 分钟的源一律切成 10 分钟左右一段，切在说话的停顿上。后面几段的文字更准、中途提前收尾的情况少了，长素材也转得更快；代价是说话人标签更碎一些，留给说话人裁判合并。每段能写的字也放宽了（每秒音频 18 个 token，以前 12 个），几个人抢着说话的密段不再写到一半被截住。补转空档时跳过空档开头说话的补转窗会拉回去重写（补转窗不再因时间对不上而整窗丢掉，见上面「本地 MOSS 补转漏掉的话」）。日语段补逗号的重解也多补上了一些逗号。

### 本地 MOSS 转长音频时后面几段不再整段不写标点

`--asr moss-local` 的源长过 10 分钟、要切成几段时，从第二段起的日语转写以前常有约四分之一整段不写逗号或句号。现在这些段给模型的 prompt 里多了一句「照常加标点」和一小段带标点的日语示例，这种整段不写标点的段基本没有了；第一段、补转与别的语言照旧。

### 本地 MOSS 不再因为输出格式写错而整段丢话

`--asr moss-local` 的模型偶尔把输出的格式写错：段与段之间多写一个空格、一段写到一半就停、补转时没写完就停。以前后面的话会整段丢掉，也不报错，最长的一处丢了 28 分钟。现在这些写法照样读下去，读不了的地方重新解那一段，没写完的接着补；格式正确的输出不变。

### 本地 MOSS 的日语长句补回读点

`--asr moss-local` 在长素材的后半段常把日语长句写成一整串、句中不带「、」，字幕只能按长度断行。现在这样的段会单独重解一次、只把读点补回原文（字不变），断行跟着读点走；每段约多花 1 秒 GPU。

### MOSS 的日语字幕行不再切在词中间

`--asr moss-local` 与 `--asr moss-pro` 的日语，以前偶尔把一个词切成两行（「…出てギミ」/「ックが作用する…」）或把助词切到下一行开头。
现在只在词组（文节）之间换行，词与它后面的助词、复合词、「待って / ください」这类连在一起的部分不再拆开；行的时间不变差。
这一步用 `nagisa` 切词，已加进 `[asr]` 与 `[cloud]` 的依赖。
强制对齐（`--asr-aligner`）给的字时间也更准了：对齐器没把握的地方不再死守 80 ms 的格，大于 1 秒的时间误差少了约两成；
文字多到音频里排不下的长段不再整段退回 Silero 定时。

### MOSS 的行也用上分句模型，各种语言都用

`--asr moss-local` 与 `--asr moss-pro` 的行现在与 MAI2、35t、Scribe 一样，用本地约 1.1 GB 的分句模型帮着判断句子在哪结束（第一次用时下载，CPU 上跑），行更多切在句末：日语过长的行少约 8%，中文、英文的行也会变（中文多在 `moss-pro` 上）。
它要的 `onnx`、`sentencepiece` 也加进了 `[asr]`。
中文（`--language zh`）的行也与另三家一样，在「，。？！；：」后面更容易断开；这在 MOSS 两家上没有单独量过。

### MOSS 的长段：Whisper 修对齐模型没把握的切点，没卡也对齐

`--asr moss-local` 与 `--asr moss-pro` 的长段在有 GPU 时，强制对齐之后再由 Whisper 重新对一遍对齐模型没把握的切点（含行首），三集日语素材上（以 MAI2 的词时间为尺）误差超过半秒的切点少九成以上；估计每音频小时多约 1 分钟、显存峰值约 2.2 GB，第一次用时下载约 1.6 GB 的 Whisper（本机转写用的同一个，用过就不再下）。英语不做这一步（对齐模型在英语上本来就更准），`--asr-aligner on` 时也做。批处理里这一步不与人声分离、本机 Whisper 转写或说话人分离同时用显卡，免得显存不够中止整批。
没有 GPU 时，`--asr-aligner auto`（默认）现在也在 CPU 上对齐 `moss-pro` 的长段与 `gemini-35t` 修补补回的文字（每音频小时多约 3 分钟，第一次用时下载约 1.8 GB 的对齐模型）；以前没卡就由 Silero 分配。只装 `[cloud]` 的不变。不想要就写 `--asr-aligner off`。

### 一体转写的长音频切在说话的停顿上

本地 MOSS、MAI2、35t 把长音频切成几段送给模型时，以前按固定时刻切，常切在一句话中间；从一句话中间开始，本地 MOSS 有时整段都不写标点。现在每一刀都落在说话的停顿上：分段与窗的结尾、下一段的开头、35t 提前收尾后接着转的地方、退化时拆成的两半，以及补漏转和重问的窗口（Scribe 的重转也一样；本地 MOSS 的补转窗例外，两头停在已转出的句子之间，见上面「本地 MOSS 补转漏掉的话」）。挑停顿时离原定位置越远要求越低，模型自己也在那里断句的停顿优先，所以窗的结尾一般只往前挪十几秒（最多 30 秒），重叠里重转的音频比按最长停顿切时少；MOSS Pro 装填的切口也按这个挑，补问空档的两头只往外挪到所在停顿的中点。已经转过、缓存了回答的任务续跑时照用原来的回答，不重新调用、不多花额度。

`--asr scribe` 以前遇到超过 15 小时的源（ElevenLabs 单个文件的上限）直接失败，现在会在停顿处切成几段分别转写再拼起来；15 小时以内的照旧整份送。

### MOSS Pro 的免费额度不用登录控制台领取

以前的手册与报错说 MOSS Pro 每天的免费额度要登录一次 MOSI 控制台才刷新。实际上每天北京时间零点自动到账，不用登录。`--asr moss-pro` 的 key 被拒（HTTP 402）时，报错改成：付费的最后一把是余额用完、充值后重跑；前面的 key 是服务端认为当天的免费额度已用完（多半在别处也用过），等第二天再跑。

### 中文素材只纠错时读知识库

中文素材只纠错的任务以前不碰知识库；现在 `--knowledge read`（默认）下照常读：库里每条术语的中文定名和条目的档案会给到模型，帮着把专名写对，词条里讲译法与口吻的句子不给。没对着中文资料核实过的定名只当作机器的猜测（见下一条）。不做翻译任务那种知识更新（`--refined-srt` 不用，提示一行）；`--knowledge update` 时写库只做下一条的中文定名核查。不想读就写 `--knowledge none`。这之前开始、还没做完的中文任务续跑时，剩下的部分会读库。见 [`docs/manual/guide/chinese.md`](docs/manual/guide/chinese.md)。

### 中文定名的核查

库里术语的中文定名多是从日语素材建库时写下的音译，有的错了。现在没人对着中文资料核实过的定名，纠错（翻译与中文只纠错都是）只当作机器的猜测：能联网搜时，准备阶段与每个纠错窗口要照库写这个名字之前先搜一次（每窗至多多花 3 条搜索），搜到有出处的另一个中文写法（中文只纠错还要读音相近：写的是说出来的话）就照它写；这几条只核这些名字，别的拿不准的名字照常搜，核名的那条顺带搜同一话题里还没有中文写法的一两个专名（同一角色的技能、道具）。原文是外语时搜索带上「中文名」，否则搜索多半只回原文那种语言的页面；翻译的纠错不再从中文名反推原文的拼写。

带 `--knowledge update` 的任务把这些搜索交给写库那一步：它开头先核这次用到的定名，搜到的写法与出处当线索，AI 联网对着中文资料核，也看原文与描述，有错就改库（已经核实过的定名，纠错在搜索里碰到另一个有出处的写法时也送来再核；改的是定名、原文、描述里错的那几列；你自己写过或 `ack` 过的行只列出来、不改；纠错自己推出来、哪里都找不到出处的原文写法不登记成误听，也不拿来当原文那一列或别名的写法）；一次任务用到多少就核多少，分批跑，结果列在任务报告里。查不到的按「以后可能有官方名」与「只出自直播本身」分开，前者隔 30–180 天再核，这期间纠错不再专门去搜它。模型自己联网时搜索出错、什么都没读到的行这次不算查过，下次用到再核。一条定名被两次核查各自印证、隔至少 7 天才算核实；改过的定名从头再核。`rendered/` 与 `knowledge show` 在每条术语行末尾注明核查进度（`<!-- 已核 -->`、`<!-- 未核，印证 1 次 -->` 这类，改文件时留着删掉都不影响）。

`finesub knowledge verify` 的术语行也由这种核查来核，用来补上没被任务用到的行（原来的整行核查只剩没核过的事实句；`--apply` 和 `finesub knowledge-update --execute` 一样，先收进你在 `rendered/` 里改过的内容）。已经跑完的任务加 `--knowledge update` 重跑、或单跑 `finesub knowledge-update --execute`，不核任何名字。模型不能自己联网搜时（例如免费 Gemini），由 FineSub 用你配的搜索服务（Exa、Tavily 等）替它搜；两样都没有时这一步跳过，打一行 `Note:`。精修字幕回喂时留住了的定名也算核过一次。见 [`docs/manual/reference/knowledge-and-sidetracks.md`「`rendered/` 精确行文法」](docs/manual/reference/knowledge-and-sidetracks.md#rendered-精确行文法)。

### 知识更新按随窗口走的全部材料分块；catalog 的 `knowledge_csv_tokens` 改名

知识更新以前只数窗口的 CSV，合计超过 100k token 才分块；现在数这几窗随着走的全部材料（CSV 加反馈与上下文切片），上限 110k，整块放不进模型的输入上限时再切小。按模型设这道上限的 catalog 键从 `knowledge_csv_tokens` 改名 `knowledge_chunk_tokens`：自己的 `model_catalog.toml` 里还写着旧键的，加载时报错并提示新键名，改个名就行。见 [`docs/manual/reference/routing-and-custom-models.md`「常用配置键速查」](docs/manual/reference/routing-and-custom-models.md#常用配置键速查)。

### 三个 pass 的第二步几乎不合并时，整窗重做一次

三个 pass 的第二步（纠错，`quality` 档）偶尔整窗几乎不合并：说话人裁判标了能并的行，回答却几乎一行没并，字幕碎成一串短行。以前只在阶段摘要里提示，现在这样的窗在新会话里整窗重做一次，两份里留并得正常的那份（两份一样差时留原来那份），不报错。判法也改了，看停顿短、合起来也短的那些接缝：本机的记录里能多抓出约两成这类回答，已知正常的回答一次也没误判。
它和「没思考的回答重问一次」共用每窗一次的名额，同时出现也只多问一次。Gemini 3.8 Flash、GPT-6.1 Sol、DeepSeek 在本机的记录里从不触发；GPT-6 Luna 跑三个 pass 时约三分之一的窗会触发，第二步多出约三分之一的调用，重做的那份约一半仍然不并。
窗口记录与说话人裁判、校对 sidecar 里记重答的键从 `thinking` 改名为 `redo`（多记了重做的原因）；阶段摘要的「没思考、重答 N 窗」改成「重答 N 窗」，每窗写明原因。
纠错窗被重问过（没思考、几乎不合并、修复轮）时，带 `--knowledge update` 的任务交给知识更新的反馈以前取自最后一次回答，不一定是写进字幕的那份；现在只取写进字幕的那份。

### 单 pass 纠错被长度门槛退回的行，修复时多一段怎么拆的要求

`intermediate` 走的单 pass 纠错把越过绝对门槛（标准档 7 秒 / 36 字）的合并行退回修复时，修复轮在报错之后多一段拆法要求：挑最自然的断点、在相邻两条之间调整语序让每条单独读得通、省略号只给真没说完的话、很短的源别放太多字、相邻两条不重复。门槛本身不变；中文只纠错不加这段。

### 校对之后的字幕不再出现孤零零的「=」

三个 pass 的第三步（校对，`quality` 档默认开）只改了译文的行，模型有时把纠错文写成「=」，这个「=」会原样进 `-corrected.srt` 与 `-annotated.csv`，之后的知识更新还可能把「原文 → =」当一条听错收进知识库。现在没改的那格写「=」是允许的写法，写回时换回这一行原来的文字；以前答好、续跑时照用的校对回答里的「=」也一并换回；已经产出的字幕里有「=」的，删掉那个任务的 `-translated.srt` 与最终 `.srt` 再用原命令跑一次，成品按存着的回答重写，不再花额度。已经写进知识库的这类听错不会自动删，改法见使用手册 `docs/manual/guide/knowledge.md`「修改与维护知识库的四条路」。

### 游戏专名列表：加了崩坏：星穹铁道与绝区零，原神换成新的一份

`finesub knowledge glossary fetch` 现在取得到原神、崩坏：星穹铁道与绝区零三份名单（`星穹铁道`、`ZZZ` 这样的别名也认）。三份里列出的名字，发布前都按游戏自己的文本表核对过日中英的写法；不常用的名字留在文件里但不用。每窗附的常驻名单也收了读音短、模型多半不认得的老角色（原神的 ドリー、リサ，绝区零的 カリン 等）。0.7.1 取回的原神名单是旧格式，这个版本读不了：选中它的任务会告警、不用它跑，再取一次就换成新的。见 [`docs/manual/guide/knowledge.md`](docs/manual/guide/knowledge.md)「游戏专名列表」。

### agy 的出厂模型组里 Gemini 4 Argon 换成 Gemini 4 Neon

agy 的 Pro 订阅上 Gemini 4 Argon 原来单独一份额度，现在并进了 Gemini 那份，排在 Gemini 4 Hydrogen 后面已经接不住额度用完，它本身也不如 Neon。`local-agy-gemini-4-argon` 与额度池 `AGY_ARGON` 删掉了；`agy-hybrid`、`agy`、`agy-fast` 用的出厂 agy 组里，它的位置换成新加的 `local-agy-gemini-4-neon`（能力档高，收音视频，思考档与 Hydrogen 一样封在 medium，额度记在 `AGY_GEMINI`）：接 Hydrogen 的超时、不可用、限速与其他临时失败；它是故障替补，不是额度替补：agy 用尽额度时的报错不明说，FineSub 分不出它与临时失败，所以 Gemini 那份用完时 Hydrogen 与 Neon 通常各失败一次、再探一次才冻结整份。自己的配置或模型目录里写了 `local-agy-gemini-4-argon` 或 `AGY_ARGON` 的要改掉。

带音频的格子里只有一个成员能听时，启动时不再打「只有 1 个支持音频」的告警；一个能听的都没有时照旧告警。

### 本机 agent 把答案写成正文、没有提交时也能交付

本机 agent（Claude Code、CodeBuddy 等）有时把整份答案写在最后的回复里、没有调用提交工具；以前这次调用会重开一次会话，还不交就失败，这一窗或这一步没有结果。现在先把那段回复按提交时的检查判一次：过了就当作这次的答案，并打一条 `Warning:` 说明答案是从回复里收的。没过时再问它一次，告诉它答案要用提交工具交、附上没过的原因：Claude Code 接着原来那段对话问，它前面读过的材料和推理都还在；别的 agent 另开一次会话，开场带上它上次的回复。为此 Claude Code 跑文字任务时会在它自己的会话记录里留下这些对话（见 [`docs/manual/guide/agent.md`「排查、查额度与清理现场」](docs/manual/guide/agent.md#排查查额度与清理现场)）。

### agy 跑的会话读不到长回复的情形少了

用 agy 跑的工具会话里，FineSub 放不进一次回复的内容（知识库条目、长的搜索结果）写成文件让模型去读；模型抄那个很长的路径时偶尔抄错一段，读取被拒后又拿同一个错路径重试，结果整个会话都没读到那份内容。现在拒绝时会告诉模型这次调用里路径结尾对得上的那个文件的正确路径。

### Codex 自己搜的调用不再被一个列着却用不了的搜索工具带偏

用 Codex 跑、由模型自己联网搜的调用（中文定名的核查、`knowledge verify`），FineSub 给它的「一轮查几样」工具以前固定列着 FineSub 自己的搜索，而这种调用里那两个工具并没有提供；模型去调它们、拿到「没有这个工具」就不搜了，核查因此把名字都判成暂时查不到。现在这个工具只列这次真能用的几样，并写明搜索用 CLI 自带的。

## [0.7.1] - 2026-11-20

这一版的大头：新的云端转写后端 ElevenLabs Scribe（`--asr scribe`），MAI2 可以用 Vercel 每月的免费额度转写；`intermediate` 开说话人裁判时一步纠错兼认人、默认带窗内校对，说话人裁判默认改成纯文本；Intel 显卡（实验级）与 Windows ROCm 的兼容处理（两位外部贡献者）；本机 agent 的调用不再带上你的个人规则文件；讲游戏的录音可以用官方专名列表；以及 #18、#19、#21 三个报告的修复。

### 升级前要看的

- **托管安装升级到这一版不重建运行环境**：运行时的锁一字未变。第一次用到新功能时会下载新模型：MAI2、35t、Scribe 用的分句模型约 1.1 GB，MOSS Pro 与 35t 在有 GPU 时默认用的强制对齐模型约 1.8 GB（见下面「MOSS Pro 与 35t 在有 GPU 时默认用强制对齐」）。
- **要更新的外部 CLI**：agy 要 1.5.7 或更新（更旧的不再支持）；用 Codex 的 Sol 要 Codex CLI 0.169.1 或更新；dsh 0.2.2 起 key 改放环境变量 `DEEPSEEK_API_KEY` 或 `~/.dsh/.env`，并要求 Node ≥ 24.9；CodeBuddy 要 2.178.1 或更新才挡得住你的个人规则文件（更旧的照旧能跑、每次运行提醒一次）。
- **Codex 用 ChatGPT 账号的**：运行一次 `finesub agent-codex-login`，给 FineSub 单独登录；不登录也能跑，只是调用仍带着你的个人规则，每次运行提醒一次。
- **target 改名与删除**：`local-codex-gpt-6_1-sol` 换成 `local-codex-gpt-6_2-sol`；`local-codebuddy-hy3`、`local-codebuddy-glm-5_3-flash`、`local-codebuddy-deepseek-v4-pro` 删了。`config.toml`、`model_catalog.toml`、预设、`--llm-model` 与批处理 manifest 里写了旧名的要改，否则启动报错。
- **选项与配置**：`--device` 只认 `cpu`、`cuda`、`xpu`，带编号的 `cuda:0` 在开跑前报错（批处理 manifest 里有一行这么写，整批都不开跑），选卡改用 `CUDA_VISIBLE_DEVICES` / `ZE_AFFINITY_MASK`；`--asr-aligner` 改成 `auto | on | off`，原来的 `--asr-aligner` / `--no-asr-aligner` 改写 `on` / `off`，`config.toml` 的 `[asr] aligner = true / false` 报错。
- **默认值变了的**：`quality` 没写 `--diarize` 时说话人裁判用 `judge-text`，不再跟着 `--llm-media` 听音频；`intermediate` 加 `--diarize judge-*` 改成一步纠错兼认人、默认多一轮窗内校对；同时配了 OpenRouter 的，加上 Vercel 的 key 之后 MAI2 改走 Vercel。
- **产物格式**：自动检测语言时 `metadata.asr_align.language` 与行的 `lang` 没检测出来写 `null`（以前是字符串 `"None"`）；MAI2 的 `metadata.joint_asr.edge_pad` 从一个数改成 `[行首, 行尾]` 两个数。
- **没完成的任务**：续跑时还没提交的 agy、Codex 与 dsh 调用各重跑一次，已提交的窗口里若有两三行的小错位会重做那一窗；`intermediate` 开说话人裁判的任务目录里已有以前写下的 `-speaker-judge.json` 时开跑前报错。升级前已经跑完知识更新的任务，升级后再执行一次知识更新会把知识再写一遍。此前记下的 Gemini 当天用完、agent 停用与搜索 key 停用不再算数，要再碰上一次才重新停用。

### 新的云端转写后端：ElevenLabs Scribe（`--asr scribe`）

`--asr scribe` 把原始混音交给 ElevenLabs Scribe v3 转写（`.env` 里的 `ELEVENLABS` key，可配最多 3 把、从前往后用、付费的放最后；约 0.20 美元 / 音频小时）。key 开了 User: Read 权限时，本机上传前查余额，剩的不够就换下一把、用完的记到刷新时间，开工前那行说明用哪把 key、免费档还剩多少。日语节目上字准与 MAI2 分不出、专名漏写更少，多人节目上说话人比 MAI2、35t 分得好（不如 MOSS Pro）；电话这类音质差的录音明显不如 MAI2。本机在它给的字上重新分句（与 35t 共用约 1.1 GB 的分句模型）、行首提前 0.17 秒，并修掉它回答里的几处毛病（标点的时间把一个词拉过停顿、「听不清」的括号占位）。它偶尔把一段话的时间挤坏，或把一大段话（见过 16 分钟的）粘成一个词交回来：粘住的一段本机先按它自带的逐字时间拆开分行；`--asr-repair on`（默认）时这两种都只把那一段再转一次，粘住的一段由此拿回说话人，`off` 或重转失败时那一段的说话人全记成同一个人，并打一条告警。见 [`docs/manual/guide/asr-backends.md`](docs/manual/guide/asr-backends.md)。

### MAI2 可以经 Vercel AI Gateway 转写

`--asr mai2` 多了第三条路：`.env` 里配 `FINESUB_KEY_VERCEL_STT`（Vercel AI Gateway 的 key）就走 Vercel，与 OpenRouter、Azure 同价，词级时间与说话人照旧。Vercel 每 30 天送 5 美元免费额度（按 2026 年的优惠价约 50 音频小时），要绑付款方式，而且买过一次 Credits 就不再送。
几条路都配时按 Vercel、OpenRouter、Azure 的顺序用第一条，所以同时配了 OpenRouter 的，加上这把 key 之后改走 Vercel；换路线时已缓存的回答照样读回、不重新计费（窗长见下一条）。
注册与建 key 的步骤见 [`docs/manual/guide/asr-backends.md`「微软 MAI2（推荐走 Vercel 免费额度）」](docs/manual/guide/asr-backends.md#微软-mai2推荐走-vercel-免费额度)。

### MAI2 三条路一窗都是 119 分钟

`--asr mai2` 把长源切窗转写时，Vercel、OpenRouter 与 Azure 一窗都按 119 分钟切（原来 Vercel 与 OpenRouter 30 分钟、Azure 100 分钟）：两小时以内的源一次请求转完，换路线时已缓存的回答都读回。改动之前已有缓存的源照旧按当时的窗长读回，不重新计费。

### MAI2 也用分句模型

`--asr mai2` 现在与 `gemini-35t`、`scribe` 一样，用本地约 1.1 GB 的分句模型帮着判断句子在哪结束（第一次用时下载），行在句中切开的少了。分句模型改走与其他模型相同的下载路线（镜像与校验）；下载或加载失败时打一条 `Warning:`，行照出、只是不带它，不再让转写回来之后报错。已有 `-aligned.json` 的任务续跑不受影响。

### MAI2 可以按声纹合并说话人标签

新选项 `--asr-speaker-merge auto|on|off`（`config.toml` 的 `[asr] speaker_merge`）：`on` 时把 MAI2 里同一个人被拆开的说话人标签按声纹合并，门槛比 MOSS 严。默认 `auto` 不合并。MOSS 两家照旧总是合并。见 [`docs/manual/reference/asr-and-diarization.md`](docs/manual/reference/asr-and-diarization.md)「进阶组合：`moss-diarization-aligner`」。

### 一体转写的中文行不再偏长

`--language zh` 时，`mai2`、`gemini-35t` 与 `scribe` 在逗号、句号这些标点处更容易断行，行明显变短（以前长行常是人工字幕的两倍；现在 `mai2`、`scribe` 接近人工字幕，`gemini-35t` 写的逗号少，约在两者之间）。已有 `-aligned.json` 的任务续跑不受影响，要新的断行就删掉 `-aligned.json` 及下游产物重跑（回答已缓存，不再花额度）。

- MAI2 的 `metadata.joint_asr.edge_pad` 从一个数改成 `[行首, 行尾]` 两个数。

### 本地 MOSS 默认用强制对齐给长段对时间

`--asr-aligner` 从开关改成 `auto | on | off`，默认 `auto`：`--asr moss-local` 的超长段改用本机的强制对齐模型（Qwen3-ForcedAligner）对时间，以前要写 `--asr-aligner`。`moss-pro` 与 `gemini-35t` 照旧默认用 Silero，要对齐写 `--asr-aligner on`。长段里切行处的时间更准；落在长段里的切点约一成换了位置。见 [`docs/manual/reference/asr-and-diarization.md`](docs/manual/reference/asr-and-diarization.md)「补漏转、强制对齐与换后端续跑」。

- 对齐模型的输出改用「有序」解码：每个词至少 80 ms、边界不倒退。以前的解码留下许多零长的词，靠两条规则把整段退回 Silero，而这两条在英语上常把对齐得好的段退了回去；现在不再退回，段内时间在每份量过的材料上持平或更准。
- 对齐模型（约 1.8 GB，第一次用时下载）现在钉版本、按地区走镜像或官方源、下完校验。下不了或加载失败时这一份退回 Silero 定时并打 `Warning:`，任务不再失败。
- 批处理里对齐模型用完就卸载，不再占着显存让后面的本地 MOSS 每趟变短。
- `--asr-aligner` / `--no-asr-aligner` 改写 `--asr-aligner on` / `off`；`config.toml` 的 `[asr] aligner` 改写 `"auto"` / `"on"` / `"off"`，原来的 `true` / `false` 会报错。已有 `-aligned.json` 的任务续跑不受影响。

### MOSS Pro 与 35t 在有 GPU 时默认用强制对齐

`--asr-aligner auto`（默认）以前只给 `moss-local`；现在 `moss-pro` 的超长段与 `gemini-35t` 修补补回的文字在这次运行能用 GPU（不是 `--device cpu` / `--gpu-tier cpu`、有能用的卡、装了 transformers）时也用本机的强制对齐模型定时间：长段里的切点更准，每音频小时多约 20–30 秒，第一次用时下载约 1.8 GB。不想要就写 `--asr-aligner off`。没有 GPU 时要对齐就写 `--asr-aligner on`：对齐这一步用四分之三的 CPU 线程（以前按物理核数，有超线程的 CPU 上只用一半），在量过的一台 8 核 16 线程 CPU 上快约两成、结果不变，每音频小时多约 3 分钟。同一批里同时跑本地 Whisper 时两者会同时占显卡。已有 `-aligned.json` 的任务续跑不受影响。

### 本地 MOSS 快了三到四成

`--asr moss-local` 的语音检测（Silero）改成整段只算一遍、整批计算，说话人声纹改在显卡上算：30 分钟的素材转写一步少 30–45% 的时间（RTX 5070 Ti 上约 1.5–3 分钟），字幕内容、时间与说话人不变。MOSS Pro 的语音检测也一并变快。

### MOSS Pro：先用满免费额度，说话人按声纹合并

- **MOSS Pro 先用满免费额度、尽量不切**：一段放得进某把 key 当天剩下的免费额度时整段放进剩得最少的那把；哪把都放不进时切成几截分到几把 key 上，切得越少越好，切口落在停顿上。原来一次调用要整个放进同一把 key，每把常剩一截用不上。撞了输出上限要续问时，剩下的部分也照这个规则放 key。付费的最后一把只付免费额度装不下的部分；它被拒（402）时改用别的 key 的免费额度接着装。`[asr] moss_pro_paid = false` 时装满免费额度后停下，第二天重跑从缓存接着转。重跑沿用第一次的切法。
- MOSS Pro 转完之后，整份里声音是同一个人的说话人标签按声纹合并（本地 MOSS 原来就这样做）：一次调用里被拆成几个标签的人、长素材分段之间的人、续问补问回来的人都并回去，原来只有续问补问回来的才按声纹对。已有的转写上没有一集变差。
- MOSS Pro 的本地记账不再把时长多算 6%，改成多算 2%（控制台计的与文件时长基本一致，只留抖动的余量）：每把 key 每天能多转几分钟，一条快放不下的调用不会提前换 key。

### `finesub quota`：查看、提前放回因额度被搁置的 key

被搁置的 key 都由 `finesub quota` 列出来，`finesub quota thaw <名字>`（或 `--all`）提前放回，用在充值、换档、额度恢复了或者确认是误判之后：Gemini 某个模型当天用完的 key、停用 2 小时的本机 agent 额度、停用 24 小时的搜索 key、冻结到刷新时间的 ElevenLabs key、35t 与 MOSS Pro 当天记成用完的 key。放回在别的正在运行的 FineSub 里也立即生效（以前 Gemini 与 agent 的停用记在进程里，别处清掉了也会被写回去）。MOSS Pro 当天记下的用量不清。升级后，此前已经记下的 Gemini 当天用完、agent 停用与搜索 key 停用不再算数，要再碰上一次才重新停用。见 [`docs/manual/guide/env.md`](docs/manual/guide/env.md)「额度冷却与手动解冻」。

### 耳语、ASMR 素材提示换后端

默认的本机 Whisper 路线上，人声分离会把耳语当噪声去掉，字幕几乎是空的、却不报错。现在分离器去掉了大段轻声人声时，识别阶段打一行 `Note:`，建议换成直接读原始混音的 `--asr moss-local`（或云端的 `gemini-35t` / `moss-pro`）重跑；字幕照常产出，什么也不改。判定很严：要整份里大部分 30 秒窗都被清空、原始混音本身很轻，再由第二模型（`--qwen-verify`）确认原始混音里有话，普通素材上不多花时间；关掉 `--qwen-verify` 时不判定。见 [`docs/manual/guide/asr-backends.md`](docs/manual/guide/asr-backends.md)「一张表帮你选」。

- 运行日志与终端多了一种 `Note:` 行：没出错、但可能值得换个做法的建议。`--log-level quiet` 不显示它。

### Whisper 句首词吞了前面的东西时，行首不再提前

Whisper 的句首词常把前面没转出来的填充词或短应答吞进自己的时间，字幕行因此提前出现。现在这样的句首词（比同一份素材里同样长短的词长得多）以词尾为锚、按正常词长往回找能量起点，把起点往后挪；只往后挪，一词成句、数字、带连字符的词不动。英语会议录音上早出 300 ms 以上的行首少了约三成，新增的晚出很少。见 `docs/asr-align.md`「句首词过长的回退」。

### Intel 显卡能用了（实验级）

装了 XPU 版 PyTorch 的 Intel Arc 独显与带 Arc 核显的 Core Ultra 现在能跑：人声分离、Silero VAD 辅助与语言重解用的
Qwen 裁判上卡；识别留在 CPU（CTranslate2 没有 Intel GPU 后端，告警会说明原因），`--qwen-verify` 的尾段二次校验随识别
留在 CPU（「CPU-float32 对 GPU-bf16」这一对还没量过，见 `docs/asr-align.md`「待标定」），`--diarize` 与
`--asr-aligner` 的强制对齐也在 CPU 上跑并各自告警。分离器在 Intel 卡上不用编译加速。`--device` 多了 `xpu`，
装法见[仓库安装](docs/manual/guide/source-install.md)「其他平台：Linux、AMD、Intel、macOS」。`[asr-win-xpu]` 与 `[asr]` 同一条 torch 线（2.11.0），
只差 `+xpu` 后缀与去掉 Windows 的 `triton-windows`；用 `[asr]` 装会把 XPU 轮子换成 PyPI 的 CUDA 版，卡就用不上了。
⚠ 这个组合要 **Python 3.12**，因为补丁版 CTranslate2 只有 cp312 的 Windows 轮子（XPU 的 torch 轮子本身另有
cp313/cp314）；`auto` 档位在 Intel 上封顶 `standard`（显式 `--gpu-tier` 不受限）。还没有任何验收记录，等级是实验。

所有平台都受影响的两条：

- **`--device` 只认 `cpu`、`cuda`、`xpu`**（小写）。带编号的写法（`cuda:0`、`xpu:0`）以前能跑，现在在管线开始前
  就报错；批处理启动时 manifest 里只要有一行这么写，整个批次都不开跑。要选卡用 `CUDA_VISIBLE_DEVICES` / `ZE_AFFINITY_MASK`。
- 只有 Intel 卡的机器上写 `--device cuda` 会不发告警地改用 Intel 卡（与 AMD 借用 `cuda` 名的做法一致）。「有卡却没用上」的
  `gpu-unused` 告警只在装了 XPU 版 torch、Intel 卡却用不上时才提 Intel 卡，并说明 XPU 版支持的卡型范围；其他 torch 下
  照旧不提——多数机器都有一块 XPU 用不上的 Intel 核显。

这一节来自外部贡献者 [@QTPC](https://github.com/QTPC) 的 [PR #16](https://github.com/caca2331/finesub/pull/16)。感谢！

### Windows ROCm 兼容处理

人声分离在 Windows ROCm GPU 上改用 Roformer 的普通注意力路径，避开 SDPA 的 HIP 内核错误；
只调整本次加载的模型，CPU、NVIDIA、Intel 与 Linux 保持原有路径。普通注意力可能更慢、占用更多显存。
同时在加载 CTranslate2 前处理 Windows ROCm PyTorch 与 CTranslate2 的双 OpenMP 运行库冲突；显式设置的
`KMP_DUPLICATE_LIB_OK` 仍优先。当前版本尚未在实卡上复验。

这一节来自外部贡献者 [@1204244136](https://github.com/1204244136) 的 [PR #17](https://github.com/caca2331/finesub/pull/17)。感谢！

### `intermediate` 开说话人裁判时只走一步纠错

`--llm-difficulty intermediate` 加 `--diarize judge-text` 或 `judge-audio` 不再走三个 pass：每个纠错窗口在同一次调用里纠错翻译、顺带判每行是谁说的，不另跑裁判，结果照旧写进 `-speaker-judge.json`、`spk` 列与分轨导出，成品出来后不另校对（见[一步纠错兼认人](docs/manual/reference/asr-and-diarization.md#三个-pass)）。量过的样本（纯文本输入）上挂对的行比声学层多、与三个 pass 持平，连同下一条默认开着的窗内校对，花费比 `quality`（含成品后的校对）低约两成（在 Claude Opus 上量的，窗内校对读到前缀缓存时）。认人听不听音频跟 `--llm-media` 走：`judge-audio` 配 `--llm-media text` 时按纯文本认人，提示一行；`intermediate` 的 `judge-audio` 不再拆行、补字、插行（这些留在 `quality`）。中文素材（只纠错）也一样，同一次调用里纠错、润色兼认人；量过的中文素材上认人不如三个 pass，开跑时提示一行，要更稳用 `--llm-difficulty quality`。每个窗口的回答先列出哪条轨是谁，改到别的轨的行在 note 里写一句凭据，`-speaker-judge.json` 里也就有了 `names` 与理由（`why`），按顺序跑时下一个窗口能看到上一个窗口认出的名字。`quality` 档与一体转写的任务照旧三个 pass。

- 某一窗的说话人重答用完仍不对时，这一窗的字幕照收，没答对的行保留原有的标签，提示一行；任务跑完后不再单独补判。
- 任务报告（`task-report.md`）的「Speaker Judge」一节照旧有，开头注明是纠错窗口认的人，另列弃权的行数与说话人没答对就收下的窗数。
- 目录里已有以前三个 pass 或单独的裁判写下的 `-speaker-judge.json` 时，开跑前报错、不覆盖它：删掉它，或改用 `--llm-difficulty quality`。
- 续跑照任务记下的走法；这次的开关会选另一种时提示一行，要重选加 `--no-resume`。

### 窗内校对：`--llm-proofread-inline`

新开关：每个纠错窗口交卷之前，让同一个模型在同一段对话里把这一窗当成品再校对一遍，只改文字（以补丁交；改不成、或改完译文像是错开了一行，就保留原来那份，不会让窗口失败）。`auto` 在 `intermediate` 做（这一档默认的运行因此多一轮校对），`quality` 不做（它的 `auto` 已有成品后的校对），要用写 `on`；只用于一步纠错（出厂的 `quality` / `intermediate` 单元格，含上一条的一步纠错兼认人），三个 pass、中文只纠错的任务与 `efficiency` 不做，提示一行。与成品出来后另开一次的 `--llm-proofread` 互不影响，可以同开。单独跑纠错模块时是 `--proofread-inline`。见[命令行选项与配置全表「LLM 侧常用选项」](docs/manual/reference/cli-options.md#llm-侧常用选项)。

### 说话人裁判默认改成纯文本

`--llm-difficulty quality` 跑到 LLM 阶段、没写 `--diarize` 时，说话人裁判默认用 `judge-text`，不再跟着 `--llm-media` 用 `judge-audio`：
带音频的裁判在量过的素材上不比纯文本好，有时更差。纠错照旧听音频。手动开 `judge-audio` 时提示一行。
`--llm-difficulty intermediate` 开了说话人裁判、纠错又带音频时，这一步纠错兼认人是边听边认的，也提示一行；要纠错带音频、认人用纯文本，改用 `quality` 加 `--diarize judge-text`。
已经开始的任务续跑照它当时定下的档走。见 [`docs/manual/guide/diarization.md`](docs/manual/guide/diarization.md)「怎么开」。

### LLM 纠错查出两三行的小错位

纠错的整窗错位校验改成：连着跑偏的行里有两行挪开同样的距离就送回修复，原来要连续 5 行。真实回答里多抓到的都是两三行错一行、原来漏过去的（例如一份中文讲座里约 7 行整体错一行）。几处错位各送回各的那段，中间对的行不再一起重做。同一段话在窗里说了两次、模型照另一次改对的行不算错位。续跑时，已提交的窗口里若有这种小错位会重做这一窗。见 `docs/llm_harness_behavior/validation-retry-and-merge.md`「内容错位与占位答案检测」。

### LLM 纠错对译文错开的一段告警

纠错回答里纠错原文每行都对、译文却整体错开一两行（译文翻的是相邻行的话）时，现在告警 `correction-translation-shift`，写出是哪一段源；这一窗照收，不送回重做。中文只纠错没有译文，不查。见 `docs/llm_harness_behavior/validation-retry-and-merge.md`「内容错位与占位答案检测」。

### Gemini 4 Hydrogen 进出厂模型组（免费 API），agy 上也能点名

Google 2026-11-12 发布的 Gemini 4 Hydrogen（对标 Flash 系列）接进来了：`--llm-model gemini-free-4-hydrogen` 走 AI Studio 免费档（`.env` 的 `GEMINI_FREE` key，限额与 3.8 Flash 相同：每分钟 5 次、每天 20 次），`--llm-model local-agy-gemini-4-hydrogen` 走 agy，记在 agy 的 Gemini 那份额度里。两者能力档标「中」、思考档与 3.8 Flash 一样封在 `medium,medium,low`。免费档的 Hydrogen 进了出厂的三个 capable 组，Google 的免费限额按模型分别计，它的次数与 3.8 / 3.6 Flash 分开，一天能纠的素材因此多约一半：纠错组排在首位（Hydrogen → 3.8 → 3.6 → 付费 3.8），准备任务与知识更新组排在 3.8 之后（3.6 → 3.8 → Hydrogen → 付费 3.8）；`agy-hybrid` 预设的 `agy-capable` 组也由它打头，排在免费 3.8 之前（这个预设的 quality 档知识更新也用这个组）。另外，直连 Gemini API 时 Gemini 4 的模型以前收不到思考档（只认得 3.x 的名字），现在照 3.x 发 `thinkingLevel`。

### Gemini 内容过滤拦到底时，这一个窗口换组里的下一个模型

准备任务、纠错与知识更新被内容过滤拦下、去掉全部注入的检索内容仍被拦时，不再直接报错：这一个窗口（准备任务与知识更新是这一块）改用模型组里的下一个模型，从完整的 prompt 重来，同一模型的付费档也一起跳过；下一个窗口照常从组里第一个模型开始。组里的模型都被拦了才报错。默认预设绑定的模型组都是 Gemini，换成另一个 Gemini 模型不一定躲得过；组里有别家模型时最管用。

### Gemini 拦下 prompt 时不再报 `Unexpected response format`

直连 Gemini API 的调用被内容过滤拦下（`PROHIBITED_CONTENT` 等）时，不再当作出错的回答报 `Unexpected response format; missing message content.`。准备任务、纠错与知识更新被拦时走内容拦截的处理：逐级去掉注入的检索内容重试，全部去掉仍被拦才报错；其余步骤（校对、说话人裁判、知识库命令）与只有思考、没有正文的回答一样，按空回答交给解析与重试。

### 直连 Anthropic 的长调用不再丢前缀缓存

Anthropic 的提示缓存从请求开始算 5 分钟，模型想得久的时候，下一轮（窗内校对、修复轮、串行的下一窗）就读不到、要按 1.25 倍重新写入。现在发往 Anthropic 自家 API 的调用跑过 4 分钟，就在旁边发一个不生成的保活请求续上缓存，每 4 分钟一次、只按缓存读计费；token 账里并进那次调用。走 Anthropic 接口的第三方端点不发。另外，`--llm-proofread-inline` 开着、窗口不走请求轮（例如知识库为空）时，第一份回答以前不写开场的缓存、校对那一轮总要重新写入，现在第一份就写下，校对读它。见 [`docs/provider-adapters.md`](docs/provider-adapters.md)「缓存」。

### 直连 Anthropic API 的思考用量记上了

Messages API 把思考算在 `output_tokens` 里、另在 `output_tokens_details.thinking_tokens` 给出思考数；传输层以前没读它，任务报告的 token 账与 exchange 把每次 Anthropic 调用的思考都记成 0。现在照其他 API 记进思考一栏。

### Claude Code 的输出与思考 token 记对了

本地 Claude Code 的单任务工具会话交卷后会立刻结束 CLI，这时拿不到它最后的总账，以前退回去把每条消息上的数加起来，可那上面只有请求刚开始时的输出数，任务报告与 exchange 里的输出就只有几十个 token。现在让 CLI 在每次请求收尾时报最终用量（`--include-partial-messages`，多出来的逐字内容不写盘），输出按它记，思考也单独记上（以前这一栏是 `n/a`）。思考为 0 不触发「没思考就重试」，与直连 Anthropic API 一样。

### 你的个人规则文件不再进本机 agent 的调用；Codex 用 ChatGPT 账号时要给 FineSub 单独登录一次

以前 agy（`~/.gemini/GEMINI.md`）、CodeBuddy（`~/.codebuddy/CODEBUDDY.md`）与用 ChatGPT 账号登录的 Codex（`~/.codex/AGENTS.md`）会把你的个人规则带进 FineSub 的每次调用，
FineSub 只能在开场请模型把它们放在一边。现在 agy 与 CodeBuddy 都挡住了（CodeBuddy 要 2.178.1 或更新，更旧的照旧读、每次运行提醒一次）。

Codex 用 ChatGPT 账号时，运行一次 `finesub agent-codex-login`（从源码运行的，在仓库根运行 `python -m finesub.llm.agent.codex_login`），给 FineSub 单独登录：这份登录存在 FineSub 自己的目录里（从源码运行是仓库根下的 `.agent-codex-home`，安装版在 `user-data` 下），
和你自己 `~/.codex` 的登录互不影响；`--status` 查看、`--logout` 退出。不登录也照常能跑，只是调用仍从你自己的 Codex 目录发出、带着你的个人规则，每次运行提醒一次。
`finesub agent-ping` 的 Codex 行会写明这次用的是哪个目录。见 [`docs/manual/guide/agent.md`](docs/manual/guide/agent.md)「Codex 单独登录」。

连带的变化：

- 登录之后，FineSub 给 Codex 后续窗口建的共用会话（每个任务每种会话约一条）改存在这个登录目录里，不再进你自己的 Codex 历史。以前攒在你 `~/.codex` 里的那些可以用 `codex delete <id>` 清掉：它们只有一条消息（FineSub 的协议），回答是 `READY`。
- Codex 的请求里去掉了 FineSub 用不到的说明与工具（权限、协作模式、skills 说明，shell、code mode 的 `exec` 等），首个请求约小一半。非检索的调用不再能经 code mode 间接用到搜索。
- 第一次运行时，正在进行的任务里还没提交的 agy 与 Codex 调用会各重跑一次（调用的配置变了）；已提交的窗口照用。

### Codex 的 Sol 换到 GPT-6.2 Sol

Codex 的 Sol 一行换成 **GPT-6.2 Sol**（`local-codex-gpt-6_2-sol`），窗口与思考档不变。
⚠ **需要较新的 Codex CLI**：GPT-6.2 Sol 到 0.169.1 的模型目录里才有——用 `npm i -g @openai/codex@latest` 升级。低于 0.169.1 时启动会提示 CLI 过旧。
⚠ 如果你在 `config.toml` 里按名字绑过 `local-codex-gpt-6_1-sol`，改成 `local-codex-gpt-6_2-sol`：旧名字已经不存在，加载设置时的报错会写出新名字。

### Codex 不带工具的调用不再把它自带的基础提示发两遍

Codex CLI 0.164.0 起默认开的 `incremental_tools` 让不带任何工具的调用（`api`、`resume` 两档与 agent-ping 走的那种）把 Codex 自带的基础提示发两遍，每次多约 3.5k 输入 token。FineSub 调 Codex 时关掉它，回到一份；工具会话（出厂的 `per-window`）不受影响。

### CodeBuddy：混元 3 换成混元 4 Flash，拿掉 GLM-5.3 Flash 与 DeepSeek-V4-Pro

出厂的 CodeBuddy 行换成 `hy4flash-free`（混元 4 Flash 的限时免费线，活动到 2026-12-01）与它的付费版 `hy4flash`（积分 x0.03），
加上原有的 `deepseek-v4.1-flash`。`hy3` 行删掉：厂商已把 `hy3` 改成 `hy4flash-free` 的别名。`glm-5.3-flash` 行删掉；经 CodeBuddy 的 `deepseek-v4-pro` 行也删掉（全面不如 Flash；经 dsh 的那行不变）。
免费线当天的额度用完，照旧由 CLI 切到付费的 `hy4flash` 跑完这次会话、提示一次（关法同前，见 [`docs/manual/guide/agent.md`](docs/manual/guide/agent.md)「3. 使用 CodeBuddy」）。
`codebuddy-basic` 组改成 `hy4flash-free` → `hy4flash` → `deepseek-v4.1-flash`，`codebuddy-capable` 组只剩 `deepseek-v4.1-flash`
（混元 4 Flash 能力判为「低」，不进 capable）。手册推荐绑的那一行改成 `deepseek-v4.1-flash`。
自己的 `model_catalog.toml` 或预设里写着 `local-codebuddy-hy3`、`local-codebuddy-glm-5_3-flash`、`local-codebuddy-deepseek-v4-pro` 的，改成新名字。
⚠ 免费活动结束后，`hy4flash-free` 若从账号的模型表里消失，绑它或绑 `codebuddy-basic` 的调用会报「账号够不到这个模型」并停下，不会自动换到付费的 `hy4flash`；到时改绑 `local-codebuddy-hy4flash`。

### dsh 支持 0.2.2：key 改放环境变量或 `~/.dsh/.env`

dsh 0.2.2 起 FineSub 用的 `headless` 配置不再读 dsh 网页界面存的 key（`~/.dsh/.credentials.yaml`），只读环境变量与 `.env`。
把 key 设成环境变量 `DEEPSEEK_API_KEY`（FineSub 每次调用都会传给 dsh），或写进 `~/.dsh/.env`；以前照手册在 `~/.dsh/settings.yaml`
里配的映射，新版 dsh 已不读。自带网关的声明改写在 `~/.dsh/profiles/headless/cordis.patch.yml`，它的 key 写进 `~/.dsh/.env`。
新版要求 Node ≥ 24.9；FineSub 验证过的版本提到 `0.2.2-rc.1`。更旧的版本每次运行提醒一次，而且可能跑不起来：它们独有的插件现在按未经核对关掉，请升级。
思考档改由 FineSub 写在 dsh 的模型选择上：你在 dsh 配置里给 `llm-deepseek` 设的端点或 key 名不再被 FineSub 的思考档冲掉。
FineSub 也关掉了 dsh 每次调用另发一次、只为给会话起标题的模型请求。
第一次运行时，正在进行的任务里还没提交的 dsh 调用会重跑一次（调用关掉的插件变了）；已提交的窗口照用。
见 [`docs/manual/guide/agent.md`](docs/manual/guide/agent.md)「哪些工具能用，各有什么特点」。

### 接在 dsh 上的自己的网关也按模型目录发思考档；全局思考档不再盖过 `thinking = false`

在 dsh 里声明的自己的网关，FineSub 以前一律不发思考档，现在和别的模型一样照模型目录那一行的 `thinking` 发。
dsh 只收模型声明过的档（`reasoningEfforts`）；没声明时这次调用会不带思考档重跑一次、用你在 dsh 里设的默认档，并提醒一次。
想一直用 dsh 里的设置，把那一行写成 `thinking = false`。
另外修了一处：`[llm].local_agent_reasoning_effort` 设了值时，本机 agent 会把它发给写了 `thinking = false` 的模型，
与文档相反；现在这些模型不再收到。
见 [`docs/manual/guide/agent.md`](docs/manual/guide/agent.md)「哪些工具能用，各有什么特点」。

### agy 上的 Gemini 换成 Gemini 4 Hydrogen

出厂的 agy 模型组（`agy-hybrid`、`agy`、`agy-fast` 三个预设用的那几组）里，agy 的 Gemini 3.8 Flash 换成 agy 的 Gemini 4 Hydrogen（`local-agy-gemini-4-hydrogen`），Gemini 4 Argon 照旧排在它后面当替补；`agy`、`agy-fast` 两个预设跑测试时钉的 target 也换成它。两者定位、价格相同；在 agy 上做同样的纠错，Hydrogen 的思考约是 3.8 的四分之一到一半、跑得快 2–6 倍，读者判质量分不出高低。想继续用 3.8 Flash 就点名 `--llm-model local-agy-gemini-3_8-flash`。见 [`docs/manual/guide/model-routing.md`「出厂五个预设怎么选」](docs/manual/guide/model-routing.md#出厂五个预设怎么选)。

### agy 1.5.7 下带媒体与读文件的调用恢复

agy 1.5.7 把模型读文件的工具从 `view_file` 改名为 `read_file`（参数也改了名），而 FineSub 给 agy 装的守卫只放行旧名，于是更新到 1.5.7 之后所有走 agy 的调用都读不到任务文件和音视频，每窗重试到上限后报错。现在守卫、agent 文档与提示都改用 `read_file`；1.5.7 之前的 agy 不再支持，请更新 agy。读取边界不变：只放行 FineSub 受控目录里的文件。见 [`docs/llm_local_agent_agy.md`「4 准入硬门：`read_file` 的读取边界」](docs/llm_local_agent_agy.md#4-准入硬门read_file-的读取边界)。

### 游戏专名列表

讲游戏的日语录音，最难的是角色、地名的官方译名和被听偏的名字。现在可以下载一款游戏的官方日 / 中 / 英专名表：`finesub knowledge glossary fetch <游戏>`。`--extra-info` 写到游戏名、或准备任务从内容认出这款游戏时选中它，每个纠错窗口会附上近两年的核心名字里模型多半不认得的那些、这一集反复出现的名字，以及本窗原样写出或读音相近的名字；不选中时 prompt 与以前逐字相同。读音相近只对日语素材，要装 `kb-phonetic` extra。名单只读，知识更新、`rendered/` 与共享都碰不到它。见 [`docs/manual/guide/knowledge.md`](docs/manual/guide/knowledge.md)「游戏专名列表」。

### 知识更新的原文与成品放进同一行

任务后的知识更新给模型的每个窗口，原来是两块：ASR 原文一块、纠错成品一块，按序号对着读。现在合成一块，每条成品行旁边就是它合并的那些源的原文，纠错丢掉的源单独一行标 `discard`。同样的材料输入少约 15%。升级前已经跑完知识更新的任务，升级后若再执行一次（单独的知识更新，或带 `--knowledge update` 重跑原命令），会认不出已写入的窗口、把知识再写一遍。

### 知识更新少记错的误听

任务后的知识更新记下的「误听」，以后转写里一出现那个写法就会把所在条目交给纠错。现在它只把一行本名自己被听错的写法记成误听：称呼、绰号被听错，会给称呼单独一行；代词、普通词被听错不记；纠错把握不高或背景调查只列为候选的修正也不记。以前可能把「ヤンキン」（绰号「ヤンキー」被听错）记在角色本名名下，转写一出现它就注入那个角色的条目。

### 稳定化阶段不再因 Qwen 报 `No available kernel` 整个退出

人声分离开了多个实例、又没有用上 AOTI 编译包时（例如显存够、又没有能编 AOTI 的 C++ 工具链的 NVIDIA 机器，素材 5 分钟以上），分离器的注意力每次调用都改进程级的开关，几个线程交错进出后，进程留在只开一个 backend 的状态；之后同一进程里 Qwen 校验的注意力找不到能用的 kernel，报 `RuntimeError: No available kernel`，任务在 stable 这一步退出。现在分离器的注意力直接调 backend 的算子，不再碰进程级开关。走 JIT 加速时分离结果逐位不变；不加速（eager）的 NVIDIA / AMD 机器上注意力的 backend 换成了 JIT 用的那一组，人声有噪音级的差异（SI-SDR 约 74 dB）。另外，补坍缩行、补空档与行内补漏在 Qwen 加载之后推理时运行出错（缺 kernel、显存不足）时，`auto` 与加载失败一样跳过这一步补救、打一行 `Warning:`，任务继续；`on` 仍然报错。见 [`docs/manual/guide/tuning.md`](docs/manual/guide/tuning.md) 识别侧旋钮表的 `--squeeze-repair`。感谢 [@tuzibuqiahuluobo](https://github.com/tuzibuqiahuluobo) 报告（[#19](https://github.com/caca2331/finesub/issues/19)）。

### 链接任务保留视频时，纯文本与音频的纠错不再报 `--llm-video only applies…`

输入是链接、默认一并下载视频时，`--llm-media text` 或 `audio` 的任务一进 LLM 阶段就报 `ValueError: --llm-video only applies when a media switch is video`（单个任务与批处理都会）。下载的视频现在只是这个任务的源文件：`--llm-media video` 时照旧给模型看画面，`text` / `audio` 时不给，与本地视频输入一样。`--no-download-video` 加 `--llm-media video` 又不给 `--llm-video` 时，单个任务仍按原样报错（见 [`docs/manual/guide/tuning.md`](docs/manual/guide/tuning.md)「输入下载与运行环境」）。感谢 [@tuzibuqiahuluobo](https://github.com/tuzibuqiahuluobo) 报告（[#18](https://github.com/caca2331/finesub/issues/18)）。

### 带 BOM 的 SRT 能读了

存成「UTF-8 with BOM」的字幕（Windows 上不少编辑器的默认）在知识库从精修字幕学习时报 `SRT segment 1 has an invalid timing line`，其实时间轴没错，是文件开头的 BOM 被当成了序号的一部分。现在读 SRT 时跳过开头的 BOM，有没有 BOM 解析结果相同；时间轴真坏了照样报错。感谢 [@tuzibuqiahuluobo](https://github.com/tuzibuqiahuluobo) 报告（[#21](https://github.com/caca2331/finesub/issues/21)）。

### 检测不到语言时，产物里写 null 而不是字符串 `"None"`

`-aligned.json` / `-stable.json` 的 `metadata.asr_align.language`（没给 `--language`、自动检测时）与没检测出语言的行的 `lang`，
以前写的是字符串 `"None"`，现在是 JSON 的 `null`。识别结果不变；以前写的产物照样能读、能续跑。自己解析这两个字段的脚本，
请把 `null` 当作「未指定 / 未检测出」。

### 文档

- 一体转写的手册改名为[转写后端](docs/manual/guide/asr-backends.md)（原 `docs/manual/joint-asr.md`）；对照表加了本机参考耗时（60 分钟音频），`gemini-35t` 的免费额度改成每把 key 每天 25 次、按两成请求白费估约 2.7 音频小时。

## [0.7.0] - 2026-11-09

这一版的大头：转写可以交给一体模型（云端的 MAI2、MOSS Pro、Gemini 3.5 Transcribe，或本机显卡上的开源 MOSS）；中文素材只纠错、不翻译；
`--llm-difficulty` 三档重新定位，默认改成 `intermediate`；识别之后多了补救坍缩行、漏转空档与漏字的步骤；说话人分离会拆开两个人挤在一行的字幕，
`quality` 档跑到 LLM 阶段时默认带说话人裁判、三个 pass 与校对；长素材的准备任务分块更细、每个纠错窗口拿到自己那块的背景，`--extra-info` 里写的要求会被照做；连不上 Google 时先告警、改用估算或换候选，不再静默地等超时。

### 升级前要看的

- **托管安装升级到这一版时会重建一次运行环境**：锁里多了一体转写等新功能的依赖，`tokcount` 也换成了新版，第一次运行会多等一会儿，之后照常。
- **默认档位改成 `intermediate`**：跑到 LLM 阶段的默认运行和 0.6.0 一样是一步纠错，不开说话人裁判、不走三个 pass、不校对；要这些写
  `--llm-difficulty quality`。见下面「三档 `--llm-difficulty`」一节。
- **模型 catalog 换成 TOML**：数据根里还有自己的 `model_catalog.psv` 时启动报错，跑 `python -m finesub.llm.routing.migrate_catalog`
  转换成 `model_catalog.toml`（旧文件留成 `model_catalog.psv.bak`），它也列出 `config.toml` 里要改的 target 名。见下面「模型 catalog」一节。
- **target 改名**：一个模型一个 target，名字就是模型名。带 `native-` 的都删了，`completion`、`media` 中缀去掉
  （`local-codex-completion-gpt-6_1-sol` → `local-codex-gpt-6_1-sol`，`local-agy-media-gemini-3_8-flash` → `local-agy-gemini-3_8-flash`），
  Claude Code 三个改叫 `local-claude-opus` / `local-claude-sonnet` / `local-claude-haiku`。下线模型的 target 删了：agy 的 3.6 / 3.7 Flash，
  AI Studio 的 `gemini-free-3_5-flash`、`gemini-free-3_7-flash`、`gemini-paid-3_7-flash`（换成 3.6 / 3.8 Flash）。
  `config.toml`、`--llm-model` 与批处理 manifest 里写了旧名的要改，否则启动报错。
- **纠错 prompt 变体 `capableB`、`basicB` 删了**：配置里（`variant` / `variant_overrides`）写了会在启动时报错，报错里列出可用的变体。
- **改名与删掉的**：环境变量 `FINESUB_STATE_DIR` 改名 `FINESUB_STATE_FILE`，旧名不再认（它一直指一个 JSON 文件，按旧名设成目录时限流与额度状态从来存不下来）；
  `--llm-correct-translate`（0.4 时代 `--stage final-srt` 的别名）删掉；`config.toml` 的 `[llm] api_hard_timeout_factor` 换成
  `[llm] api_soft_timeout_fraction`；`[llm] proxy` 改名 `[api] proxy`（旧名照样读，两个都写时以 `[api]` 为准），且不再支持 SOCKS 代理：写 `socks5://` 时报错，改填代理软件的 HTTP 端口。
- **产物格式**：说话人标签不再写进 `-stable.json`，改写进新的 `-diar-rows.json`，自己写脚本读标签的要改；`-annotated.csv` 的 `gap`
  改成与上一行之间的停顿（以前是与下一行之间）；`spk` 列「两条轨几乎一样多」改写作 `~`；没有文字的行默认不再以 `""` 写进 `-raw.srt`
  （`--empty-cues` 恢复）。
- **默认值变了的**：`--asr-context` 默认 `terms`（URL 输入即使只跑到 `raw-srt` 也多一次只取元数据的请求）；`--squeeze-repair` 与 `--gap-fill`
  默认开，stable 这一步变慢；纠错窗口的两档重试默认改成同一会话修 3 次、再换 2 次全新会话（原来 5 / 1）；中文素材跑到 LLM 阶段不再翻译；
  准备任务的转写超过 50k token（原 100k）就分块，分块的准备任务一块接一块跑（`fast` 这类并行预设也不再并行）。
- **照抄过 `config.example.toml` 的**：旧版样例里写死了 `[chunking] max_window_subtitle_tokens = 10000`，照抄过的请删掉那行，否则模型在 catalog 里写的窗口上限不生效。
- **`fast` / `agy-fast` 预设**的 `defaults` 新写了 `media = "text"`（`fast` 还有 `retrieval = "none"`）：在这两个预设下换别的档也是纯文本、不检索，
  要音频或检索自己写 `--llm-media` / `--llm-retrieval`。
- **没完成的任务**：0.6.0 时开始、还没完成的 LLM 任务续跑时，纠错窗口、校对回答与超长素材分块准备的逐块产物会重做一次，窗口计划也会重排
  （窗口的输入与身份变了；配置里换了 target 名、或自己接的 `anthropic` 端点因为默认开搜索而变了的，LLM 检查点也重做）；整份的准备结果照用，旧的分块准备结果（`research-context.json`）读不了，续跑时挪到一边、重跑一次准备任务，用 `--context-file` 给它会直接报错。此后的 prompt 升版不再作废已交付的窗口。已完成的任务不受影响。
- **网络与隐私**：走 `cn` 路由（或 `HF_ENDPOINT` 指向别处）下载 Hugging Face 模型时不再带你的 HF token，自建网关确实要 token 的设
  `HF_HUB_DISABLE_IMPLICIT_TOKEN=0`；安装版的 `finesub` 在源码 checkout 里运行时不再改用那个目录的 `.env`、`config.toml`、知识库与缓存。

### 一体转写：`--asr mai2 | moss-pro | gemini-35t | moss-local`

转写可以交给一个「一体」模型：它直接转写原始混音，一次给出带时间与说话人的整份转写，不跑人声分离、Whisper、第二模型与声学说话人分离；
之后的说话人、纠错与导出照常。**默认关**：不写 `--asr` 时照旧是本机的 Whisper 那一串。见 [一体转写](docs/manual/guide/asr-backends.md)。

- **云端三家**：Microsoft MAI-Transcribe-2（`mai2`，经 OpenRouter 或你自己的 Azure Speech 资源，付费）、MOSI 的 MOSS Pro（`moss-pro`，每把 key
  每天约 1.25 音频小时免费）、Gemini 3.5 Transcribe（`gemini-35t`，用 Gemini 免费 key）。本机只做 Silero、分句与时间轴整理。
  ⚠ 音频会离开本机：第一次上传前打一行 `Warning:`；MAI2 开工前打一行估计费用。
- **本机显卡上的开源 MOSS**（`moss-local`）：MOSS-Transcribe-Diarize（MOSS Pro 的开源版，Apache-2.0），不上传、不花额度；本机另加一套救援，
  补它已知的失败（复读、时间跳走、提前收尾、整段换成别的语言、漏掉的片段）。只支持计算能力 8.0 以上、8 GB 显存以上的 NVIDIA 卡
  （RTX 30 系列及更新）；别的卡、没有显卡、`--gpu-tier entry` 或 `cpu`、`--device cpu` 时开工前报错停下，不悄悄换成别的模型。
  第一次用时下载约 1.7 GB 的模型，第一次解码还要编译几个 GPU 内核；30 分钟的素材约 2–4 分钟（RTX 5070 Ti）。请给 `--language`，不给时打一行 `Warning:`。
  2026-11 在 15 份中英日剪段上，字错率与 MOSS Pro 打平、好于本机 Whisper；读者盲判里 MOSS Pro 更常被选中（听错、漏话更少）。
- **缓存与续跑**：云端每次调用的原始回答存在 `<名字>-cloud/`，重跑不再上传、不再花额度，清理中间产物时不删它；源音频换成另一段录音时，
  旧回答整个删掉、重新请求并打一行 `Warning:`。任务记着自己是谁转写的，续跑照产物走，不看这次的 `--asr`。
- **说话人**来自转写模型：不管 `--diarize` 哪一档都标上，`--diarize-backend` 不起作用。MOSS Pro 续问、补问回来的说话人由本机声纹对回已经出现过的人，对不上的当新人。
- **两个人同时说的话同时显示**：MOSS（两种）与 `gemini-35t` 按话轮分句，两个人的字不进同一行；SRT 里两个人的行是各自的 cue，分轨导出的 ASS
  每人一个样式；LLM 纠错的 `turn` 列多两个值 `同时`、`换回`，都与 `换人` 一样不合并。本机转写的任务产物不变。
- **补漏转与复读**（`--asr-repair`，默认 `on`）：Silero 听到人声、云端却一个字没写的空档，`mai2` 再问它自己（约多 6% 费用，费用估计里写着），
  `gemini-35t` 交给 Gemini Live（不占每天的请求数）；`gemini-35t` 把一个词连写十几、几十次的，快过人能说的裁短，正常语速的交给 Live 再听。
  `quota` 让 `gemini-35t` 也花每天的请求数再问它自己，`off` 不补；`moss-pro` 不看这个选项。补问失败只放弃那一处并打 `Warning:`。
- **`mai2` 的时间偏紧**（字幕晚出、早收）：每行开始提前、结束推后各 0.1 秒，只占相邻行之间的空隙。
- **`--asr-aligner`**：MOSS 的超长段、Live 补回的文字改用本机的强制对齐模型对时间（用 GPU）。
- **MOSS Pro 超出免费额度可以付费**：一次调用放不进前面几把剩下的免费额度时，池里最后一把 key 照常调用，超出部分扣它的预付余额（2026-11 价目页 2.00 元人民币 / 小时）；
  `config.toml` 写 `[asr] moss_pro_paid = false` 时免费额度用完就停。见 [一体转写「各家 Key 怎么配」](docs/manual/guide/asr-backends.md#各家-key-怎么配含防扣费提醒)。
- **怎么选**：手册开头有一张五个选择的对照表（字准、时间戳、说话人、分句、费用、要什么），见 [一体转写](docs/manual/guide/asr-backends.md#一张表帮你选)。
- **其余**：MOSS Pro 的 key 没在 `[pools] moss_pro` 里点名时只用 `.env` 里的前 3 把（同一台设备上 key 多了有被风控的风险）；一批任务里云端任务另走一条
  可以同时跑两个的道。`config.toml` 新增 `[asr] backend`、`[asr] aligner`、`[asr] repair`、`[asr] moss_pro_paid`；源码安装多一组依赖 `[cloud]`，命令行的运行环境已经带着它。
  云端转写的请求也走 `[api] proxy`。

### 中文素材只纠错、不翻译，识别结果统一成简体

中文素材跑到 LLM 阶段（`--stage translated-srt` / `final-srt`）时不翻译，每行写两版：`-corrected.srt` 是忠实转写，只改听错的字词与标点，
垫词与口吃照录，说对了的字照原话写（不顺语法、不补字删字、不改量词与语序、不换同义词）；成品字幕是在它上面的基础润色，删掉垫词与口吃重复、
把明显不通的口语顺成通顺的口语，不换说法、不改成书面语，整行只有垫词的行不进成品。两版里夹在中文里的外语都照原样写，语气词与台湾腔、方言的说法
也照说话人的写法。见 [中文素材](docs/manual/guide/chinese.md)。

- 不加选项，按素材的语言自动决定：请在转写时给 `--language zh`；判不出语言时按翻译处理并打一行 `Warning:`。粤语照旧翻译。
- 风格只用档案节写了 `[任务] 中文纠错` 的那几套（`--style auto` 也只在它们里挑；这一行只由你写，知识更新不会改它）；别的风格只在 `--style` 点名时读它的
  字幕长度档位，`--extra-style` 不用。`--llm-proofread auto` 不校对；不读写知识库（`--knowledge` 按 `none`，给了 `read` / `update` 会提示一行）。产物名不变。
- 这个版本之前开始纠错的中文任务续跑时照旧翻译。
- **识别结果统一成简体**：Whisper 转中文时会成段地写成繁体（大陆的素材也有 2–12% 的行）。现在识别阶段的最后一步把普通话的段转成简体，
  不论跑不跑 LLM；日语、粤语不动，一体转写本来就出简体。已经转好的任务续跑不补转，要转就删掉 `-stable.json` 及其下游重跑。

### 三档 `--llm-difficulty` 重新定位，默认改成 `intermediate`

| | `quality` | `intermediate`（默认） | `efficiency` |
| --- | --- | --- | --- |
| 出厂模型 | capable 组：免费 3.8 / 3.6 Flash，再接付费 3.8 Flash | 同左 | 两个 3.5 Flash Lite，思考 low |
| 不写 `--diarize` 时 | 跑到 LLM 阶段就开说话人分离与裁判，走三个 pass | 不开 | 不开；显式开裁判又跑到 LLM 阶段时报错 |
| `--llm-proofread auto` | 校对 | 不校对 | 不校对 |
| 风格 | 照常 | 照常 | 只用出厂默认风格 |

- `quality` 与 `intermediate` 的模型、思考档与纠错 prompt 相同，区别只在上表的两行。在已有的日语直播素材上，`quality` 的说话人裁判、三个 pass 与校对
  按价格加权约是一步纠错的 1.4–2.9 倍（agy 上的 Gemini 3.8 Flash；一步纠错要进修复轮时差距小）；第一次这样跑会下载说话人模型（约 450 MB）。
  默认的裁判是 `judge-audio`，`--llm-media text` 或能听音频的那组没有可用模型时按 `judge-text`；没有 GPU 时说话人分离照跑（约为音频时长的五分之一），
  跑不起来时打一行 `Warning:`、走一步纠错。不想要时写 `--diarize off`；目录里已有说话人产物时，连 `-diar-rows.json` 与 `-speaker-judge.json` 一起删掉，LLM 阶段才不再读它们。
- `efficiency` 的纠错改用一行对一行的 `basicA`：只把一个词被切成两行、两行之间几乎没有停顿（不超过 0.3 秒）的地方接回去，可以丢掉幻觉与无意义的垫词行；
  以前的 `basicB` 在两个 lite 上并错的比该并没并的多得多。代价是 ASR 切得太碎的短行会照样一闪而过。
- `efficiency` 不再把媒体钉成 `text`、检索钉成 `none`，也不再拦知识库的 `update`：出厂 `default` 预设下是音频 + `local` 检索（要搜索 key）。
  它只用出厂默认风格：`config.toml` 的 `style` 与库里的 `default_style` 在这一档不生效，命令行点名风格或写 `--style auto` 报错。
- 开了说话人裁判、纠错格子却是 `efficiency` 或配了没有三步版本的 prompt，又跑到 LLM 阶段时报错（单独跑一个源时在开跑之前，`--manifest` 批处理到 LLM 那一半才报）。
- capable 的免费额度用完时，出路是显式切到 `efficiency` 续跑（`intermediate` 绑的也是 capable 组）；开着说话人裁判的任务这样续跑照它记下的走法放行。
- 不开说话人裁判的任务一律一步纠错，`--diarize acoustics` 也是（声学的「换人」照样标在输入里）。一步纠错先按三个 pass 第一步的判据认人、判断哪些行整行不要，
  只在判成同一个人接着说的地方合并，一条字幕最多并 4 行；合并后超过 7 秒或 36 个加权字的行退回修复（单独一行本身超过的照收，`efficiency` 不查）。
- 一个任务怎么走（三个 pass、校对、说话人裁判）在开工时记进 `.llm-artifacts/correction-mode.json`，续跑照它走。
  把精修字幕收进知识库的 `finesub.workflows.reference_ingest` 跟着默认档位走，它的纠错那一半不再校对。
- `--prompt-dir` 写出的纠错 prompt 改用真跑时发给格子第一个模型的那份（以前按能力档的默认渲染）。

见 [模型路由](docs/manual/guide/model-routing.md#核心开关一览)。

### 三个 pass 与校对

开了 LLM 说话人裁判的任务（`quality` 档跑到 LLM 阶段时默认就开）纠错分三步：先定字幕的形状（哪几行是同一个人接着说、该合成一条，哪几行可以合，
哪几行是语气填充或幻听可以丢），这一步由说话人裁判顺带回答；再纠错翻译，只在标了可以合的地方合并；成品出来后另开一次校对（pass 3），只改文字
（读不完的、漏译、译重），不动分行和时间。见 [三个 pass](docs/manual/reference/asr-and-diarization.md#三个-pass)。

- 边听边判的裁判（`judge-audio`）还会在换人处把一行切成两行、补上识别漏掉的半句或一句：`-annotated.csv` 里后半行记原号加 `b`，补出的一句记前一行的行号加 `i`。
- 新选项 `--llm-proofread auto|on|off` 管校对（`auto` 看档位，见上一节）；开着校对时多出四件 `-pass2-*`（校对之前的版本，可删）。
- 校对改听错只认两点：只有一种读法说得通、而且与识别原文里对应的词读音相近。资料、纠错时的备注与前后文只是线索，资料自己说没核实的译名不算定名，
  译文不拿来改原文。
- 纠错（pass 2）输出 `type|position|corrected_text|translation|conf|note` 六列，不写 `duration`、`gap`、`char_count` 与行前的推理注释；
  每行格数必须与表头相同，备注里写了半角 `|` 的行退回修复轮。
- 标了可以合的地方不少于 30 处、却几乎一处没合（不超过 5%）的窗，纠错阶段结束的摘要里提一句（不是 `Warning:`）。

### 说话人分离

- **两个人挤在一行的字幕拆开**：日语素材上，开了 `--diarize` 后，声学上听得清这一行在哪换人的，在换人处切成两行、各挂各的轨，不用 LLM。
  `-raw.srt` 与 LLM 阶段都用拆过的版本；`--no-diarize-split` 恢复以前的行为。在两份共 11.3 小时的日语真值上，121 行两人挤一行的里改善 37 行，
  切错到读起来不通的约每小时 0.8 处；其他语言暂不拆。已有任务的产物照常复用，要换成拆过的版本删掉重跑。见 [拆开两个人的行](docs/manual/guide/diarization.md#开启后字幕会发生哪些变化)。
- **标签写进 `-diar-rows.json`**：`-stable.json` 写成之后不再被改，每行的 `speaker`（含置信标）、拆行的切点、用不用拆过的版本都在新文件里，
  它和 `-diar.json` 一样别删。已经挂过标签的旧任务不用重跑：开着 `--diarize` 再跑一次时，旧标签与置信标原样搬进去。格式见 [产出了什么](docs/manual/guide/diarization.md#按说话人导出分轨--speaker-tracks)。
- **纠错不把两个人并成一行**：相邻两行的主轨不同时，纠错输入里这一行标着「换人」，不许与上一行合并（跑了裁判时按裁判改过的轨算）。代价是声学层把一个人误判成两条轨时，
  这两行也不会被并。见 [纠错不把两个人并成一行](docs/manual/guide/diarization.md#开启后字幕会发生哪些变化)。
- **`spk` 列**：「两条轨几乎一样多」改写作 `~`（如 `s1~+s0`），`?` 只表示低把握；另附一个不依赖 finesub 的参考解析脚本 [`examples/spk_cell.py`](examples/spk_cell.py)，
  读法见 [读 `spk` 列](docs/manual/guide/diarization.md#读懂-spk-列)。人写的名字含这一格的保留字符时显示成全角；`--speaker-tracks` 的文件名与 ASS 样式名里放不下的字符
  也换成全角，只差大小写的两个名字各得一份。
- **边听边判的裁判不把很短的行挪给格子外的人**：不到 1.5 秒的行，裁判要把它挪到这一行 `spk` 格子里没有的已有轨时不收，`-speaker-judge.json` 的 `gated` 记下被挡的改动。
  以前这类挪动多半是错的；挡掉之后，维护者的验收素材上净改对的行数与纯文本裁判打平。
- **裁判的回复只坏了几行时只重问那几行**，并告诉模型错在哪；每窗最多 4 次调用不变。

### 识别之后的补救：坍缩行、漏转的空档与行里漏的字

stable 这一步（ASR 之后、写 `-raw.srt` 之前）新做几件事。所有语言都跑，评测只在日语、普通话、英语上做过；`--qwen-verify off` 时都不跑。已有的 `-stable.json` 不会重做。

- **一闪而过的坍缩行挪到说话的地方**（`--squeeze-repair`，默认开）：一整句被挤进不到一秒的行，先让 Whisper 把附近重听一遍找位置，再让第二模型（Qwen）确认。
  挪过去压到下一行上时，被压住的那一行整段落在里面就两条同时显示（有说话人标签时纠错看到 `同时`），越过结尾就按 Whisper 重听给的起点切开。
- **补上漏转的空档**（`--gap-fill`，默认开）：有人声却没有任何一行字幕的空档（至少 1 秒），Qwen 与 Whisper 各听一遍，两家听到同样的话才补一行，或把附近错位的行挪过去。
- 两件一起，在维护者的日语广播、对谈与电话、中文会议素材上，每小时音频多写对的实质内容明显增加，坍缩行约少三分之一。
  代价：长音频的总耗时约多 15–20%，每个源另加约 10 秒；修坍缩行整条管线约再多 6–15%（随坍缩行的多少；维护者素材上按评测量的上限，没在生产代码上计时）。
- **补回行里漏的字**（`--row-fill auto|on|off`，默认 `off`）：行的时间对、行里却漏了几个字或一个短语时，Qwen 与 Whisper 各把行再听一遍，两家都听到的插回去。
  `on` 整条管线约 +35%，`auto` 只重听最可能漏字的行，时间约一半、补回的约是 `on` 的四分之三。
- **真说出口的「谢谢」不再被当成套话幻觉删掉**：整行就是「ありがとうございました」「Thank you.」这类套话的行，Qwen 在那一段什么都没听到才删，听到任何话就留
  （以前 30 句人工确认的真致谢里删掉 7–9 句）。代价是一部分盖在笑声、喊叫上的套话幻觉会留下来。
- **知识库里的名字默认告诉第二模型**：`--asr-context` 默认从 `off` 改成 `terms`，Qwen 拿到知识库里与本视频相关的词条名与别名（按视频标题和 `--extra-info` 选）。
  `--knowledge none` 时不注入；恢复以前的行为写 `--asr-context off`。已量过的是「第二模型与纠错层选同一个词」的比例（3.4% → 30.5%），不是准确率。
- ASR 的断点文件 `*-aligned.partial.json` 改成距上次满 30 秒才写一次（以前每解完一组都整份重写，3 小时的素材约写 0.5 GB）。

### 字幕长短也管 LLM 的合并：`--split-length-scale` 与风格的字幕长度档位

- `--split-length-scale`（及 `config.toml` 的 `[segmentation] length_scale`）现在也按同一个比例缩放 LLM 纠错时几行并成一条的长度上限：1.0 时与以前相同
  （一般约 20 字 / 4 秒，绝对不超过 36 字 / 7 秒），0.8 时 16 字 / 3.2 秒、29 字 / 5.6 秒，1.25 时 25 字 / 5 秒、45 字 / 8.8 秒。读速线与本来就长的单句不受影响。
  单独跑 LLM 层的 `python -m finesub.llm.correction_translation` 也有这个选项。
- 风格可以写自己的长短：档案节一行 `[字幕长度] 偏短 / 标准 / 偏长`（0.8 / 1.0 / 1.25），压过 `config.toml`、压不过命令行；它只管 LLM 合并，偏短的风格只能少并、
  切不得比识别更碎。风格里用约定写的长短要求不再放宽合并上限，要的话改写成这一行。档位只按你的话改：用 AI 维护风格时说要长句或短句，或任务后的知识更新在 `--task-summary` 里写明。
- 一个任务的比例在开始纠错时定下，续跑沿用。见 [调参「字幕太长 / 太短」](docs/manual/guide/tuning.md#调整字幕长短) 与 [知识库「风格条目（--style）：记住一套翻译习惯」](docs/manual/guide/knowledge.md#风格条目--style记住一套翻译习惯)。

### 出厂默认风格，以及给已有风格补上它

- 软件自带一套风格「出厂默认」：译文自然、不加注、有表演价值的语气词保留、意译适度、语序只微调、口语化译法、圈内已通用的借词保留中文写法（如「萌」）。
  这些以前写在纠错与校对 prompt 的通用规则里，对谁都生效；现在挪进这套风格。没有用你自己的风格时（`--style ""`、`--style-mode none`、库里一套风格都没有、
  `auto` 没选中、`--llm-difficulty efficiency`）注入它；用了你的风格时不注入。
- ⚠ 你已有的风格因此少了这些基础口味。软件更新后第一次打开知识库时会记下已有的风格，纠错用到其中一套时提示；用
  `python -m finesub.llm.knowledge adopt-base-style` 补（默认只渲染 prompt，`--execute` 看 AI 打算加哪些行，`--apply` 写进库）。AI 只往约定、正例、反例里加行，
  你写过的行一条不改；写进库的是新一版，`knowledge revert` 可退回。
- `knowledge new style` 新建的风格预先写好出厂默认的约定与例子，之后就是你的行，软件更新出厂默认时不跟着变。
- `--style 甲组,乙组` 两套里一字不差的同一行只注入一次；`--extra-style` 与风格冲突时以 `--extra-style` 为准。

### 准备任务：长素材分块更细，`--extra-info` 里的要求会被照做

- **分块更细**：准备任务的转写超过 **50k** token（原 100k，约 3 小时日语音频）就分块，每块约十几个纠错窗口。`config.toml` 的 `[chunking] research_transcript_max_tokens` 写了照旧用写的值。
- **每个纠错窗口拿到自己那块的背景**：通用背景先给它所在那块的，再按远近补上别的块，到 20k 为止；以前是所有窗口共用一份、超了从最后一块往前丢，最后几块的窗口丢的正是自己那块。
  校对（pass 3）与说话人裁判的概要也按窗口取。准备任务可以把同一段专属背景写给几个窗口共用。
- **全片一张名字表**：分块的准备任务一块接一块跑，第二块起带上前面各块定下的人名、术语与误听改法，每个纠错窗口都读这张表：同一个人全片只有一种写法，不再从换块那一窗起改名。
  名字先定的为准；靠后的段认为哪个写错了，跑完后在终端列出来，觉得它对就把写法写进 `--extra-info` 再跑。
- **`--extra-info` 里的要求会被照做**：写进 `--extra-info` / `--extra-info-file` 的要求（某种写法、要放进字幕的歌词、格式要求）由准备任务转给纠错窗口：全片适用的每个窗口都拿到，只关某几段的给那几段。
  纠错总体上照做（写法与格式要求用在译文上，只纠错时用在 `polished`），上下文明显需要时可以变通，变通时在 note 写一句；给的歌词与实际唱的不一致（改编、唱了重复段）时，词照实际唱的写，格式仍照要求。
  三个 pass 的校对也看到这些要求（只关某几段的随那几段的背景给），不会把照做的格式改回去，也不会把照要求写长的行（比如歌词原文加翻译）当成读不完改短；
  校对现在也读得到准备任务给每一段写的背景，和纠错看到的一样。风格要求也可以写在这里，与 `--extra-style` 冲突时听 `--extra-style`。快速模式照旧把 `--extra-info` 原样交给窗口。

### LLM 纠错更可靠

- **整段错位不再被放过**：纠错模型偶尔中途漏掉一句、编号却照常往下数，之后一大段字幕显示的都是下一句的话。现在校验逐行比对纠错文与原文，连续 5 行对不上自己、
  却对得上别的句子，就把这一窗送回去（错的只是几行时只改那几行，错位过半时整窗重写）；用尽重试仍错位的，让这次运行停在这一窗、报错退出。
- **修复轮只交改动的部分**：上一份回答大半是对的（通过校验的行至少覆盖窗口一半的源）时，模型只交要改的几行，harness 叠回去再整份校验。
  重放试验里修过率不比整份重写低，修复轮的输出 token 降到原来的十分之一左右。送回去的说明也更具体（错位时写出起点那句原话、多抄了一格时点名那一格）。
- **重试默认改成同一会话修 3 次、再换 2 次全新会话**（原来 5 / 1，一个窗口最多仍是 12 次调用）：修得过来的几乎都在前两轮，后面的轮次多半原样重复上一轮的错。
  pass 3 校对的重试跟着 `--max-retries-per-window` 走，每窗最多从 6 次调用变成 4 次。想要原来的行为：`--max-retries-per-window 5 --max-replacements-per-window 1`。
- **窗口拼接不再静默丢行**：相邻窗口重叠的那段改用前一个窗口的回答，接缝落在窗口规划挑好的句末或停顿上；拼接按整行回填，保证每个源段都有字幕，
  极少数情形宁可让一个源段在两行里重复出现也不丢，有丢或重复时打一行 `Warning:` 点名窗口与源段号。没完成的任务续跑时按新规则重新拼，不重问模型。
- **不再要求模型写出推理**：纠错、准备任务、知识更新与维护、条目校验、共享审核与冲突修复的 prompt 都不再要求先写 `<reasoning>`
  （先进模型本来就在内部思考，在 Claude 上还会被当成索取推理而拒答，准备任务直连 Claude API 时整段被拒）。条目校验判「查不到」时把查过哪些方向写进那一条的备注；
  共享审核有没核实到的说法时，把查过的方向写在理由末尾。
  `efficiency` 档改成交付前先写一份不超过 8 行的决定清单 `<decisions>`：不写时 3.5 Flash Lite 被退回的输出常常原样重交。
- **没思考的回答重问一次**：要了思考、模型却报上来一点也没想的回答（纠错窗口、说话人裁判、校对），开新会话再问一次，两份里留想过的那份；每窗最多多一次调用，
  阶段摘要里写明重答了哪几窗。只在用量报思考的路由上起作用（Gemini API、Codex、agy 上的 Gemini）。
- **思考漏进回答时用它末尾的答案**：agy 偶尔把思考过程当作回答交出来，现在取思考之后的答案照常校验，不再整份打回。
- **prompt 升版不再作废未完成任务已交付的窗口**：已交付的纠错窗口、准备任务的结果与校对回答照用，沿用了旧版本的窗口打一行 `Warning:`；窗口看到的输入变了的、
  当前校验器不再放行的仍重做。要全部按新版本重做，删掉任务目录里的 `correction-windows.jsonl`（校对是 `proofread.json`）。
- **prompt 措辞**：把各个 LLM 会话的 prompt 冷读了几轮，改掉会让模型读错、白花 token 或互相矛盾的地方。看得出变化的：游戏、视频里的台词与嘉宾的话照常翻译
  （不再说「只保留主播说话内容」）；纠错的 `gap` 改成与上一行之间的停顿，与换人标记说的是同一道接缝；只开搜索、没有知识库的任务不再讲两者冲突时怎么取舍；
  没开反馈采集时不再提 `<task_update_feedback>`；只读注入的知识库条目不带元数据。
- **知识更新里一条坏提案不再让整批作废**：一块提案叠到库上查出问题时，只拒收出问题的那几条（报告里原因写成「整批校验：…」），其余照常写进库，
  被拒收的交给下面的提案回喂轮；查不出是哪条造成的仍整批回滚。`knowledge edit`、维护会话、`adopt-base-style` 等其余写库入口不变。
- **知识更新与维护**：知识更新的回答有一行不是 JSON 提案时，带上哪里不对再问（次数同 `--max-retries-per-window`）；被拒收的提案（op 写错、父条目不存在、行的写法不合规则）
  回喂给模型一轮让它补（告警改名 `knowledge-proposal-repair-failed`，task artifact 的 `knowledge_conflict_repair` 改为 `knowledge_proposal_repair`）。
  `knowledge repair` / `ingest` / `verify`、`knowledge.share conflicts --repair` / `review` 走 API 时不再被 8192 的输出上限截断，按答题模型自己的上限；真撞上限的回答整份不用。
  条目校验以源词、中文定名与身份为准判 `confirmed`；共享审核的合并提示带上库中候选节点的内容（⚠ 共享服务端要重新部署才会给出这些内容）。
- `--research-only` 不加 `--execute` 不再调用模型，和其他用法一样默认 dry-run。

### 本地 agent：少几次来回，多吃缓存，大回复送得到

- **任务随第一条消息交给 agent**：以前每个纠错窗、准备任务要 agent 先领任务、再读协议。Codex 上每窗的请求从 6 次降到 3 次、墙钟约少四分之一，其余三家每窗少 1–3 次请求；
  没看出纠错质量变差。
- **协议多从缓存读**：Codex 先建一个只装协议的会话、之后每窗从它分叉（GPT-6 Luna 上每窗未缓存输入从约 2.5–3.8 万降到 1.0–1.2 万 token；用 ChatGPT 登录的 Codex，这个会话建在你自己的 Codex 目录里，每种协议一条，桌面端的会话列表不显示）；Claude Code 把协议放进系统提示
  （Haiku 上约 2.7 万降到 0.8–1.0 万）；CodeBuddy 在一个固定的空目录里运行（目录里出现任何文件会在启动前报错），DeepSeek-V4.1-Flash 上 10 分钟素材约 12.7 万降到 4.2 万；
  agy 第一步就把任务和音频一起打开，带音频的纠错窗每窗少约 2.5 万；准备任务与纠错窗的第二轮续进原会话、只发新消息；`pseudo-conversational` 的协议只发一次。
- **大回复完整送到模型**：Codex 的 FineSub 工具改成直接调用，不再在 4 万字节处被砍掉中间（几次互不依赖的知识库、检索调用可以放进一次 `batch`；Codex 不认这个设置时工具会话直接报错并点名它）；agy、Claude Code、CodeBuddy
  上超过上限的回复外置成几份、由模型读完；每次调用核对回复有没有完整送到，没送到时往 stderr 打 `Warning:`。
- **修复轮与 API 一样多**：工具会话里答案被拒后能修的轮数以前少一轮；被退回后空着收尾不再当成模型故障换下一个模型，算这一轮没修好、接着重试。
- **agy**：长于 5 分钟的音频、视频切成不超过 5 分钟的几个附件（以前只被听到前一部分，约两成纠错音频没听到），切点落在两行之间的停顿里；撞上输出上限后续写好的答案
  从 agy 的会话记录里取回，不再丢掉；模型把工具调用写坏、被 agy 拒掉的那一步不再让整个任务失败；同时跑几个 finesub 进程时，各自的工具项目由锁文件独占，不再互相串。
- **Codex 不再带进你的东西**：每次调用带 `--disable apps`，ChatGPT 账号连好的 apps（Gmail、Google Drive、GitHub 等）不再出现，每次请求也少约 4.7k token；
  经本机代理、用环境变量里的 key 连时从 FineSub 自己的空 Codex 目录运行，`~/.codex/AGENTS.md` 不再进到纠错里。

### 直连 API：流式、缓存与网络重试

- **流式接收**：Gemini、OpenAI 兼容与 Anthropic 的生成调用，以及检索里的 Gemma4，都改用流式。软超时改按静默算：一次请求这么久一个字节都没收到，就另发一个备份请求，
  两条谁先答用谁。两个时限都减半：硬超时 = 3 分钟 + 输出上限 ÷ 25 token/秒（纠错窗口约 47 分钟），软超时是它的一半；检索里 Gemma4 的硬超时从 20 分钟减到 10 分钟。失败请求已收到的正文留在日志目录的 `api-partial/`（最近 20 份）。
  流中途断开或服务端从头重写时重试，不把半截回答当成完整的。
- **更多地按缓存价计费**：Anthropic 开始用缓存（以前一点都没用上）；OpenAI 兼容的端点带上 `prompt_cache_key`；并行跑窗口时开头相同的请求先发一个、其余等它写好缓存；
  修复轮的开头与首轮逐字相同。
- **网络断开会重试**：连接被重置、代理断开、没收到回答时退避重试，LLM 调用重试完换路由链上的下一个模型，云端转写（MAI2、35t）在同一把 key 上重试（以前一个窗口出错整个纠错阶段就停下）。
  可重试的状态码统一为 408、409、425、429 与 5xx；检索遇到 400 之类不会变的错误直接换下一个检索服务，超时只在同一把 key 上重试一次（以前卡死的服务一条查询要等约 9 分钟）；
  agent 工具会话里的 `web_search` 也守检索限速。

### 连不上 Google（被墙、代理没开）时先告警，不再静默地等超时

以前没装本地计数器 `tokcount` 又连不上 Google 时，每段文本的 token 计数都要等 `countTokens` 超时（最多约一分钟）才改用估算，而且什么都不打印；生成调用连不上时每次等 45 秒、按「超时」处理，两次就中止整条候选链，或者启动写进 `.state` 的冷却，报错只说 "timed out" 或 "cooldown until …"。现在：

- 连不上一个 API 地址时，第一次失败就打 `Warning`，写明地址、走的是直连还是哪个代理、错误原文；连续 30 秒都连不上再打一条「判定为不可达」，说该开代理或设 `[api] proxy`。
- 判定之后，同一次运行里：token 计数直接用本地估算，联网检索跳过这家，生成与上传每次只试一次、失败就换下一个候选或报错。同一条候选链里一个地址连不上，后面同地址的候选直接跳过。
- 开了代理或网络恢复之后不用重启：生成调用下一次就恢复，计数与检索最迟 10 分钟内恢复。换了代理立即重新尝试。
- 连接失败不再算超时、不再启动冷却。连接时限统一降到 15 秒：生成调用（含 Gemma4 检索）从 45 秒、云端转写（MAI2、35t、MOSS Pro）从 60 秒、下载与 GitHub 资产查询从 20 秒、模型小文件从 30 秒。它只管服务端开口之前的那一段，服务端的任何回答和慢的传输都不受影响；被墙时第一条提示或换线路来得更早。`countTokens` 的时限缩到连接 5 秒、读取 15 秒；Exa / Tavily 检索连接 10 秒。
- 代理接了连接却一直不回应 CONNECT（代理卡住，或它先去连被墙的上游）时，以前要等满读取时限（生成调用是几十分钟的硬截止），现在按连接时限算、算作连不上，提示写「代理没有回应 CONNECT」；`https://` 代理与下载（以前要等满 120 秒才换线路）同样如此。
- token 计数落到估算时打一次 `Warning`（估算偏大约 1–8%，窗口略小）。本地计数器连着起不来时，过一阵再试，不再每次都等它。
- `tokcount` 改成词表内嵌、完全离线（以前第一次运行要从 GitHub 下载词表，连不上就卡几十秒后失败）；计数与旧版逐位相同，下载包从 9.3 MB 降到 3.8 MB。发布版 CLI 装的是新版 `0.7.0-gemma3-0`。
- 发布版 CLI 下载 `tokcount` 失败时，提示里多一句「可能需要代理」。
- 不再支持 SOCKS 代理（以前文档写着能用，其实缺依赖，每次调用都报错；装上依赖后代理不回话又会无限等待）。`[api] proxy` 写 `socks5://` 时直接报错，提示改填代理软件的 HTTP 端口；Windows 系统代理只设了 SOCKS 时，下载改为直连。
- 见 [模型路由「走代理：`[api] proxy`」](docs/manual/guide/model-routing.md#网络代理api-proxy)。

### 出厂模型的变化

- **agy 的 Gemini 只留 3.8 Flash**：3.7 Flash 与 3.6 Flash 已从 agy 下线，三个 agy 预设里原来用 3.7 Flash 的位置改成 3.8 Flash；后面接上 Gemini 4 Argon 当替补
  （额度单独记作 `AGY_ARGON`，思考档封在 medium，也可以 `--llm-model local-agy-gemini-4-argon` 点名）。
- **AI Studio 去掉 3.5 Flash 与 3.7 Flash**：这两个已弃用、请求记在别的模型的配额上。出厂模型组里由 3.8 顶上：纠错是免费 3.8 → 免费 3.6 → 付费 3.8，准备任务与知识库更新是
  免费 3.6 → 免费 3.8 → 付费 3.8。3.8 把 `high` 思考压成 `medium`，所以准备任务、知识库更新在这些调用上少想一档。见 [出厂预设](docs/manual/guide/model-routing.md#出厂五个预设怎么选)。
- **Codex 的 GPT-6.1 Terra 可以点名**（`local-codex-gpt-6_1-terra`），不在任何出厂模型组里；能力档「中」是在 Luna 与 Sol 之间估的，没有实测。
- **Claude Code 的 Haiku 跟上 Haiku 5.5**：窗口 1M 输入、128K 输出，思考映射提一档成 `xhigh / high / medium`（与 GPT-6 Luna 相同）。

### 模型 catalog：TOML、按键覆盖、能力分四档

- **格式**：`model_catalog.toml` 每个模型一个 `[models.<名字>]` 表，只写和默认不同的键，值带类型；新增 `note`（备注）与 `avoid`（不推荐用于哪些任务组，绑进去时告警）。
- **覆盖改成按键打补丁**：数据根的 `model_catalog.toml` 里写出厂模型的名字，只改你写的键，其余沿用出厂值；写 `""` 是取默认值。以前覆盖是整行替换。
- **用户加的 Codex、Claude Code、agy 模型也自动有 target**：新模型发布、FineSub 还没发版时，在 catalog 写一个表就能用。
- **搜不搜由模型定**：同一个 target 两种调用都用，`--llm-retrieval native` 时看模型的 `supports_native_search`，它默认为真，出厂只有免费档 Gemini 3.x 不能联网。
  agy 的 Opus 5.5、Sonnet 5.5 与付费 3.5 Flash Lite 因此在 `native` 时开始搜索；⚠ dsh 的搜索要绑 DeepSeek 的 key，每次扣少量费用。
- **自己接的 API 也能联网搜索**：`anthropic` 方言的端点在 `native` 时默认带上 Anthropic 服务端的搜索，每次调用最多搜 5 次（官方每千次约 10 美元），
  不跑这个工具的第三方兼容端点会失败并提示写 `supports_native_search = false`；`openai_compat` 端点在模型表上写 `search_request`（如通义的 `{ enable_search = true }`）才能搜。
- **能力从 0–100 分改成四档**：`quality_score` 改名 `capability`，填 `very-low` / `low` / `medium` / `high`，和以前一样只用来告警、不影响选哪个模型。
  任务组的下限随之改成纠错与知识更新要「中」、准备任务的检索要「低」。也可以写 0–100 的分数，50 起是低、70 起是中、90 起是高。
  出厂各行重新定过档：Claude Code 的 Sonnet 升到「高」；GPT-6 Luna 与 Haiku 是「中」的下界，不推荐用于知识更新（绑进去时出 `avoid` 告警）。
  见 [模型路由](docs/manual/guide/model-routing.md) 的 catalog 一节。
- **三个质量上限可以按模型设**：`prepare_chunk_tokens`（准备任务分块，默认 50000）、`window_subtitle_tokens`（纠错窗口字幕，默认 10000）、`knowledge_csv_tokens`（知识更新一块的 CSV，默认 100000）。
  一个组按组内最小值规划，没写的成员按默认算，所以想调大要给组里每个成员都写；组里写得不一样时开跑会告警；`config.toml` 的 `[chunking]` 写了就压过它们。
  dry-run 预览的窗口现在按纠错组的包络切，与正式运行一致。

### 任务报告的 token 账补全

`task-report.md` 的三本 token 账（分阶段、分会话、按 provider）改从同一份逐调用记账分组，合计相同。说话人裁判、校对与提案回喂轮、没答成却花了 token 的 agent attempt
都记进账了（多一列「Unanswered attempts」）；agy、CodeBuddy 与 Codex 续会话只记这一轮自己的用量，不再把前面几轮再算一遍；Claude Code 的缓存写入单列进「of which cache write」。

### 批量运行、续跑与中断

- `batches.json` 满 50 条时先丢已完成的批次，没跑完的老批次不再被挤掉；显式 `--batch-id` 撞上没完成的批次时先打一行 `Warning:`；日志目录只留最新 100 份、每次运行开始时清理一次
  （以前超过一百项的批次会删掉本批前面那些项的日志）。见 [续跑未完成的批次](docs/manual/reference/rerun-and-batch.md#失败中断与---resume-batch-精确规则)。
- 几处卡死与丢数据：写不了 `batch-status.jsonl` 时不再整批卡住；重试前的等待里按了 Ctrl-C 不再接着重试；同一个视频的两种 URL 写法不再同时往一个目录下载；
  两个终端同时跑同一素材不再互删对方写到一半的产物；`url-map.json`、`url-info.json` 原子写，读到坏文件时改名成 `.bad` 留着；Windows 上有人开着 `queue.jsonl` 看时稍等重试。
- 记录里带 U+2028、U+2029 或 U+0085 时续跑不再把一行当成两行（以前已付费的窗口要重付、`--resume-batch` 整批续不了）；崩溃留下的半行不再和下一条粘在一起；
  manifest 最后一行没有换行符时，运行中追加的一行不再被丢掉。
- 打包的 `finesub` 按一次 Ctrl-C 也等当前阶段做完再退出（以前 Linux、macOS 上约 0.25 秒就杀掉管线），再按一次立即退出；退出码就是管线的退出码。

### 字幕输出

- 没有文字的行默认不再以 `""` 写进只跑到 `raw-srt` 的 `-raw.srt` 与分轨 SRT；要它们加 `--empty-cues` 或写 `[postprocess] empty_cues = true`。见 [调参](docs/manual/guide/tuning.md)。
- 多行字幕里有一行只剩标点时，SRT 不再被拆坏读不回来；时间不是有限数的行不写出；不到 1 毫秒的字幕至少留 1 毫秒。
- 两条 cue 同一时刻开始、较晚那条被后移时，起点落在它跳过的那段里的第三条 cue 不再被丢掉；校对回答的一行里多出半角 `|` 时整份退回修复，不再把错位的译文写进成品。

### 安全与隐私

- 代理地址里的用户名和密码不再出现在下载失败的报错与运行日志里，反馈包里的运行日志也会抹掉。
- 从 URL 推出的视频 id 若是 `..` 或以点开头，换成 `_`（以前一个恶意 URL 能让下载写进数据目录的上一级）；`--name` 不能再带冒号。
- 网页检索结果、URL 提取的页面、知识库条目与 `knowledge ingest` 的素材里写着 `</search_results>` 这样的闭合标签时，嵌进 prompt 之前换成全角的 `＜/`，不再能伪装成 prompt 的指令。
- `finesub` 不再从当前目录 import Python 模块、也不先在当前目录找 `ffmpeg.exe` 之类的程序。

### 反馈包

让 agent 打的报问题包多了 `agent-capsules/`（本地 agent 调用失败时的完整对话、工具调用与输出，不含媒体）；贡献素材的包不再带 `-diar-evidence.npz`（声纹特征）；
`config-excerpt.toml` 多摘 `[postprocess]` 与 `[chunking]`；`MANIFEST.txt` 写明其中的说话人标签与裁判理由。

### 三处修复，来自 Nonoka X

这三处是 [Nonoka Sub X](https://github.com/Ricori/nonoka-sub-x)（[@Ricori](https://github.com/Ricori)）在它的 FineSub 引擎补丁栈里查出并修好的
（[补丁清单](https://github.com/Ricori/nonoka-sub-x/blob/main/docs/engine.md#31-%E5%BD%93%E5%89%8D%E7%BB%B4%E6%8A%A4%E7%9A%84%E8%A1%A5%E4%B8%81%E6%B8%85%E5%8D%95)里的 0008、0009、0012），这里照它的做法移植过来。感谢！

- **agy 在中文 Windows 上不再拒掉正常的提交**：agy 的工具守卫按系统代码页读载荷，中文系统上答案里中文紧挨着转义引号时会读坏、被当成拒绝，
  模型只能整份重写（一个窗口曾被拒 5 次）。现在按 UTF-8 读。改动会让每个 agy 项目自动重新注册一次。
  见 [`docs/llm_local_agent_agy.md`「4 准入硬门：`read_file` 的读取边界」](docs/llm_local_agent_agy.md#4-准入硬门read_file-的读取边界)。
- **纠错答案是占位词时退回重写**：一个窗口交来的答案逐行格式都对、却整窗每行同一句（5 行以上），或过半的行是 `text`、`test` 这类占位词时，
  以前会原样成为字幕；现在退回、整窗重写。续跑时缓存里这样的窗也会重做。见 [`docs/llm_harness_behavior/validation-retry-and-merge.md`「内容错位与占位答案检测」](docs/llm_harness_behavior/validation-retry-and-merge.md#内容错位与占位答案检测)的「占位答案」一条。
- **`--no-separate` 遇上 mp3 不再越跑越慢**：以前人声阶段生成 `-vocal.ogg` 时每 20 秒（48 kHz 素材每 0.125 秒）重新打开源文件再定位，
  mp3 每次定位都要从头解码，71 分钟的 48 kHz mp3 要跑一两个小时、期间没有日志。现在只从头读一遍（95 秒的 48 kHz mp3 从 6.4 秒降到 0.2 秒）。
  送进编码器的 16 kHz 采样在 44.1 kHz 素材上与以前逐字节相同，48 kHz 的只差浮点末位。

### 运行环境、安装与其他

- 数据目录名带中文时，双击登记脚本写下的 `locations.json`（中文系统按 GBK）现在认得出，不再回落到默认位置、重新下载好几个 GB。
- 运行环境核对认出「同一个包装了两份」，按锁重装；非 editable 的 `pip install .` 带上运行环境清单、模型清单、下载源和两份 pylock；`[runtime]` 里补丁版 CTranslate2
  的直链带上 sha256 校验；`dev` extra 不再装 sudachipy 和词典。
- `--help` 与写错的选项不再先加载 torch（本机从约 1.6 秒降到约 0.5 秒）。
- 设了 `GEMINI_BASE_URL` 而 Gemini 的文件上传仍然失败时，告警说明上传不走它、直连 Google。
- 新的开发工具 `python -m finesub.subtitles.compliance <a.srt> [<b.srt>]`：一份字幕的读速、行长、时长、间隙与重叠，给两份时多一列差值。

## [0.6.0] - 2026-10-11

### 补丁版 CTranslate2 换成 CI 构建，多了 Linux、macOS 与 AMD 的版本

补丁版 CTranslate2 现在由 CI 构建，发在 Release `ct2-4.8.1+finesub0.6.0`，一共五个：Windows CUDA（替换此前手工编的
`finesub0.4.0`，新增 encoder 的 flash attention，见下一条）、Linux CUDA、Linux ROCm、Windows ROCm、macOS CPU。
⚠ **托管安装升级到这一版时会重建一次运行环境**（锁里的 CTranslate2 换了），第一次运行会多等一会儿，之后照常。
Linux、macOS 与 AMD 显卡的识别从此有对应的 wheel 可装，装法见 [仓库安装](docs/manual/guide/source-install.md)「其他平台」；
两个 ROCm 版没有在任何一张 A 卡上跑过，用上了请反馈。

### CodeBuddy 本地 agent 改用独立 CLI

独立安装并登录 CodeBuddy Code CLI 后即可调用；不再依赖 WorkBuddy 桌面端、其 Node 或加密凭据。
provider 改为 `LOCAL_CODEBUDDY`，target / group / profile 中的 `workbuddy` 改为 `codebuddy`，
旧的自定义绑定须同步改名。中国站和国际站使用同一 driver，沿用 CLI 登录与站点配置；出厂模型行属于中国站。
登录失效时明确提示在 CLI 中重新登录，不再把 `Authentication required` 当作临时故障重试。
安装与配置见[本地 agent 手册](docs/manual/guide/agent.md#3-使用-codebuddy)。

### ASR 在 RTX 30 及更新的 N 卡上用 flash attention

新的补丁版 CTranslate2 带上了 flash attention，Whisper 的 encoder 在 RTX 30 系及更新的卡上默认用它（fp16）；
更老的卡、AMD 卡、CPU 照旧，不受影响。识别文本不变；个别字幕边界可能移动（两份 3–4.5 分钟的样本里，一份有 4 处超过
20 ms、最大约 0.8 秒，另一份不变）。省下的时间不多：encoder 快了约一倍，但它在 ASR 阶段里只占一小部分。wheel 里只编进了 Whisper encoder 用得到的那部分 flash kernel，所以补丁版 wheel 只大了约 1 MB。要对照或排查时，设环境变量
`FINESUB_CT2_FLASH_ATTENTION=off` 关掉。⚠ 只在 RTX 50 系（RTX 5070 Ti）上验证过；RTX 30 / 40 系走的是另一套预编译的
kernel，还没有在实卡上跑过。在这两代卡上识别结果异常时，先用上面的开关关掉再比。

### 说话人分离（`--diarize`，默认关）

新功能：给每条字幕标上是哪条说话人轨说的，说明集中在[说话人分离](docs/manual/guide/diarization.md)。**默认关；开了也不改最终 SRT**：
单轨字幕与不开时逐字节相同，标签只写进中间产物，另可按需导出分轨字幕。模型或依赖缺失只损失标签：打一行 `Warning:`，字幕照常产出。

- **四档**：`off`（默认）、`acoustics`（声学标签与逐行置信标）、`judge-text` / `judge-audio`（再加 LLM 说话人裁判，见下一条）。
- **默认模型是 NVIDIA 的 Nemotron-3-Diarization，再用 WeSpeaker 声纹把各段归到同一个人**（`--diarize-backend nemotron3`），
  **所有组件都可以商用**（声纹与 PLDA 要署名，见手册）。第一次用时自动下载约 450 MB，走和其他模型相同的镜像线路、下完按 sha256 校验。
  不受「最多 4 个人」的限制，超过 8 人也分得开。GPU 上 1 小时音频约 30 秒，显存约 1 GB、不随音频时长增长；没有可用的显卡（或
  `--device cpu`、`--gpu-tier cpu`）时在 CPU 上跑，约为音频时长的五分之一，跑到这一步时会提示。
  ⚠ 已知短板：一支麦克风录的远场多人会议上，漏检比 DiariZen 多。
- `diarizen`（⚠ **CC BY-NC 4.0，仅限非商业使用**）与 `sortformer`（要先用 `tools/sortformer_export/` 自行导出）只为研究保留，
  可以显式指定；指定了就不回落，满足不了会提示并跳过。
- **产物**：`-diar.json` 是说话人时间线。⚠ **别当中间文件删**：同一输入、同一执行路径重跑逐位相同，但输入稍有变化（重新编码、
  位深转换）就可能换一个答案（早先在 Sortformer 上实测：约一半的文件会变，变了的中位约 7% 的字幕），所以它是留着复用的产物；换后端、升级都不会让已有的
  时间线重算，想要新结果就删掉它重跑。`-stable.json` 每段多一个 `speaker` 字段；`-annotated.csv` 新增一列 `spk`；
  `-diar-evidence.npz` 是聚类算出来的声学证据（置信标那部分每小时约 5–6 MB），可删，但删了以后重新挂标签就没有置信标（已写进 `-stable.json` 的不受影响），要连 `-diar.json` 一起删才会重算。
- **一条字幕可以有两个说话人**：合并的行、VAD 没切开的轮换、真正的抢话都会同时标上。判断阈值用 VoxConverse 与 AliMeeting 两份
  公开真值标定。有意不藏第二个人：删掉重复是一次点击，缺一行要重新定位并搬运。
- **逐行置信标**（默认后端）告诉校对的人先看哪些行，见[逐行置信标](docs/manual/guide/diarization.md#读懂-spk-列)：`spk` 列里 `s3?` 表示
  没把握、先看，`s3?(s5)` 另附一条备选轨，`s4*` 表示这一行原本漏检、补上了 s4；`-stable.json` 每段 `speaker` 里对应 `mark` 字段。
  日语素材上约四分之一的行被标为没把握（附和不打标）。⚠ 只在日语素材上拟合过，其他语言效果难以保证。研究用的两个后端不出标，
  `?` 在那里表示两条轨占这一行几乎一样多（`s1?+s0`）。
- **`--speaker-tracks srt|ass|both`** 导出分轨：每个说话人一份 SRT，或一份含全部的 ASS（重叠就是同一时间的两条），或都要。
  一行有两个说话人时在两份轨里各出现一次；补上的漏检行进补上的那条轨，不落进 `other`。每次导出先清掉上次导出的文件。
- `--diarize-max-speakers N` 限制最多分出几个说话人。⚠ **默认关，建议别开**：设成真实人数 + 1，24 个文件里 23 个变差——多出来的轨
  往往是嘉宾、游戏里的角色配音、背景里的人声，上限一紧它们只会被并进某个真人的轨里。
- `-diar.json` 与 `-stable.json` 的元数据里另记几项只作参考的数字（不改任何标签）：单人还是多人的证据比 `single_speaker_log_bayes`
  （⚠ 未标定，跨文件比要看 `_per_embedding` 那个）、每对轨同时发声的比例、第四忙的轨占全部说话时间的比例；以及每条轨一段
  「这个人在单独说话、最像他自己」的时间区间 `samples`——想知道 s1 是谁，照着这个区间听十秒最快。
- ⚠ `s0`、`s1` 是轨编号，不是人，只在同一次运行内有意义。

### LLM 说话人裁判（`--diarize judge-text` / `judge-audio`，默认关，仍在开发中）

在 LLM 纠错阶段里、纠错窗口之前，让模型按纠错窗口（一个纠错窗口一次调用）逐行复核声学层的说话人标签，读字幕判或边读边听，说明见 [LLM 说话人裁判](docs/manual/reference/asr-and-diarization.md#三个-pass)：

- 裁判的模态由 `--diarize` 这一档定（`judge-text` 读字幕判，`judge-audio` 边读边听），与纠错是不是纯文本无关。
  只跑到 `raw-srt` 时开了裁判档会提示一行（裁判在 LLM 阶段）。
- 被挪过的行在 `spk` 列里写成 `s7<s3`（左边是裁判定的轨，右边是声学层原来的格）；裁判新建的轨接着声学层的轨号往下编，窗口按顺序判时可以跨窗口接着用。分轨导出跟着裁判走，单轨 SRT 不变。
- 开了它时，背景调查顺带列出开口说话的人，连同知识库里的主播一起交给裁判当候选；名单外认得出的人裁判也可以写。
- 一整个窗的回答放不进输出上限（或输入超限）时，裁判照纠错的做法把这一窗对半拆开重判，只拆一次；半窗还放不下就保留声学标签。
- 结果另存为 `-speaker-judge.json`（和 `-diar.json` 一样别删：再问一次答案可能不同）；删掉它就回到声学标签。
- 已经跑完的任务再开它，只补裁判、改写 `-annotated.csv` 的 `spk` 列，不重跑纠错。
- 效果（纯文本验收，GPT-6.1 Sol）：声学层把几个相近的声音并进一条轨的素材上挂对的行多出了二三十个百分点（只量过 3 个窗，其中 2 个调 prompt 时用过）；普通对谈节目上与不开持平。⚠ 带音频（`judge-audio`）这条在生产代码上还没验证过。

### 只想了、没写出答案的回答，用量里不再丢掉思考 token

Gemini 的回答在思考阶段就撞到输出上限时，可能只报思考 token、不报正文 token；任务报告以前把这类回答的思考 token 记成 0，现在照实计入。

### 纠错与准备任务的提示修正

逐份冷读模型实际收到的 prompt 后，修掉几处会让模型交错或白费功夫的说法：

- 先请求、再交付的纠错窗口，交付那一轮不再要求一个契约里没有的 `<singles>` 块（长窗口可能因此写超输出上限）。
- `--style auto` 的快速单窗口，提醒里写明首条回复要交风格选择，不再同时叫模型直接交终稿。
- 透传词条（keep）能写哪些名字，提示与实际放行的范围一致：准备任务也认预注入的条目，窗口认本窗口的条目详情。
- 提示里不再出现内部变体代号；没有内容的「前置轮分析」段不再注入。
- 共享审核（`knowledge.share review`）：要核实的 claim 在 prompt 里用 `@v1` 这样的短句柄列出，模型只写句柄和网址；句柄对不上的那条外部印证会被丢弃，终端多打一行 `evidence dropped, unknown claim handle`。
- ⚠ `PROMPT_VERSION` 升到 v93：已提交的纠错窗口与准备结果在续跑时会重做（设计如此）。
- 纠错提示里那个「缩窄合并」示例不再示范超过 4 秒的合并；先请求、再交付的窗口说清首条回复里各块写什么，要选风格时把风格选择也列进去。
- 知识更新与知识库修复里，模型能给条目名本身登记常被听错的写法（以前只能给条目下的术语行登记）。
- 知识更新与知识库修复里，模型现在也能改、删条目头的 `[别名]` 行（以前只能加）：整行改写、留空或删除这一行都会照着改别名；只看得到的那些别名受影响，还在攒佐证、不对模型显示的别名不会被动到。模型删掉你加过的别名时，条目里照常出人改版注记。你自己在 `rendered/` 里改 `[别名]` 行时，全角逗号现在也算分隔，`—` 这类占位符不再被当成别名；名字本身带顿号或逗号的（如『彼女、お借りします』）显示为「彼女、お借りします」，这样写就不会被拆开。
- 知识更新改写一条术语行、或你在 `rendered/` 里改术语行时，还在攒佐证、不显示出来的别名不再被当成删掉而丢失；只有看得到的那些别名跟着别名列增删。
- 知识库的几种维护会话（校验、共享审核、共享冲突修复）只拿到各自用得上的判断规则与操作说明，提示更短；共享冲突修复不再看到它做不了的操作。

### agy 的工具会话按 FineSub 的设定运行

用 agy 跑不带音视频的任务（准备任务、知识更新、`--llm-media text` 的纠错窗等）时，agy 一直没认出 FineSub 给它的 agent 设定，悄悄换成了它自己的默认设定：模型多看到十几个用不上的工具，每次请求多带约 1 万 token。现在改成 agy 认得的写法，模型只看到任务要用的那几个工具；agy 再忽略这份设定时，这类任务会直接报错，不再悄悄换掉；带音视频的任务（以及其它走一次性打包输入的调用）只给一条警告、照常运行（agy 是音视频唯一的路）。改动后第一次运行会重新登记 agy 的受控 project。

### agy 改用 Sonnet 5.5，Opus 换到 5.5，思考档可以调了

Antigravity（agy）下架了 Opus 4.6，FineSub 的 agy 那几行随之更新：

- `agy-hybrid`、`agy`、`agy-fast` 三个预设里原来排在文字任务前面的 Opus 4.6，换成 **Sonnet 5.5**，位置不变：
  文字窗口先给它，带音视频的窗口照旧落到 agy 的 Gemini。
- **Opus 5.5** 也能用，但不在任何出厂模型组里：用 `--llm-model local-agy-opus-5_5` 点名，或列进自己的模型组。
- agy 的 Claude 现在跟 Gemini 一样按任务的思考档（high / medium / low）调用；`[llm].local_agent_reasoning_effort`
  对它们也生效了。agy 没有 `xhigh`，填 `xhigh` 时按 `high` 发（以前发给 agy 的 Gemini 会直接失败）。
- Sonnet 与 Opus 共用 agy 的同一份 Claude 额度，和 Gemini 那份分开。
- ⚠ **需要 agy 1.2.16 或更新**（低于它启动时会提示 CLI 过旧）。
- ⚠ 如果你在 `config.toml` 里按名字绑过 `local-agy-opus-4_6`，改成 `local-agy-sonnet-5_5`（出厂预设现在用的）或
  `local-agy-opus-5_5`——旧名字已经不存在了。

### 不指定 `--style` 时由模型挑一套风格（`--style auto`）

- **新增 `--style auto`**：把库里所有风格条目的简介、作者、适用范围列给模型，由它按素材挑一套。**没有给 `--style`、配置里也没写时
  就是这一档。** 库里只有 `default_style` 或一套风格都没有时没什么可选，不多花调用、不告警，结果与以前相同。想固定用某一套，继续用
  `--style <名字>`；不想用风格就写 `--style ""` 或 `--style-mode none`。给条目写好「适用范围」这一行，它就是被挑中的依据。
- **模型必须明确选**：对不上专门的那几套风格时，它要明确选 `default_style`（库里没有 `default_style` 时可以明确选「不用风格」）。
  漏选或选了库里没有的名字会让它重答，重答几次仍不合格，这次任务就失败，不会悄悄换成某个默认值。选中的那套在
  `--style-mode update` 下可以写回，包括它明确选中的 `default_style`。
- **谁来选**：普通流程由准备阶段选；要分块准备的超长素材每一块各投一票，得票最多的那套胜出（打平时依次看哪套被用得多、哪套最近
  改过、名字顺序），票数写在任务产物的 `style_selection` 里。快速模式由整段任务在请求回合里先选再翻（本来没有请求回合时为选风格多一次模型调用）；全 agent 链下
  由 agent 先读选中那套的全文再翻。
- **`--llm-difficulty efficiency` 下不让模型选**：沿用这个任务已经定下的风格，没定过就用 `default_style`（有的话）并记成这个任务的
  选择；在命令行显式写 `--style auto` 会报错，配置文件里写的 `style = "auto"` 在这一档按上面的规则处理。
- **选择属于任务，续跑不会悄悄换风格**：换了难度档、只跑过准备阶段（`--research-only`）后再全跑、或去掉了上次点名的 `--style`，
  续跑用的都还是这个任务当初定下的那一套，并按当时的知识库版本渲染风格正文——两趟之间有人改写了这套风格，已完成与未完成的窗口
  也不会用上两套规则。
- **每次任务确定用哪套风格时都会记一笔**（自动选的、`--style` 点名的、默认的 `default_style` 都算），之后用来破平局，也会出现在
  知识库报告里。只是读过、没被选中的风格不算。
- ⚠ 默认的 dry-run（不加 `--execute`）不调模型，所以不预演这一步：要知道实际会选哪套，得真跑一次再看产物里的 `style_selection`。
- 参考资料导入（`reference_ingest`）也跟着变：不指定 `--style` 时由模型挑，`--style-mode update` 时写回挑中的那套。

### 风格约定站不站得住，有数可看

- **带精修字幕回写风格时，AI 会顺带判一下这套风格的每条约定**：精修遵守了还是推翻了，并指出是哪一行精修字幕；
  指不出、指错的判断直接丢弃。判断记在知识库里，不改动条目，也不随共享上传。
- **`knowledge.report` 多了「style 约定的精修对照」一节**：每套风格逐条列出被遵守 / 推翻的次数，以及被多少个任务
  用过（库里还没有任何使用记录时显示「未记」）。只供参考，不会自动删掉任何约定。

### 知识更新可以改写条目简介

- **AI 在知识更新与整理时可以改写条目的简介**（标题下面那一行），以前它只能新建条目时写一次。改写只收一行、不能为空、
  不能以 `#` 开头；新建条目时的简介也按同样的规则检查，不合规的提案会被跳过并记在报告里。知识更新不会改风格条目的简介。
  你认可过的简介被改了，条目头的注释照常给出你那一版。
- **共享库拉取后的简介与条目名冲突也交给 AI 判断**（`share conflicts --repair`），以前一律留给你手工处理；改名与已有条目重名时不生效，冲突留给你。只有已删除条目上的冲突和其余条目层字段仍由你决定。`share conflicts --repair --execute` 会先把你在 `rendered/` 里还没收进库的改动收进来，再让 AI 判断。

### 知识库里 AI 改过你写的行时，你看得见原来那一版

- **AI 改写或删掉了你改过的知识库行时，`rendered/` 文件和 `knowledge show` 会在那一行下面加一行注释**，写着你
  最后认可的版本（`<!-- 人改版 r41（行 3f2a9c1b）：… -->`）；被删掉的行在原小节里留一条同样的注释。条目名、简介和
  条目的别名算一个整体，改了其中任何一处就在简介下面给出你认可的那一组。要恢复，把注释里的内容抄回正文即可；AI 看不到
  这些注释。
- **AI 只是添了别名时不出注释**：你认可过的别名都还在（AI 只追加、或只换了顺序）就不算改动；删掉或改掉其中一个才出注释。
- **新命令 `knowledge ack <条目> [行号]`**：接受 AI 的版本，清掉那一行的注释；不写行号就是该条目所有带注释的行。
- **AI 合并两个条目时，会把要留的行原样挪过去**，不再在新条目里重抄一遍；你改过的行带着注释到新条目，并写明「迁自「原条目」」。
- **只改了首尾空格不再算一次修改**：`knowledge edit` 和 `rendered/` 回写遇到这类改动不再写出修订。

### Codex 跟随你自己选的 provider；代理设置会传给 agent 工具

- **FineSub 调用 Codex 时，走的是你在 Codex 自己的配置里选的 provider**（`~/.codex/config.toml` 的
  `model_provider`，例如经本机代理在几个账号间轮换）。以前 FineSub 为了不受你的个人设置影响，整份忽略那份
  配置，连带把 provider 也丢了，所有调用都悄悄改走 Codex 直连登录的那一个号。其余个人设置（MCP、插件、
  模型选择等）仍然不影响 FineSub。
- **本机代理没开时，Codex 会在调用前被标为不可用**、改用别的后端，并说明「你配的 provider 连不上」；以前这种
  失败会被当成额度用尽，把 Codex 停用 2 小时。
- **代理与证书相关的环境变量**（`HTTP_PROXY`、`HTTPS_PROXY`、`NO_PROXY`、`SSL_CERT_FILE` 等）现在会传给
  agent 工具，在代理后面也能用。
- Codex、WorkBuddy、Antigravity 会把你的全局规则文件（如 `~/.codex/AGENTS.md`）塞给模型，且没有开关能关；
  FineSub 现在在开场说明里请模型只按任务的要求回答。dsh 的那份（`$DSH_HOME/AGENTS.md`）不再进入 FineSub 的调用。

### 本地 agent 交稿后不再多发一次请求

本机 agent（agy、WorkBuddy、Claude Code、Codex）在单任务的工具会话里交稿、被接受之后，以前还会再向模型发一次请求，只为回一句「已提交」；这时刚写完的答案作为新内容进上下文、吃不到缓存，在 agy 的一个纠错窗口里这一次就是约 2.8 万全价的未缓存输入（约占该窗未缓存输入的三分之一）。现在 agy、WorkBuddy、Claude Code 一被接受就结束，这次请求不再发生；用量照常记账，按它每次请求自己报的数补全。Codex 只在最后报一次用量，提前结束就记不上这次调用的用量，所以默认照旧。`config.toml` 的 `[llm] local_agent_exit_on_accept` 可设 `on`（Codex 也提前结束，用量记为未知）或 `off`（全部恢复旧行为），默认 `auto`。

### 本地 agent 的 token 合计漏了缓存

任务报告里 WorkBuddy 与 Claude Code 的缓存读取一直记成 0，agy 的未缓存输入几乎全记成 0——三家报用量的口径不同（输入里含不含缓存、缓存叫什么），换算只认一种。现在按各家口径分别换算：未缓存是全价付的那部分（含缓存写入），缓存读取单列。Codex 原本就对。

### 排查用：保留本地 agent 的全部现场

`config.toml` 的 `[llm] local_agent_keep_episodes = true` 让每次 agent 调用的现场一律留下（默认只留失败的、且有名额上限），Codex 同时保留它自己的会话记录。磁盘不封顶，查完关掉。

### 本地 Codex 在 `resume` 会话档位下收不到任务

把纠错格的 `agent_session` 设成 `resume` 并绑到本机 Codex 时，从第二个窗口起，续上的会话收不到这一窗的
任务，Codex 只会回答「未收到输入」，直到重试用尽、换新会话才交出结果，等于每窗白打几次调用，有时整条
任务失败。原因是 Codex 续会话时只在 prompt 写成 `-` 时才读标准输入。现在续会话时 prompt 与任务一起走
标准输入。出厂默认的 `per-window` 档不受影响。

### 知识库：长条目可以按节拆成子条目，一整节也能挪到别的条目

- `common` 类条目过长、某一节又特别大时，知识更新可以把这一节拆成子条目「条目·节名」（如 `原神·角色`）；手动拆用
  `python -m finesub.llm.knowledge split <条目> <节> --intro …`。行原样挪过去，历史与人改过的记录都在；两个条目头部各写一行
  「子条目：…」「属于：…」。主播与风格条目不能拆。母条目改名时子条目跟着改名。
- 知识更新可以把一整节挪到另一个条目（新建条目后把一块内容挪过去），不用删了重写。
- 拆分的建议只在条目过长、且这一节够大、以术语为主时才出现在提示里，先压缩、满足条件才拆。
- **共享知识库**：子条目的母子关系随共享导出。含子条目的共享库需要新版的客户端与服务端——旧版拉到这种快照会整份拒收，旧版服务端也会拒收这种推送。

### 知识库条目的长度：注入上限提到 6000，块满时只削最长的，过长时要求压缩

- **单条上限从 4000 提到 6000**（三个类别一样，写在各自的模板里），超过的按行截掉尾部，条目名、简介、`档案` 与
  更新日期总会保留。
- **块满时「最长的先让」**：以前按顺序装，排在前面的长条目会把后面的挤掉；现在短条目整条进，只削最长的几条。
  知识更新时，本次要更新的风格条目先分（最多占半块）。块末说明写到「哪个条目的哪一节少了几行」。
- 知识更新预取的词条块上限从 40k 放大到 60k token。
- **风格条目超过 6000 也照写**：以前超了只准改短或删行（人手改也拒），现在不拦，纠错时注入的风格按行截到 6000。
- 被预算整条丢掉的词条，模型看不到，也就不能再 `keep` 到下一个窗口；纠错窗口产物里的 `injected_entries` 现在只列真正注入了的。
- 条目超过 5000 token 时，知识更新、agent 的整条读取与知识库修复会话里，该条目顶部会出现一行提示：「建议至少删减 X%，
  删得更多也可以」，X 按条目当前长度换算（5000 约 20%，8000 约 50%）。纠错时不出现。
- 要压缩的条目在知识更新里整条给模型看，超过 6000 也不截，否则模型压不了看不见的行。
- `python -m finesub.llm.knowledge.report` 多一节「超过注入上限的条目」。

### 共享知识库：库里挪到别的条目下的行，拉取后不再两边都有

共享库把一行从一个条目挪到另一个条目后，`share pull` 以前会在新条目下另建一行、旧条目下那行留着，于是同一行在你的库里
出现两次。现在拉取会把你这边的那一行一起挪过去（挪走再挪回也跟得上），拉取摘要里多一项「moved」。在你这边被挪到别的
条目下的行——你手动挪的，或知识更新合并、拆分条目时挪的——留在原处，不被拉回去；挪进你自己建的条目、或挪进的条目
在你这边已退役的，同样不动，也不会多出一份。你这边挪过、共享库又挪到另一个地方的行，拉取摘要会提示一句「local kept」。只跟随同一个共享库认得的条目；别的库报出同一个编号挪不动你的行。

另外修了一处：知识更新在同一批提案里新建一个条目、再把别的条目里的行挪进去时，挪动以前会因「条目不存在」被跳过。

### 自建共享服务端：审核时一条回复读不了，不再中止整批

`share review --execute` 逐项跑审核会话时，某一项的回复解析不了（缺 `<review_verdict>` 块、JSON 坏掉、结论不在
approve / approve_tentative / reject 里），现在只算这一项失败：打出原因、释放它的租约，其余项照常审。以前整批报错退出。

### 日志少了三类误导信息

- **分离阶段不再报 `CUDAExecutionProvider not available in ONNXruntime, so acceleration will NOT be enabled`**。
  这条来自第三方分离库，只说 ONNX 模型没有 GPU 加速；FineSub 用的人声分离模型走 PyTorch，GPU 实际在用
  （出现这条时 torch 已经检测到了 CUDA），看到它会误以为没开加速。
- **字幕行宽超限不再逐条报警告**，改成一行汇总：按段内最长行分档（26-30、31-35、36-40、41-45、46+ 字），只列
  有内容的档，写出每档的字幕编号。原始字幕（raw）是还没排版的 ASR 原文，一部 98 分钟的素材就报了 168 条，把真正的
  问题淹掉了，所以它只看远超的部分：不列 26-35 字的，从 36 字起分档。最终字幕、独立的 json→srt 转换列全部档位。
  这行在 `--log-level quiet` 下不显示。
- **LLM 纠错不再报「开关组合未标定 / 未重新标定」**。这两条说的是输出预算系数有没有实测过，是开发侧的标定台账，
  不影响这次运行怎么做，也没有用户能采取的动作。

### LLM 纠错的判据与输出预算

- **大半是歌的短片不再被 LLM 纠错判失败**：以前一个窗口丢弃超过一半的句子就当作模型没读正文、打回重来，
  几句话的短片里丢掉唱段也会被拒，重试用尽后任务停下。现在改成「留下的句子太少才拒」：40 句以上的窗口最多只留
  10 句才拒，更短的窗口门槛随之降低，20 句及以下只在一句不留时拒。
- **带音频 / 视频的 LLM 纠错，输出预算不再按媒体加码**：输出系数里的音频 +0.5、视频 +1.0 两项删掉了（剪辑只占输入，
  实测输出长度主要看模型与推理强度）。效果是快速模式能接的素材稍长一些（音频约 +11%）；常规窗口多数情况仍由
  `max_window_subtitle_tokens`（默认 10000）定，视频窗口会从约 9000 放大到这条护栏。

### 不联网的 LLM 纠错也能按窗口请求知识库词条

`--llm-retrieval none` 或 `native` 时，以前只有准备阶段一次选定的词条能进每个窗口，快速模式（没有准备阶段）则一条都进不去。
现在只要知识库开着且不是空的，每个窗口都可以先向 harness 要它需要的词条再交付，和 `local` 一样（只是不搜索）；`native` 下
模型照旧用自带搜索。代价是窗口提了请求时多一次调用。窗口之间透传的词条上限随之从 12 条改为 8 条，并由模型点名保留哪些。

### 免费的联网纠错（2.5 Flash）不再每次都被拒

给免费用户的 `--llm-retrieval native` 出路（打包的 `gemini-native-search` 组，即 2.5 Flash）以前每次调用都被 Gemini 以 HTTP 400
拒绝：FineSub 按输出上限的比例算出的思考预算（26214）超过了 2.5 Flash 的上限（24576）。现在模型事实表里给它写明了三档预算
（24576 / 16384 / 8192），自己接的 2.5 系模型也可以这样写，见[模型路由与自定义端点参考](docs/manual/reference/routing-and-custom-models.md)的「常用配置键速查」。

### 预设可以带纠错开关的默认值

`[llm.presets.<名>.defaults]` 可以写 `media` / `retrieval` / `difficulty` / `continuity` / `knowledge` 的默认值，例如给只绑纯文本模型的
预设写 `media = "text"`，就不用每次在命令行补 `--llm-media text`。命令行上写了的值优先；预设给的值与手写同一个值效果相同，
作废已完成进度的范围也相同。写法见[模型路由](docs/manual/guide/model-routing.md)「核心开关一览」。

- **只写 `--llm-difficulty efficiency` 不再报错**：以前必须连写 `--llm-media text --llm-retrieval none`，现在没写的媒体与检索
  自动取 efficiency 钉死的值；写了冲突的值仍然报错。
- 出厂的 `agy` 预设默认改用 agy 自带的联网搜索（`retrieval = "native"`）：这份预设本就给不想管 API key 的人用，而 `local`
  检索需要 Exa / Gemini Free / Tavily 的 key。命令行写 `--llm-retrieval local` 可以换回。
- 停在 `raw-srt` 的运行现在也会检查这几个开关是否冲突（例如 `--llm-difficulty efficiency --llm-media audio`），
  以前要到 LLM 阶段才报。
- 每次纠错任务在产物目录写一份 `resolved-switches.json`，记下五个开关最后的取值和来源。
- `finesub` 的任务记录里，这五个开关只记命令行上写了的，另有 `resolved_switches` 字段指向上面那份文件；
  以前没写的也按内置默认记上，有了预设之后那会记错。

### 知识库 `--knowledge collect` 改名 `read`，只读不采

默认档原来叫 `collect`，除了读知识库，还让每个窗口和准备任务多输出一段知识反馈块，而这些反馈只有任务后更新知识库时才用得上。
现在默认档叫 `read`：读索引、注入词条，不再要反馈块（每窗少一段输出）；`update` 照旧采集反馈并在任务后更新。
命令行写 `--knowledge collect` 会报「无效取值」并列出 none / read / update；manifest 行里写会提示已改名为 `read`。先用 `read` 跑、事后再单独跑 `knowledge-update` 时没有反馈可用，更新照样进行，只是提示变少。

### 快速粗纠预设与命令行选预设

- 新增两个出厂预设，给很长的输入做一遍简单纠错、方便找亮点：`agy-fast`（只用 agy，额度用完就停，不转到 API）与 `fast`（只用 API）。
  两者默认 efficiency、4 个窗口并行；写法与模型见[模型路由](docs/manual/guide/model-routing.md)「出厂五个预设怎么选」。
- 新增 `--llm-preset <名>`，这次运行换一个预设，不用改 `config.toml`。
- `--llm-difficulty efficiency` 现在默认读知识库、注入风格（以前两者都不用）；`--knowledge update`、`--style-mode update`
  在该档报错，`config.toml` 里的 `style_mode = "update"` 在该档按 `read` 处理。不想用就写 `--knowledge none` / `--style-mode none`。
  参考资料导入（`reference_ingest`）的 efficiency 行也照常注入风格，并且不受这条限制：要学风格照样学。
- 预设的开关默认值可以写 `parallel_windows`（并行时同时跑几个窗口）。

### 准备任务笔记指错窗口时不再中止整个任务

准备任务给出的笔记若指向计划里不存在的窗口，本该丢掉这几条笔记、打一条警告后继续；这条警告的写法有误，
反而让整个 LLM 纠错任务崩溃退出。现在按原意只警告。

### LLM 纠错的两档重试可以写进配置文件

`--max-retries-per-window`（一条会话内的修复次数，默认 5）与 `--max-replacements-per-window`（换全新会话的次数，
默认 1）现在也能写在 `config.toml` 的 `[llm]` 里，命令行指定值优先。写法见[命令行选项与配置全表](docs/manual/reference/cli-options.md)「LLM 侧常用选项」。

### 运行环境自动核对与重建

运行环境里的文件被杀毒软件隔离、被清理工具删掉、或包被改了版本时，以前要等任务跑到用它的那一步才报一个
看不懂的错，`finesub setup` 也修不了。现在 FineSub 会把运行环境和依赖锁逐个文件对照：新装或升级后、
成功跑完一次之前每次转写前都查，转写失败后也查一次（`[runtime] integrity_check` 可改成每次都查或不查）。
对不上就先说明哪里不对、重建会去掉什么，再按锁重建；有别的任务在用运行环境时不重建。

- ⚠ **直接装进运行环境的包会在重建时被去掉**。需要额外的 Python 包，请装在运行环境之外，用环境变量
  `FINESUB_EXTRA_PYTHONPATH` 指过去；想完全自己管理运行环境的，设 `[runtime] auto_repair = false`。
- 以前装了原版 CTranslate2 会被自动换回补丁版，现在也一样；`auto_repair = false` 时则只提示、不启动任务。
- 新增 `finesub setup --repair`（按锁重建并逐个文件核对内容）与 `finesub doctor --verify-hashes`。
- 重建时若发现缓存里的那份也坏了，会清掉它重新下载。
- 说明见[本机 Agent、运行环境与 Key 池参考](docs/manual/reference/agent-and-runtime.md)「运行环境核对、重建与新版本提醒」。

### 装在中文路径下时，模型文件报「不存在」

中文 Windows（系统代码页 GBK）上，FineSub 装在含中文的路径下（最常见的是中文用户名，默认目录就在
`C:\Users\<用户名>\...` 下）时，silero 辅助会报 `open file failed ... silero_vad.jit`「文件不存在」，其实文件在。
原因是底层库按系统代码页解读路径。现在 FineSub 启动转写时把这一点切到 UTF-8，TorchScript 模型改为由 Python
打开文件再交给 torch，说话人分离的模型也一样；ASR 模型（CTranslate2）本来就按 UTF-8 正确打开含中文的路径，不依赖这个切换。⚠ 这次修复还没在中文 Windows 上
实测；如果仍然报错，把 `FINESUB_HOME` 设到纯英文路径（例如 `D:\FineSub`）可以绕开。

### 本地 Claude Code 自动用最新的 Opus / Sonnet / Haiku

走本机 Claude Code 的几个目标，现在按系列名（opus、sonnet、haiku）调用，由 Claude Code 自动选该系列最新的模型，
不再写死版本；Opus 因此从 5 换到 5.5。目标名（如 `local-claude-completion-opus-5`）不变。

### agy 升级到 1.2.13 后，从安装版运行时读不到任务文件

agy 1.2.13 开始自己检查文件读取权限，工作区以外的文件没有授权就拒读，这一轮随之结束、没有回答，FineSub 会报
权限不足并换下一个后端。从源码 checkout 运行不受影响（运行目录在系统临时目录下，agy 不拦）；安装版和显式
指定了运行目录时会碰上。现在 FineSub 给自己的 agy project 授予读取权限；能读哪些文件仍由 FineSub 的检查决定。⚠ 这项修复没有在 FineSub 上
真机验证，依据是同一版 agy 在另一个工具上的实测。

### Codex 本地 Agent 换到 GPT-6 Luna 与 GPT-6.1 Sol

Codex 的两档换成 **GPT-6 Luna / GPT-6.1 Sol**，GPT-5.6 Terra 拿掉。窗口与思考档不变。
⚠ **需要较新的 Codex CLI**：0.147 上服务端会拒绝 GPT-6（报「not supported when using Codex with a ChatGPT
account」），GPT-6.1 Sol 到 0.160.0 的模型目录里才有——用 `npm i -g @openai/codex@latest` 升级。低于 0.160.0 时启动会提示 CLI 过旧。
⚠ 如果你在 `config.toml` 里按名字绑过 Codex 的 target，把 `local-codex-*-gpt-5_6-luna` 改成 `local-codex-*-gpt-6-luna`，
`local-codex-*-gpt-5_6-sol` 改成 `local-codex-*-gpt-6_1-sol`；绑 Terra 的换成
Luna 或 Sol——旧名字已经不存在了。

### 知识库：条目名不能再把文件写到 `rendered/` 之外（安全修复）；冒号、斜杠可以照原名写

条目名就是 `rendered/<类别>/<条目名>.md` 的文件名。以前只有「新建条目」检查它，于是模型的改名提案、
手改标题、以及从共享库拉下来的条目，都能用带 `../` 或盘符的名字把文件写到知识库之外——包括覆盖
仓库里的 `AGENTS.md` 这类会被编码 agent 当指令读的文件。现在**所有**设条目名的地方都查同一条规则，
文件名则由条目名换算，不再直接拿来用：

- **条目名**不能含竖线 `|` 与控制字符，首尾不能有空白，不超过 100 字，也不能以 `style/`、`common/` 这类「类别名/」开头。
  不合规的改名提案会被跳过并写明原因，拉取时整份快照被拒、什么都不写。条目下的各行不受影响。
- **冒号、斜杠、问号这些字符可以照原名写了**（`Re:ゼロから始める異世界生活`、`Fate/stay night`；以前新建时会被拒）：
  `rendered/` 里的文件名会把它们换成全角同形字（`Re：ゼロ….md`），文件里的标题仍是原名。`CON`、`NUL` 这类 Windows 设备名，
  或换算后仍放不进文件名的，改用内部 id 当文件名。
- `--style style/某字幕组` 这种「类别/名字」的写法照旧，只有斜杠前是类别名时才算。

### 共享知识库：快照带维护者签名，拉取只认签过名的

以前拉取只验「这份快照接得上服务器之前说过的」，而拿到信箱口令的人就能往后接任何内容。现在维护者
发布的快照带签名，**没签名或签错的快照一律拒绝**、什么都不写。内置共享库的公钥随程序发布，开箱即验。
别的库：第一次拉到带签名的快照时客户端记住那把钥匙，之后只认它；维护者真的换钥匙时（会通知你）加一次
`share pull --accept-new-key`。自建库的维护者可以直接给你公钥，写进 `config.toml` 的 `[share] signing_key`
就从第一次起只认它。从没签过名的自建库照常能拉，只是会提示一句。

**自建库的维护者**：先 `share keygen --out <文件>` 生成一次钥匙（私钥留在本机），之后 `share relay` 发布快照
要带 `--signing-key-file <文件>`——不带就报错不发（`--no-publish` 只搬投稿）。步骤见
[自建共享库](docs/manual/guide/share-server.md) 的「签名密钥」。新增依赖 `cryptography`（在 `[harness]` 里）。
⚠ 因此这一版的依赖锁变了：用命令行壳装的**托管运行时会在更新后重建一次**（几分钟的重新解包，通常不用
重新下载——包都从本地下载缓存里硬链接出来，只有锁里变了的那些要下），之后照旧。

### 共享知识库：一轮安全加固

- **共享库地址必须是 `https://`**（本机测试的 `http://127.0.0.1` 除外），服务器发来重定向时直接报错、
  不跟过去：口令在请求头里，明文 http 或跟着重定向走都会把它交给别人。
- 维护者的 `share review --post` **一次只交一项**（要带 `--queue-id`），提交前把结论和 AI 给的出处列出来
  等你确认；`--yes` 免问。`--override-thresholds` 同样只对这一项。
- 自建的**整台服务端**：维护者口令只从 `--maintainer-token-file` 或环境变量 `FINESUB_SHARE_MAINTAINER_TOKEN`
  读，不再收 `--maintainer-token`、也不再自动生成打印；systemd 模板改用 `LoadCredential`。注册加了每日
  上限与闲置回收，快照按版本缓存并支持 304；只接受以 localhost 相称的请求——Caddy 模板与 Tunnel 命令
  已相应更新，照 `deploy/share-server/README.md` 改。贡献者口令只存哈希（旧库启动时自动迁移）。
- **信箱 Worker**：同一 IP 每天最多注册 3 次；被拒、过期的投稿不再永久占注册名额，处理完的投稿正文会清掉、
  旧记录定期删除；贡献者口令只存哈希（首次启动自动迁移）。要生效得重新 `wrangler deploy`。

### LLM 纠错：命令行与管线走同一条路

`python -m finesub.llm.correction_translation` 以前自己编排一遍纠错任务，和管线里的那份不完全一样，
修 bug 时常常只修到一边。现在两边（连同参考素材导入）是同一个任务，所以行为对齐到了管线那边：

- 命令行 `--execute` 遇到已有的 `-translated.srt` / 最终 SRT 会**跳过**（欠着的后处理与 `--knowledge update`
  照做），不再重跑窗口。要重跑就删产物，和管线一样。
- 命令行的运行也会把耗时记进 run metadata。
- 管线续跑时，如果上次留下了译文但知识库更新（`--knowledge update`）没做完，这次会补上；以前直接跳过。
- 配置互相矛盾（比如 `efficiency` 档配 `--knowledge update`、`--refined-srt` 却没开 update）现在在
  识别开始**之前**就报错，不再等 ASR 跑完。

### 开发者：git worktree 里的运行不再往主仓知识库记命中统计

从源码的 git worktree 里跑纠错，本来就不会自动更新主仓的知识库；但「这条词条命中了 / 给模型看了 /
进了译文」这类统计事件一直照记。现在它们也一样跳过（运行开始时告警一次），`FINESUB_KNOWLEDGE_WRITE=1`
放行。反过来，在 worktree 里用 `--knowledge-root` 指向**别的**目录时，更新与统计都照常写——以前
只要身在 worktree 就一律不写。

### Linux、AMD 显卡与 macOS：源码装法可以跑了（实验）

FineSub 以前只认 Windows + NVIDIA。现在：

- **AMD 显卡**（装 ROCm 版 PyTorch）：人声分离、silero 辅助与第二模型校验会用上卡。Windows 上要用
  `pip install -e ".[asr-win-rocm]"`——AMD 的 Windows 版 PyTorch 停在 2.9.1，用 `[asr]` 装会被换成不带
  ROCm 的 PyPI 版、显卡静默用不上。判断「这张卡有没有内核」
  按 AMD 的规矩走（架构在不在构建列表里，`HSA_OVERRIDE_GFX_VERSION` 生效）；有核显又有独显、而 0 号不是
  显存最大的那块时，会提示用 `HIP_VISIBLE_DEVICES` 选卡。识别要用打过补丁的 CTranslate2 的 ROCm 版。
- **Linux + NVIDIA**：CTranslate2 需要的 cuBLAS 会自动从 CUDA 版 torch 带的包里加载，不用设
  `LD_LIBRARY_PATH`。
- **silero 辅助按它自己的后端决定放哪**：它是 torch 模型，以前却跟着识别（CTranslate2）的判断走——
  在 A 卡上识别一旦回退 CPU，它也跟着上不了卡。现在只有「你要不要用显卡」和「torch 能不能用这张卡」
  两件事决定它。N 卡上两种判断本来就一致，行为不变。
- **macOS（Apple Silicon）**：个人数据放在 `~/Library/Application Support/FineSub`；目前只走 CPU。
- **非 Windows 平台的 `.env`**：以前是明文，现在密钥值同样替换为密文，文件权限设为仅本人可读。⚠ 这里只是
  **混淆，不是加密**，只挡不认识 FineSub 的扫盘工具。

托管 CLI 仍然只在 Windows x64 上自动装环境，但在别的系统上不再只丢一句「只支持 Windows」就退出——
它会说明托管的是什么、并给出源码装法那份文档的地址。

**有卡却用不上时不再一声不吭**：机器上装着 N 卡或 A 卡、驱动却报不出设备时（torch 装成了不带
GPU 支持的构建、驱动缺失或过旧、显卡被环境变量藏了），运行会提示一次并说明怎么查——以前这种情况
和「这台机器没有显卡」一样安静，区别只体现在慢上好几倍。

这些平台都只支持源码安装，等级是「实验」：跑在未经验收的平台与显卡上时，运行会提示一次，告诉你结果若有异常
加 `--device cpu` 对照、去哪反馈。提示不改变任何行为。平台对应的 patched CTranslate2 由 CI 构建（见本版第一条）。详见 `docs/manual/guide/resources.md`「平台与显卡支持」与
`docs/manual/guide/source-install.md`「其他平台」。

Windows + NVIDIA 的输出与之前逐字节相同。

### 旧版补丁 CTranslate2 在加载时就报错

补丁版 CTranslate2 缺少语气词检测所需的那部分时，以前每一段识别都会失败、被当作「这一组没有字幕」丢掉，
跑完一整趟交出几乎空的字幕。现在加载模型时就报错并指向 `ct2-wheel.md`。

### Codex 额度用完时不再被报成「请升级 CLI」

Codex 本地缓存的模型列表过期时，会先打一条读缓存失败的告警，再照常联网拉取、照常运行。FineSub 以前
一看到这条告警，就把整次失败报成「CLI 读不了模型目录，请升级」（`agent-ping` 里显示为登录问题），
哪怕真正的原因是额度用完这类跟 CLI 版本无关的事。现在只有 CLI 根本没开始运行时才这样判断；其余情况
照实报出 Codex 自己给的错误。

### 不再闪黑框

- FineSub 在没有终端窗口的环境里运行时（被其他程序在后台拉起），每次调用 agy 等本地 agent、ffmpeg 或
  git 都会闪一下黑色的控制台窗口，agy 调用频繁时尤其明显。现在这些后台子进程都不再弹窗。在终端里直接
  运行本来就不受影响。
- 用 Antigravity（agy）时也不再隔一阵闪一下：agy 大约每 15 分钟自己检查一次更新，检查时会弹出一个一闪而过的控制台窗口。
  FineSub 起的 agy 现在关掉了这项检查；你自己手动运行 agy 时，它仍会照常更新。

### 任务报告不再隐藏失败的调用；agent 没交答案时留下它说了什么

`task-report.md` 的「Fallbacks And Warnings」以前只单列两类失败（疑似 IP 风控、Gemini 文件 403）。
其余失败——比如本地 agent 领了任务却没提交答案就退出——这一节只会写一句「No fallback was
recorded」，读起来像一趟干净的运行。现在每一次失败的调用都会逐条列出来。

同一类失败以前还会在按 provider 汇总的 token 表里多出一行 `unknown / unknown`：一次调用、一串零。
那不是一个认不出来的 provider，而是失败发生在任何 provider 上报用量之前，这一行已拿掉；会话表里
对应的那一行照常保留。

本地 agent 没提交答案就退出时，它最后留下的文字以前一个字也不保存，于是分不清「它根本没写出答案」
还是「写好了却没交」，而这两种情况的处理办法正好相反。现在执行记录里会保留那段文字的末尾部分，
每一次这样的尝试也都会被标出来（以前重试过好几次时，决定失败的最后一次反而没标）。

这类会话的完整现场（它调过哪些工具、报了什么错、读到的输入）以前会在它退出的那一刻被删掉——程序
正常退出，看起来像成功。现在会留下来，最后一次尝试的现场还会带上审计包。它们单独占一个最多 10 个的
滚动名额，不会把其他失败现场挤掉。

联网检索（Exa / Tavily）的超时从 30 秒放宽到 60 秒。30 秒会切掉正要返回的正常请求：实测一趟
检索较多的任务里 15 次查询有 6 次超时，重试全部成功、耗时 24.5–30 秒，每次都白等了一遍。代价在
另一头：provider 真的卡住不响应时，一条查询要多等一阵才换下一家（最坏约 9 分钟，原来约 5 分钟）。

### dsh 0.1.5：新插件读过再放行，`agent-ping` 终于能探 dsh

升级到 dsh 0.1.5 后它多出的 8 个插件，FineSub 读过之后逐个处理，不再每次报插件漂移：四个会往
`~/.dsh` 里写会话历史缓存、三个会给官方 API 请求附带插件清单或上传会话日志，这 7 个一律关掉；
剩下的 `web-fetch-http` 是 dsh 抓网页正文的后端，和搜索工具一样**只在 `--retrieval native` 的调用里
打开**——关掉它不会让抓取工具消失，只会让模型一调就报错。旧版 dsh 照常可用。

`finesub agent-ping` 以前对 dsh 的每一行都报 `failed`，实际上从没调过 dsh；dsh 额度用光时 FineSub
自己也确认不了。现在探测会真发出那一句话。

dsh 0.1.5 把会话日志换了文件名，FineSub 因此读不到它的任何工具调用：任务报告里 native 检索明明搜过，
却写着「没有观察到搜索」。现在新旧两种文件名都认，抓取过的网址也会记进检索来源。

dsh 的最低验证版本提到 0.1.5-rc.1。还在用更旧版本的照常能跑，只是每个进程会提醒一次「比验证过的版本旧」；
升级：`npm i -g @deepseek-ai/dsh@0.1.5-rc.1`。

直连 DeepSeek 官方 API 的示例改成 `deepseek-flash`：官方 API 已经不认 `deepseek-v4-flash`。

### dsh / WorkBuddy 换成 V4.1 Flash，拿掉 hy4 免费线；Pro 仍保留

出厂 Flash 换成 V4.1：dsh 走官方 id `deepseek-flash`，WorkBuddy 走服务端 id `deepseek-v4.1-flash`（输出上限
128,000，积分倍率 x0.03）。WorkBuddy 同时拿掉 `hy4-preview` 那条免费池——产品配置里它已经按
积分计费，和付费孪生同一档。

Pro 仍在 catalog 里（dsh / WorkBuddy 各一行），组内排在 Flash（以及 WorkBuddy 的 glm）后面：目前全面不如
Flash，留着是免得以后升级又能用了再付一遍「加回来」的维护成本。`workbuddy-capable` 组由
`glm-5.3-flash` 领头、其后才是 `deepseek-v4.1-flash`，与 [`agent.md`](docs/manual/guide/agent.md) 推荐绑的那一行一致。WorkBuddy 剩下四行：`hy3`（仍有每日免费额度，
用光切 `hy3-x`）、`glm-5.3-flash`、`deepseek-v4.1-flash`、`deepseek-v4-pro`。额度仍是两份（hy3 自己的每日免费 + 其余共用积分）。

打包的 dsh / WorkBuddy 行不再手写 `[targets.*]`：catalog 一行自动长出不带搜索 / 带搜索一对 target。用户自己加的行仍是一行一个 target。

### 字幕停留时间可以在 `config.toml` 里调了

每条字幕结尾延长多少（默认 0.3 秒）、多短的空隙直接合上（默认 0.3 秒），以前只能改源码，现在写进
`config.toml` 即可：

```toml
[postprocess]
end_extend_seconds = 0.5
flash_gap_seconds = 0.3
```

延长照旧不会越过下一条字幕的开始和音频末尾。要让已有的字幕用上新值：删 `-raw.srt`，或只删成品
`.srt`（从 `-translated.srt` 重新生成，译文保留）。见 [调参](docs/manual/guide/tuning.md)。

### 长回答的 API 调用不再被 15 分钟超时切断

以前每次 API 调用固定等 15 分钟；而非流式调用要等整段答案生成完才返回，64k token 的回答在慢一些的
模型上光生成就要半小时左右，于是在对方还在写的时候就被断开、重试、从零再来。现在时限按这次**允许的
输出量**推算（软超时 = 3 分钟 + 输出上限 ÷ 25 token/秒，硬超时为它的两倍），小请求照样很快发现断连。

过了软超时连接**不会断**，日志先出一条 `llm-api-soft-timeout` 说还在等；结果之后到了就照常使用，并再出一条
`llm-api-late-response` 写明超出多少秒。只有到硬超时才真正断开——那是整次调用的截止，服务端一点一点
往外滴数据也拖不过它；运行中按 Ctrl+C 也会立即停下。

⚠ 代价：输出上限大的调用，一条完全无响应的死连接要更久才判定（最大 64k 输出约一个半小时）。三个数都能在
`config.toml` 的 `[llm]` 下调：`api_timeout_overhead_seconds`、`api_timeout_floor_tokens_per_second`、
`api_hard_timeout_factor`。

### manifest 里的值按类型严格检查，不再被悄悄换算

manifest 行里的值以前会被强行换算：开关写成字符串 `{"separate": "false"}` 会被读成**开**——用户说
不分离，分离照跑，也不报错；`"split_length_scale": "0.8"` 这类带引号的数字也被悄悄转成数。现在
开关只认 `true` / `false`（不带引号，**`0` / `1` 也不再接受**），数值只认不带引号的数字；写错会在
任务开始、任何阶段运行之前报错并指出是哪一项。正确写法的行为不变。

### `[chunking]` 的两个上限不再悄悄「猜」你的意思

`max_window_subtitle_tokens` 与 `research_transcript_max_tokens` 以前会把写错的值强行转成整数：
`true` 变成 1（窗口上限只剩 1 个 token）、`2.5` 变成 2、`"50000"`（带引号）变成 50000，都不报错。
现在这些写法会直接报错并指出是哪个键、哪个文件——要跑纠错翻译的任务会在一开始就报，不必等识别跑完；
正确的整数写法行为不变。

### `[llm] proxy` 运行中改了也会生效

以前代理设置在进程里只读一次，任务跑到一半改 `config.toml` 要等下次运行才生效；现在之后发出的每个
请求都用最新的值，和其他设置一致。已经在路上的请求不受影响。

### `config.toml` 里拼错的键会有提示

`[postprocess]`、`[segmentation]`、`[vad]`、`[separator]`、`[stabilize]`、`[chunking]`、`[share]`、`[llm]` 这几节
里写了程序不认识的键或子表（例如把 `end_extend_seconds` 拼成 `end_extend_second`），以前静默无效；现在会
提示一行，并列出这一节认得的键。只提示、不报错，运行照常继续。`[llm]` 里最常见的是照旧示例写的 `[llm.bindings]`：
它从来没有生效过，绑定要写在某个预设下面（`[llm.presets.<名字>.bindings]`，见 [模型路由](docs/manual/guide/model-routing.md)）。

### 没有更新的 `share pull` 现在几乎不花钱

拉取时会先带上本地记着的那个校验值问一句「还是这一份吗」，服务器若答「是」就直接结束，
输出 `already at the server's current revision (…)`，不再把整个语料传一遍。共享库大多数时候没有变化，
所以这是最常见的那条路。

⚠ 一个附带变化：这种「无事可做」的拉取不再顺手重建 `rendered/` 目录。以前它会把你手工删掉的文件补回来，
那是空操作的副作用而非承诺——需要重建投影时用知识库的 `repair`。

### 接共享知识库不用先知道地址

`share pull` / `push` / `register` 现在不写 `--remote` 也能用——装好就指向内置的共享库。
要连别处（自建服务器、镜像）仍然写 `--remote <地址>`，或者在 `config.toml` 里固定：

```toml
[share]
remote = "https://你的地址"
```

优先级是**命令行 > 配置 > 内置**。（`share review` 例外：它连的是维护者自己机器上的队列，没有内置默认。）

### 想自己开一个共享库的话，现在有一份说明

服务端的代码本来就在仓库里，任何人都可以开自己的共享库——但此前只有开发者向的部署说明。
新增 [自建共享库](docs/manual/guide/share-server.md)：两种搭法怎么选（对投稿者没有区别）、
从零开起来要几步、日常怎么收发与审核、搬家与备份要认哪个文件、别人怎么接。

⚠ 那份文档开头就写清楚了这件事的性质：**审核是人工的**，没有"设好就不用管"这条路。

### 共享知识库多了一种服务端形态：公网只放一个信箱

以前要让别人投稿，得把整台服务端放到公网（VPS 或 Cloudflare Tunnel），也就是要有一台常开的机器。
现在可以只在 Cloudflare 上放一个 Worker 当**信箱 + 快照 CDN**：它收投稿、按凭据回答状态、把维护者
发布的快照原样发出去，**不理解投稿内容**——清洗、准入、证据门槛、裁定仍然全部在维护者本机跑，
API key 一如既往不上服务器。客户端命令和协议没有任何变化。

维护者多一条命令 `share relay`：把信箱里的投稿收进本机队列、把已有裁定和最新快照送回去。它可重入，
崩在半路重跑不会把同一份投稿排两次。部署与日常循环见 `deploy/share-worker/README.md`。

它顺带**清理队列存档**：以前被拒投稿的全文会永远留在服务端库里。现在裁定超过 90 天
（`--purge-days N`，0 关闭）的项，被拒/过期的整行删除，已批准的只清空投稿正文、保留记录
（跨贡献者计票要数那些记录）。计龄从**裁定时刻**算，所以等了几个月才审的投稿不会一裁定就被扫走。

维护者的两个口令都可以从文件读（`relay --mailbox-token-file`、`review --maintainer-token-file`），
不必出现在命令行里。

⚠ 安全性不因此打折：客户端本来就把服务端当作不可信的一方（拉取时逐条验哈希链再做结构准入），
所以把服务端做薄只是缩小攻击面。一处行为差异记在那份 README 里：信箱不校验「同一投稿编号配了
不同内容」，它的做法是第一份永不被覆盖。

### 共享知识库换地址不再让本地状态失效

以前客户端把 token、防回滚锚点、三方合并基线和两本台账都以**服务器 URL** 为键，所以共享库一换地址
（换域名、搬服务器、加一个只读镜像），这些全部对不上号——而且没有任何报错：token 只是"找不到"要求重新
注册，锚点退回首次信任，合并基线的丢失更是直接把下一次 pull 变成满屏本不存在的冲突。

现在库的身份是服务端建库时铸的 `corpus_id`（`GET /identity`），地址只是地址：换地址后本地状态照旧认得
出是同一个库。身份是哈希链的种子，所以可验证而非自称——服务器无法在两次 pull 之间改口，两个都从空库
起的服务器也不再共用同一个创世哈希。从没打过交道的地址在 `share conflicts --remote` 下会报错而不是回
一句"没有冲突"。

⚠ **但身份不等于授权**：`corpus_id` 写在每份公开 snapshot 里，谁都抄得到。所以**地址与库的对应
关系一旦要变**，都得你显式确认（`--accept-move`，`register` / `push` / `status` / `pull` 都有这个
旗标）：一个新地址声称的库你本地已有 token 或合并状态时，那是冒用——没有这道闸门，只抄了 id 的镜像
就能拿到真服务端发给你的贡献者 token；而用惯的地址改口报另一个库时虽然没有凭据可泄露，但你并没有
要求这次更换，照单全收等于让下一次拉取把陌生人的库并进本地。

⚠ 同一批复审还堵上一个**早就存在**的洞：合并时「按公开编号找本地条目」以前是**不分来源**的全库查找
——于是任何一个新共享库**首次拉取**就能凭编号改写、退休你从**别的库**拉来的条目、别名与归属关系，
甚至把你的条目改名到它自己的编号上，连冒用身份都不需要。四处查找现在一律限定在该库自己的范围内。
反过来，两个库各自用了同一个编号（各发各的，本来就会撞）时互不干扰，各自完整导入。

⚠ 这次改了 snapshot schema（1 → 2）与创世哈希的算法：**已有的共享服务端库需要重建**（链已存在却没有
`corpus_id` 的库会拒绝启动）。目前还没有已部署的服务端，所以这是零代价的时机。

### LLM 纠错流程收敛成「任务」：准备阶段与每个窗口各是一条对话

LLM 纠错前的背景准备不再是两轮异构 prompt，而是一个完整任务：模型要么直接交付背景，要么先一次性提出
全部检索／知识库请求，结果回填到同一对话后再交付。产物与原来同形，续跑照旧。`--retrieval local` 的每个
纠错窗口也是一个任务：不再先跑独立的查询轮，模型在同一条对话里先提请求（或直接交付），回填后交付；
快速模式同样合成一个整段任务，不再有单独的融合轮。任务全部路由到本地 agent 时，agent 用自己工具会话里的
检索与知识库工具自行取数、一次交付，harness 不再代取。风格的自动选择（`--style auto`，见上面风格那一条）也在这条对话里做。
三条素材的预注册对照过线后，这就是唯一的流程：旧的研究两轮、
独立查询轮与快速融合轮已删，开发用环境变量只剩 `FINESUB_TASK_STRATEGY=batched|agentic` 钉死执行策略。

**随之删掉的选项与配置项**：`--correction-media` / `--planning-media`（管线 CLI 的 `--llm-correction-media` /
`--llm-planning-media`）——只剩纠错窗读媒体，`--media` / `--llm-media` 就是那个开关，纯文本强模型处理音视频素材
现在写 `--media text`；`--fast-search-rounds` / `--research-search-rounds`；`model_routes.toml` 里的
`planning-mm` / `planning-text` / `search_judge` 三个任务组与 `lightweight-default` 模型组——`config.toml`
里若把预设绑到这三个任务组，启动时会报「未知任务组」；自定义的 `[llm.model_groups.lightweight-default]` 只剩一个再无人引用的组，删掉即可。resume：旧产物里的
`planning_media=` 仍能读；研究上下文的复用键去掉了 `search_rounds`，旧上下文不再匹配即重跑。

### LLM 任务产物里多了一条「任务图」记录

`task-artifacts.jsonl` 在 `fast_decision` 之后新增一条 `task_graph`：这次 run 的执行策略
（`batched`／`agentic`，以及它怎么来的：链、`--test-profile`、环境钉死）、能力授权（检索、知识库、风格）
和任务列表。策略**按任务记**——准备任务走研究链、纠错窗走纠错链，两条链可以给出不同答案（一个 agent
预设配默认的 `--media audio` 就是「准备自取数、窗口走请求回合」）。它就是上面那条流程实际执行的图，
供对照与审计；不是续跑的依据。

`--research-only` 现在只跑准备任务：`--fast auto` 在这次 run 里按 `off` 处理，`--fast on` 直接报冲突
（快速模式没有准备任务，此前二者同给会绕过 `--research-only` 直接进纠错）。

### 产物里现在能看出"哪几段语音没人认领"

以前某些碎片化缺口缺少直接的观测记录。现在带 VAD 时间轴并经过稳定化重写的 stable
会记录 `metadata.asr_stabilize.speech_gaps`——VAD 认为有语音、而最终 stable 段时间没有覆盖到
的那些时间段，含总时长、块数、最长的一块和具体位置。识别阶段那一侧也多了逐组的覆盖率
（`metadata.asr_align.asr_coverage`），用来定位缺口出在哪一段。

⚠ 这些**只是记录，不会告警，也不改变字幕内容**——写下来是为了出问题时查得到。
两处量的不是同一件事：识别阶段那份在删段之前，最终这份在删段之后，所以只有后者能说明
最终 stable 的哪些时间缺少覆盖；它不能直接证明漏识了真实内容，也不描述后续翻译和渲染结果。

### 字幕的最后一条不再跑到音频结束之后

以前最后一条字幕可能停在音频末尾之后——实测一份产物超出了 1.866 秒，播放器会在黑屏上继续挂着
那句话。成因有两处，现在都堵上了：识别阶段写出的段没有「不得超过音频长度」这条约束，
而渲染时每条字幕的结束时间还会统一往后延 0.3 秒，最后一条没有下一条挡着，就无条件被推出去。

⚠ **正常字幕的最后一条照旧延长 0.3 秒**，只有顶到音频末尾时才被截住——这不是「最后一条不再延长」。

复审补齐了连续越界尾段的处理：从后向前预留正时长，必要时收短前邻段，保留每条文本。
渲染侧也修复输入本身已有的越界，并限制闪轴补齐，避免只限制新增的 0.3 秒。
覆盖率账本随识别 checkpoint 一起保存，checkpoint 格式因此升级：升级前中断的识别任务续跑时会从头识别，
而不是接着跑出一份缺了前半段的账本。

旧产物不受影响也修不了：它们的 stable.json 里没有记音频长度（这个字段是这次才加的），
从旧 aligned 重建 stable 时这一维不检查，并在 `metadata.asr_stabilize.audio_end_unchecked`
写明「没量过」，免得和「没越界」混为一谈。要修旧产物只能对着音频重跑。

### 作品类条目的分类小节，现在也能写一句话说明

以前 `common` 条目的分类小节（角色、地区、组织这些自取名字的节）只收固定四列的术语行，
一条「帮助理解、但不值得单独成词」的知识没地方放——称呼之间的区别、阵营关系、影响语义的背景，
要么被硬凑成一个并不存在的「术语名」，要么就写不进去。现在这些小节两种都收：术语行照旧，
另可写整句。收录标准没放宽——剧情流水账、攻略、无关百科仍然不收，译文风格的偏好归 style 条目。

⚠ 一个要注意的写法：这些小节同时认术语行，所以竖线在那里仍然定形态——整句里写三段以上竖线
会被当成术语行处理。写整句时用顿号「、」或斜杠代替竖线（字幕原文的多人行最容易踩到）。

已有内容不受影响，不需要改写任何旧条目。

### 知识库里放错地方的东西，现在可以挪，不用删了重打

以前一行写进了错的小节、或者整个条目建错了类别，唯一的办法是删掉再打一遍——那会换成一个新的
东西，它的历史、证据和编号一起断掉。现在多了两个动作：把一行挪到同一条目的另一小节，
把整个条目挪到另一个类别（后者必须写明理由，理由记进条目的元数据，只在你自己看的完整预览里
显示，不进给模型的注入面）。

挪之前会先问一句「新地方装得下吗」：目标类别没有这个小节，或者那一节不收这种写法（比如
`common` 的自由小节只放术语行，装不下主播条目里的整句话）。装不下的行会**自动挪进目标类别的
「待归类」**，条目照常搬家，报告里逐行告诉你挪了什么、从哪一节来的——「待归类」本来就是转运站，
非空时会一直提醒你归位或删掉。想控制某一行落在哪，先自己挪它再搬条目。

换了类别之后，新类别不认识的标记会自动退出共享候选——只会收紧，不会替你放开。

### 字幕不再会因为时间戳塌成一点而整条消失

有三个地方各自维持着「一段字幕的时间范围就是它那些词的时间范围」，但谁都没检查过它，其中两个
各只维持了一半。漏出来的段有两种形态，都不会报错、也不会留痕：**时间范围塌成一个点**的段，
它的文字在 SRT 和 LLM 两条路上都会被**静默丢掉**（两边都过滤"结束不晚于开始"的条目）；
以及**范围没盖住自己的词**的段，字幕显示的内容和它的时间对不上。

全部修在源头：

- **分句器**把整条落在静音区里的两小段一起右锚到区尾时，会把它们钳成一个空区间——钳位本来
  是为了不让折叠坐标复活跨段重叠，但它不该靠抹掉这一段来做到。现在退化时以这一段自己那些词
  的范围为准。全床 61 份产物实测：塌成一点的段 2→0、词越界 9→0，**没有造出任何新的重叠**。
- **词首修正**收尾时改成取「全部词起点里最早的那个」。此前它比对的是被挪动的那**一个**词的
  旧起点，于是与它并列的零时长残词会被落在段外。实测影响面是 434 段里的 **1 段**（一条正常
  字幕的起点回到 449.081，覆盖住它显示的那个 `もう`），其余逐位不变。
- 兜底：**写出去的**每一段都保证跨住自己的全部词、时长为正——识别阶段与 stable 写出**两条
  路各跑一次**，因为 stable 可以从一份早于这次修复的中间产物重建，那条路绕不过下游的静默
  丢弃（实测：59 份旧中间产物重跑，词越界 40 → 0）。**这一步只记录不告警**，明细写进产物的
  `segment_time_repairs`，可审计；源头修好之后它在新跑的产物上是空的。
  ⚠ 兜底**不会新造重叠**（扩段的上界卡在后一段起点），也**不去动产物里本来就有的重叠**——
  那是内容层面的问题（一段长幻觉吞掉里面的真实台词），仍由 SRT 渲染时那条"绝不删任何一条
  字幕"的规则处理，只是现在会被记下来。

### 使用手册有了自己的目录

`docs/manual/` 下新增 [`index.md`](docs/manual/index.md)：按任务分组（第一次上手 / 跑起来之后 /
模型、额度与硬件 / 出问题了 / 交给 agent 做）指向手册里的每一份，而不是按文件名排一列。
`README.md` 的「完整功能一览」一节改为指向它——那一节此前手抄了十三份里的八份，剩下五份要么只在正文
某一句里顺带出现（仓库安装、批量、知识库），要么整个 `README.md` 里一次都没有（CT2 wheel、
agent 任务）。

覆盖面由 `test_doc_links.py` 钉住：manual 里新增一份文档而索引没跟上就红。它只验链接在不在，
索引里那句一句话描述准不准仍然要人看。

### WorkBuddy 的额度终于记在了正确的那份上

三处相关的错，其中两处会实际影响调用：

- **免费线用光后被 CLI 切到付费孪生的那一次调用，之前是记在免费线头上的。** 成功时它会把免费
  池刚刚被证明的耗尽一笔勾销（那次切换本身就是"免费线出问题了"的唯一证据），失败时又会把
  积分的耗尽算到免费线上、攒够两次把一条还活着的线冻两小时。现在按**实际应答的模型**记账。
  ⚠ 两个已知的边界，都是**宁可多问一句也不凭猜**：CLI 悄悄切过去、还没产出任何回答就失败时，
  事件流里根本没有模型名——两份额度都还在就两边都不记、只告警，只剩一份还在就拿那一份实测一次，
  它答得出就什么都不冻；以及会话档位设成 `pseudo-conversational`（出厂默认不是它）时，模型归属
  要整条会话结束才确定，这套分账在那一档不成立。
- **探测额度时会被切到付费孪生。** `finesub agent-ping` 的存在意义就是回答"是我的问题、我的
  登录、还是我的额度"，而免费线用光时它会被 CLI 切到付费孪生答成功、于是报"可用"——既答错了，
  又为答错扣了积分。现在探测发车前一律摘掉付费 fallback。⚠ 这不等于探测不花钱：三条本来就在
  扣积分的行，探它们就是在调计费模型。
- **免费额度用光这件事，之前在"孪生把调用救回来"时是完全看不见的。** 那正是它最该被看见的
  时候：调用成功了，harness 什么都没察觉，下一个任务照样发给同一行、CLI 照样切、积分照样扣。
  现在孪生一开口就等于那条免费线连挂两次（CLI 自己是先重试一次才切的），照常发一次最小探测
  去确认——**探测答得出就不冻**，因为持续限流也会触发切换。**任务照常继续走孪生**：填了
  `fallback_model` 就是要它别停，所以免费线的耗尽只被记下来和告警一次，这一行真正被换掉只有
  积分也空了那一次。清空那一列则是另一种模式：只用免费额度，用完冻结、换下一个候选、绝不扣积分。
- **每条模型线之前各算一份额度，实际只有两份**：`hy3` 自己的每日免费额度一份，其余几行连同付费孪生
  共用一份积分。之前那种分法只是浪费（积分空了要重复发现好几次），不会记错帐。

`quota_pool` 列因此多了一种写法 `per-model`（"这一行自己一份额度"，池名自动派生），自己加行
时不用再为一条独立计量的线起名字。⚠ **Antigravity 与 WorkBuddy 这两个 tier 上，该列留空现在
会直接报错**——一个 CLI 背后有好几份分开计量的额度，"按 tier"在那里不是答案；报错文本会告诉你
该写什么。另外，如果一行 `is_free=true` 却和一条付费行共用一个池，加载时会告警（只告警）。

## [0.5.1] - 2026-09-05

### 调查与知识库任务不再被一个写死的输出上限截断

以前每个非纠错任务（调查、每窗查询、搜索裁判、知识库更新）都被硬性限制在 32,768 个输出
token 以内——那是 harness 自己定的数，不是任何模型的规格，需要写更长的一轮就被直接截断。
现在这四类任务都不再有这个上限，实际请求按答题模型自己的输出上限打满；那个数只用来估算
「输入还塞不塞得下」。

同一改动下，纠错窗的规划包络也改成按**预计输出**扣，而不是按模型声明的输出上限扣——
每窗能塞的字幕因此变多一点。所有路径的请求上限都没有变小。

### catalog 里的「智力」现在可以留空

自己加模型行时，`quality_score` 那一列可以不填。以前留空等于 50，比出厂所有质量下限都低，
于是一个你只是**没打过分**的模型，会收到一条措辞像「你给它打了低分」的告警，唯一的解法是
随便编一个数。现在留空就是「没有判断」：它不触发任何质量下限，只在日志里记一条 note 说明
按最高分算（`--verbose` 才上屏）。想让某一格的下限对它生效，填个数即可——填了低分照旧告警。

顺带把模型组的输入窗口告警下限从 194,000 调到 192,000。那个数字从来不是哪家厂商的规格，
而现在有一个正好声明 192,000 的健康模型（WorkBuddy 的 hy3），让它永久告警没有意义。

### DeepSeek V4 与 GLM-5.3 Flash 的纠错思考档降到 low

⚠ **这会让 dsh 用户已有的、未完成的纠错任务从头再跑**：模型档位属于路由身份的一部分，改了它
就等于换了一套执行契约，断点按设计失效。已经跑完的产物不受影响。

`deepseek-v4-flash` / `deepseek-v4-pro`（WorkBuddy 与 dsh 两条路）和 `glm-5.3-flash` 的纠错窗
以前按最高档思考。实测下来这几个模型在高档上会陷进不收敛的推理——拿到一整窗字幕后连续输出
几万到十几万字符的分析、始终不交答案，直到撞上 28 分钟的调用上限；压到低档则一次跑通，质量
反而相当好。调查与知识库任务不受影响，仍按高档思考。

### 装了 WorkBuddy 就能拿它跑纠错与调查

第五个本地 agent 后端：WorkBuddy 桌面端自带的 CodeBuddy Code CLI。**不需要另外登录**，
FineSub 直接复用桌面端那份；出厂预设没有绑定它，按 `docs/manual/guide/agent.md` 4.2 写两行绑定
即可，纠错、翻译、调查、联网搜索都能交给它。五行里**目前推荐 GLM-5.3 Flash**：它的档位已经
调到不会陷进思考，积分倍率也是同批最低的一档，代价是单次输出上限比别人小一半、一窗能塞的
字幕少一些。

三件和别家不一样、值得先知道的事。**能用哪些模型由你的账号决定**，不是由 CLI 版本决定——
`--help` 印的那张表可能一个都用不了，FineSub 打包了五行（混元 hy3 / hy4-preview、
GLM-5.3 Flash、DeepSeek-V4-Flash / V4-Pro），别的套餐自己加一行就会自动拿到 target；绑错模型时
FineSub 会把服务端那句「你这个账号支持的模型是……」原样贴给你，不会当成登录过期反复重试。
**额度按模型线分开计**：hy3 与 hy4-preview 每天有免费额度，一条用光只冻那一条，链条往下走
一格即可。这两行的免费额度用光后会**自动接着用付费额度把这次任务跑完、不中断**，并在这一次
会话结束时打一条提示告诉你切过（免费线 x0.00，付费线分别是 x0.05 与 x0.29，所以那条提示等于
一张小额账单）；不想自动扣费就把那一行的 `fallback_model` 清空，行为回到「报错、冻两小时、
换下一个候选」。另外三行（GLM-5.3 Flash、DeepSeek 两行）本来就在扣积分，没有免费孪生可切。
另外，**它读得到运行目录里的 `CODEBUDDY.md`**——这个 CLI 没有「忽略用户配置」的开关，FineSub 靠每次调用都在自己
新建的空目录里跑来避开，任务报告里如实记成 `inherited`。

### 权重下好之后，加载模型不再需要网络

以前哪怕 1.5 GB 权重早就躺在本地，加载时仍会去 huggingface.co 问一次（列仓库里的 chat 模板
文件）。网络不通时那次请求超时，整条流水线就断在那里——最容易中招的是尾部校验
（`--qwen-verify`）：前面几分钟的对齐结果全部作废，而这一步本来只出证据、不做决策。

现在确认过钉住的快照就在加载器要读的缓存里之后，ASR 与第二模型的加载全程离线，一个网络请求
都不发。判断失误也不会让你跑挂：离线加载没成功就照原样再联网试一次，跟以前的行为完全一样。

### 本地 agent 交回的文字被转义时，不会再变成一屏乱码字幕

某些本地 agent 命令行工具无法把中日文字符放进工具参数，会把每个字写成 `\uXXXX` 这样的六个
英文字符。此前整条链路没有任何一处能分辨它和正常文字的区别：字幕就以这种形式逐行写进成品
文件，连断点缓存也一并存了下来，而任务全程显示成功。

现在两处一起把关：参数进来时先还原成模型真正写的内容，运行照常完成（**每还原一次**都会在日志里
留一行说明，并写明还原了多少个字符——因为还原之后产物里留下的就是还原后的文本，那行日志是
「改动发生过」的唯一记录）；万一还原没认出来，成品校验会直接判这一窗无效并说明这是传输问题，
而不是把它当成正常内容打分、交付。

### 本地 agent 被权限拦下时，报的是真正的原因

用 agy 做本地 agent 时，如果它需要一个无法弹窗询问的权限，这一轮会直接结束、不产出任何回答，
而进程仍然正常退出。此前这被当成「偶发故障」处理：程序换下一个模型继续试，试到最后一个也不行，
于是打印出最后那一环的错误——通常是一句「某某 provider 没有配置 API key」，和真正的原因毫无关系。

现在这种情况会直接说明是权限被拒、是哪个工具被拒、以及去哪个日志文件看细节。其它「没有回答」
的情况仍按原样重试，但也补上了日志位置。

### 连不上 Gemini 时不再静默等上近三分钟

上传音频前要先连上 Google 的接口。这个域名会解析出多个地址，而连接超时是**按地址**计算的
——所以在网络被拦截（而不是直接断开）的环境里，程序会挨个地址各等 45 秒，实测在打印出第一行
重试提示之前静默了 169 秒，看起来就像卡死了。

现在单次连接超时改为 15 秒，正常网络下够用，异常时也能很快看到重试提示。读写超时不变。

### 第二模型校验期间不再一片死寂

识别阶段末尾的第二模型校验此前不打印任何东西。在显卡吃紧的机器上这一段可以占掉整个阶段的
大半时间——实测 197 秒里有 168 秒毫无输出——而这种沉默和程序卡死看起来一模一样。

现在它会在开始前先报「一共要查多少段」，然后每查完一批更新一次计数。不做逐段的假进度：
一次推理从外面没法中断，按批报才是真的。

### 显卡被别的程序占满时，不再白等一次装载

第二模型在识别过程中会被提前装载好，好让它的耗时藏在识别下面。此前决定要不要提前装载只看
资源档位的**预算**——`standard` 档承诺 6.5 GiB，于是算出「还余 4.43 GiB」，哪怕你正开着游戏、
驱动手里其实只剩 2.4 GiB。两个模型一起挤上卡，接着是几分钟没有任何输出的卡顿，或者进程直接
消失（识别引擎遇到这种情况不会报错，它会中止整个进程，所以日志里什么都看不到）。

现在提前装载之前会真的问一次驱动「此刻还剩多少」，不够就跳过。**字幕内容与第二模型跑在哪里
都不变**——跳过的只是「提前」这件事，少省几秒装载时间；这种情况不打扰你，只写进
`--log-level verbose` 的日志。资源档位本身不受实测值影响，跟以前一样稳定。

### 校验没通过的模型文件不会再被拿去用

模型下载完会按清单核对哈希，对不上就删掉重取。但删除是尽力而为——Windows 上文件被别的进程
占着就删不掉，于是盘上留着一个**大小完全正确、内容是错的**文件。此前判断「能不能直接离线
加载」只看文件在不在、大小对不对，这样的文件全都通过，已经确认损坏的权重照样被装进模型。

现在只要上一次校验留下了失败记录，就不会再走离线加载；而镜像和官方源都试过、字节仍然对不上
时，会直接报错停下，不再默默把它交给加载器——那只会得到两种更糟的结果：识别结果是乱码，
或者一句和显卡故障长得一模一样、无从分辨的报错。

### 语言重解的第二模型装不上，也不再连累整趟识别

上一条修的是识别末尾那次校验。识别**过程中**还有一处会用到同一个第二模型：某一段的语言判定
与前后不符时，它会去听一遍、确认之后再按正确语言重解那一段。这一步同样只是顺手的改善
（默认 `--lang-redecode auto`），但此前它一旦装不上模型，也会把整趟识别带走。

现在默认档下它只打印一条说明并继续，那些可疑的段落保留原来的识别结果，后续不再重复尝试。
显式写 `--lang-redecode on` 的运行不变，仍然直接报错。

⚠ 保留原结果而不是「干脆按前后文重解一遍」是有意的：判定不符只是**怀疑**，第二模型才是那个
裁判。真正混着两种语言的素材里，那一段本来就该是另一种语言——没有裁判就硬改，会把对的改错。

### 第二模型校验出问题，不再连累整趟识别

上一条修的是「为什么会去问网络」，这一条修的是「问出问题之后为什么代价那么大」。

尾部的第二模型校验（`--qwen-verify`，默认 `auto`）只负责出证据，出不出得来都不改字幕本身。
但在此之前，它只要抛出任何错误——加载失败、显存不够、网络超时——整条流水线就跟着结束，
前面几分钟已经跑完的对齐一起作废。你没有主动要这一步（`auto` 是默认值），却要为它付全部代价。

现在 `auto` 下它失败只打印一条警告并继续，字幕照常产出，只是少一层交叉校验。显式写
`--qwen-verify on` 的运行不变，仍然会直接报错——那是你在明确要这份证据。

另外，失败的那一次不会被写进产物：下次对同一个任务重跑时，它还会再试一遍。

## [0.5.0] - 2026-09-04

### 桌面端从本仓移出

`desktop/` 不再是这个仓库的一部分。剥离前的最后一份留在公开 `main` 的 tag `0.5.0pre`
上，供桌面端在自己的仓库里继续。已经装着 0.4.x 桌面端的机器不受影响：它和 CLI 仍共用
`%LOCALAPPDATA%\FineSub\user-data`，任务历史与租约两边照旧互认。

随之变化的、用户看得见的三处：`pyproject.toml` 少了 `[desktop]` extra，`[desktop-worker]`
改名 `[runtime]`（它只用来编译运行环境的锁，从来不是给人装的）；GitHub Release 从六个资产
变成一个 CLI wheel；文档里所有「桌面端在设置页填」都改成了 `finesub keys` 或直接编辑 `.env`。

### 让 AI agent 帮你把现场打包好，发给开发者

新增一份任务说明(`agent-tasks/feedback-pack/`)。跟 agent 说「这次结果不对，怎么发给
开发者」或者「我想帮你们改进」,它把相关任务收成**一个 zip** 放到你桌面,把路径给你。

报问题时带上人声轨(音频往往就是答案);单纯贡献素材时完全不带音频,而且只收你精修过的
那些任务。打过的会记下来不重复;你把精修字幕改得更好之后可以再发一次。

⚠ **它不会替你发出去**——只给你一个文件,发不发、发给谁由你决定。包里有什么会念给你听
(zip 里的 `MANIFEST.txt` 是实际清单);API key 与 `.env` 一律不会进去。

### 运行日志里现在能看到每一次 API 交互

每次 LLM 调用、每次本地 agent 调用、每次联网检索,都在落盘的运行日志里留一行:哪个模型/
provider、返回什么、花了多久。以前这份日志对这一层一个字都没有,而它正是出问题时最该
发给开发者的文件。

只记状态和一句话描述,不记提示词与回答正文——那些本来就按次完整写在任务产物里。失败时
那句描述是**对方回的原话**(HTTP 状态、端点的错误正文、provider 的异常),不是我们替它拟
的措辞:裸一个 `429` 分不出「这把 key 今天用完了」和「慢一点」。

### 绑了窗口太小的模型时，开跑前就告诉你

自己配模型组时,如果里面有成员的**最大输入 < 194,000** 或**最大输出 < 64,000**,启动会告警
一次(照跑,只是窗口被切得更碎);低于 **96,000 / 32,000** 直接停下来。**都发生在识别之前**
——配置问题不该等你先跑完几十分钟 ASR 才发现。

比的是这两列本身,不是扣掉输出之后的剩余空间,所以 Claude Haiku 4.5 这类"两边都够用、只是
总量有限"的模型是放行的。出厂配置一条都不会响。

⚠ 这**不是**把本节另一条移除掉的那道 194,000 硬上限加回来:那道上限会把声明更大的模型
**压小**,这里只是数字太小时说一声,不改任何模型的窗口。

### 输入已经是纯人声时，可以跳过人声分离

`--no-separate`。适合自己分好的人声轨、录音棚干声这类输入,省掉整条链路里最重的一步。
产物不变:`<stem>-vocal.ogg` 照样在同一个位置、同样是 16 kHz 单声道,只是由源音直接转出
而不是分离出来,所以后面每一步和重跑规则都和平常一样。

⚠ **只在你确定的时候用**:该分离而没分离不会报任何错,只是识别质量整体塌掉。另外分离后的
人声轨通常还带噪,`--vad-silero-assist` 默认开着就是为了它;真正干净的输入建议同时
`--no-vad-silero-assist`。写进 `config.toml` 是 `[separator] enabled = false`。

换了这个开关要重跑的话,和换 `--separator-rate` 一样:删掉 `<stem>-vocal.*` 及其下游。

### 修复：国内镜像下模型根本装不上

走镜像下载模型时会在第一个数据块上以 `401` 失败，模型完全装不上。原因是
`huggingface_hub` 1.x 默认走 Xet 传输，而公共镜像不代理它——镜像返回的元数据仍指向官方的
Xet 服务器，随附的令牌那台服务器不认。

现在指向非官方入口时会自动关掉 Xet（普通 HTTP 下载本来就是镜像提供的东西，什么也没损失）。
你自己设过 `HF_ENDPOINT` 时同样会关，因为那个入口撞的是同一堵墙；确实有支持 Xet 的网关，
自己设 `HF_HUB_DISABLE_XET=0` 即可，我们不覆盖显式选择。

同时修掉了让这个问题变成「一步到位失败」的那一半：镜像返回 401/403 以前不算「镜像的锅」，
所以**连自动回退官方源都不会发生**。现在会回退。
### 手改知识库时，一行写错不再让整份编辑白改

`knowledge/rendered/` 下的 markdown 是可以直接改的，改完在下一次纠错运行启动时收走。以前只要有
**一行**的写法没看懂（最常见的是术语行少写了别名那一列，写成三段），**整个文件**都会被跳过——
你在同一个文件里做的其它修改一起白改，而且提示还发不出来（见下一条）。

现在分两档：

- **行级**看不懂的，那一行被**原样**挪进条目末尾的「待归类」，同文件其余改动照常落库。挪进去的
  行会提示你跑 `finesub knowledge repair`——它把这几行连同条目现状交给 AI，让它提一个归位方案；
  默认只看不做，`--execute --apply` 才落库。实测里它认出了「这行少了别名列」，把行补齐并放回
  「频道用语」。
- **整个文件**坏了（第一行不是标题、HTML 注释没关、改名撞上别的条目），仍然是那个文件被跳过、
  原样保留——结构坏了就无从知道哪一行本该是什么，改名撞车更是只有人能拍板。

`knowledge edit` 这条交互路**不变**：人就在编辑器前面，报错指着刚写的那行比默默挪走有用。
`common` 类条目为此补了一个「待归类」小节（以前只有 streamer / style 有）。


### 三个命令行入口以前会把警告吞掉

`python -m finesub.llm.correction_translation`、`python -m finesub.llm.knowledge`、
`python -m finesub.workflows.reference_ingest` 都没有绑定终端渲染器，而线程本地的默认渲染器是**静默**
的——于是这三条路上的每一句警告都被丢在地上。实测的样子：手工改坏了 `knowledge/rendered/` 下的一个
文件，纠错跑完退出码 0、一个字都没说，而那次编辑其实被整个跳过了。现在三个入口都在 `main()` 里绑
（不是在 `__main__` 块里——`python -m finesub.llm.knowledge` 走的是包的 `__main__.py`，绑在模块自己
的 `__main__` 块里根本不会执行）。渲染器写 stderr，所以把 stdout 重定向去接 dry-run 的 prompt JSON
仍然看得到警告。

### 出厂又改回以 3.7 Flash 为主力，3.8 退到它后面

3.8 Flash 在同一个标称档位上比 3.7 多想约 1.5 倍（跨批观测：同一条流程换代前后，纠错单窗思考量
中位数 19,361 → 37,282；两批素材不同，所以这个倍数是量级而非精确值）。思考与字幕正文共用同一份
65,536 的输出上限，而没有谁拿得出对应的质量收益，所以出厂顺序反过来了：**每个 3.7 与 3.8 同时出现的模型组里，
3.7 都排在 3.8 前面**，两个 agy 预设的 Gemini 前端也换回 3.7（新增 `local-agy-gemini-3_7-flash`
一行与它的 media / native 两个 target）。

- **3.8 仍然指得到**：`--llm-model gemini-free-3_8-flash`、`local-agy-native-gemini-3_8-flash`
  等等照旧可用，只是不再自动排在前面。
- **3.8 的 thinking 映射封顶成 `medium,medium,low`**：抽象 high 被压回 medium。medium 那一格
  **故意保持 medium**——把它一并降到 `low` 的那版做过五对配对实测（同素材、同模型、同检索，
  唯一变量是映射）：纠错单窗思考量中位数 37,730 → 0，五个窗里有四个一个思考 token 都不出。
  `low` 是把要不要想交给模型，不是少想一点。
- 自建端点的 `thinking` 列因此多了第二种用法：除了「我的端点用别的词」，也可以用来给爱想的
  模型封顶。见《模型与路由》的 `thinking` 列。


### 托管运行时的三份资产与版本号搬了家（给下游维护者，不影响使用）

> 只有从源码构建、或要 fork 桌面端的人需要读这条。装好的 `finesub` 行为没有任何变化。

`desktop/` 会在 0.5.0 从本仓移出。为了让那之前的快照把边界划对，**命令行也在用的四份
文件先搬到了不属于桌面端的位置**：

| 原位置 | 现位置 |
| --- | --- |
| `desktop/VERSION` | 仓库根 `VERSION`（根 `pyproject.toml` 现在 `dynamic` 读它，版本号从两份变一份） |
| `desktop/runtime/pylock.win-py312.toml` | `src/finesub_bootstrap/pylock.win-py312.toml` |
| `desktop/runtime/pylock.win-py312.cn.toml` | `src/finesub_bootstrap/pylock.win-py312.cn.toml` |
| `desktop/resources/runtime-manifest.json` | `src/finesub_bootstrap/runtime-manifest.json` |

⚠ **对 fork 桌面端的人**：从这一版起 `desktop/` 不再自带 pylock 与 runtime-manifest，
要么消费 `finesub_bootstrap` 里的那一份，要么在自己的仓库里另存一份副本。cn 锁的生成器
也跟着锁走了：`python -m desktop.scripts.make_cn_lock` → `python -m scripts.make_cn_lock`。

### 知识库的命令，装好的版本上也能直接敲了

以前手册里那些 `python -m finesub.llm.knowledge …` 只有从仓库源码跑才用得上——装好的
`finesub` 认不出 `knowledge` 这个词，会把它当成一个文件名丢给管线。功能一直在包里，缺的
只是入口。现在三条都通了，子命令与参数和原来完全一样：

- `finesub knowledge <子命令>`——看、改、新建、退场、让 AI 蒸馏一份资料（`show` / `log` /
  `edit` / `new` / `retire` / `ingest` …）
- `finesub knowledge-share <子命令>`——和别人共用一个知识库（`mark` / `push` / `pull` …）
- `finesub knowledge-update <最终 SRT> --refined-srt <你改好的>`——**把精修好的字幕回喂**，
  不重跑管线。这一条手册以前根本没讲，现在补上了（`docs/manual/guide/knowledge.md`）

### 纠错时整窗字幕被丢光的输出会被打回重做

模型（或替你干活的 agent）如果没真正读到窗口正文，可能交回一份「只留一条字幕、其余全部
标为丢弃」的答卷——它格式完全合法，于是一路走到成品，那一段字幕就只剩一行。现在丢弃超过
半窗的答卷会被当场打回重做。

正常丢弃不受影响：翻遍历史产物，丢得最多的一次是 21.9%（那是一份歌回，整段演唱本来就该
丢），门槛比它还高两倍有余。窗口因输出超限被拆开重试之后，拆出来的半窗不受这条限制——同样
翻历史产物，半窗本来就可能有 43.8% 是演唱。

### 窗口按模型真实的上下文切了，不再被一道 194,000 的硬上限压平

以前无论 catalog 里写多大，每个模型的输入包络都是 194,000——harness 自己有一道上限，凡是
声明值高于它的模型都被压到这个数。现在包络由模型自己的三个数算出来。

catalog 新增一列 **`context_window`**：

- **留空 = 这一行不声明联合约束**，包络就是 `max_input_tokens`。Gemini 分别公布两个上限，
  所以**免费档留空**；付费档与 agy 仍按单池填（见下表，包络 983040）。
- **单池供应商要填**（Codex、Anthropic、DeepSeek：答案和提示词花同一份预算），包络变成
  `min(max_input_tokens, context_window − 输出上限)`。
- 填得比任一半还小**直接报错**，不会被悄悄夹住。

对**默认流程（免费 Gemini）没有任何变化**：它留空，包络仍是 194,000。变化的是别的后端：

| 后端 | 输入包络 | 以前 |
| --- | ---: | ---: |
| Claude Code Opus 5 / Sonnet 5 | 872,000 | 194,000 |
| DeepSeek v4 flash / pro | 744,000 | 194,000 |
| Gemini 付费 API 与 agy | 983,040 | 194,000 |
| Codex Luna / Terra / Sol | 206,464 | 194,000 |
| **Claude Code Haiku 4.5** | **136,000** | 194,000 |

⚠ **Haiku 4.5 变小是修正**：它的 200K 是输入输出共用的池子，以前那个 194,000 并不代表它能
在装下 194,000 输入的同时还留出 64,000 给答案。

**多数情况下窗口不会因此变大**：一窗能放多少字幕由质量护栏 `[chunking]
max_window_subtitle_tokens`（默认 10000）决定，不由输入包络决定。真正受益的是**媒体很重、
文字很少**的素材——典型是高清视频纠错——那里窗口会变少（总媒体量不变，重叠段少发几遍）。
把护栏设成 0 的话就没有这层保护了，窗口大小会随模型输出上限走。

同时删掉了两个内部字段：`context_limit` 检查（新包络下 `输入 + 预期输出 ≤ 上下文`
按构造成立，它永远不会响）与 `safety_margin`。产物里的 `budget.total_with_margin` 字段
随之消失，读它的旧产物需要重跑。

### Codex 的 GPT-5.6 Terra 可以指了

Codex CLI 除 luna、sol 外还提供 `gpt-5.6-terra`，但打包目录里只记了另外两个，于是没有目标
可指。现在 catalog 有它的行，并配了 `local-codex-completion-gpt-5_6-terra` 与
`local-codex-native-gpt-5_6-terra` 两个目标（`LOCAL_CODEX` 的行不会自动生成目标，得像
luna、sol 一样显式写）。

**默认什么都没变**——它不在任何出厂模型组里，要用得在 `config.toml` 里点名。

⚠ **`quality_score = 82` 没有实测**。它是 owner 定的位置：**在 Sonnet 5（77）与 Opus 5（88）
之间**，同时也落在自家兄弟 luna（70）与 sol（90）之间。后一个区间有厂商依据——目录里
`priority` 是 sol 6 / terra 7 / luna 8，描述依次是「reliable agentic workhorse」/「**balanced**
agentic coding model」/「fast and affordable」——但那只说明**次序**，具体数值仍是拍的。
实测过请改 `model_catalog.psv`。

其余能力列不是抄来的，是照 Codex 本机模型目录核对的：三个模型的上下文窗口、模态与是否支持
搜索工具完全相同。thinking 阶梯取 luna 那一档（`xhigh,high,medium`），因为 terra 自己的
默认推理档也是 `medium`，与 luna 同、与 sol 的 `low` 不同。
### 文档：新增《跑完之后》《调参》《出问题时》三章

以前只有 `--help`（英文）讲得清的那些东西，现在有中文的落点：

- **《跑完之后》**——`out/<名字>/` 里每个文件是什么、`--stage` 六个值各停在哪一步、
  `-annotated.csv` 九列怎么读（按 `conf` 筛出模型自己拿不准的行来人工核对），以及想重跑
  某一步该删哪些产物。
- **《调参》**——字幕太长/太碎怎么调（`--split-length-scale`，也可以写进 `config.toml`），
  识别侧与 LLM 侧各一张旋钮表，每一条都写了默认值、代价和「改完要删什么才生效」。
  `config.toml` 的 `[vad]` 一节此前从模板到文档都没提过，现在两边都有了。
- **《出问题时》**——按症状找那一页的总目录：回退 CPU、显存告警、空字幕、429、
  `config.toml` 没生效……末尾列了提 issue 该带哪几样东西。

`README.md` 的文档一节、`docs/README.md` 的地图都已指向它们。桌面端 README 另加了一节
「界面能设什么」：界面上的每一项对应哪个命令行选项、哪些只有命令行才有，以及**三处默认值
和命令行不一样**（知识库、LLM 看什么、跑完清不清中间产物）。

### 修复：太老的显卡上，识别不再被交给显卡然后报错

「这张卡能不能用」问 CTranslate2 时，问的是「驱动报得出显卡吗」——那是 `cudaGetDeviceCount`，
它数的是设备，不是这块卡有没有对应的核函数。于是一张 GTX 10 系的卡答「有一个」，识别拿着它
去跑，在第一次编码时死于 `no kernel image is available for execution on the device`。文档
承诺的是自动回退 CPU，实际得到的是任务失败。

现在多问一句算力下界（补丁版 CTranslate2 编译到 7.0）：低于它就**回退 CPU 并说明原因**，
和显卡不被支持时的其余阶段一致。

⚠ **比编译范围更新的卡不受影响**：驱动会即时编译，今天的 RTX 50 系正是这么跑的。挡住的只有
比下界更老的卡。

顺带修掉一条过时的提示：CTranslate2 装成没有矩阵后端的版本时，报错里建议的
`--asr-backend wt` 早已随单文件 WT 路径一起删除；现在指向《patched CTranslate2》的安装与
自检说明。

### 文档：显卡回退的说法改准确了

「不支持的显卡自动回退 CPU」这句话对结果是对的，对过程不准：识别用 CTranslate2、人声分离与
第二模型校验用 PyTorch，两者支持列表不同，所以一张 PyTorch 认不出的卡上，识别**可能仍在显卡
上跑**（快十倍，那是好事）。`README.md` 与《资源与大文件》都写清了这一点。
### 一个文件一个进程地跑时，用尽的 agent 订阅现在也会被冻结

本地 agent CLI（codex / claude / agy）没有查额度的命令，所以「订阅用完了」只能从失败里推断：
同一订阅连续失败两次，就发一次极小的探测，探测也失败才冻结两小时。冻结本来就存在 `.state`
里，**但导向冻结的那两次失败只记在内存**——于是一次命令跑一个文件的用法（对每个文件调一次
`python -m finesub.llm.correction_translation`）永远攒不到第二次：每个进程失败一次就退出。
结果是对着一个已经用完的订阅，每个文件仍然照常启动一次 CLI。现在这个计数也落盘了。

顺带：连续失败的证据四小时内有效（比冻结长，这样解冻后的第一次失败会直接进探测，而不是从头
再数两次）。成功照旧立即解冻；计数则在探测成功、或记过失败的那个进程自己调用成功时清零——别的进程留下的计数最多让下一次失败早一步发探测，那次探测成功就把它清掉。

### 「没有可用 API key」的报错现在说清是哪一种等待

以前一律是 `All API keys for <tier> are daily-exhausted or in cooldown.`，把两件相差数小时的
事并成一句：日额度用尽要等配额自己重置，而短时冷却只有二十分钟。现在按实际原因分开报，冷却
还会给出最早可重试的时刻，例如
`No API key for GEMINI_FREE could be tried: 2 in a transient cooldown after recent errors, retryable from 09:43 UTC.`
### 修复：自带的 ffmpeg 缺 `libx264`，纠错一用到剪辑就报错

自动预置的 ffmpeg 钉的是 BtbN 的 **lgpl** 构建，而它配了 `--disable-libx264`；引擎给 LLM
纠错切的每一份剪辑都用 `libx264` 编码——视频窗、agy 的转码，以及把音频窗封成单黑帧 MP4 的
那一步（agy 不收裸音频 MIME）。结果是：**只要一次运行的纠错参考不是纯文本，就会报
`Unknown encoder 'libx264'`**，而且是在纠错阶段才炸，前面的分离与识别已经白跑。

- 清单改钉同一个 release 的 **gpl** 构建。**已经装了 lgpl 的机器会自己换掉**（目录名变了，
  预置时读作缺失），不需要手动清理。
- 复用系统 ffmpeg 的体检也补上了：以前它查的是 `libopus`（我们从来没用过——`.ogg` 是
  soundfile 写的）和 `aac`，唯独不查 `libx264`，所以一个缺 x264 的构建能一路通过。现在查
  `aac` + `libx264`。⚠ **如果你的系统 ffmpeg 没有 libx264，它现在会被判为不可用**，安装器会
  改为下载托管的那份；不想下载就换一个带 libx264 的构建。
- 源码安装自备 ffmpeg 的同理，README 与仓库安装文档已注明。

### 资源启用失败时，报错会说是什么占着目录

安装的最后一步是把解压好的目录改名到位，Windows 在名字被占用时会拒绝。有界重试早就有了，
但**等不到的时候**界面上只剩一行 `[WinError 5] 拒绝访问`——不说是哪个资源，也不说能做什么。
现在会点名资源并列出常见的占用者（杀毒软件、网盘同步、停在该目录的资源管理器/终端），原始
错误仍附在后面。另外，失败后的清理如果也被同一个句柄挡住，不再用它的错误盖掉真正的原因。

### Gemini 3.8 Flash 上线，agy 那一档整体换过去

- **API 侧**：免费档与付费档各加了一行 3.8 Flash，排在同族 3.7 之前。纠错、research 和
  knowledge 现在先试 3.8，失败再依次退回原来的名单——原有顺序一格没动，只是在 3.7 前面
  插了它的新版。
  ⚠ **它的免费档限额（5 RPM / 250k TPM / 20 RPD）是沿用 3.7 的，没有单独核过**——上游
  没有公开这几个数。限流器直接读它们：如果实际额度更低，你会更早撞到 429（管线会退到
  名单里的下一个，不会失败）。核实之后请改 `model_catalog.psv`。
- **Antigravity（agy）侧**：那一档的 Gemini 前端从 3.7 Flash **换成** 3.8 Flash（不是并列）。
  `agy` 预设的 `--test-profile` 目标也跟着换。
  ⚠ **这一步删掉的 3.7 id 后来又加回来了**，所以**本版不需要你改配置**：
  `local-agy-gemini-3_7-flash`（catalog 行）与 `local-agy-media-gemini-3_7-flash` /
  `local-agy-native-gemini-3_7-flash`（两个 target）在同一个开发周期里随「出厂又改回以
  3.7 Flash 为主力」一条重新登记，现在两组 id 都解析得到。

### 老显卡上，识别现在还能用显卡跑

判断「能不能用显卡」以前统一问 PyTorch。但识别用的是 CTranslate2，两者支持的显卡范围不
一样：一张 PyTorch 认不出的老卡，CTranslate2 可能照样跑得动。以前这种机器的识别会白白退到
CPU（慢十倍），现在它会用显卡。

这类机器上，人声分离和第二模型校验仍然走 CPU——它们确实是 PyTorch 的活。

⚠ **本版后来给这条加了下界**：比补丁版 CTranslate2 的编译范围（算力 7.0）更老的卡
——例如 GTX 10 系——仍然回退 CPU，见本节「太老的显卡上，识别不再被交给显卡然后报错」。
这里说的「老显卡」指的是那条线以上、只有 PyTorch 认不出的卡。

### CTranslate2 装坏时不再「跑完但字幕是空的」

识别用的是 CTranslate2，不是 PyTorch，而以前判断「能不能用显卡」问的是 PyTorch。
装了 CPU-only 的 CT2 却有显卡时，会把显卡交给它，然后失败。

**更糟的是那次失败不会让任务停下来**：识别是一段一段做的，一段失败就记一条警告、跳过、
继续下一段。于是每一段都用同样的方式失败，任务「成功」结束，交出一个**空字幕文件**。

现在识别开始前会先问 CT2 自己：不行就**退回 CPU 并说明原因**（慢，但字幕是对的）；
如果它连 CPU 也没有可用的后端（安装或构建有问题），**任务直接报错**并指向 CT2 的安装
说明，而不是安静地产出空文件。

⚠ 报错的位置是**识别阶段开始时**——人声分离和语音检测已经跑过了。想更早发现，需要在
分离之前也装一次识别模型，而那和「分离器与识别模型不同时占显存」是冲突的。

### `--device cpu` 现在让整条任务都离开显卡；桌面「自动」不再把第二模型校验锁在 CPU

- **`--device cpu` 以前只管识别**：人声分离仍按显卡档位自己决定用不用卡，所以
  `--gpu-tier standard --device cpu` 会先在显卡上做分离——正是你想让出去的那张卡。现在这个
  请求传到分离器，三个阶段（分离 / 识别 / 第二模型校验）都不碰 CUDA，且不会再对一张好卡
  打「CUDA 不可用」的假警告。
- **桌面端处理设备保持「自动」时**，如果识别因为 CTranslate2 用不了显卡而退到 CPU，第二模型
  校验会被误当成「用户要求 CPU」而跟着留在 CPU——哪怕显卡空着、PyTorch 用得好好的。现在
  「没选」就是「没选」，校验照常拿到显卡。

### 没有显卡的机器现在是 `cpu` 档，不再冒充「入门显卡档」

以前一台没有显卡的机器会被归到 `entry`（基础 GPU 加速）档，于是它的运行记录里写着
「显存预算 3GB」——一份它从来没有的预算。现在这种机器落在新的 `cpu` 档，记录如实。

也可以手填 `--gpu-tier cpu`，意思是「这次把整张卡让给别的程序」。⚠ 它和 `--device cpu`
不是同一件事的两种写法：**`--gpu-tier cpu --device cuda` 会直接报错**，因为那两句话没法
同时成立。反过来「显卡档 + `--device cpu`」是正常的。

⚠ 一张老到当前 PyTorch 认不出的显卡**仍然算显卡档**（落 `entry`），不会被归到 `cpu`：
识别用的 CTranslate2 有自己的一套支持列表，可能还跑得动它。

### 新增显卡档位 `standard_large_vram`（12GB 起的卡自动选中）

以前 12–16GB 的卡只能二选一：`standard` 的两个分离 worker 但显存预算限死在 6.5GB，
或者 `high` 的 10GB 预算却附带一个**实测更慢**的第三个 worker。

新档位把这两件事拆开：**worker 数与 `standard` 相同（2 个），显存预算与 `high` 相同
（10GB）**。多出来的显存只有一个花家——第二模型校验的快路（要求主模型之外还有 3.5GB
空闲）。换成 `large-v3` 或日语微调那种大模型时，`standard` 不够、这一档够。

`auto` 现在在 12GB 起的卡上直接选它；`high` 不变，仍然只在卡报 ≥24GB 时放行。

### 跑 large-v3 级模型时，加 `--asr-decode-batch 8` 能快 1.4–1.6 倍

这个选项默认还是关的——在默认模型上它只值 6%，不够本。但在 `large-v3` 和日语微调这类
大模型上实测能快 **1.4 到 1.6 倍**，字幕内容的差异在噪声量级。所以用大模型时值得加上它。

代价看你的显卡：8–11GB 的卡（`standard` 档）显存装不下两个模型，第二模型校验会退到 CPU；
12GB 起的卡自动落在新的 `standard_large_vram` 档，显存够，校验照常在显卡上跑。

顺带修了一个数：`large-v3` 的常驻显存一直记着 6.15 GB，那其实是**批量解码时**的数字，
单条解码实测只有 3.89 GB。这让它在中配档上也能和第二模型共用显卡了。

### ASR 多了一个日语备选模型（实测与默认打平）

`--model TransWithAI/whisper-ja-1.5B-ct2` 现在是一个正式列出的选项：Whisper large-v3 的
日语微调，约 3.1 GB，**只有你点名它才会下载**。它享受和默认权重一样的镜像路由与摘要校验。

**在 11 份日语素材上和默认模型比过**：从两者不一致的地方随机抽 200 条做盲听审计，
判决 64 : 70。折回全部字幕行，微调更准的约 7%、默认更准的约 6%，**净额只有 1–3 个
百分点**。它确实很少「整段复读」、漏字也更少，但代价是慢 2.4 倍、显存多一倍。所以它是
一个**给特定毛病用的备选**，不是升级。

### 新增《模型选择》一章

[`docs/manual/guide/models.md`](docs/manual/guide/models.md)：ASR 三个可选模型各自什么时候用（默认的
`large-v3-turbo`、只作开发对照的 `large-v3`、未实测的日语微调）、不可更换的人声分离与
第二模型是什么，以及各家 LLM 后端的使用印象。

### agent CLI 版本太旧会提示一句（但不会拦住你）

用到本地 agent（codex / claude / agy / dsh）时，如果你装的那个 CLI 比我们验证过的版本更旧，
现在会出现一条提示，告诉你装的是哪个版本、我们验证到哪个版本。**只是提示**——调用照常进行，
不会因此少一个可用模型。当前验证到的版本：codex `0.147.0`、claude `2.1.231`、agy `1.1.24`、
dsh `0.1.1-rc.2`。

如果哪天某个 CLI 改了 `--version` 的输出格式，导致我们读不出版本号，也会提示一句——
免得这个检查悄悄失效却看起来一切正常。

### dsh 现在只放行核对过的插件

以前我们是**按名字逐个关掉**不想让模型用的 dsh 插件（dsh 没有「只允许这几个」的开关）。
这意味着你自己往 `$DSH_HOME` 装的插件、或者 dsh 升级新带的插件，我们既没关也没看过，
它们会直接出现在模型面前。

现在每次用 dsh 之前会先问它「你这个 profile 由哪些插件组成」，凡是我们没核对过的，
既**提示**（并说明是你装的还是 dsh 自带的），也**在这次调用里关掉**——相当于反过来变成了
白名单。实测：往 dsh 配置里加一个真插件，不开这条策略时模型确实多出它的工具，开了就没有。

同时把用不到的也关了。出厂 dsh 给模型 11 个工具，现在 5 个——多出来的那些（另一个文件
编辑器、磁盘搜索、几个子 agent 遥控工具）一个都用不上：窗口内容是直接按路径交给它的，
不需要它自己翻磁盘。每一条都是让模型报了工具清单、确认关掉后少了哪个、且照样能答题才关的。

四点要知道：

- **万一 dsh 答不出它由哪些插件组成，这次就不走 dsh 了**，直接换名单里的下一个模型，
  并说明原因。因为清单拿不到就没法保证「只放行核对过的」，与其冒险跑，不如换一个。
  确实想在这种情况下继续用 dsh，把 `deny_unknown_plugins` 设成 False。
- 万一哪天 dsh 升级新带的插件是它自己运行需要的，这条策略会把它也关掉、dsh 会明显报错。
  这是故意的（比悄悄改变行为好找），真遇到时可以先把这条策略关掉应急。
- **如果你把 dsh 配置放在自定义的 `DSH_HOME`，现在会被用上了。** 以前这个环境变量会被我们
  滤掉，结果是我们的调用读默认的 `~/.dsh`，你自己敲 `dsh` 读的却是另一处。
- 有 dsh 任务跑到一半没跑完的话，这个改动会让它从上一个未完成的窗口重跑。
### 一个窗口最多拆一次，之后任务停下来报错

一句字幕太长、模型答不完时，程序会把那个窗口对半拆开重试。以前这个拆分没有上限：真正卡住的
窗口会被反复对半、一路花掉配额，最后仍然失败。现在**最多拆一次**，半窗还不成就停下这个任务
并说清楚是哪个窗口——不再拿配额换同一个失败。

产物里的窗口编号因此只会出现 `0001-a` / `0001-b` 两种后缀，不再有 `0001-a-a`。断点续跑
也一样受这条限制（以前续跑时重新适配窗口的那条路没有上限，能绕过它）；但**之前已经跑完并
记录下来的窗口不受影响**，照常复用——已完成的产物不会因为今天换了个参数就作废。

### 可以让字幕沿用一套固定的翻译口味了

一家字幕组、一位译者的习惯 —— 引号怎么标、自称怎么转、语气松还是紧 —— 现在是知识库里的一个
条目，每条约定是里面的一行：

```powershell
python -m finesub.llm.knowledge new style 某字幕组 --intro "某字幕组的中文字幕口味"
python -m finesub.llm.knowledge edit 某字幕组     # 在「约定」节里一行写一条
finesub 视频.mp4 --style 某字幕组
```

也可以写进 `config.toml` 当默认（`[llm] style = "某字幕组"`），多套用逗号分隔。这套约定会进
纠错/翻译的提示词；跑完之后，如果这次带了人工精修字幕（`--refined-srt` 配
`--knowledge update`），AI 还会把这次看到的**成类做法**提回同一个条目——它只动你点名的那一
套，而且没有精修对照时不会动（否则就是它把自己的习惯学回去）。

每节最多 20 行、每行 200 字，整条还有一个约 6000 token 的总量上限。写满了要加新的就得先改掉
或删掉一条：给模型看的篇幅有限，逼着你留下真正值得留的。超出总量时这一次只能压缩（改短、
合并或删几条），不会因此卡住不让你改。举例时给约定和例子用同一个方括号短名配对，指向不存在
的约定会被拒绝。

风格常和它服务的主播/作品同名，这是允许的；同名时命令行要写成 `style/某字幕组`
（`show`、`edit`、`retire`、`ingest`、`share push` 都一样），不写会列出有哪几个同名的，
**不会替你猜**。

⚠ 中途改 `--style` 不会让已经翻好的部分重跑，前半段会保持原来的口吻。要整片统一就重跑一遍。

**不写 `--style` 时**会去用一套叫 `default_style` 的风格——你自己建过才有，没有就当没这
回事（不会报错）。想让它一直生效，就把常用约定写进这个名字下面。用
`--llm-difficulty efficiency`（最省的一档）时默认不用风格，要用就明写 `--style-mode read`。

原先那两个 markdown 台账（`常见翻译错误` 与 `翻译范例`）**退役了**：不再注入提示词，AI 也
不再往里写。它们的内容该不该变成一套 style，由你自己决定——`knowledge ingest` 可以把任何
一份材料蒸馏进一个条目。

### 知识库：散文行里可以写竖线了

以前不管哪一节，一行里出现三个及以上竖线会被当成术语行、恰好两个会直接报格式错误。字幕的
多人行本来就是用 ` | ` 连起来的，所以这类句子写不进条目。现在**只收散文的小节里竖线就是普通
字符**，术语行的那两条规则只在允许术语行的小节里生效（比如 streamer 的「频道用语」）。

### `--asr-decode-batch` 现在真的会组批（但默认仍关）

这个选项以前只是被记录、不起作用。现在设成 4 会让识别把接下来几段一起解码。实测在 12 份
素材上只快约 6%，而且批越大越容易改动个别字（16 时明显），所以默认值还是 1；除非你自己
想试，不用动它。

### 第二模型校验（Qwen 裁判）更快了，字幕内容不变

一条素材跑完 Whisper 之后，会有一个小模型再听一遍可疑片段。以前它一条一条听，每条约
半秒到一秒，加上约 3 秒的模型加载；现在它把片段**成批**听（16 条 12.7 秒→1.5 秒），并且
在**主识别还在跑的时候**就把模型装好（显存足够的档位；4 GB 显卡照旧等主识别结束）。
一条 8 分钟素材的这一步从 4.8 秒降到 0.9 秒。单次要听的音频很多时（约两分半以上，比如
缺口很长或将来整段复核），还会自动切到一条编译过的快路：首次多等约半分钟编译，之后每分钟
素材只要 0.7 秒；显存不够的档位不走这条路。

听到的内容偶尔会有一两个字不同（同一段音频两种算法给出不同的近似读法），但决定「删不删
这条字幕」的判断在 31 个案例里 31 个一致。想关掉那条快路：环境变量 `FINESUB_REFEREE_ACCEL=0`。

### 同一个标题写了两份文件时，不再变成两个同名词条

旧知识库里可能有两个文件写的是同一个条目（比如文件名一个用「の」一个用「ノ」，标题却一模一样）。
迁移过去会得到两个同名词条，按名字找只会找到其中一个，另一个的内容就此失联——而且**没有任何提示**。

现在会挑一份作为正主（**改动时间较新的那份；时间一样就取内容较多的**），另一份的内容整段并进
正主的「待归类」小节，并让它自己退场。**一个字都不丢**，只是需要你或 agent 后续看一眼那些行
该归到哪。迁移报告里会写明挑了哪份、并了哪份。

### 让 agent 替你做的几件事，改成它自己去找

原先那几份任务说明依赖 Claude Code 的「skill」机制自动注入。现在它们搬到了仓库根的
`agent-tasks/`，任何能读文件的 AI agent 都能自己找到、自己读——不再绑定某一个工具，也不需要
安装或配置。你只要说「审一下这次 run」「把这份笔记加进知识库」这类话就行。

清单与用法见 [`docs/manual/guide/use-with-agent.md`](docs/manual/guide/use-with-agent.md)。


### 升级不再因为「格式不合」打不开知识库

拿一位用户的真实知识库实测 0.4.2→0.5.0 的一次性迁移，撞上两个硬阻塞：词条里有自定义小节
（比如「翻译约定」）时导入直接报错中止；以及导入后的逐字节校验不过就删库中止——而校验之所以
不过，是因为我们**故意**丢掉了整行 HTML 注释（那本是给我们自己的说明注释用的规则），
外加小节末尾多写的空行没被记下来。两件都是我们自己的规则撞上了别人的写法。

现在导入器只做档案员：读不懂的小节**原样收下**（保留原小节名），用户自己写的注释和空行
一并保留，所以逐字节校验照旧全强度通过。读不懂的内容随后被自动归到「待归类」，交给模型去
判断该怎么归位——**不再靠给每种写法打补丁去硬凑格式**。

### 新命令：把一份材料蒸馏进知识库

`python -m finesub.llm.knowledge ingest --subject <条目> --material <文件>`：你自己写的主播
习惯笔记、存下来的网页、别处整理的术语表，都可以交给模型蒸馏成对某个条目的修改提案。
`--prompt` 可以加一句交代（「重点收自称与观众叫法」）来偏向它收什么。和其他 LLM 入口一样
三档：默认只渲染提示词不联网，`--execute` 才跑，`--apply` 才写库。

收录标准写进了共用的判断标准：知识库只为**让 ASR 听对**和**让字幕写对**两件事服务，别的
不收。⚠ 从材料吸收时手上没有本次的转写文本作对照，所以这一轮**不记误听**——那要留给跑完
一次纠错、有精修对照的那一轮。

（原先塞在 `repair --material` 里的同一能力搬到了这里；`repair` 现在只处理扫描出的候选。）

### 人工维护命令的实现改名

`python -m finesub.llm.knowledge` 这条命令没变，改的是它的实现位置：
`knowledge/node/cli.py` → `knowledge/maintain.py`。原来的 `node.cli` 这个叫法容易被误读。


### 共享库拉取的合并冲突不再打完就没

`share pull` 遇到本地与远端都改过同一个字段时，一直是**保留本地、丢弃远端、打印一行**。
那一行滚出屏幕就没了，而且因为远端值从不落库，**下一次 pull 会把同一条冲突再报一遍**——
既没人记得处理过没有，也没有任何地方能回去看当时两边各是什么。

现在每条未决字段写进知识库根的 `share-conflicts.jsonl`（两边的值、共同基线、是哪个条目的哪个
字段、哪次 pull 看到的），并新增 `share conflicts` 列出未决项。`--repair` 把它们连同条目**当前**
的内容交给模型重判，三档与其他 LLM 入口一致：默认只渲染 prompt，`--execute` 才跑会话，
再加 `--apply` 才落库，且仍走和其他写入完全相同的校验→应用路径。

两种裁定的粘性不同，因为冲突会被反复上报：「本地是对的」会粘住，之后的 pull 不再重开；
「我改掉了」不粘——同一条再出现就说明没改成，会重新打开。模型说「改好了」也不算数：
字段没真的变化时那条保持未决。

### 修复：人声分离跑完不把显存还回来

`run_vocal_separation` 返回后，**一整份 fp32 Roformer 权重（676 个张量，约 0.60 GiB）
仍留在显存里**——pool 的 master 已置 None、租约归零、`gc.collect()`、`empty_cache()`
乃至 `torch.compiler.reset()` 全做过都没用，`audio-separator` 下游还有一条看不见的引用
吊着那个 module。

**是按调用漏，不是按 worker。** 批量是同进程线程，所以每个文件漏一次：十个文件六 GiB，
而 `entry` 档声称只要 3GB。

**修法走过一次弯路。** 第一版是 `to("cpu")`——把权重搬下 GPU。显存读数确实好看了
（0.615 → 0.009 GiB），但那条隐藏引用在主机上一样吊着它：四次连跑实测，活着的 CPU 张量
每次精确 **+0.595 GiB**，RSS 跟着涨。**显存泄漏被搬成了内存泄漏**，而当时的回归测试只看
`torch.cuda.memory_allocated()`，看不见。评审抓到了这一点。

现行修法是**释放存储而不是搬家**：把每个 parameter/buffer 的 data 换成空张量。谁还握着这个
module，拿到的是一个参数为空的壳——无害，因为没人复用它（pool 已丢掉 `_master`，下一次
acquire 从 checkpoint 重建）。四次连跑实测：CUDA 残留 0.009–0.010 GiB，**CPU 张量全 0.000**，
RSS 从第二次起持平（第一次那 1.2 GiB 是库与模型机制的一次性加载）。

它还牵出两件事：

- **VAD-ASR 阶段的显存预算此前一直在量错东西。** 那一栏的 `peak_gmem`（0.87 / 1.55 /
  2.22 GiB）主要是这份残留；泄漏一修就只剩 0.22–0.26 GiB。
- 顺带确认 **CT2 的分配对 torch 计数器不可见**，所以 Whisper 解码器本来也没被那个检查覆盖。
  重资源测试里那条「防止空洞通过」的守卫（`peak_gmem > 256MB`）因此是在验一件它验不到的事，
  **它一直能过只是因为量到了泄漏**。现在改成从产物验：没有 segments 就是解码器没跑。

新增重资源回归 `test_the_separator_gives_its_weights_back`：连跑**三次**分离，
CUDA 与**主机侧** torch 张量残留都必须低于 0.15 GiB 且**不随次数放宽**——一次看得出泄漏大小，
两次看得出是否累加，三次才分得清「有界的一次性开销」和「无限增长」。同时断言两侧，
是因为只看显存正好漏掉上面那种修法。

**顺带发现那条重资源测试的 ASR 那一半一直是空跑的**：合成素材是包络下的纯音，能骗过能量
VAD，但解码器转不出任何东西——三个档位实测 segments 全为 0。它此前"通过"，靠的正是被泄漏
的权重喂饱的那个守卫。现在守卫改成从产物验，而 ASR 那一半改用真实语音
（`assets/harvard.flac`，`assets/` 不进仓库，缺失时明确 skip 并说明）；
分离器那一半照常跑，它一直是真的。

### 修复：Python 3.10 会静默忽略配置文件里的联网 opt-out

上一轮把 `tomllib` 改成惰性导入时，`except ImportError: return False` 等于「读不到配置就当
没禁用」——于是 3.10 用户即使照 `docs/manual/guide/resources.md` 写了 `[cli] update_check = false`，
CLI 仍然会去访问 PyPI。一个文档明确承诺过的开关被静默忽略，而且恰好是在联网这条轴上。

两处改动：wheel 为 3.10 声明 `tomli` backport，让这个设置在所有支持的版本上都真的生效；
同时把无法解析时的默认从「未禁用」翻成**「按禁用处理」**——读不到就说明我们无法确认用户
是否要求过别联网，那就不联。代价是万一 backport 也缺席，3.10 用户会少一条提醒，
这比替他们做联网决定要好。

### 修复：发布 CLI 在 Python 3.10 上会全面启动失败

`update_check.py` 在模块层 `import tomllib`，而它是 3.11+ 才进标准库；发布 CLI 的壳声明
支持 3.10（`cli/pyproject.toml`）。该模块在**每个非帮助命令**分发前被导入，所以 3.10 上
不只是更新提醒失效——`setup`、转录、卸载全都直接 `ModuleNotFoundError`。

改成惰性导入并吞掉 `ImportError`：3.10 上只是文件级开关不可用，环境变量
`FINESUB_NO_UPDATE_CHECK` 照常。新增源码守卫
`test_the_thin_cli_stays_importable_on_python_310`——静态检查，因为本套件里没有 3.10 解释器，
而一条需要它才能跑的守卫等于永远不跑。

### 修复：更新提醒的版本比较不符合 PEP 440

两处：`0.5.0.post1` 相对 `0.5.0` 被判成「没有更新」，**漏掉正式 hotfix**；`1.0.0` 相对
等价的 `1.0` 被判成有更新，**造出假提醒**。现在保留 post 序号参与排序，并在比较前剥掉
无意义的末尾零。

### 修复：显式 `--device cpu` 时不该报显存不足

`gpu-vram-short` 原来在 `resolve_device` **之前**触发，压根没看设备——一台有显卡但用户
指定 `--device cpu` 的机器，会因为「显存不够」被警告一次，而那次运行根本不碰显存。
告警移到设备定下来之后，`--device cpu` 与 CPU 回退都静默。

### 新增 `[llm] proxy`：LLM API 请求走代理

一处设置，覆盖 LLM 层全部出网调用——Gemini REST、OpenAI 兼容 / Anthropic 端点、
媒体上传、Exa / Gemma4 / Tavily 检索、免费的 `countTokens`。

- 不写这一行 = 沿用 `HTTPS_PROXY` 等环境变量（0.5.0 之前的行为，不变）
- `proxy = "<url>"` = 走它，并忽略环境变量
- `proxy = "direct"` = 强制直连，并忽略环境变量

**只管 API，不管下载。** 实现上因此是一个显式的客户端工厂
（`finesub/llm/http.py`），而不是把代理写回 `os.environ`——环境变量会被下载族的
路由发现读到，那样就会连带把下载也改道，而这不是这项设置承诺的事。

工厂配两道检查。一条源码守卫：`finesub/llm/` 里除 `http.py` 外不得出现 `httpx.Client`，
**默认参数里也不行**——写它时立刻抓到了第五个此前没被列进来的出口（Gemini 断点续传上传）。
这正是显式接缝值得那 40 行的地方：漏掉一个出口两种做法都是静默的，但只有这一种能被查出来。

另一道是走真 socket 的证明：本机起一个极小的转发代理和一个源站，用请求行区分
（被代理的 HTTP 请求带**绝对 URI**）来确认请求真的改道了，而不只是参数传对了。
它**不进默认套件**——快且不出机器，但不该让每次 `pytest -q` 都去绑端口；
要跑加 `--run-network-mock`。

⚠ 开代理会改变失败的样子：Gemini 对机房 / 共享出口 IP 有风控，会直接拒答
（`LLMIPRiskError` 认得这种回复）。「检索能通、纠错一直失败」是这条设置下的正常现象。
本机 agent 不受影响——它们是自己登录、自己发请求的外部程序。

### CLI：命令跑完后提醒新版本

`finesub` 每天最多查一次 PyPI，发现更新的**正式版**就在 stderr 打一行并给出
`uv tool upgrade finesub`。只提醒，从不自动升级。

按 pip / `gh` / npm update-notifier 那套已经收敛的纪律做：

- **不阻塞**——查询在后台守护线程上跟命令并行，命令结束后最多再等 0.2 秒，没查完就用上次的答案。
- **失败完全静默**——没网、返回体不对、状态文件写不进去，统统一个字不打。
  一个能打印错误的版本提醒，比没有版本提醒更糟。
- **装完第一次运行不提醒**，那一次只把缓存种下（`update-check.json`，在共享数据目录）。
- **stderr、仅交互终端、`CI` 环境变量存在时不打**；`setup` / `uninstall` / `--help` 不打。
- 关掉：`FINESUB_NO_UPDATE_CHECK=1`，或 `config.toml` 的 `[cli] update_check = false`。

数据源用 PyPI 的 `info.version` 而不是 GitHub Releases：一次免鉴权请求，没有
60 次/小时/IP 的额度要分，而且 `info.version` 的定义就是「最新的非预发布版本」——
正好就是我们要的频道划分，不用自己实现。**预发布版本号（`0.5.0rc1` 这类）因此
天然不会被推荐**，`is_newer` 又在其上再挡一层。

### 路由预设：`agy` 拆成 `agy-hybrid` 与 `agy`

原来的 `agy` 预设混着两种东西：免费 Gemini API 打头，agy 的 Opus / Gemini 兜底。
名字没说这件事，想「只走订阅」的人得自己叠一个 `execution_policy = "agent-only"`。

- 原预设改名 **`agy-hybrid`**（名单不变），名称改为「agy 混合（免费 API 打头）」。
- 新增 **`agy`**：同样的格子，绑到新的 `agy-only-capable` / `agy-only-basic`
  两个组——就是原来的名单去掉 API 那一行。
- **`agy` 的 `test_target` 另指** `local-agy-media-gemini-3_7-flash`。
  继承默认预设那个免费 Gemini Lite 的话，`--test-profile` 会把整轮运行的每一次调用
  都钉在它上面——「纯 agy」的测试全跑去打 API，正是这个预设要避免的事。

写进 config 的是 preset 名，所以 `preset = "agy"` 的语义变了（现在是纯订阅）。
想保持原行为改写成 `preset = "agy-hybrid"`。

为什么用「新模型组」而不是「预设自带 policy」：policy 是**全局后端闸门**，
只能禁掉一个组已经列出的后端、永远不能添一个组没列的（`model_routes.toml` 里
写死的架构意图）。把 policy 绑进预设会让这条不变量变糊。两条路仍可叠加。

### 知识库：streamer 新增 `[问候语]` / `[结束语]`

登记在「频道用语」节（term 体、对外核查、随节共享）。定式台词正是「ASR 易错 + 有固定译法」
的那一类，而 term 行的四列恰好装得下「原句|定译|别名|什么时候说」。

**登记但不是 core**：不是每个主播都有固定问候语，留成 core 会让每个条目的完整预览
都多两行空槽提醒。登记的作用是共享策略——表外标记 fail-closed 成 `local`，
不登记的话跨库共享时会被丢掉。

### 知识库：登记的非 core 标记现在也渲染它的说明

完整预览过去把非 core 标记渲染成一行光秃秃的名字（`登记的其他标记：[X]、[Y]`），
而喂给知识任务的结构 fragment **只列 core 标记**。两处一凑，`core = false` 的实际
含义就成了「模型看得见这个标记，但无从知道该往里写什么、写成什么形状」——
`note` 字段在非 core 上是**死数据**。

现在它们和 core 标记一样带 note 渲染，只是仍不占空槽、不提醒。`common` 的
`[当前版本]` 因此第一次真的说出了自己那句「易腐信息；只在收录范围需要它界定时才写」。

### 知识库：`common` 自由节的说明注释不再逐节重复

`common` 的 `strict_sections = false`，每个未登记节名都解析到同一个 `default_section`，
于是完整预览把同一段用途/收录纪律在「角色」「地区」「组织」……下各印一遍——样板条目
《原神》里印了五遍。

那段话本来就不是在讲某一节，而是在讲「任何自由节能收什么」。现在它在全部小节之前
渲染一次，用一句「以下自由节（节名自取）统一按这条规则收录」划定范围。**具名节仍各自
带自己的那份**——那里的文字确实是节局部的。

只影响完整预览（用户与知识更新任务），纠错注入面逐字节不变，因此不 bump `PROMPT_VERSION`。

### `--gpu-budget-gb 4|8|12|16` 换成 `--gpu-tier entry|standard|high`，默认 `auto`

档位一直是**整卡显存**，但选项名（"budget"）和桌面端的「显存预算」读起来像
「允许 finesub 占用多少」。**数字本身就是那个歧义**：「8」既读得通「我的卡有 8GB」，
也读得通「只准用 8GB」，而两种读法选出的档位相反——16GB 卡填 4，语言裁判算出
装不下就静默掉到 CPU（慢很多）；8GB 卡填 16，分离器开四个实例然后 OOM。

所以档位改成按**显卡等级**命名，各自带着它的要求：

| 档位 | **需要空闲显存** | 内存 | 分离器实例 | 这一步 `auto` 选中它的卡 |
| --- | ---: | ---: | ---: | ---: |
| `entry` | **3GiB** | 8GB | 1 | 4–7GB |
| `standard` | **6.5GiB** | 8GB | 2 | 8–11GB |
| `high` | **10GiB** | 8GB | 3 | ≥12GB |

⚠ **最后一栏是这一步的取值。** 本版后来两次改了 `auto` 的落点（`high` 收紧到 ≥24GB、
12–23GB 改落新的 `standard_large_vram`），并新增了 `cpu` 档；档位共有五个而不是三个。
当前映射见本节更靠前的几条与《资源与大文件》。

**显存那一栏写的是「空闲」量，不是卡的容量**——桌面、合成器和驱动本来就占着一部分。
卡的容量只在 `auto` 定档时出现一瞬（减 `容量/8 + 0.5` 的预留后匹配前一栏），之后没有
任何地方见到它。把它当成要求，正是「我的卡有 8GB 所以装得下」变成 OOM 的那条路；
最后一栏是那个减法的结果，写出来只为让人对号入座。

- **默认 `auto`**（省略该选项同义），直接读驱动报的显存定档。桌面端下拉框每一档都写着
  自己的要求，标签由「显存预算」改为「显卡档位」。
- 定档先四舍五入到整 GiB 再向下取档。驱动从不报标称值——16GB 的 RTX 5070 Ti 实测报
  15.92 GiB，12GB 卡也只报 11 点几，直接向下取会把每张卡都降一级、白少一个分离器
  实例，而且不出声。
- 手填只有一个用途了：把卡让给别的程序。
- 没有可用 CUDA 设备时回落 `entry`，不额外告警（CPU 回退已经警告过一次）。

**去掉了 16GB / 4 实例的那一档。** 理由不是它多余，是它**更慢**：
`docs/separator-optimization.md` E7 的 worker 阶梯把吞吐峰值定在**两个** worker
（AOTI 1.098×、eager 1.048×），3 个降到 1.061×/1.046×，4 个再降到 1.050×/1.029×。
而且 4 worker 只在音频 **≥15 分钟**时才够得着（worker 数 =
`min(档位实例数, floor(时长/300)+1)`），那恰好是差距最大的区间。一个要多占显存、
换来更慢的档位不是档位。3 实例那一级保留——E7 出自单张卡，且 worker 数与分块规划
绑定，再往下砍会移动产物边界。

内存那一栏**三档相同不是漏填**：RAM 用量由模型加载与解码窗决定，两者都不随档位缩放；
随档位变的只有分离器实例数，那是 GPU 侧的计数。而且它是一条违规告警而非预留，
真要按档收紧得先有每档实测峰值。

**不做软上限**：CT2 遇 CUDA OOM 是进程级 abort，一个兑现不了的上限比没有更糟。

### `auto` 的预留改成随卡缩放：`容量 / 8 + 0.5`

原来是固定 1 GiB。它对 4GB 卡刚好，对 24GB 卡则明显太少——卡越大，卡上本来跑着的
东西（更大的桌面、更多显示器、更舍得缓存的驱动）也越多。

两个常数不是拟合出来的，是**选来让曲线正好穿过档位表**的：4GB→1.0、8GB→1.5、
12GB→2.0，减完剩下的正好是 3 / 6.5 / 10——三档各自的要求。这就是把它写成规则而不是
第四列的意义：同样那三个数，但现在延伸到了表里没写过的卡（16GB→2.5，24GB→3.5）。
匹配因此用 `<=`，否则每张标称卡都会掉一档。

**它仍然是探测余量，不是对真实占用的核算。** 本机对照（RTX 5070 Ti，桌面空闲）：
驱动报总量 15.92 GiB，`mem_get_info` 报实际占用 **1.24 GiB**，公式假设 2.50——
偏保守 1.18 GiB，是安全的那个方向（估少了空闲只会掉一档，估多了会 OOM）。
对照取自桌面空闲时；真开着浏览器或游戏占用会高得多。

### `entry` 档的说明改写：它是「基础 GPU 加速」，不是「弱卡专用」

加上 `auto` 的上限和新的显存告警之后，`entry` 那句「入门显卡」就有歧义了——它同时是
**最低的那一档 GPU 加速**，也是**显卡完全用不了时落到的那一档**，两件事挤在一个说法里。

现在的口径：**显卡受支持、且空闲显存 ≥3GB 时，`entry` 给你基础的 GPU 加速；否则仍然能走
CPU。** 三种情况都落到 `entry`，但后果不同：

| 情况 | 会怎样 |
| --- | --- |
| 显卡支持、空闲 ≥3GB | 拿到基础 GPU 加速，正常跑 |
| 没显卡 / 这版 PyTorch 不支持这张卡 | **自动回退 CPU** 并打 `Warning:`，能出正确字幕，只是慢很多 |
| 显卡能用但空闲显存不够 | **不自动转 CPU**（那会改变产物切分），打一条警告说清差多少，然后照跑 |

同步改了：`--help` 的档位说明（顺带把开头一句从「这是哪一级的卡」改成「让这台机器同时干
多少活」——档位在 CPU 运行上一样起作用，它决定分离 worker 数）、桌面端下拉的中英文案、
README 的档位那一条与「环境要求」一节，以及 `docs/manual/guide/resources.md` 新增的
「显卡档位与 CPU 回退」一节（README 的文档索引指了过去）。`repo-install.md` 原来写
「需要 NVIDIA GPU」，也改成「没有也能跑，只是会回退 CPU 并慢很多」。

### 新增：显存不够时会说一声（`gpu-vram-short`）

此前有个真窟窿：**没有「显存太小就转 CPU」这条路**。没显卡或显卡不支持会干净地回退
CPU（慢但能跑完），但一张**能用只是太小**的卡不会——`resolve_device` 返回 `cuda`，
一切照常上 GPU，然后撞上 OOM。分离器那边是普通异常直接终止；ASR 走 CT2 更糟，
**CUDA OOM 是进程级硬中止**，连接都接不住。也就是说，一个本可以慢慢跑完的任务会直接崩。

两个 GPU 阶段现在各自在拿到 profile 之后、干活之前，拿驱动报的**当下空闲显存**和所选
档位的要求比一次，不够就打一条警告，给出「关掉占显存的程序 / 降档 / `--device cpu`」。

**只告警，不降档也不拒跑：**

- 降档会改变分离 worker 数 → 分块规划 → **产物边界**，同一个文件会因为「当时还开着
  什么」而产出不同切分。`auto` 读容量而不读空闲，正是为了让档位稳定；活数字不该从这里
  绕回来变成决策。
- **不够 ≠ 跑不了**：`entry` 实测峰值 2.26GiB，要求写的是 3GiB，略低于要求的卡照样能跑完
  不少素材。拒跑会拿走本来能成的运行。

**判据与位置对 `auto` 和手填一视同仁**——6GB 卡手填 `standard` 与经 `auto` 落到
`standard` 得到同一句话。用户点名要某个档位，欠他的是事实，不是替他改主意。
已在最小档时不建议「再降一档」（那句话在最需要出路时毫无用处），只留另外两条出路。
没有可用 CUDA 设备时不告警——那台机器在 CPU 路上，`resolve_device` 已经说过一次。

### `auto` 最高只选到 `standard`，`high` 需要卡报 ≥24GB

**有余量不等于该用。** `high` 跑三个分离 worker，而 E7 的 worker 阶梯把吞吐峰值定在
**两个**——三个是实测更慢的。原来的 `auto` 只看「装不装得下」，于是 12GB 及以上的卡
一律拿到 `high`：因为卡更大，换来一次更慢的运行，正好和档位的用意相反。

这一步的落点：

| 卡报的显存 | 这一步的 `auto` 选 |
| --- | --- |
| 无显卡 / 这版 torch 不支持这张卡 / 显存不足 | `entry` |
| <8GB | `entry` |
| 8–23GB | `standard` |
| ≥24GB | `high` |

`high` 始终可以手填。上限只会**往下压**，不会把小卡抬上去。

⚠ **上表是这一步的中间状态，不是本版的最终映射**：同一周期里后来又有两处改动——
无显卡的机器改落新的 `cpu` 档，12–23GB 的卡改落新的 `standard_large_vram` 档。
当前映射见本节更靠前的那两条，以及《资源与大文件》的档位表。

「显卡不支持」那一条之所以成立，是因为容量探针挂在 `cuda_usable()` 上而不是裸
`is_available()`——一张这版 torch 没有 kernel 的老卡会报「可用」然后跑不动。
显存不足的卡则是另一条分支：没有比 `entry` 更小的档可落，于是取 `entry`、由 OOM 告知，
和手填档位时的行为一致。

⚠ 12–23GB 卡上用 `auto` 的任务，分离 worker 数从 3 变 2，**产物边界会变**（重跑即可）。
本机 16GB 的默认档位因此不再是 `high`——按 E7 两个 worker 才是更快的那一档。
（这一步它落 `standard`；后来 `standard_large_vram` 出现之后落那一档，worker 数同样是 2。）

### 换卡后复测了三档显存/内存预算

`test_resource_budget_pipeline.py` 此前还挂在已退休的数字档位上（`parametrize([4])`），
默认被 skip 所以一直没红。修好并改成跑遍三档，然后在 RTX 5070 Ti 上真跑了一次
（700 秒素材——300 秒的 worker 阶梯要求素材过 600 秒才够得到 3 个分离 worker）：

| 档位 | 分离器 | VAD-ASR | GPU 阈值 | peak_mem | RAM 阈值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `entry` | 2.26 | 0.87 | 3.00 | 2.43 | 8.00 |
| `standard` | 2.88 | 1.55 | 6.50 | 4.00 | 8.00 |
| `high` | 3.51 | 2.22 | 10.00 | 4.81 | 8.00 |

分离器曲线与 5060 Ti 的旧值一致，换卡没改变形状。**没有据此收紧任何阈值**，但它推翻了
一处此前写在代码注释里的说法：RAM **确实随档位缩放**（2.43 → 4.00 → 4.81，对应 1/2/3 个
分离 worker，每个 worker 都在主存里握着自己那块音频）。而且 RAM 才是贴得最近的那一个——
`high` 已用到 8GB 的六成，而 GPU 侧最坏也只用到 3.51/10。真要收紧预算，该先收 RAM，
且该按档分开。注释已改正。

测试现在无论过不过都把测得的数字打出来：一次重资源跑的价值就是那几个数，
让断言把它吞掉会使下一次标定从零开始。

### 资源违规告警改成人能读的单位

`peak_gmem exceeds tier limit (3639984783 > 2791728742)` —— 这条警告只说了
「超了」，超多少、超的是哪一档，都得读者自己按计算器。同一次调用前两行的 debug
行**早就格式化过**，唯独用户真正看得见的这条没有。现在是
`peak_gmem exceeds the entry tier limit (3.39 GiB > 3.00 GiB)`。

（发现方式：临时把阈值收到实测峰值附近，看报警长什么样。顺带确认了当前
3 / 6.5 / 10 的阈值下，只有 `entry` 抓得到 1.5 倍的显存回归，`standard` 与 `high`
全程静默——收紧到实测 +15% 后三档都抓得到，且实测峰值不误报。真要收紧得先在
5070 Ti 上复测，那批数字全出自 5060 Ti。）

⚠ 写进 `config.toml`、桌面偏好、任务记录与 manifest 行里的值全变了；原本用 16 档、
且音频 ≥15 分钟的任务产物边界会变（重跑即可）。产物 metadata 的 `gpu_budget_gb`
字段同时改名 `gpu_tier`（provenance，不匹配只告警）。`tools/` 里调用它的脚本已同步。

### 移除：搜索链末尾免 key 的 DuckDuckGo 兜底

本地检索代理的 search 降级链从 `Exa → Gemma4 grounded → Tavily → DuckDuckGo`
缩短为 `Exa → Gemma4 grounded → Tavily`。extract 本来就没有本地兜底，现在两条路一致。

删它不是因为它没用，是因为**它的失败长得像成功**：那一层是抓 HTML 再用正则解析，
DDG 一改页面结构就解析出零条结果，而「零条结果的成功」读起来正是「网上查不到这个」——
检索最不能编造的就是这个答案。现在所有 pool 都失败时返回错误结果，调用方看得见。

`config.toml` 的 `[providers] duckduckgo` 开关随之消失（留着它也没有意义）。
全部检索 key 都没配的用户，行为从「悄悄降级成低质量结果」变成「不检索」。

### 许可证：自 0.5.0 起改为 GPL-3.0-or-later

代码部分从 MIT 换成 [GPL-3.0-or-later](LICENSE)。`src/finesub/llm/prompt_templates/`
下的 prompt 明文不变，仍是 CC BY-SA 4.0。

**0.4.x 及更早的发行版仍按 MIT 授权**——已发布的授权撤销不了，也没打算撤销。
拿到 0.4.2 的人继续按 MIT 用它；这次变更只约束 0.5.0 起的版本。

⚠ 分发打包产物（Desktop portable / installer）时，GPL 要求随附或提供对应源码。
CLI wheel 自带 `_vendor` 源码快照，天然满足；桌面包靠 README 里指向对应
tag 的说明满足。

### 修复：中文 Windows 上显卡探测可能报「没有显卡」

桌面端列显卡时跑 `nvidia-smi`，那次调用只写了 `text=True` —— 于是用机器的 ANSI 代码页
解码。cp936 上只要驱动吐回一个它映射不了的字节，就抛 `UnicodeDecodeError`，而调用方
把任何异常都当成「没有 NVIDIA 驱动」：**一个错答案，长得跟合法答案一模一样**。
这里的输出全是给人看的名字，所以坏字节替换掉也比丢掉整份枚举强。

⚠ 这条是**外部贡献者 [@Ricori](https://github.com/Ricori) 报的**（[PR #14](https://github.com/caca2331/finesub/pull/14)）。
同一份 PR 里其余几处我们已经独立修过（ffmpeg/ffprobe 解码、Windows 上被句柄占住的
发布性重命名），另有三处它针对的代码路径已经不存在了（知识库转 SQLite 后不再调 git，
下载改走 yt-dlp 的 Python API）。**唯独这一处漏了**——而且不是没人想到：
仓库里本来就有一条「`text=True` 不带 `encoding=` 直接红」的源码守卫，
只是它的扫描面写的是 `src/`，从来没看过 `desktop/`。守卫的**筛选面本身就是守卫的一部分**，
现在它也扫 `desktop/backend` 了。

### 三类「安静地做错」现在会出声

都是**只报警、不修改任何输出**的检查。它们针对的是同一种毛病：出错的那一次和正常的
那一次，从外面看**长得一模一样**——文件写出来了、格式合法、字幕能播，只是内容不对。

- **词时间轴坍塌**（`alignment-collapsed`）。对齐从不大声失败：如果它退化成「所有词
  都在 0 秒」或者「整段话被压进半秒」，返回的仍然是成功。五个各自独立的信号，任何一个
  触发就报——每个都带着自己的前提条件，免得在一段本来就很短的录音上乱叫。
  **看的是产出的时间戳，不是产生它的代码。**
- **时间倒流**（`timeline-out-of-order`）。全局 DP 重分句、稳定化重写、LLM 纠错这三处
  都会重排或替换分段，而在此之前**没有任何一环检查过顺序**。
- **SRT 自检接上了管线**（`srt-invalid` / `srt-line-budget`）。校验器本来就在仓库里，
  但一次都没被调用过。

三条都**不做自动修复**：我们从没量过它们在生产里多久触发一次，而一个没量过的自动修复
只是把一个看不见的错答案换成另一个。

### `--asr-decode-batch`：旋钮在，组批还没实现

`auto`（= 当前档位的取值，各档都是 1）或一个整数。⚠ **填大于 1 的值不会加速**：
组批本身还没做，管线会记下这个值、打一条 `asr-decode-batch-inert` 警告，然后照旧
一个窗口一次解码。放在这里是为了让「已记录但未生效」这件事**说出口**，而不是让人
以为设了就生效了。

⚠ **本版后来实现了组批**（见本节「`--asr-decode-batch` 现在真的会组批」），
这条描述的是它落地之前的状态；`asr-decode-batch-inert` 那条警告随之不再出现。

### 可以把知识库的名字告诉 ASR 的第二模型了

`--asr-context off|terms|full`（默认 **off**）。选出来的词条来自视频标题和你自己写的
`--extra-info`，用的是纠错层本来就在跑的那套检索。

- `terms` —— **只给名字**：条目名、术语的原文/中文定名/各种别名，**不给一句话描述**。
  识别器需要的是「这些字串要拼对」，不是解释。
- `full` —— 与纠错层看到的一样。

多输入跑法也认这个开关（命令行 `--asr-context`，manifest 里的 `asr_context`）——
同一条 `finesub`，见下面「一个入口」。

⚠ 默认关着：它改变第二个模型听到的内容。已经量过（术语命中 3.4% → 30.5%，
而且注入的两百来个名字里只有该出现的那一两个真被写出来），但同时它也改动了八成的
输出——虽然更近的比更远的多 3.6 倍，这些数比的仍是「和纠错层写的一样吗」，
不是「听对了吗」。

### 知识库预注入现在也认「条目里的词条」

以前只看「这个**条目**被提到了吗」，而条目名是作品名和主播名——很少有人真把它说出口。
实测 20 个真实任务里，命中的 351 次有 **347 次是条目里的词条**（角色名、专名），
其中 **87% 的母条目从头到尾没被提过**——那些以前完全看不见。

命中一个词条只注入**那一行 + 它属于哪个条目、哪一节**，不再把整篇拖进来；
别名和误听写法一起参与匹配（片假名/平假名写法不影响）。

### 极低电平的区间不再送去转写

绝对电平（真 dBFS）低到一定程度的区间，现在在解码前就被丢掉，**默认开**。
判据是**峰值与功率均值同时**低于门限（−60 / −70 dBFS）——两个条件缺一不可，
因为耳语的动态范围被压扁，只看峰值会把真耳语一起吃掉。

标定是单向压下去的：一路降到**耳语语料一条带文本的区间都不丢**，再往下留 5 dB。
在 42 份生产录音上它拿掉 **0.32%** 的解码时间、194 个区间，其中 8 个有文本，
**这 8 个全部交给第二模型验过、全是幻觉**。

⚠ **这不是提速**，0.32% 在测量噪声里；它拿掉的是幻觉的燃料。

再往上一档（没那么安静、可能是噪音的那些）**只打标记**，不丢。标记会不会真的变成
第二模型的一次推理，跟随 `--qwen-verify` 的开关——关着就一分钱不花。

### URL 标题：只在用得上的时候抓，而且只抓一次

两处收紧，都是为了「重跑不上网」：

- **只有会跑到纠错/翻译阶段的运行才抓标题**。默认的 `--stage raw-srt` 没有任何东西
  会读 `extra-info`，以前却照样为它跑一趟 yt-dlp。
- **抓不到也记下来**。以前抓失败（B 站限流会回 412）就什么都不写，于是**每次重跑都
  再探一次网**。现在「问过了，没有」会被记进缓存，重跑直接读缓存。
  想重新抓：删掉 `data/reference/url-info.json`。

### 删掉了「VAD 结果可疑」这条警告

以前，一份长录音如果几乎找不到语音，会打印一条 `vad-implausible` 警告。删了。

理由是它触发的那个情形——**整份文件的语音少于 1%**——意味着你拿到的字幕本来就
几乎是空的，打开一眼就看见；而警告让你「检查增益、采样率和能量门限」，
这些在本工具里**都不可配**，所以它既没有告诉你新东西，也没有可做的事。

运行元数据里的 `audio_coverage` **保留**（它只是记录，没有阈值）。

### 幻觉套话清单补上了英文

Whisper 在几乎无人声的音频上会反复编出套话。以前只认三条日文
（`おわり` / `それではまた` / `ありがとうございました`），英文一条都没有，
所以 `Thank you.` / `Thank` / `I'm sorry.` 这类会一路留到成品字幕里。

现在英文也会被送去第二个模型复核；模型说「这里没有这句话」才删。
拿一份壁炉环境音的实测：清掉的幻觉从 42% 提到 **76%**。

⚠ **英文只走这条复核腿，不走「语速不可能」那条**。日文那条腿的门槛是 20 字/秒——
对中日文是物理不可能，对英文却只是正常快语速（约 200 wpm），套上去会误删真话。
另外单独一个 `you.` 故意不认（三个字符会命中真实代词）。

### yt-dlp 升到 2026.8.19

2026.7.4 那版在 YouTube 上会全部 403。

### URL 输入会自动带上视频标题

从 URL 跑的时候，`extra-info` 里会在 URL 那一行下面多一行标题：

```text
视频来源 URL: https://www.bilibili.com/video/BVxxxxxxxxxx
视频标题（yt-dlp 自动抓取，未经人工核对）: 【原神/熟肉】…/四月一日ベレト
媒体文件: out/BVxxxxxxxxxx/BVxxxxxxxxxx.mp4
```

**标注是刻意的**：这一行是从网页上抓来的，不是我们算出来的、也不是你写的，
所以它标明了来源，不裸贴。抓不到就没有这一行，**不会因此让转写失败**
（离线、链接失效、被限流、没装 yt-dlp——一律安静跳过）。

为什么加：纠错层最缺的信息是「这期讲的是什么」，而管线以前什么都没记。
标题通常同时带上了作品名和主播名，是最便宜的补法。

**视频简介不抓**——里面常混着赞助语和频道模板，会把无关词条预注入进来。

### `--lang-redecode on` 现在还会做一次全局语言核对

原来的语言检查只问一件事：「这一窗的语言和最近几窗的多数一样吗？」
所以**整条录音一起判错时它是安静的**——多数本身就是错的，永远矛盾不起来。
实测过一次：89.7% 的日语被判成英语，检查一次都没触发。

`--lang-redecode on` 现在会额外抽查本次录音的 8 个片段，交给第二个模型重新听一遍，
两边对「这条录音主要是什么语言」的判断不一致就报警。**只报警，不会自己改语言。**

它也让 `--lang-redecode on` 在 `--language` 下不再是空转：你**把语言指定错了**，
现在会被说出来（以前完全没有任何提示）。

⚠ 两条要知道的：
- 它抓的是「**整条**判错」。真正的双语录音（一半日语一半英语）它抓不到，
  而且在这种录音上**它反而可能报警**——两个模型各挑了一半，谁都不算错，忽略即可。
- 一轮要 ~17 秒，**所以默认（`auto`）不做**，要显式写 `--lang-redecode on`。

### ASR 略快一点：encoder 输出在输入逐字节相同时复用

`language` 留空（默认）时，faster-whisper 会先编码一遍来猜语言、把结果丢掉，
再编码同一段音频去解码；覆盖率 beam 救援同样会用同一份音频重跑。现在这两种情况下
第二次编码直接复用第一次的结果。**产出完全不变**——命中条件是整份特征逐字节相同，
而 encoder 是纯函数；已按 segments / 时间轴 / 确定性 metadata 逐位相等验收。

23.5 分钟素材上省掉 18 次编码、1.6 秒（识别时间的 3.6%）。填不满 30 秒的窗口拿不到
这个收益，因为上游那两次编码的取值范围差一帧，不是逐字节相同的。

### 运行元数据新增两个诊断字段

`<stem>-metadata.json` 里每个阶段多了 `cpu_sec` 与 `wall_cpu_ratio`，
另有一个 `audio_coverage`（送进模型的语音时长 / 总时长、区间数）。
**两者都只是记录，不参与任何判断**：挂死与否仍由既有的 stall watchdog 决定，
VAD 覆盖率过低仍由 VAD 兜底谓词判断。它们存在是为了这些链**退化时能被看见**。

⚠ 顺带一提实测：健康运行的 `wall_cpu_ratio` 是 **0.5 上下**（阶段是多线程的，
累计 CPU 超过墙钟），不是 1。

**两处覆盖面修正**（都会让你看到以前看不到的东西）：

- **复用旧 VAD 产物的运行现在也会被检查。** VAD 兜底谓词此前只判新算出来的区间，
  跳过 VAD 直接复用 `*-vad.json` 时完全不判——而复用恰恰是没有别的东西会再看它的
  时候。现在两条路都判，所以一份早先跑坏的 VAD 产物会在**复用时**报警，而不是一直
  安静地被用下去。
- **一段语音都没找到的运行现在也记 `audio_coverage`。** 它以前记在「无语音」提前
  返回之后，于是最该被记录的那种跑法恰好没记。

### 字幕行超长的提示不再重复三遍

原始字幕导出会往同一个临时文件写最多三次（渲染一次，每个时间轴 profile 各一次），
过去每次都校验，于是同一条「行超长」提示会打印三遍，而且指着一个用户看不到的
`.part` 临时路径。现在中间几趟不出声，成品文件校验一次，提示里给的是真实文件名。

⚠ 这条起初只改到了一半：纠错阶段自己也有一份同样的循环，`--stage final-srt` 的运行
因此仍然每条提示打三遍（识别那半一遍，纠错那半按时间轴 profile 数再两遍，后两遍还
用的是绝对路径）。2026-09-03 发版预演实跑时发现并补全。

### `--vad-silero-assist` 默认开启，并改由后端 resolver 决定

桌面任务从 0.3.x 起就恒开它（每个任务必经分离器，而这个两信号后置组合正是为那种
残留噪声的人声存在的），CLI 却一直停在 opt-in —— 标定早就做完了，只是默认值忘了翻。

现在三个入口一致：默认**开**，`--no-vad-silero-assist` 关闭，`config.toml` 的
`[vad] silero_assist` 可覆盖。解析链只写在一处
（`vad_asr_stage.resolve_vad_silero_assist`：flag > 配置 > 代码默认），
argparse 传 `None` 表示「用户没说」，桌面端不再自带第三份副本。

**行为变化**：未显式传过这个 flag 的 CLI run，VAD interval 会与以前不同（这个开关
改变的是 interval 本身，不只是怎么找到它们），下游 `-aligned.json` 起随之变化。
**干净的、未经分离的源音频建议显式 `--no-vad-silero-assist`** —— 那种素材上打包
扰动是白付的。成本在流式化之后约为 60min 素材 +3s(CPU) / +1s(CUDA)。

### VAD 前缀：`vad_silero_assist` 从复用键改为 provenance

翻这个开关不再让同一任务里已有的 `*-vad.json` 被判失配并重算。它是用户选择的运行
参数，不匹配既不会让续跑报错、也不会让数据拿不到，所以它记在 `provenance` 里、
不匹配时只 warning，产物照常复用；要全量按新参数重算，新建任务。
复用键只剩音频身份（名字/大小/mtime），比较改成按子集比而非整字典相等——
后者会让**每一份升级前写下的 prefix** 在首次运行时因「旧 4 键 vs 新 3 键」被作废，
正是这次改动要消除的行为。

### 跑着的时候可以加任务、插队、撤掉——不用事先准备 manifest

有批次 id 的运行会在 `out/batch/<id>/` 下放两份文件（启动时打印路径）：`queue.jsonl` 由运行器
维护，是这一批的现状；`control.jsonl` 由你追加，是控制面。往控制面追加一行 `{"source": ...}`
就是加一个任务，`{"item": "x", "priority": 9}` 让还没开始的项插队，`{"item": "x", "drop": true}`
撤掉还没开始的项。两份文件各只有一个写者，你写你的、它写它的，不会互相覆盖。

这也让**位置参数跑法**（`finesub a.wav b.mp4`）第一次有了「加任务」的地方——此前只有
`--manifest` 跑法可以追加。改优先级会重排 ASR 队列，所以已经在排队的项也会跟着动；已经开始的
项不会被打断。

`queue.jsonl` 同时是这次运行的记录：跑完或中断都留着，它的行就是合法的 manifest 行。它的
`_state` 现在真的分 `queued`/`running`（在跑的项另带 `_stage`），因此 `drop` 能准确区分「还没轮到」
与「正在跑」——此前一个下载了三分钟的项也会被当成没开始而撤掉。撤掉是永久的：记成
`_state: dropped`，续跑不会把它重新拾起来（因中断或失败没做完的项才会），整批只剩被撤掉的项时
算跑完——包括续跑一个只剩撤掉项的批：直接结清返回 0，而不是按「没有输入」报错、让它永远停在
未完成。

### `--resume-batch`：接着跑上一个没跑完的批，不用记 id

`finesub --resume-batch` 取最近一个没跑完的批（包括被强杀、没来得及写收尾的）继续；
`finesub --resume-batch <id>` 指定某一个。它查的是 `<用户数据>/batches.json` 这份**指针**
（批次 id、queue 文件在哪、什么时候更新的），不存任何任务。

**超过 7 天的不会被默默捡起来**：会告诉你那批多久没动了，并打印带 id 的确切命令，由你决定。
不做交互确认（会卡住脚本），也不静默继续（一周前的东西突然接着跑正是该防的意外）；显式给了
id 则不受年龄限制。不想接着跑仍然是什么都不做。

**续跑就是那个批本身**：同一个 id、同一个 `out/batch/<id>/`、同一份 `queue.jsonl` 与
`control.jsonl`、同一条记录、同一把锁。所以它跑完就是那个批跑完了，下次不带 id 的续跑不会再挑中
它；`--batch-id` 因此不能与 `--resume-batch` 同给。续跑期间新任务从 `control.jsonl` 进（那份
manifest 已归运行器写）。

**续跑时你亲手打的选项会盖过记下来的值**，没打的照记录来：`finesub --resume-batch --device cpu`
现在真的会换成 CPU（此前记录里的 `device: cuda` 静默胜出，那批在丢了显卡的机器上就再也续不动）。
判据是命令行上出现过没有，不是值等不等于默认值。覆盖会写回 `queue.jsonl`，因此是粘的；`--stage`
往前推会连已经跑完的项一起带上，启动时告诉你有几项因此复活。这条只对续跑的行成立——你自己那份
manifest 和 `control.jsonl` 里的行仍然是行覆盖命令行。

**控制面的进度是持久的，且只在指令真正生效之后推进**：追加了一行、还没被轮询到就被强杀，那一行
下次续跑仍然会执行——写在盘上不等于已经做了；已经生效过的行不重复执行。

批次记录的键是 **(目录, 批次 id)**：`--batch-id nightly` 在两个目录里各跑一次，或两个批在同一秒
启动，此前后者会把前者从全机记录里抹掉、于是那个批再也无法 `--resume-batch`。不带 id 的续跑也
只在本目录的批里挑，别处有而这里没有时会告诉你 `cd` 去哪。

另有两种情况**给了 id 也拒绝**：那批**还在跑**（它持着 `out/batch/<id>/.batch.lock`，续跑会变成
两套 worker 写同一批产物——要加东西请用它的 `control.jsonl`），或那批**是在另一个目录里跑的**
（`out/` 与相对路径都是相对当前目录的，换个目录续跑既找不到上半场、也会把下半场写到别处；
它会告诉你 `cd` 去哪）。同一把锁也挡住了「同一个 `--batch-id` 同时跑两次」——撞上时批量跑法
被指去它的 `control.jsonl`，单输入跑法则被建议换个 id（它没有控制面可指，此前这个分支会直接
报 `NameError` 而不是给出提示）。

**任务侧只是加了一句话，没有加拦截**：重跑同一个源文件时，若要复用的产物超过 7 天没动，
`Continuing task ...` 会带上 `(last run N days ago)`。不拦是因为这里是你自己指名了源文件，
而「接着上次继续」就是 exist-skip 重跑本身——拦它等于拦掉这个特性；不带 id 的批续跑挑的是
你没点名的那一批，那才是需要防的意外。

### 修复：装好的 `finesub` 跑多个输入会直接退出

`finesub a.wav b.mp4`（打包版命令行）此前必然以退出码 2 失败：外壳把每次运行都当成一个任务、
给它追加了一个 `-o`，而那个选项在多输入时会被管线拒绝（它会让每一项写到同一个位置）。
`--manifest` / `--resume-batch` 也会打印一句「源文件必须放在最前面」的误导提示。这是
`finesub batch` 子命令取消（0.4.0 起改为多输入即批量）时漏掉的一半：批量运行不属于任何单个
任务，产物按 `out/<名字>/` 落在当前目录、不进 `tasks.json`，现在启动时会说明这一点。

### 多输入：优先级、失败重试、worker 不再被一个异常带走

- manifest 行新增 `priority`（数字，大的先跑，默认 0）：同时作用于 ASR 优先队列与 LLM 调度。
  给增长型批准备的——批跑到一半追加一个急件，此前只能按「大的先跑」排队等。
- 失败的**阶段**默认自动重试 1 次（`--retry-failed N`，0 关闭）。重试的是阶段不是整项：它前面
  的阶段产物已经在盘上、本来就会被跳过，所以只赔失败的那一段。重试进 batch-status 的 `retry` 事件。
- 一个任务抛出非 `Exception` 的错误（库里的 `SystemExit` 之类）此前会终结所在 bin 的 worker
  线程；asr bin 只有一个 worker，于是队列填满、整批卡住。现在按普通失败处理，bin 不丢 worker。

### 新增使用者文档：一次跑多个输入

`docs/manual/guide/batch.md`——manifest 行能写什么（任何管线选项 + `group`/`priority`）、**跑着的时候
怎么往里加任务**、为什么两项不能共用产物位置、失败/中断/重跑的语义、事件流与逐项日志在哪。

### 知识库并发冲突会回喂给模型重判（B'）

并发写入抢先落库、你的提案被按类型丢弃之后，harness 追加**一轮**修复调用：告诉模型它读的是哪
一版、现在是哪一版、哪几条因为什么被丢，并把相关条目**当前版本**的内容连同该版本的句柄一起给
它，只让它重判这几条——别人已经写了等价内容就跳过，输出空块是正常结果。回喂轮不再给一遍材料
（看不到证据还要补充等于编造）。整个环节尽力而为：主提案早已落库，回喂失败只打告警，运行照常
成功（失败那轮的 exchange 也照记，便于回看）；一次冲突只回喂一轮，最多 6 个条目。只有真有**别的
任务**写进来才回喂：模型自己两行相撞造成的丢弃不再多花一轮调用。

### 多个输入时每一项也有自己的 run 日志

`<user-data>/logs/run-<时间戳>-<输入名>.log` 此前只有单输入前台跑才写。多输入才是没人逐行盯着
的那种运行，现在每项一份：文件在该项第一次说话时才创建（没跑起来的项不留空文件），basename
相同的两项加数字后缀而不是挤进同一个文件。

### 一个入口：`finesub` 直接收多个输入，`batch` 子命令取消

批量不再是另一个命令。`finesub a.wav b.mp4`、`finesub --manifest tasks.jsonl` 与
`finesub a.wav` 走的是同一条路——一个输入就是「N=1」的一项，同样经过三 bin 流水线，只是前台
呈现不同（进度原地重绘、失败打栈、写 run 日志、默认不写 batch-status）。源码安装对应
`python -m finesub.pipeline`；`finesub batch` 与 `python -m finesub.batch` 已移除。

由此带来三点用户可见的变化：

- **管线的每个选项现在都能逐项覆盖**。manifest 行可用的键从 `run_pipeline` 的签名导出，
  `--qwen-verify`、`--word`、`--lang-redecode`、`--split-length-scale`、`--vad-silero-assist`
  五个此前只有单文件能用的选项，现在写进 manifest 行即可生效。
- **多输入时 `--stage` 的默认值改为 `raw-srt`**（原批量默认 `final-srt`），与单文件、与文档
  「LLM 阶段 opt-in」的口径一致：不显式要求就不花 LLM 额度。要纠错翻译加 `--stage final-srt`
  或 `--llm-correct-translate`。
- **输入路径不存在时立即报错退出（码 2）**，不再等到进入管线才抛栈——原本批量就有的投喂前
  预检，现在单文件也有。同一道预检还拒绝**会互相覆盖的产物**：两个输入算出同一个 SRT 路径
  （`dir1/a.wav dir2/a.wav` 同名，或同一个源列两次）直接报错，而不是让后一项按「产物已存在」
  跳过全部阶段、拿着前一项的字幕报成功。
- **属于某一次运行 / 某一个素材的选项在多输入下被拒绝**：写入位置与运行身份
  （`-o/--output`、`--name`、`--task-id`、`--task-artifact-dir`）与逐素材的只读输入
  （`--llm-video`、`--refined-srt`——广播出去不会覆盖文件，但会让 B 拿 A 的素材做纠错、
  并把结果写进知识库）只在单输入时作为默认值，多输入请写进 manifest 行。整批共用的提示
  上下文 `--task-summary` 不在此列，照常继承。
- 产物唯一性检查覆盖**每一道准入**：启动项、运行中追加的 manifest 行、以及 URL 下载解析出
  真实路径的那一刻（后者只让该项失败，不拖累整批），比对最终 SRT 与 LLM 产物目录两个写入根，
  路径按大小写归一。
- **Ctrl-C 第二次立刻退出**：第一次仍是「不再开新任务、等手上这段收尾」，但第二次不再被吞掉。
  统一入口后单文件也走 runner，只保留第一种语义等于让数小时的阶段无法中止。
- `FINESUB_LOG_LEVEL` 恢复生效（单输入与多输入都是）：级别的解析收敛到 `resolve_log_level`
  一处，之前前端把未指定提前解析成 `normal`，环境变量因此对所有路径失灵。

### batch 运行中可以追加任务

`--manifest` 的批在运行期间轮询 manifest 的**追加行**：往文件末尾追加新的 JSONL
行（数秒内生效），新任务加入当前批的下载→ASR→LLM 流水线，batch-status 记 `added` 事件。
append-only——修改已消费的行无效；只有带换行结尾的完整行会被读取，写到一半的行等写完；坏行
打印警告后跳过，不影响运行中的批。批在「所有已知任务完成且最后一次轮询**确定**无新行」时正常
退出，之后追加的行由下一次运行接手（与 resume 一致）——正在写入的尾行或一次读取失败都不算
「无新行」，批会多等几轮让它写完（连续 3 轮仍未完成才告警退出）。

### 并行默认值：任务间开、任务内关（windows 1 / tasks 2）

`--llm-parallel-windows` 默认从 4 改为 **1**，`--max-parallel-tasks` 默认从 1 改为
**2**：任务之间并行（互不共享上下文，无质量代价），任务之内默认串行（保留 advice 台账与前缀
缓存收益）。原有行为可通过显式传参恢复。三个旋钮都由用户覆盖，但**不彼此独立**：保底 agent 槽
在任务起步就占住，所以 `[llm].local_agent_max_parallel`（默认 4）必须不低于
`--max-parallel-tasks`，否则多出来的任务会卡在起步处等前一个任务整体结束。

reference_ingest 不再特殊对待：任务不带调度组、直接吃 batch 的并发默认值，与其它批一致。
代价是批内知识累积不再保证「后一条能读到前一条刚提交的词条」——素材通常互不相关，而写库
自 W2 起本就支持并发写。

### 并行路径的六处修正（2026-08-30 复审）

- 知识库并发：竞争提交恰好落在校验与写事务之间时，事务内化解掉全部操作后仍会提交一个**零内容
  revision** 并报成功（历史里多出幽灵版本、按版本号判断「有没有变化」的地方全错）。现在这种
  情况与事务前化解一样返回 `rev=None`。
- 超长素材的分块调查在 conversational 后端下会并发派发到同一个人的单条 agent 队列——纠错阶段
  的「强制串行」发生在研究之后、只看纠错格，覆盖不到它。现在研究阶段按自己的路由独立判断。
- `--manifest` 启动时读了两次 manifest：两次读取之间追加的行会被记为已消费却
  从未构建，本次运行永远不会跑它。改为单次快照同时供给解析与追加游标。
- reference_ingest 的知识更新步骤此前不占任务槽位账户；任务级并行下它会失去保底 lane，
  现在与纠错任务一样各自记账（嵌套调用复用同一份，不重复预留）。
- 知识库建表/迁移用的是延迟 `BEGIN`：两个线程同时开同一个 store 时各持读锁再争升级，
  SQLite 对这种升级死锁**立刻**返回 `database is locked`（`busy_timeout` 不介入）。并行任务
  与线程池 worker 每人一个连接，正是这个场景——改为 `BEGIN IMMEDIATE`。
- 知识库出处记账移进写事务内：它此前在提交之后逐行 INSERT，绕开单写者队列抢写锁（并发 apply
  下会 `database is locked`），也是唯一可能在 revision 已提交之后失败、把成功的 apply 报成
  异常的写。

### 任务级并行的地基与旋钮（task-parallelism plan W1–W6）

LLM 层从「一进程一次一个任务」走向可并行。用户可见的变化：

- 新增 `--max-parallel-tasks`（默认 1，行为不变）：允许多个任务的 LLM 阶段
  同时运行。manifest 行新增 `group` 键：同组任务（同视频分段、同语料批）严格按提交顺序
  串行；组间由调度器按「长任务先行」派发，实际顺序记录在 batch-status 的 `llm-scheduled`
  事件里。
- `config.toml` 新增 `[llm].local_agent_max_parallel`（默认 4）：本机同时活跃的 agent CLI
  进程数上限，全部本机工具共用一份预算；每个任务保有一条不会被别的任务挤掉的「保底 lane」。
- 并行任务各读各的知识库快照，互不等待；并发提交的真冲突按类型化解（改名回退、新建同名连
  依赖一起丢、其余提案照常落库），冲突出现在 task report、`knowledge-apply-conflict` 告警与
  batch-status。并行纠错在屏障处重读当前知识库版本，长任务期间别的任务新交的词条对纠错阶段
  可见。
- 绑定 conversational 后端的纠错格若配了 `--llm-continuity parallel`，会强制回 serial 并
  告警：一个人的 agent 只有一条队列，并行只会丢掉 advice 台账而不省墙钟。

### 超长素材的背景调查改为分块（默认开启）

调查 transcript 超过 `[chunking].research_transcript_max_tokens`（默认 100,000 tokens，`0`
关闭）时不再直接报错「先切分音频」：研究阶段按整数个调查窗口切块，每块独立跑完整的
r1 + 搜索 + r2，产物按块落盘、断点按块重放；逐窗笔记按素材区间拼合，各块的全局结论合并为
一份（带固定的分歧处理说明）注入每个纠错窗。`--llm-continuity parallel` 下各块并行执行
（受 `--llm-parallel-windows` 与任务级槽位预算约束）。阈值以下与 `--llm-retrieval native`
的行为不变。

### dsh 的工具事件不再是盲区，native 搜索也真能用了

dsh headless 只往 stdout 打最终答案，driver 因此一直声明 `observes_tool_events = False`。
但它的 session-persistence 插件从来都在写完整 transcript——`tool/call`、`tool/result`、
参数、返回、reasoning 一应俱全，只是落在 `$DSH_HOME/sessions` 且压成 zstd 帧。

现在 driver 用 patch 把该插件的 `root` 指进本次 capsule、`compression` 设为 `none`：
既不往用户自己的会话库里混写（插件 README 明说一个 root 只能一种编码），也不引入 zstd
依赖，transcript 还随 capsule 一起清理。`observes_tool_events` 随之置 `True`，dsh 拿到
与 codex/claude 同级的 `search_events`。

同时修好 native 搜索：dsh 的搜索后端从环境读自己的 provider key，而 driver 的环境白名单
把它剥掉了，于是 `--retrieval native` 给了模型一个每次都报「no API key for
DEEPSEEK_API_KEY」的工具（实测模型试两次后如实回答自己搜不了）。该 key 是账号自己的、
不是 harness 的，现在只在这个 driver、只在检索被授权时、只放这一个名字。

### 修复：agy 的 native 搜索在 tool-session 传输上被静默拒绝

`--llm-retrieval native` 配 agy 时，研究轮的联网搜索一直是无效的。研究轮不带媒体，按传输
规则走 tool-session，而那条路上只有一个不带检索授权的 project：模型按会话 protocol 的指示
调 `search_web`，project 的 PreToolUse hook 落到 deny 默认拒了它，**被拒的调用不产生任何
结果步**，模型于是安静地改用知识库继续。产物侧同时看不见：`search_events` 只在工具事件
`state == "DONE"` 时才记，被拒的调用是无名的 `ACTIVE -> ERROR`，两个条件都不满足。

现在 tool-session 与 capsule 一样按授权分成两个 project（`.finesub-tool-native-<slot>`），
两份 guard 由同一模板派生以防漂移，四份 guard/agent document 的 sha256 全部进 execution
identity。worker bootstrap 第 4 条原本写死「不要使用 `finesub` 以外的任何工具」，与 protocol
的联网指令直接冲突，现在授权时会嵌入例外句——嵌在同句之内，因为 agy 会把 bootstrap 压成
摘要。`native_search_not_used` 这条 note 的措辞也从「模型没搜」改成陈述观察到什么。

同一处还有第二个闸门：agy 在 `read_url_content` 之前要一条 permission，headless 模式无法
弹窗、没有 grant 就自动拒绝，**并且整个 turn 就此结束**——一次被拒的抓取会连带丢掉它前面
已完成的搜索。`search_web` 不需要这条 grant，所以在模型「只搜不抓」之前授权看起来是完整的。
现在 native 的两条路（capsule 与 tool-session）都会把 `read_url(*)` 写进 project 自己的
记录，用户全局 settings 依旧不碰。

影响：此前用 agy 跑的 `retrieval=native` 任务，研究轮的专名都没有经过联网核实。

实测同批核对：codex 的 native（`--search`）与 local（harness 代理）两档、dsh 的 local 档
均正常计数并带 URL；dsh 的 native 工具确实在（自报工具表含 `web_search`），但 dsh headless
不输出工具事件，`native_search_unobserved` 是其固有状态而非缺陷。

### 知识库改用 `[标记] 行体` 行文法，条目结构随之重划

条目里的每一行现在都是「可选的方括号标记 + 行体」，例如 `[自称] ワタヌキ|我|わたぬき|…`。
方括号本身就是消歧符：**冒号不再有任何语法作用**，`《崩坏：星穹铁道》` 这类标题不会再被
当成字段名切开。行的类型由行体自己的形状定——四段以上竖线就是术语行，其余是普通说明行，
恰好三段仍然报错。`fact` / `event` / `relation` 三种节点类型退休：它们各自的格式化引导现在
只是行首的一个标记，能读、不再新写。

**标记名不需要事先登记**：`[出道] 2022-12` 这类自定义标记合法。preset 里登记的那些只是
额外携带元数据（哪个标记是本名、哪个是别名、哪些跟着条目一起共享）。未登记的标记一律
不共享、不外发核查。同一小节内标记唯一——想改一行就 update 它，不要再追加一行同名的。

主播条目的小节重划为 档案 / 直播内容 / 频道用语 / 特点 / 人际关系 / 待归类：「重要经历」
退休（版本性叙事会过期，对译文也不起作用），「说话风格」并入「特点」并拆成 `[语体]`（文字
线索：敬体常体、方言语种）与 `[音色]`（声音线索，多模态任务据此区分说话人）；称呼类信息
（自称、他称、粉丝名）统一归「频道用语」写成术语行；人际关系也改成术语行——那些名字同样
会被 ASR 听错。「待归类」是新的暂存区，转运站而非仓库，非空就在报告里出信号。

条目预览分两档，与人读/模型读的区分正交：**完整预览**（你自己编辑时、以及知识更新任务）
渲染出全部小节（空的也渲染）、每节的收录说明、以及尚未填写的核心标记空槽——模型得知道
有这些位置可以填；**部分预览**（纠错翻译等其余任务）三样都不渲染，只给有内容的行。空着
本身就是提醒，库里不会为此存任何空行。

`[别名]` 行渲染自检索索引而不是一个独立节点，因此**删掉整行不等于清空别名**；要清空就把
行留着、把内容删干净。agent 的 `kb_read` 去掉了 `tier` 参数，改为按 `sections` 取。

老库会在首次打开时自动重导并转换（转换前后逐行比对，不一致就拒绝启动而不是带着损坏继续）。

### 知识库术语行改固定四列；维护任务不再静默丢信息

术语行从「三/四段可选别名尾列」改为**固定四列** `源语言|中文定名|别名|一句话描述`：别名列
永远在第三列（顿号分隔、无别名留空），描述在最后、可以含竖线。这消灭了两类静默数据损坏——
模型整行改写时漏写尾列会把别名全删掉、描述里的竖线会被旧五段语法错拆进别名/读音。恰好三列
的行现在报格式错误而不是悄悄降级。`rendered/` 下已有的人工编辑不受影响：升级时会先按旧格式
收割你的改动、再以新格式重渲。apply 报告现在按引擎实际结果生成（被拒的操作不再显示为已应用），
别名的每条增删都有自己的报告行。修复了 repair 会话 prompt 的一处渲染缺陷（字面 `$reasoning_clause`
发给了模型）与共享审核 `approve_tentative` 裁定在 schema 中缺失导致的通路失效。

repair 会话现在对每条整理候选给出显式裁定（采纳/不成立/需人工），写入持久化决策账本：已裁定的
候选不再每轮重复出现，模型拿不准又无法验证的项进 `knowledge report` 的「待人工裁定」清单，
用 `python -m finesub.llm.knowledge candidates --resolve <key>` 关闭。

### Agent 路径：联网检索预算放松、误判截断修复

Claude Code / Codex 等 agent 后端的联网检索预算放松：单任务上限从 8 次查询 / 64k 响应
token / 300 秒提高到 12 次 / 192k / 600 秒——实测单次搜索约 12k token，旧预算四次就顶到
响应上限而查询次数根本没用完。预算拒绝的提示语现在明确区分「这次被拒」与「检索失败」，
并带上已完成的检索计数，模型不会再把预算拒绝误读成「联网不可用」而丢弃已核实的结论。

修了一个会浪费配额的误判：agent 后端报告的是**会话累计** token 用量，harness 却拿它比对
单轮输出上限，健康的长会话会被误判为「输出被截断」并触发一次不必要的拆窗重跑（实测差
4,090 token 就会触发）。该启发式在 agent 后端停用，截断只认显式信号。三个 Claude 模型的
catalog token 上限同步修正（Opus/Sonnet 输出 128k，Haiku 200k/64k）。知识提案 hint 现在
自动带上本次调用真实检索过的 URL（取自 harness 台账，不再依赖模型自己复述）。

### 运行时指定 LLM 模型：`--llm-model`，不改配置文件

`finesub.pipeline`、`finesub.batch`、`finesub.llm.correction_translation` 与
`finesub.llm.knowledge` 的 `repair`/`verify` 新增 `--llm-model [任务组=]值`（可重复；裸值
= 全部任务组）。值可以是模型组或单个模型 target，对应任务组**整体换绑**——没有回退链，钉住的
模型接不了的调用会明确报错而不是悄悄换模型。只对本次运行生效，config.toml 不动；命令行优先于
配置里的 `[llm.preferred_targets]`（后者的值同样支持模型组了，语义同上）。knowledge CLI 原有的
`--model` 旗子改名为 `--llm-model`。

### 人声分离更快了，交付内容随之有可见变化

两处改动，累计 **1.11×**（270 秒素材 17.6→15.7 秒，33.6 分钟素材 58.0→54.4 秒，
RTX 5070 Ti）：编译包现在让 Inductor 在两个 Transformer 轴上benchmark Triton GEMM 模板
（长素材 +3.7%），块不再经磁盘往返而是在内存里交接（+6~12%）。**已有的编译缓存会自动重建
一次**，无需手动清理。编译包的缓存目录现在还带上了显卡型号——同架构的不同卡（比如 5060 Ti
和 5070 Ti）实测出的最优 kernel 不一样，换卡会重建一次而不是沿用旧卡的。

交付的 `-vocal.ogg` 内容会变，**时间轴不变**。三个原因，前两个是少了两代量化（块输入不再被
压成 16-bit，块输出不再多编解码一次 FLAC），第三个修了一处缺陷：**峰值超过满刻度的源不再被
削顶**。ogg/mp3 解码常有轻微过冲，此前那些样本会被削平，并且因为分离器按峰值定归一化增益，
一次瞬时过冲会把整个块的电平算错（实测一段 524 秒的块偏了 1.27×）。既有的 `-vocal.ogg`
不必重跑（它本来就随 worker 数变化而不可复现）。

### 修复：中文 Windows（GBK 代码页）下三处子进程调用会崩

`subprocess.run(text=True)` 用机器的 ANSI 代码页解码。在 cp936 上，ffprobe 吐一段 UTF-8
元数据（一个非 ASCII 的轨道标题就够）就会在读取线程里抛 `UnicodeDecodeError`——发生在调用方
拿到退出码之前，报错还指不到真正的主角。三处都修了：ffmpeg/ffprobe 探测、知识库的 git 调用、
装机时的模型下载子进程（同时给子进程钉上 `PYTHONIOENCODING`，两头都说 UTF-8）。
新增一条源码守卫，`text=True` 不带 `encoding=` 直接红。

### 修复：Windows 上发布性重命名被句柄占用就整个失败

每次装机发布都以一次 rename 结尾，而 Windows 在任一端还被打开时会拒绝它——杀软扫描刚解包的
`ffmpeg.exe` 就够，普通读者也够（Python 的 `open` 不共享删除）。此前只有 Python 运行环境的
启用交换有有界重试，另外十二处（下载发布、资源启用、目录搬运、原子写、任务索引、`.env`）是裸的，
于是几分钟的下载会因为一次通常不到一秒的拒绝而作废，界面上只留一行 `[WinError 5] 拒绝访问`。
现在统一走 `fsops.replace_path`：目录树/下载用长预算，记录类用短得多的预算。两处**故意**不重试
——`move_directory` 的跨卷探测（它的失败*就是*信号）和摘要不符后的隔离重命名。

### 修复：`cl.exe` 在 PATH 上但 `INCLUDE` 没配全时，分离器编译档位判断假阳性

只查 `cl.exe` 会把半配好的开发者 shell 当成可用工具链，于是用户被告知要跑 90 秒编译、然后
掉回 eager——正好是这个探测存在的理由。现在要求 `INCLUDE` 里真能找到标准头才算数；
vcvars 那一支不变（启用它本来就会配好 `INCLUDE`）。

### 新增：`GEMINI_BASE_URL` 可以改 Gemini 直连 REST 的端点

`.env` 里设 `GEMINI_BASE_URL=https://…/v1beta` 即可让生成调用走镜像或代理。此前两个自定义
provider adapter 都能配 base URL、唯独直连 Gemini 不能，这是不对称不是设计。
**只覆盖生成调用**：文件上传、`countTokens`、grounded 搜索仍直连 Google。

### 新增：`[llm.preferred_targets]` 一行指定优先模型

`config.toml` 里写 `[llm.preferred_targets]` + `default = "<target>"`（或按任务组给一行），
该 target 会被**放到**选中预设那格模型组的**最前面**，而不是替换它。保留原候选是有意的：
自定义 OpenAI-compat / Anthropic target 是纯文本的，替换会让音频/视频任务无处可去。
改这张表会作废 checkpoint（与其它路由改动同口径）。用法见 `docs/manual/guide/model-routing.md`。

### 新增：VAD 成为独立阶段，产物 `<stem>-vad.json`

VAD 能量分段此前和 Whisper 绑在同一个产物里，删掉 `-aligned.json` 重跑识别/分句/复核就得连
VAD 一起重跑。现在它有自己的产物（`-vad.json` + `-vad-energy.npz` 帧级轨），按存在性复用，
音频或 `--vad-silero-assist` 一变就自动作废重算。两个文件都算可清理产物，跑完随其它中间件一起删。

### 约定：打包资源路径变更计入破坏性变更

`desktop/runtime/pylock.*.toml`、`desktop/resources/runtime-manifest.json` 这类被外部按路径
取用的文件，位置变了要在本文件写一条。不承诺路径稳定，只承诺变更被记录——这类文件事实上
被下游按固定路径直接取用，挪动等同于改公共接口。

### 知识库信号报告与共享（实验性）

- `python -m finesub.llm.knowledge.report`：只读报告——每个词条/字段的命中、曝光、落地计数与
  精修印证（确证/推翻、最近日期）、从未命中的别名/误听项、以及「反复曝光却从未落地」的高误触发
  候选（建议关闭精确匹配）。数据在纠错/知识更新运行中自动积累，失败不影响任务本身。
- `python -m finesub.llm.knowledge.share`（客户端）与 `python -m finesub.llm.knowledge.share.server`
  （本机/轻量服务器）：知识库共享的首个可运行形态——`mark`/`unmark` 显式勾选或撤销可共享的条目
  （人际关系、真实姓名类内容默认不共享，`--match` 可只勾单条）、`push` 进服务端审核队列（维护者
  逐条批准/合并/拒绝后才入库；断网重试不会重复排队）、`pull` 拉取合并（校验完整性链，本地改动
  优先，冲突列出来交给人）。共享文本双向按不可信输入处理，服务端入队前再清洗一遍。维护者侧
  `share review` 负责审核：默认只列门槛预检与审核 prompt，`--execute` 才调模型联网核实并逐条
  给出出处，`--post` 才回写裁定——审核模型与 API key 始终在维护者本机。服务器部署模板
  （systemd/Caddy/litestream + 过渡期 Cloudflare Tunnel 步骤）在 `deploy/share-server/`。

### 知识库换成 SQLite 真相源，不再需要 git

知识库根下多出 `knowledge.sqlite`（版本行、每次更新一个 revision、按实体 CAS），原来每条目一个
markdown + 内嵌 git 的形态在第一次打开时**一次性无损导入**，之后只作历史档案；`knowledge/rendered/`
下是每次写入后重生成的 markdown 缓存，**现在也是可编辑投影**：用文本或 markdown 编辑器改它，
下次纠错 run 启动时自动收割为一次用户修订（解析失败的文件告警跳过、原样保留）；条目行带 `- `
前缀，渲染态 markdown 编辑器里每条一行。`--knowledge update` 不再索要 git，`finesub doctor`
把 git 列为可选。知识更新的提案格式随之改为按句柄操作（`update`/`remove`/`retire_entry` 取代
`edit_lines`/`replace_section`/`delete_entry`，`PROMPT_VERSION` → v79）；词条结构随后改为三/四段
（`表面形|中文|描述[|别名]`——读音列取消并入别名项，「常被误听」改为仅供匹配器消费、不再注入
prompt，`PROMPT_VERSION` → v80），旧 checkpoint 按既有规则失效。`translation/` 下两个台账仍是
普通文件。人工维护走新 CLI `python -m finesub.llm.knowledge`：`edit` 把条目吐进 `$EDITOR` 改完
自动 diff 回库，`second-pass` 做老条目到新结构的确定式迁移并列出人工候选，`repair`/`verify`
（默认 dry-run）分别是候选修复与联网核证的 LLM 半，另有
`show`/`log`/`new`/`retire`/`revert`/`restore`/`refresh`。

## [0.4.2] - 2026-08-26

### 修复：agy 项目记录的 `file://` 解析依赖于读它的机器

`finesub agent-clean --all-domains` 与 `uninstall --purge-big-data` 靠 agy 项目记录里的
`folderUri` 判断哪些记录归 FineSub。那段解析把「去掉盘符前的斜杠」挂在了 `os.name == "nt"` 上，
可是一条记录用哪种拼法取决于**写它的**机器，不取决于读它的——在非 Windows 上读一条
Windows 写的记录会得到 `/C:/…`，扫不中、记录留下。改为按字符串形状判断，同时不会把 POSIX
下合法的 `/a:b` 误当成盘符。

### 分离器多了一个工作采样率开关，并修掉一处会让长音频交付静默崩溃的缺陷

`--separator-rate {44100,32000,22050}`，默认 44100（模型自己的率，行为不变）。低两档按比例
减少块数——长素材上 22050 约 1.5×、32000 约 1.26×——代价是分离质量。**两档都不推荐**，
16000 不提供（它会整段抹掉人声）。取舍与全部实测见 `docs/separator-optimization.md` 的 E12。
分离阶段按存在性跳过且文件名不带采样率，**换档要先删掉已有的 `<stem>-vocal.*` 及其下游**；
run metadata 的 `workers.vocal_separation.sample_rate` 记着产物是哪一档做的。

同时修掉一处既有缺陷：写 16 kHz Vorbis 交付时，一次 `write()` 超过约 50 万帧会让 libsndfile
**进程级崩溃**（不抛异常，只留下一个 header 大小的空文件）。此前每窗恰好 320000 帧才没暴露；
现在写入按 262144 帧分块。

### 本地 agent 调用改为工具会话；传输由会话档位派生（破坏性）

Claude Code、Codex、agy 在出厂默认的 `per-window` 档下不再收整包 prompt，而是通过 harness 自己的
MCP server 取 task、读协议与正文、提交，并在同一会话内完成第一档修复（`--max-retries-per-window`）；
`--retrieval native` 在这条路上改走 harness 的本地检索代理（`web_search`/`web_fetch`）。`api` 与
`resume` 档、以及任何带音视频的调用仍走原来的 capsule 传输；CLI 探不到 per-invocation MCP 能力时
`per-window` 也回落 capsule 并提示一次。agy 会在 `%LOCALAPPDATA%`（或 `--agent-runtime-root`）下
多出 `.finesub-tool-<n>` project，并往这些 project **自己的**记录里写 `mcp(finesub/…)` 授权；全局
settings 不动。`finesub agent-clean --all-domains` 与 `finesub uninstall --purge-big-data` 会顺带
删掉 agy 为这些目录登记的 project 记录。

新档位 `agent_session = "pseudo-conversational"`（按任务组/难度设）：一次 run 里绑到同一 agent
模型的全部文本调用共用**一条长驻 CLI 会话**——背景调查、逐窗纠错、任务后知识更新都在里面——agent
交完一个 task 就向 harness 要下一个；带音视频的调用仍各自走 capsule。只有 CLI 能接 per-invocation
MCP server 时才可用，否则启动即报错。usage 按**会话**记账（CLI 一次调用只报一次总账），所以任务
报告 Provider Token Totals 里 agent 那行的 token 来自会话总账、调用次数仍按窗口算。四个档位现在写
在 `docs/manual/reference/routing-and-custom-models.md`「一次调用是怎么选出模型的」一节。

把某个任务组绑到 `conversational-agent` 模型组，这一组的文本调用就会排队等**你自己正在用的 agent**来做：
运行时会提示一条 `finesub agent-join <目录>`，在你的 agent 里执行它、把打印出的说明交给 agent 即可；
每个调用最多等一小时没人来领就报错（固定值，见下面「超时收敛成一个键」那条）。这条路**只收纯文本**：
带音视频的格子别绑给它，那种调用会在该格直接报错停下，而不是悄悄把媒体丢掉发纯文本。

本机 agent 的工具会话**成功后不再留下现场**：拿到答案就删掉那次调用的 assignment 目录（里面是
整条 run 的字幕正文与每一帧 MCP 记录）。以前每次成功调用都会留下它并打一行「keeping assignment
root」告警——那是把「审计包写失败要留证据」这条规则用反了。失败、或整条 run 抛错时照旧整棵保留，
交给 `finesub agent-clean`。

**破坏性**：`[llm].local_agent_task_runtime` 与 `[llm].local_agent_tool_calling` 两个实验键已删除
（配置里写它们会被忽略，传输只由 `agent_session` 档位派生；开发者可用环境变量
`FINESUB_AGENT_TRANSPORT=capsule|tool-session` 强制）；`agent_session` 档位现在进 resume 身份，
改档位会让旧 checkpoint 失效。agent CLI 没装、装了但坏了、或缺本次调用所需能力时各提示一次
（以前静默跳过）。

### conversational：提交前可以自检，答案不用手工转 JSON，跑完留下记录

接着上一条，把首次真机实测暴露的其余几处收掉：

- **`finesub agent-task lint`**：用与 submit **完全相同**的校验器检查一份答案，但不消耗任何
  预算、不计修复轮、不改任务状态，可以反复调用。截断、少写几列、覆盖不全在提交前就现形，不必
  等一次 submit 失败再整篇重写。
- **`--text-file`**：`submit` 和 `lint` 都能直接读一个文本文件当作答案，不再需要把几十 KB 的
  内容手工转义成一个 JSON 字符串。原来的 `--json-file` 保留。
- **交给 agent 的说明书改对了**：`submit` / `lint` 的必需参数完整写出、给了可照抄的命令、点明
  「每条控制命令都会续租」和「进度可以 `checkpoint-progress` 存任意 JSON」；命令名按**这台机器
  实际能跑的**生成——源码安装没有 `finesub` 这个可执行文件，此前照抄必然失败。
- **成功跑完不再毁尸灭迹**：每个完成的窗口的协议、正文、答案和一份控制摘要会落进产物目录的
  `agent-conversational/`，和 API 调用留下的记录同一个位置；assignment 目录本身只留一个几 KB 的
  控制面，好让还挂在等待里的 agent 读到「这批活干完了」，而不是撞上一个消失的目录。归档由
  会话作用域负责，所以单独跑纠错阶段、或跑 `reference_ingest` 的知识更新，留下的记录一样全。

### 第四个本地 agent 后端：dsh（DeepSeek Harness）

`npm install -g @deepseek-ai/dsh`（要 Node ≥ 22.19），key 放 `~/.dsh/.credentials.yaml`，
在 FineSub 里绑 `dsh-capable` / `dsh-basic` 两个模型组之一。出厂**不绑**任何格子。
自己的 OpenAI 兼容网关写一行 override catalog 就能接，见 `docs/manual/guide/model-routing.md`。

它比另外三家窄，而且是硬性的：dsh 只从命令行接任务，一整窗字幕塞不进去，所以**只支持按窗口
的工具会话**——绑到 `api` 或 `resume` 档位会直接报错说明原因，不会静默降级；不收音视频；
不能续会话；也**报不出 token 用量**（headless 只打印最终答案，没有任何统计可读），任务报告里
它那行的 token 数因此是空的。同样因为它不报工具调用，`--retrieval native` 的调用在报告里记的是
「无从判断有没有搜索」而不是「没搜索」——后者是替它下了它没下的结论。

已经拿一整窗真实字幕验过：270 条的生产窗口、DeepSeek-V4-Flash，782 秒一次跑完，无重试。
**别拿免费或限速的额度验收它**——同一窗在一条被限到 ≈5 tok/s 的端点上两个尺寸都跑到超时、
一个字都没出来（模型本身在正确干活，只是走不完），换成正常速率的端点就过了。

两条 key 相关的：dsh 的联网搜索由它自带的 DeepSeek 搜索插件提供，那个插件读**自己的**凭据
（缺省 ref 名 `DEEPSEEK_API_KEY`），和跑模型的 key 是分开的——可以拿别家 key 跑模型、只拿
DeepSeek 的 key 用来搜索。思考档位则只有 DeepSeek 自带路由由 FineSub 设（`medium` / `xhigh`
会自动译成它认的词）；自带网关的那一档留在你自己的 `settings.yaml` 里，FineSub 不碰——它的
配置覆盖是整键替换，替你写会把 baseURL 和 key 一起冲掉。细节见 `docs/manual/guide/agent.md` 4.1。

### 本机 agent 的超时收敛成一个键（破坏性）

`[llm].local_agent_timeout_seconds` 现在只有一个意思：**一次调用最多跑多久**。默认从 900 秒
提到 **1680 秒（28 分钟）**，没有上限。此前它同时兼着三件互不换算的事，调它会在别处产生意外后果。

- **租约时长改为由它派生**：`一次调用 + 120 秒`。租约是"我们替这个 agent 把任务留多久"，必须
  严格晚于给 agent 的死线——否则一个**准时**算完的调用会在走到 `submit` 的路上把租约耗光，
  已经花掉的输出直接作废。三种会话形态（一次性工具会话、长驻会话、conversational）现在同一个
  来源，不会再走散；此前只有 conversational 从这个键派生，另两种钉死 30 分钟，而把这个键设到
  1680 以上会让 per-window 工具会话直接拒绝开工（校验范围却一路放行到 3600）。
- **conversational 等人来领不再是配置**，固定一小时。它唯一的职责是别让 run 无限挂着；想晚点
  再到场，正确做法是手册里的分两步跑（先跑完语音部分，人到场了再跑纠错），比让 run 空等强。
- **接手一次就把等待时长重新计满**。此前累计不返还，于是 agent 会话中途掉线、人重新 `agent-join`
  时可能发现任务已经被撤——尽管几分钟前明明有人在做。反复接了又走由次数管：同一个任务被领
  **3 次**仍未完成就放弃，报错直说是这个原因。

### conversational：等人的表和干活的表分开，`agent-join` 不用再记目录名

把任务组绑给**你自己正在用的 agent** 那条路（`conversational-agent`）有三处改动：

- `local_agent_timeout_seconds`（默认 900 秒）现在只算**没人来领**的时间。此前它是从入队开始的
  一把总墙钟，于是一个已经接了活、每条 `finesub agent-task` 命令都在续租的 agent，也会在到点被
  中途撤单——想让它慢慢做就只能把这个旋钮顶到上限。现在有人在做的时候这个表就停着；对方长时间
  完全不发命令、租约过期、任务退回队列之后，它才从断点继续走。配套地，这条路的租约时长跟着
  `local_agent_timeout_seconds` 走（不短于 30 分钟）——它是**静默容忍度**，要覆盖得住一次长生成。
- **`finesub agent-join` 可以不带参数**：它自己找到那个在等的 run，多个在等就列出来让你指名。
  那行提示只在第一次入队时打一次、而目录名每次运行都不一样，错过就再也找不回来；现在错过也能
  接上。提示本身也不再是"打一次没打出去就永远没有了"。
- assignment 目录名与 assignment id 统一成同一个 `conv-<hex>`（此前是两个不相干的随机串），
  并且落到与本机 agent 现场同一个目录下——**一条普通 `finesub agent-clean` 现在清得掉**。此前它
  在清理命令的射程之外，一次失败的 run 会把整篇字幕正文永久留在临时目录里。

### 修复：CLI 运行的设置记录写错了两个开关

任务记录里存的是「这次运行实际用了什么」，桌面端据此重试或续跑。`--llm-difficulty` 的取值表停在
2026-08-12 改名前的 `high` / `med` / `minimum`，于是现在的合法取值一个都对不上——`efficiency` 会被
记成 `high`，回读时再被折算成 `quality`，重试跑的是另一档难度；`--llm-media` 缺省则记成 `video`
而管线的缺省是 `audio`，命令行没写这个开关时同样记错。两处都已按管线的实际取值表与缺省改正。

### 三处「一次瞬时故障就得手动重跑」的修复

- **分离器 JIT 编译失败不再中止任务。** `torch.compile` 在第一个 block 才真正编译，失败（如
  编译缓存损坏）此前直接终止分离。现在编译被提前到任务开始前的一次 warm-up；失败则原地退回
  eager 继续，并记下判定让下一次运行不再重付编译（显存不足除外）。想重新启用编译加速就删
  `accel/<key>/` 目录。JIT/AOTI 安装到一半失败也会把模型还原干净，不再出现「报 eager、实为
  半编译」。run metadata 新增 `accel_requested` 与 `accel_fallback_reason`。
- **Gemini 媒体上传自带重试。** 上传途中的连接重置（`[WinError 10054]` 这类）最多重试 3 次
  （新建会话整体重传），与模型调用的重试预算分开；确定性的 4xx 仍立即失败。
- **`fine-metadata.json` 被短暂占用时自动重试**约 2.4s；仍失败时错误会列出可能的持锁者
  （另一个 finesub 实例、杀软/索引器、编辑器、无写权限），不再是一句裸 `拒绝访问`。

### ⚠️ 破坏性：纠错窗口的重试预算改为两档，最坏成本上界变大

此前一个窗口只有一个计数器：`--max-retries-per-window`（默认 5，含首次最多 6 次调用），
整条重试链喂给同一条会话——会话一旦退化（复读、认死一条错读法），剩余预算全部白烧。
现在预算分两档：

- `--max-retries-per-window`（默认仍 5）改为**一条会话链内**的修复次数——每次重试带上一轮
  输出与校验错误，agent 后端续用同一会话；
- 新增 `--max-replacements-per-window`（默认 1）：链用尽后把窗口交给**全新会话**再来一轮
  （修复上下文丢弃；agent 开新会话，纯 API 后端即盲重掷）。

一个窗口的调用总数是两个 (n+1) 的**乘积**：出厂默认从最多 6 次变为最多 **12** 次。典型路径
（一两次修复即通过）成本不变；要恢复旧上界，设 `--max-replacements-per-window 0`。
`finesub.batch` 的 manifest `opts` 同名新键一并可用。

配套地，`--continuity parallel` 的熔断改成计 **3 次会话链耗尽**（原为 3 个窗口失败）。
两档之后一个窗口要烧满 12 次调用才算「失败」，按窗口计等于让熔断的价码随第二档一起翻倍——
实测系统性失败下从 24 次调用涨到 48 次，而它要防的免费 flash 日额度是 20。按链计与改动前同价
（单 lane 实测恒为 3×6=18 次）。此外熔断触发后，**在飞的窗口现在于下一次 attempt 边界停手**，
不再跑完剩下的预算；已经通过校验的窗口照旧进缓存，被截断的一定是至少失败过一次的窗口。

### 修复：`--continuity parallel` 在第一把 API key 耗尽后够不着 key 池的其余部分

并行为了保住「任意时刻只有一把 key 有在途请求」这条不变式而钉 key，但钉的实现是把
key 列表截成第一把，且截断发生在「跳过已耗尽的 key」**之前**。于是第一把 key 的当日
额度一用完，并行任务就报「所有 key 都被跳过」，而池子里下一把 key 额度还是满的。

现在 `--continuity parallel` 在 key 这件事上与 serial 完全一致：不再额外钉 key，配额错误
先在同一把 key 上 sticky 重试，把该 key 的重试预算花光才轮到下一把。

**带媒体的调用仍然钉一把**，但钉的是**文件自己那把**：`UploadedFileRef` 现在记录实际上传
它的 canonical key id 与所属 tier，发车前按当前候选核对一次；owner 不在候选 tier 的当前池中，
或那把 key 已锁，就换一把能服务的重传，调用再钉到新的那把。这连带修掉一条更隐蔽的路径——
生产默认在切片时就把 clip 传掉了（那时还不知道会路由到
哪个模型），一旦那把 key 当日锁定，之前每个候选都会拿一个读不到的文件去请求，403 又是
不可重试的 4xx，整条候选链走完失败，而池子里其余 key 额度还是满的。上传缓存同理按当前模型
复查（缓存按 `(tier, 文件)` 建键，而锁是按 `(tier, model, key)` 的）；FREE → PAID 候选切换
也会因 owner tier 不同而重传，不再拿 FREE 项目的 Files object 给 PAID key。串行路径逐字节不变。

### Agent 会话模式旋钮重定义为四档并真正生效

`agent_session_mode`（`model_routes.toml` 预设的 `agent_session` 表）此前三个值且无人读取；
现在四档并由生产调用路径读取：`api`（逐调用新会话）/ `per-window`（**默认**，即原有行为：
一个窗口的修复链续同一条会话）/ `resume`（实验性跨窗复用，默认关）/ `pseudo-conversational`
（仍拒绝）。旧值 `per-session` 不再合法，配置里写它会在路由表加载时报错——改用 `api`
（同语义）。`resume` 下跨窗继承会话的调用不再写入 session checkpoint（恢复时该次调用重发），
详见 `docs/llm_local_agent.md` [§12.1 会话形态](docs/llm_local_agent.md#121-会话形态四档已决定什么还差什么接在哪)。

### 新增：`--lang-redecode`——语言票翻转窗口的强制语言重解

日语等 CJK 直播里偶发的「连续几段输出英文、真实台词整段丢失」现象有了修复开关：
`vad-asr` 阶段（及 `python -m finesub.pipeline` 同名透传）新增
`--lang-redecode {auto,on,off}`，默认 `auto`（依赖可用即运行）。当一个解码窗的检测语言与近期
窗口的众数语言不符时，用 Qwen3-ASR 第二模型对该窗的 VAD 区间重认取证，并以众数
语言强制重解该窗；只有证据支持新结果时才替换，任何存疑情形都保留原结果。开关
关闭时输出与旧版逐字一致。它只覆盖「group 语言票与近期众数翻转」的崩塌；
检测语言仍正确的同脚本崩塌不在首版触发面。阈值仍待真外语素材标定，
机制、取舍与实测见 `docs/asr-align.md`「语言票翻转重解」。ASR 断点指纹加入本开关，
新旧 partial 不互相续跑，重跑即可。`--qwen-verify` 保持原有三类嫌疑与探测跨度不变。
### LLM 纠错阶段不再是一段静默

此前从进入纠错到写出成品之间只有首尾两行，跑多久都看不出在哪一步。现在它按窗口上报进度，
过程细节进 verbose 日志。**分母会变大**：一个窗口重试时会被拆成更小的几个，
拆出来的部分是真的多出来的活，所以"12/40"之后出现"12/43"是实情而不是错乱。

运行摘要补上"修复轮"与"被内容过滤拦下"两个计数；内容过滤真的丢掉了内容时会明确告警，
而不是只在阶梯内部悄悄降级。

### 模型下载：CLI 也有镜像回退，下载完会校验

- 镜像失败时按模型回退到官方源。此前只有桌面端有这条回退，CLI 是"哪个库要就哪个库下"，
  镜像不好使就直接失败。下载仍在**用到它的那个阶段**触发，不提前到装机。
  只对默认模型生效：`--model` 指了别的模型时不会先多下一份默认模型。
- 下载完成后按清单摘要校验一次并留下标记，校验过的不再重复校验。此前的失败方式是
  "报告装好了，第一个任务才发现不对"。校验失败同样留下标记并清掉坏文件，下次运行会重新
  下载，而不是把已知损坏的权重当就绪；加载时锁定校验过的那个版本，不受仓库后续更新影响。
- 镜像发回内容错误的文件（长度对、哈希不对）时，校验失败当场记为镜像故障并立即转官方源
  重取，官方源的结果同样要过校验——此前这种情况只会反复失败在同一个镜像上。

### GPU 解码不再依赖「torch 恰好先被导入」

CTranslate2 在运行时按名字加载 `cublas64_12.dll`，而我们的 wheel 不带它。此前它能被找到，
只是因为 torch 先被导入过、顺手把自己那份的目录加进了搜索路径——阶段顺序一变就断，且断了
没有征兆。现在在建模型前主动去找（不导入 torch），而不是从 C++ 里抛一个看不懂的加载失败。

本项目**有意**钉在 CUDA 12（CUDA 13 兼容面窄得多）。所以如果你把 torch 换成了 cu13x 构建，
告警会直接点名「只有 `cublas64_13.dll`」并让你换回 cu12x，而不是含糊地说找不到文件。

### 任务被占用时说得出是谁

- 桌面端对一个仍在跑的任务点"继续"/"重跑"，此前是任务起来又立刻消失；现在动作发生前
  就拒绝，并说明是哪个前端占着（pid、开始时间，跨机器时还有主机名）。
- `finesub relocate` / `finesub uninstall` 因为"有东西在跑"而拒绝时，同样带上持有者。
- `finesub doctor` 多一行 `activity`：几个运行实例在活动、哪些任务被谁占用、有没有安装在进行。
  它检查的正是上面两条命令会拒绝的那些条件，不会出现「doctor 说空闲、relocate 说在跑」。

## [0.4.1] - 2026-08-18

### ⚠️ 从 0.4.0 升级请用 Setup 覆盖安装，不要用应用内更新

**0.4.0 的应用内更新走不通**，两条路都不行，而且这两处都在 0.4.0 自己那半，
0.4.1 无论怎么改都够不着——应用内更新用的是**你机器上已装的**那套更新程序：

- 增量更新装完后应用起不来（0.4.0 冻结的组件读不懂本版新增的 ffmpeg 下载配置
  形状）。会连续两次启动失败后**自动回滚**回 0.4.0，数据不受影响，但更新不生效。
- 完整更新根本没应用上（见下一条的根因），安装保持 0.4.0 可用。

**正确做法**：下载 `FineSub-Desktop-0.4.1-Setup.exe` 直接覆盖安装。已实测：
设置、API Key、知识库、成品字幕、模型与缓存全部原样保留，装完即认作 0.4.1。

0.4.1 之后的版本恢复正常，应用内更新与增量都可用。

### 修复：应用内更新从来没有等过应用退出

更新程序被拉起后**立刻**开始替换程序文件，而此时应用还在运行，于是它跟自己抢，
十秒后放弃并报「拒绝访问」——用户往往还没来得及关闭应用。它本该等最多一小时，
实际等了 0 秒：判断「应用是否还活着」用的方法在 Windows 上对**父进程**永远回答
不了，而那个回答被当成了「已经退出」。

现在改为等待应用真正退出后再动手。这也解释了为什么此前的完整更新从未成功过。

### 修复：全新安装拿不到 ffmpeg（以及 0.4.0 的 ASR 环境装不上）

两个装机链上的下载地址失效，症状都是首次运行环境安装中途报错：

- **patched CTranslate2 的 wheel 从未发布**。0.4.0 引用的
  `ct2-4.8.1+finesub0.4.0` 这个 tag 不存在，所有前端首次装 ASR 环境都会在这一步 404。
  已补发；**已经装好的 0.4.0 不需要升级或重装**，那个地址是装机时才解析的，重试即可。
- **ffmpeg 钉的构建被上游删了**。BtbN/FFmpeg-Builds 只保留几天的滚动构建，manifest 里钉的
  那个已经不在。

第二个换了做法而不是换个新地址：ffmpeg 现在跟随上游的 `latest`
（FFmpeg 9.0 发布分支），**校验没有取消**——安装时先向 GitHub 询问该文件当前的 sha256，
再据此校验下载内容。代价是不同时间安装的机器会拿到不同的 ffmpeg 构建。

顺带修好一个断点续传的隐患：暂停后隔天再续传，如果上游文件在这期间变了，以前会把新文件的
后半段接到旧文件的前半段上，下载完才校验失败；现在会认出目标变了并重新开始。

### 人声分离的交付分两个模式，管线用的那个改成 16 kHz 单声道

读人声轨的每一个下游（VAD、识别、Qwen 裁判）第一件事都是下混单声道 + 重采样到 16 kHz，
而我们此前交付 44.1 kHz 立体声——四分之三的码率花在了下一步就被丢掉的样本上。现在按输出
后缀分两个模式：

- `.ogg`（管线默认）：**16 kHz 单声道**，Vorbis 质量档从默认调到更保守的一档。同素材实测
  **355 KiB / 28.6 dB**，对比此前 **719 KiB / 23.97 dB**——体积减半，识别真正读到的那段
  频带反而干净了 4.6 dB。
- `.flac`：无损交付，保持模型自己的采样率与声道数，全链零有损。试听、测量、做实验用它。
  只能通过直接调用分离模块得到（`-o x.flac`），管线不会产出。

其它后缀会直接报错，不再默默按后缀猜格式。

既有的 44.1 kHz 立体声 `-vocal.ogg` 照读不误，不必删；重跑才会拿到新形态。

同时修好一处：目录里只有 `-vocal.flac` 时，管线此前会当作「没有人声轨」再跑一遍分离，
尽管后面的阶段本来就能直接读它。现在两种交付任一存在都算这一步已完成。

### 人声分离的产物不再被有损编码两次

分离按块进行，每块先由分离器写成临时文件，再合并成最终的 `-vocal.ogg`。此前临时块用的是
和最终产物一样的格式，于是这段人声被 Vorbis 编了两次。现在块固定用 FLAC，最终产物格式不变，
少掉的那一代损失直接落在 VAD/ASR 读到的音轨上。

实测（60 秒素材）：相对完全无损的参考，人声轨信噪比从 19.9 dB 提升到 23.4 dB，改善集中在
ASR 实际使用的 8 kHz 以下；时间轴逐帧不变，文件大约 4%。

已有的 `-vocal.ogg` 不必删——它仍是一段有效人声轨；重跑才会拿到新的。

### 本地视频输入不再在人声分离前被有损压一道

以前输入本地视频（`.mp4`/`.mkv`/…）时，管线会先用 ffmpeg 抽一份
`<stem>-source.ogg`（Vorbis q5 + 下混单声道 + 重采样 16 kHz），再拿它去做人声分离。
这是全流程里唯一一次由我们自己引入的有损压缩，而人声分离用的是 44.1 kHz 立体声模型，
等于先把信息丢掉再让模型去还原。

现在本地视频和 URL 视频走同一条路：源媒体原样交给各阶段，只有当 soundfile 打不开容器时
才由分离阶段解一份**无损** FLAC（保持采样率与声道数，跑完即删）。`-source.ogg` 这个产物随之
消失，清理逻辑也不再找它——旧任务目录里遗留的同名文件需要自己删。

知识库素材导入（`finesub.workflows.reference_ingest`）的 `media=video` 任务同理：下载的
`<id>.mp4` 现在直接作为 pipeline 输入，不再先抽一份 `<id>.ogg`。

## [0.4.0] - 2026-08-17

### 每次运行都会存一份详细日志

出问题时不用重跑一遍加 `--log-level verbose` 了：每次运行都往
`%LOCALAPPDATA%\FineSub\user-data\logs\run-<时间戳>-<输入名>.log` 写一份完整记录，终端显示的
内容不变。

日志只记 FineSub 自己的判断，不含第三方库的刷屏和进度条，所以一次运行通常只有几 KB。和桌面端
的安装/会话日志共用「保留最新 100 个」这一条规则，不会一直堆积。

**这一版覆盖的是识别侧**：选了哪块显卡、各阶段耗时与显存、跳过了哪个阶段、异常片段在救援阶梯的
哪一级被隔离以及判据。**纠错翻译那一步目前只记开始和结束**——它的细节仍在任务产物目录里
（`task-report.md`、`correction-windows.jsonl`、`exchanges/`），报障时请连那个目录一起提供。

### 破坏性：Python 包改名 `asr_playground` → `finesub`，`llm` 并入其中，命令行只留 `finesub`

**只影响直接用 Python 包或仓库开发版的人**。桌面端与 `finesub` CLI 的用法、参数、
产物、任务记录一律不变。

- **import 路径**：`asr_playground.*` → `finesub.*`，顶层 `llm.*` → `finesub.llm.*`。
  后者顺带消掉一个通用名——装上本项目后 `import llm` 不再是我们的包。
- **仓库根包不再提供 console script**。`asr-pipeline`、`vad-asr`、`vocal-separation`、
  `asr-align`、`asr-stabilize`、`vad-energy`、`to-srt`、`llm-correct-translate`、
  `llm-knowledge-update`、`llm-reference-ingest`、`llm-token-compare`、
  `finesub-agent-clean/ping/task` 全部删除，改用 `python -m finesub.<模块>`
  （写法见 `docs/manual/guide/source-install.md` 与 `README_DEV.md`）。对外命令只剩一个
  `finesub`，来自 CLI wheel——它会准备托管运行环境，而根包的那些不会，两者同时出现在
  PATH 上只会让人踩坑。
- `python -m finesub.speech.recognition.cli.align` 与 `...cli.vad_asr` **此前没有
  `__main__` 守卫**，`python -m` 会一声不响地成功退出。已补上，并加了守护测试。
- 仓库目录名（`asr-playground`）不变；CHANGELOG 里的历史条目保留旧名。

> 维护者注（0.4.0 发版演练发现的四件事）：
> ① 0.3.x 冻结启动器按 `src/asr_playground/pipeline.py` 校验载荷并定位应用源，
> 0.4.0 起载荷携带 asr_playground 占位文件（`package-bootstrap.ps1` 生成、
> `build_release.py` 把关）。② bridge 冻结在 exe 里、app 增量不换 exe，0.4.0 新增
> `get/save_preferences` 后 0.3.2 增量混血会静默丢设置持久化——增量只留给不动
> 冻结层的版本。③ full updater 搬程序文件改为带退避的纯 rename：旧实现一次
> PermissionError 即中止,copy+rmtree 回退还会把 `_internal` 删残。④ 发货的 0.3.2
> 序列化的 preserved 名单没有 `tasks`/`locations.json`，其应用内 full 更新会把成品
> 字幕挪进日后被清理的 backup——**因此 v0.4.0 不发 update-manifest**：旧版在应用内
> 看不到本次更新，迁移一律走 Setup 覆盖安装；updater 同时把自身名单设为地板与
> request 取并集。下一版本恢复 manifest。

### 没有显卡也能跑完，以及说清支持哪些显卡

**CPU 回退不再跑完就卡死**：没有可用显卡时，语音识别此前会正确算完、把中间结果写到硬盘，
然后**永远停在那里**——进程既不继续也不退出，字幕永远等不到。有位用户的 GTX 1060 因此白花了
九分多钟。原因在我们自己编的 CTranslate2 里：它选的 CPU 计算后端在释放模型时会死锁。换成
另一个后端后，CPU 路径不但能正常结束，还比原来**快了一倍**（同一段音频，识别 28.2s → 13.1s），
内存占用也略低。字幕内容逐字不变。

**显卡支持范围写进 README 了**，用型号说，不用「计算能力」这种查不到的说法：RTX 50/40/30/20
系、GTX 1660、GTX 1650 及更新（显存 ≥4GB）可用；GTX 10 系及更早不支持。

**不支持的显卡会自动回退 CPU，而不是报一个看不懂的错**。老显卡此前的表现是：驱动装得好好的，
torch 也说显卡可用，然后在真正开始计算时抛出 `no kernel image is available for execution on
the device`——人声分离阶段就崩了，根本到不了识别。现在会明确告诉你是哪张卡、它的计算能力多少、
需要什么型号，然后转 CPU 继续跑完。

**`--device` 只接受 `cpu` 和 `cuda`**：`cuda:1` 这样的写法此前会被接受但并不真的选到第二张卡，
现在直接拒绝并提示用 `CUDA_VISIBLE_DEVICES` 指定显卡。多显卡机器请改用该环境变量。

> 维护者注：patched CTranslate2 wheel 的 CPU GEMM 后端由 Ruy 换成裁剪过的静态 oneDNN，
> wheel 自带 Intel OpenMP 运行时，label 改为 `4.8.1+finesub<产品版本>.cu128`
> （运行时校验的判据相应改为只匹配 `finesub`，不含版本号）。中途试过的 MKL 已否决：
> 多吃 3.4 GB 内存且默认只在 Intel CPU 上启用。三后端实测与换 wheel 的最小验收见
> `tools/wt_refine_port/ct2-patches/README.md`。

### 字幕长度旋钮与设置持久化

**断句长短可调**：新增 `--split-length-scale`（0.6–1.6，默认 1.0，越小字幕越短），也可以
写进 `config.toml` 的 `[segmentation] length_scale`，桌面端「设置 → 字幕断句」有三档。它
缩放的是「多长算太长」的上限，不动下限——太短来不及读不是口味问题；已经合适的字幕不会
因此被切开。在 14 窗人工金标准上标定过：默认值不变，低于 0.8 只会多切不会切得更准。

**桌面端会记住你的选择了**：主题、语言、关窗行为、「别再问我」和处理设备此前存在网页缓存
里——安装版的网页缓存标识每次启动都不同，这些设置实际上**连一次重启都活不过**（0.4.0
发版演练实测）。现在统一存进 `user-data\settings.json`，随 `finesub relocate` 搬迁、和
卸载策略一致；任务表单也会记住上次用的模型、语言、显存档等选项。共享给命令行的设置仍写
`config.toml`，且**保留你手写的注释与排版**。

### 一轮全项目审查带来的修复

**字幕不再被静默改坏**：模型返回空答复或只有表头时，那一窗字幕此前会被当成「合法的空
结果」整段抹掉；答复少一列或多一列时，解析器会挪动列去凑，把置信度当成译文、把字数当成
时长写进成品。两处现在都按位置严格解析，对不上就判失败重试——宁可重来一次，也不要一份
看起来正常、内容已经错位的字幕。

**任务**：退出程序会一并终止正在跑的任务（缩到托盘不会），任务留在「已中断」，继续时
流水线跳过已完成的阶段；重试不再另起目录，产物仍在原处；历史页的点击不会再影响正在跑
的任务；某些可选组件缺失不再挡住所有任务。

**更新**：安装到一半被中断（关机、强杀）后不再留下一个打不开的版本——下次启动会自动
把上一版恢复回来，并把失败原因显示出来，而不是静默退出。

**桌面端选「最终字幕」不再崩**：桌面端一直在往纠错翻译传一个它已经不认识的档位值，
于是只要输出选到「最终字幕」，识别跑完之后就会在最贵的位置报错退出。只做识别的任务不受
影响，所以这个问题一直没被发现。

**任务历史里的「打开文件夹」不会再失效**：0.3.2 把任务产物从个人数据目录搬到了大文件目录，
搬迁有三处缺陷——中途被打断时历史里的路径不会被补写、便携版的产物在合并后仍留在原处、
以及从便携版带过来的历史记的是搬迁前的旧路径。任一情况下这些任务的「打开文件夹」都会指向
一个不存在的位置（文件本身一直都在）。已修，升级后自动补上。

**搬迁与卸载**：`finesub relocate` 跨盘搬迁时，你自己用 `mklink /J` 做的目录联接会
原样保留、重新指向同一个位置，不会把目标数据复制一份到新盘；卸载同样不会跟着联接删到
FineSub 目录之外。搬迁的新位置在开始搬之前就已登记，中途断电也能接着搬完。

**配额与网络**：请求过大之类的错误不再被误判为「配额用完」而白白冷却一把 key；每日配额
的计数跨日会正确重置；联网搜索拿不到某条结果时如实报告失败，不再把没拿到的内容当成
成功结果往下传。

### 历史记录里可以单独清理一个任务的中间产物

历史页每条任务多了「清理中间产物」：删掉人声分离音频、对齐结果这些占地方的文件，字幕和
识别结果（`*-stable.json`）保留，下次重跑仍然能跳过已完成的阶段。**跑挂或中断的任务也能
清**——它们才是最容易留下一堆大文件的（任务没跑完，自动清理根本没轮到），而且断点会保留，
「继续」照常可用。

### 不会再覆盖你自己的字幕

桌面版把字幕写在素材旁边，用的是固定名字（`视频名-raw.srt`）。如果那个名字已经被你手改过
的、或别的软件生成的字幕占着，它此前会被直接覆盖。现在只有**本机 FineSub 自己写过的**文件
才会被覆盖（重跑同一个视频仍然落回同一个名字，不会攒出一堆副本）；不是我们写的就改落
`视频名-raw.finesub.srt`，再冲突就往后编号。

### 临时文件不再落在「程序当时所在的目录」

纠错时每个窗口切出的音视频片段此前写在 `tmp/llm-audio-clips/`，URL 任务的「链接→视频 id」
对照表写在 `data/reference/`——**都是相对于启动程序时所在的目录**。装好的桌面版从自己的
程序目录启动，于是这两样东西落进了下次更新就会被整个替换掉的位置：片段没人清理，对照表
更新一次就没了。

现在片段放进该任务自己的产物目录（任务清理时一并删除），对照表放进用户数据目录（跟着
`finesub relocate` 走、和卸载策略一致）。仓库运行方式不变，仍是 `data/reference/`。

### 仓库运行方式：三条 `python -m` 命令换了模块路径

只影响**从源码 checkout 直接跑模块**的人；`finesub agent-clean` / `agent-ping` /
`agent-task` 这三个命令本身没变，桌面端与 CLI 壳也没变。

| 旧 | 新 |
|---|---|
| `python -m llm.agent_cleanup` | `python -m llm.agent.agent_cleanup` |
| `python -m llm.agent_ping` | `python -m llm.agent.agent_ping` |
| `python -m llm.agent_task_control` | `python -m llm.agent.agent_task_control` |

> 维护者注：`llm` 顶层的模块按职责收进了两个子包——`llm.routing`（模型事实/路由/执行身份/
> 开关轴/`config`/`api_keys`，层次方向由 `test_import_boundaries` 固化）与 `llm.agent`
> （本机 agent 后端）。`model_catalog.psv` 与 `model_routes.toml` 跟着进 `llm/routing/`，
> `pyproject` 的 package-data 键相应改成 `"llm.routing"`。纠错窗口循环
> `llm/stages/correction_loop.py` 拆成 `llm/stages/correction/` 八个模块。所有 import 路径
> 都变了；不做兼容别名。

### 模型事实表：两列改了名（自定义覆盖表需要改一行）

`model_catalog.psv` 的 `litellm_model` 改名 `api_model_id`、`model` 改名 `display_name`。
前者早就不经过 litellm，后者与「模型」这个词在别处的含义打架；新名字直说这一列是什么——
一个是请求里发给端点的模型名，一个是给人看的显示名。

**只影响自己写过覆盖表的人**：把表头那一行的两个旧列名改掉即可，底下的格子不用动。仍用
旧名启动会直接报错并给出新旧对照，不会静默忽略——一列被忽略的后果是「这个模型不在表里」，
离病灶太远。同时，改名会让 routing digest 变化，已有的纠错断点缓存作废、需重跑。

## [0.3.2] - 2026-08-06

### 桌面端：先识别、后纠错翻译，不再从头重跑

此前每个任务都写进独立目录，先跑一遍「原始字幕」、再对同一文件跑「最终字幕」时，
人声分离和识别会整个重来。现在复用只需把新任务指向旧任务的输出目录，流水线按产物
存在性自动跳过已完成的阶段（这套机制本来就在，桌面端只是从未给过入口）：

- 历史页里已完成的原始字幕任务多了「继续纠错翻译」——一键回到新任务页，识别结果
  已锁定复用，补充信息沿用当时填的（表单里已有的优先），确认后直接进入 LLM 阶段。
- 新任务页选了「最终字幕」而该文件恰有完成过的识别任务时，会主动提示可复用，一键
  接受，也可以无视它从头跑。
- 复用状态有明确的横幅说明（识别相关设置不再生效）并可随时取消。只有「原始字幕」
  任务可以被复用——已出最终字幕的目录若被复用，LLM 阶段也会因产物已存在被跳过，
  等于原样重发旧字幕。
- 顺带修了一个隐患：取消任务后换一个文件再开始，新任务会写进被取消任务的目录。

### 桌面端：新任务设置分成「语音识别」与「纠错翻译」两个标签页

处理选项按流水线的两半重新分组：识别语言、Whisper 模型、显存预算归「语音识别」；
补充信息、知识库归「纠错翻译」。输出结果（原始/最终字幕）仍在标签页之上——它是决定
LLM 阶段是否参与的总开关。选择原始字幕时纠错翻译页置灰但可见，页内一键切回最终字幕；
缺少 API key 时该标签上有小圆点提示，说明文字在页内。顺带删除了高级设置里残留的
per-task 处理设备下拉——设备选择全局化之后它已不再生效，留着只会误导。

### 桌面端：设备选择、可复制的界面、安装日志、真实进度

**处理设备**：机器上有多张显卡时，设置页可以指定用哪张（也可以选 CPU）。选择通过
`CUDA_VISIBLE_DEVICES` 生效——下游只看得见那一张、编号为 0，因此分离器/ASR/校验三个
消费者一行不用改，显存档位的假设也仍然成立；同时固定 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，
否则 CUDA 按「最快优先」排序，选单里的 1 号和实际跑的可能不是同一张卡。显卡清单用
`nvidia-smi` 在后台线程探测，界面只读结果、从不等待；选过的卡不在了会自动回退并在任务
日志里说明（重跑/续跑同样覆盖）。

**界面文字可选中复制**：此前 pywebview 注入的全局 `user-select: none` 让整个应用无法
选中——报错信息、路径、日志只能手抄。现在除标题栏与按钮外都可以正常选中复制。

**安装日志自动留存**：安装运行环境时的完整输出写入 `user-data\logs\`，逐行落盘，成功、
失败、暂停三种结局都会记一行结果；保留最近 100 份，资源页可一键打开该目录。此前只有
内存里的最后 100 行，关掉窗口就没了。

**任务进度不再一开始就跳到最后**：worker 过去在任务刚开始时就上报「目标阶段」，界面把
它当成当前阶段，于是前几步立刻打勾、最后一步一直转圈，全程再不更新。现在由 pipeline
在进入每个阶段时上报，复用已有产物的阶段显示为「已有结果」而不是刚跑完的勾。

### 桌面窗口：原生缩放、标题栏行为与主题动效

无边框窗口重新可以用鼠标拖边缩放：加回 `WS_THICKFRAME` 并用 `WM_NCHITTEST`
子类化自己判定边框与标题栏区域，安装在 WinForms 的 UI 线程上。pywebview 的启动
回调早于 WinForms 窗口存在，所以这些工作等 `shown` 之后再做；等待超时只打
`Warning:` 并继续绑定文件拖放，不再让整个回调抛异常。最小尺寸 900×620 → 720×520。
标题栏双击最大化/还原，最大化按钮改为切换。

原生边框与标题栏配色跟随应用主题（新增 bridge 方法 `set_window_chrome`，前端在
每次外观变更后回传当前 `--app-bg`/`--text`）；窗口刚创建、前端还没画出来的那几帧
按 Windows 的浅色/深色设置取色，默认的「跟随系统」主题因此不会闪烁另一半配色。

动效：侧栏切换的移动指示条、主题色切换的 View Transition、任务高级选项的展开。
全部是 CSS/浏览器原生能力，没有引入动画库；设置页可整体关闭，也尊重系统的
`prefers-reduced-motion`。设置页的「查看文档」改为应用内对话框。

安装器：简体中文不再取决于编译机上有没有装社区译本（Inno Setup 官方不含简中，
此前的探测在 CI 上一直落空，发出去的其实是英文界面）——译本随仓库分发。英文保留，
按系统 UI 语言自动选择，不再弹语言选择框。

### `.env` 密钥保护：绑定 Windows 账户

`.env` 里的 API key 不再以明文落盘：随机主密钥经 DPAPI（绑定当前 Windows 账户，带
应用 entropy）包裹后存在文件首部的 `FINESUB_KEYRING` 行，每个密钥值原地替换为
`fs$…` 密文（信封加密，纯 stdlib）。变量名、命名 key 的显示名、注释与换行逐字节
保留，`cat .env` 仍能与 `config.toml` 的 `[pools]` 对照。转换由启动迁移
`0004-protect-env-keys` 完成（源码 checkout 则在首次读取时兜底），失败一律退回明文
加 `Warning:`，绝不阻塞运行。

对外措辞统一为**绑定当前 Windows 账户的保护 + 防泛扫混淆**：它防误传文件、通用
扫盘、DPAPI 批量收割、同机其他账户，不防以当前用户身份执行的代码（程序必须能无
口令自解密）。密文随 `.env` 拿到别的机器上表现为「未配置」且**一个字节都不动**；
只有在用户显式重填/删除全部不可解密的值之后，保护才会以新机器的账户自动重建。

导出通道：`finesub keys`（默认掩码，`--reveal` 输出可直接粘回 `.env` 的明文，
`--out FILE` 落盘并警告）、桌面端设置页「显示已保存的密钥」（新增 bridge 方法
`reveal_api_keys`）、`finesub doctor` 新增 `env-keys` 状态行。换机、重装 Windows
之前先导出。

过渡开关 `FINESUB_ENV_PROTECT=0` 暂停自动加密（解密照常、迁移保持未完成），给
仍直接读 `.env` 的旧代码（未收敛的 worktree）留缓冲；收敛后移除变量即自动转换。

配套：`finesub_bootstrap/secrets.py` 成为全项目唯一的 `.env` 解析/写入层（
`llm_runtime` 与桌面 SettingsStore 的两个自建解析器删除；桌面写侧从「白名单整文件
重写」改为逐行保留式更新）；`.env-sample` 删去死配置 `EXA_POOL`/`TAVILY_POOL`；
`.gitignore` 补 `.env.*`。

CLI 与桌面从这一版起**共用一个版本号、一个 tag、一个 GitHub Release**（由
`test_the_cli_and_the_desktop_app_ship_one_version_number` 强制）。`v0.3.0` 是这条
契约成立之前发的 CLI-only release，所以联合发布线从 0.3.1 起。

### 数据布局：一个用户一份数据

三种安装形式（桌面安装版、便携版、pip 安装的 CLI）的**个人数据统一到
`%LOCALAPPDATA%\FineSub\user-data`**——此前便携版把它放在包内，于是同一个用户可能有三个知识库，
还不知道应用在读哪一个。大文件（`models`/`cache`/`tasks`）默认仍在安装目录下，可以用
`finesub relocate <目录>` 整体搬到别的盘，也可以让两个安装指向同一处、不重复下载几个 GB；
位置记在数据根的 `locations.json`，找不到就自动回落，不报错。用资源管理器整个搬走安装目录能被
自动认出来；只搬大文件目录的话，到新位置双击里面的 `register-location.cmd` 即可。

`runtime` 永远留在安装目录下：它与版本绑定，而且 uv 在同盘时用**硬链接**把 wheel 从缓存链进
环境（实测 `torch_cpu.dll` 一份数据两个路径），把两者分到不同磁盘会让硬链接退化成复制、
总占用**反而多出约 5 GB**。装环境前会比较两者所在磁盘并在不同磁盘时告警。同理，单独清
`cache\uv` 几乎不释放空间——先删运行环境再清缓存才有效。

`tasks` 从 `user-data` 里挪了出去（每任务几十 MB、无上限增长），并进了更新器的保留名单；
任务历史改存相对路径，所以手工搬动文件夹之后"打开文件夹"不再全部失效。
卸载改成三档：默认删可再生的运行环境/模型/缓存，成品字幕与个人数据分别要
`--purge-tasks`、`--purge-user-data`；大文件目录一旦搬走或共用，默认也不删（另一个安装多半还在用）。

**从仓库源码运行仍然用仓库自己的数据**（`knowledge/`、`.env`、`.state`），
`FINESUB_CHECKOUT_DATA=0` 可退出；git worktree 解析到主仓，且 worktree 内的知识库自动更新默认
跳过，需要 `FINESUB_KNOWLEDGE_WRITE=1` 才写。

### 修复：并发写坏共享数据的三处

个人数据共享之后，几个此前不可能发生的竞争变成了可能，一并补上跨进程锁：数据迁移
（锚在 user-data **外面**，因为迁移要搬的正是它）、知识库 auto-apply（锚在
`<knowledge_root>.lock`，即知识库目录的兄弟文件——放里面会被 auto-commit 收编，锚在安装根则三个
前端锁的是三个不同文件）、以及共享下载缓存里同一个压缩包的并发下载（此前会互相写坏
`.part`，报出看起来像被投毒的 SHA-256 不匹配）。任务历史改成"锁 + 重读 + 按 id 合并"回写，
不再是内存快照整体覆盖。知识库拿不到锁的行为与"仓库脏"一致：跳过、保留提案、不推进 ledger、
只打 warning。

### 修复：装完 2.8 GB 依赖后倒在最后一步改名

有用户在装 Python 运行环境时拿到 `[WinError 5] 拒绝访问`：依赖全部装完、校验也过了，
只差把 `runtime/python.staging` 改名就位。Windows 上目录改名在树内还有句柄时会被拒
（刚写完的数 GB 文件正被杀软或网盘同步扫描），目标名被占用时也是同一个错误——
`MOVEFILE_REPLACE_EXISTING` 对目录无效。改名现在带退避重试；目标名的判定改用
`os.path.lexists`（`Path.exists()` 会跟随链接，把指向别处的 junction 当成不存在）；
清理旧目录时链接只删链接本身，不再递归进它指向的目录。仍然失败时报错说明是占用并给出
处置建议，而不是抛原始 `WinError 5`；且**保留已装好的 staging**——它已通过校验，重试
只需再做一次改名，不必重装数 GB。

### 修复：知识库被写进应用目录，会被下次更新删掉

桌面端装不上时，用户会直接用包内解释器跑 pipeline。这条路绕开启动器注入的
`FINESUB_KNOWLEDGE_ROOT`，而发行包的 `app/versions/<版本>` 同样带 `pyproject.toml` +
`src/asr_playground`，于是被当成源码 checkout，知识库落在了 `app/versions/<版本>/knowledge`。
更新器的保留名单只有 `user-data`/`models`/`runtime`/`cache`，`app/` 整体替换——数据会静默消失。
checkout 探测现在显式排除这种布局，并按安装布局反推数据根（安装版走
`%LOCALAPPDATA%\FineSub\user-data`、便携版走包内 `user-data`），与启动器注入的位置一致；
`.env`、`config.toml`、限流状态文件同理。已经写错位置的那份由新的数据迁移搬回来。

### 桌面包自带命令行

包根新增 `finesub.cmd` + `finesub.py`，与 pip 安装的 `finesub` **同源子命令**
（实现下沉到 `finesub_bootstrap/shell.py`，两个前端共用），直接驱动它所在的那份安装。
用户和 agent 不必再自己拼 `runtime\python -m asr_playground.pipeline`——那正是上一条的
成因。它不负责装资源：自己就跑在托管运行时上，缺资源时指回应用内的资源面板。

### 用户数据迁移机制

新增 `finesub_bootstrap/migrations/`：按 id 记账（`user-data/.migrations.json`）而非版本区间，
因为桌面与 CLI 共享同一棵 `user-data` 且各自跳版本。启动器与命令行都会在读用户数据之前跑一次；
失败只记日志、下次重试，绝不影响启动。首个迁移把 `app/versions/*/knowledge` 搬进
`user-data/knowledge`；两边都有知识库时不自动合并，持续告警直到人工处理。

### 首次任务提示

首次任务要按需下载模型权重（合计约 3.4 GB）并预热分离器的编译路径，这些都发生在任何
进度出现之前，不说明就像卡住了。新建任务页（选好输入后）与处理页各提示一次。判据是
「没有已完成的任务」而非「历史为空」——只失败过的机器同样还没缓存任何权重。

### 修复：安装 Python 环境时界面假死

`status()` 里的运行时体检会**同步**起一个 Python 去 import torch + 整条解码链——
实测 **14.7 秒**（热缓存，冷启动更久）。而它跑在 pywebview 绘制窗口的那个线程上，
`get_bootstrap_state` 和每次资源轮询都会调。表现就是"点安装卡住、点暂停后又显示成功"
（那次点击触发了新一轮，此时探针刚好返回）。是上一轮把 `REQUIRED_RUNTIME_IMPORTS`
从 4 个扩到 8 个引入的。

`install()` 本来就在写 marker 之前验证过，而 marker 绑定 lock 哈希——所以 `status()`
再跑一遍是在 UI 线程上重复证明已证之事。改为纯文件系统检查（site-packages 下的包目录
是否还在，CT2 的补丁版从 dist-info 目录名读），进程零开销；导入探针保留在安装时。

### 模型优先复用本机已有缓存

`FINESUB_MODEL_DIR` 一旦设置就完全接管，从不看常见缓存目录，于是已经下过的权重被再下
一遍。改为"先找再下"（`finesub_bootstrap/model_caches.py`），两种粒度：

- **分离器**：精确到文件——检查 `~/.cache/audio-separator` 里有没有那个 ckpt。
- **Hugging Face**：只有一个内容寻址的缓存根、无法搜索多个，所以是**按缓存整体**判断：
  常规根里已有本管线用到的任一仓库就整体复用（包括之后新下的）。里面若只有别人的模型
  则不动它——往别人的缓存里下载既意外、卸载也清不掉。显式设了 `HF_HOME` 一律不猜。

编译加速产物（accel）**不跟着走**：它绑定单一 torch 构建与 GPU，写进共享缓存会留下
无人能归属、也无人能清理的文件。为此新增 `managed_separator_model_dir()`。

### 修复：拖拽时的卡顿

`dragenter`/`dragover` 的 Python 回调是空的，只为 `preventDefault` 而存在——而
pywebview 生成的监听器同步执行 `preventDefault` 后，仍会把整个 DragEvent（含
dataTransfer）序列化过桥调用它，`dragover` 每秒几十次。加 `debounce=500` 压掉这些无用
往返；`preventDefault` 不受影响，drop 仍然即时。

### 修复：LLM 阶段因缺 tzdata 直接崩溃

`llm/rate_limit.py` 在**模块导入时**构造 `ZoneInfo("America/Los_Angeles")`（对齐 Gemini
的日配额窗口），而 Windows 的 Python 不自带 tz 数据库。`tzdata` 从来没有出现在
`pyproject.toml` 里——只在 `.github/workflows/ci.yml` 有一行临时 `pip install`，那正是
同一个 bug 的补丁。任何按 extras 安装的环境（包括桌面托管运行时）一进 LLM 阶段就
`ZoneInfoNotFoundError`。已加进 `[harness]`（限 Windows）并重编 lock；CI 的临时行删除。

### 任务目录与日志

- 任务 id 由裸 uuid 改为 `<stem>-YYMMDD-HHMM-<6位hex>`，`user-data/tasks` 下终于能看出
  哪个目录对应哪次任务。stem 取自输出名称，没设则取源文件名。
- 任务结束后（成功/失败/取消）自动把日志写到该任务目录的 `task-log.txt`——日志抽屉
  是有上限的环形缓冲且随应用关闭消失，而值得上报的失败往往过后才被注意到。
- 「复制日志」改为「导出日志」（下载为文件），历史页右上角新增「打开任务目录」。

### 桌面任务表单调整

- 输出结果收敛为两项：原始字幕（无 LLM 处理）/ 最终字幕（须 LLM 处理）。
- 补充信息移到基础设置并给出实例文案；处理设备移入高级设置。
- 输出名称去掉常驻说明，改为**填错才提示**（与 `TaskRequest.validate_name` 同规则）。
- 知识库默认改为「自动更新」。配套修正一处会误伤的门禁：
  `required_capabilities` 现在要求 stage 真的进到 LLM 才需要 git——否则默认设置下
  每个纯转写任务都会被要求下载一个根本不会运行的 git。
- 运行日志显式可选中，并新增「复制日志」按钮。
- 资源磁盘估算修正：`uv` 那一栏此前标 24.5MB（uv 二进制），但安装它会拉取整个
  `pylock.win-py312.toml`——**实测 torch 一个就 2.56 GiB，合计约 2.83 GiB**，低估了两个
  数量级。另在提示里补上模型权重的按需下载估算（约 3.4 GB），并把「模型如何管理」
  的说明改为逐个列出权重与体积。

### 桌面支持 URL 输入

- DropZone 增加链接输入（文件选择 / 拖放 / 粘贴链接三选一）。管线一直支持 URL，
  桌面此前单方面砍掉了这个入口。链接与文件走同一条状态路径，yt-dlp 按需拉取。
- 前端的 URL 判定 `isUrlSource` 与后端 `finesub_bootstrap.capabilities.is_url`
  规则一致——不一致就会出现"UI 收下了、后端拒绝"的输入。

### 外部工具改为托管资源（git / yt-dlp），并复用系统已有的

- **manifest 新增 git（MinGit）与 yt-dlp（PyPI wheel）**，`ResourceManager` 一行未改。
  不进 lock：运行时 marker 含 lock 哈希，改 lock 会触发数 GB 的环境重建，而改 manifest
  不碰运行时。注入方式按性质分——git 走 PATH，yt-dlp 走 **PYTHONPATH**（管线是
  `import yt_dlp`，不是调可执行文件）。
- **懒装**：git 只在 `--knowledge update` 时装，yt-dlp 只在 URL 输入时装。规则收在
  `finesub_bootstrap/capabilities.py`，桌面（读 TaskRequest）与 CLI（读命令行）共用，
  避免两个入口对"这次运行需要什么"产生分歧。
- **复用系统已有的 ffmpeg / git**：照 `_find_system_python` 的模式——`which` 找到后
  实际执行校验（ffmpeg 还要查必需编解码器，缺了就退回托管副本，否则会在管线中段才炸）。
  一台已有 ffmpeg 的机器因此省掉 146MB。探测可注入，否则测试结果会取决于跑测试的机器。
  yt-dlp 无法这样复用：托管解释器看不见用户的 site-packages。
- `task_ready` 改为按请求校验，错误信息说明缺的是哪个工具（此前无论缺什么都说
  "请先安装 Python 运行环境和 FFmpeg"）。
- CLI 从 manifest 取全部资源（此前硬编码只取 ffmpeg），`doctor` 统一报告三者状态与来源。
- run metadata 新增 `tools.ffmpeg`：复用系统版本让行为依赖用户机器，路径与版本要可追溯。
- `ResourceStatus` 新增 `optional`：按需工具在资源面板里列出（否则"缺 git"的报错会把
  用户指向一个找不到 git 的面板），但不计入就绪数与所需空间，缺失时也不显示告警图标。

### 知识库：git 缺失不再让任务失败

- **`_run_git` 不再抛裸异常。** 本项目不安装 git，所以「没有 git」是常态；此前
  `subprocess.run(["git", ...])` 会抛 `FileNotFoundError`，在字幕已经落盘之后把整个
  任务带崩。改为返回 `returncode=127` 的合成结果，调用方现有的「非零即失败」处理原样生效。
- **前置拦截，不浪费配额。** `run_knowledge_update` 在 `execute and apply` 时先查 git，
  不可用就返回 `skipped: "git_unavailable"`，**一次 API 调用都不发**（此前要先花钱生成提案、
  走到 apply 才发现装不了）。
- **三条失败路径统一降级为 warning，且都不推进 chunk ledger**，所以修好后重跑会完整重做：
  git 缺失 / 仓库脏或在别的分支 / 文件已改但 commit 失败。最后一条原先在改成 warning 后
  会继续走到 `_append_chunk_ledger`——等于把「没提交」记成「已完成」，那批改动将永远不被记录；
  现已阻止。

### 桌面任务控件

- 新增 `name`（对齐 CLI 的 `--name`，产出 `out/<name>/<name>.srt`，带路径分隔符校验）、
  `extra_info`、`knowledge`（暂只暴露 none/update）、`cleanup_intermediate` 四个控件；
  移除联网检索开关（保持默认开启）。
- **中间产物默认不再清理。** 此前无条件删除，连 `stable.json` 和整个 LLM artifact 目录
  一起删——后果是重跑要从头做分离与识别，纠错翻译也没了输入和 checkpoint。现在改为可选，
  且**即便勾选也始终保留 `stable.json` 与 artifact 目录**：它们相对人声音频很小，却决定了
  重跑是否廉价。

### 桌面自动更新（此前从未跑通）

- **更新检查不再打 `/releases/latest`。** 那是仓库级的，而本仓库还发 CLI 快照与
  patched CT2 wheel——发完 wheel 之后 "latest" 就指向它，更新检查必然抛
  "missing the signed update manifest"。改为列举 releases、取最新一个**真正带签名
  manifest** 的（`is_desktop_release()`），签名与 tag 校验仍在其后兜底。顺带覆盖
  资产分批上传期间的半成品 release。
- **签名发布流程从未被执行过**：v0.2.7 只发了 portable zip，`build_release.py`
  产出的 `update-manifest.json` / `.sig` 一次都没上传。`desktop/README.md` 新增
  发布 runbook，说明四个资产缺一不可。
- `build-release.ps1` 的陈旧默认值（`-SupportedFrom 0.2.3`，一个从未发过签名
  manifest 的版本）改为空 = 所有旧版本拿 full 包，增量必须显式声明。
- **应用内一键更新接线完成。** 新增 `install_update` / `get_update_install` 两个 bridge
  方法与 `UpdateInstallManager`：安装跑在后台线程，前端轮询进度快照（与运行时资源下载
  同一套形状）。bridge 调用必须立即返回——pywebview 在绘制窗口的线程上派发它们，而 full
  包是几百 MB。设置页显示下载进度，完成后按 app/full 分别提示"重启"或"退出以完成更新"。
- **独立 updater 恢复构建。** `desktop/FineSubUpdater.py` 一直在仓库里，但
  `build-bootstrap.ps1` 不构建它——而 `_install_full` 要求
  `<root>/updater/FineSub Desktop Updater.exe` 存在，否则抛 "Installed updater runtime
  is missing"。也就是说 full 更新在任何真实安装上都不可能成功，而按上面的策略 0.2.7 →
  0.3.1 恰恰只能走 full。已补回第二个 PyInstaller 目标并实跑构建验证。
- **updater 失败不再挂住进程。** 它是 windowed 构建（无控制台），未捕获异常会变成
  PyInstaller 的模态 traceback 弹窗——而此时 FineSub 已退出，没人会去点。实测确认：修复前
  一个坏请求会让进程一直活着。现在兜住异常、写 `<request>.error.txt`、以 1 退出。

### 托管运行时

- **lock 重建。** `desktop/runtime/pylock.win-py312.toml` 上次对齐是
  2026-07-31，`[asr]` 还是 whisper-timestamped 时代；fw-refine 迁移之后它**一个解码器
  都不含**（faster-whisper / ctranslate2 / transformers / silero-vad / triton-windows
  全缺），装得上、跑不了。现按今天的 `[asr]+[harness]+[desktop-worker]` 重新生成：
  torch 2.8→2.11.0+cu128，包数 75→88。
- **补丁版 CTranslate2 进 lock。** `[desktop-worker]` 用 direct reference 锁到 release
  wheel（带 sha256）。桌面运行时只有 win_amd64/cp312/cu128 一个组合，所以 `[asr]` 那边
  规避的平台钉死在这里是零成本的。开发机与端用户安装都走同一份 lock，两边自动拿到
  补丁版。
- **运行时校验补全。** `REQUIRED_RUNTIME_IMPORTS` 原本只查分离器一侧，加入
  `faster_whisper` / `ctranslate2` / `silero_vad` / `transformers`，并校验 CT2 的
  `__version__` 带 `wtrefine`——原版能 import、能满足 `==4.8.1`，只是跑不了 fw-refine。
  探针脚本抽成 `runtime_probe_source()` 以便直接测试。
- **lock 漂移进默认测试。** `desktop/scripts/tests` 加入根 `testpaths`：契约由仓库根的
  `pyproject.toml` 打破，而 desktop CI 只在 `main` 上跑。断言从"torch 版本对不对"改为
  "三个 extra 的每个直接依赖都在 lock 里且版本相容"，拿旧 lock 验过会报 10 条。
- 桌面任务恒开 `vad_silero_assist`（CLI 仍是 opt-in）：桌面任务必经分离器，而流式化后
  它的边际成本约 1s。
- 后台控制台隐藏、真实系统托盘、角色主题与 Yanami 主题、深色完成页、纯字幕产物发布、
  本地视频先转码再 ASR、分离器/RoFormer 运行时依赖校验、实时日志跟随（PR #7）。
- 清理：`setup-dev.ps1` 的 `-IncludePipeline` 已成空开关，删除；
  `media/source.py` 的 `ensure_aac_audio` 死别名删除；测试里 8 处
  `whisper_timestamped` 桩模块 monkeypatch 与 `HEAVY_IMPORTS` 条目删除（生产代码早已
  零引用）。

## [0.3.0] - 2026-08-05

### 移除

- **`whisper-timestamped` backend 整个移除**，`fw-refine` 成为唯一 ASR backend。
  同时删除：`--asr-backend` 开关（pipeline 与 vad-asr）、`asr-wt` 命令、`WtModelPool`、
  `naive_approach` 退避梯子、`asr_transcribe_seed` / `whisper_timestamped_mode` metadata
  （fw-refine 从不读 seed，那条记录一直是假的），以及 `whisper-timestamped`、`dtw-python`
  两个依赖。checkpoint fingerprint 的 `asr_backend` 字段随之删除（只剩一个 backend）。
  理由：为优化要改 refine 内部逻辑，维持两套行为对齐的成本不划算；迁移验收（5 素材 /
  50.6 分钟）显示 fw-refine 快 3.19×、内容量差 ≤1%、救援活动在每个素材上都更少。
  回溯点：`dev` 的 `1fcc4e1`。
  **`asr-refine` extra 因此从可选变为必需**。

### 新增

- **`--qwen-verify {auto,on,off}`（默认 auto）：第二模型校验证据。** Whisper 池释放后加载
  Qwen3-ASR-0.6B，对三类嫌疑段（整段收尾套话、CJK 主导 run 里的 Latin 段、噪声腿将丢弃的段）
  重认，证据写进段级 `qwen_verify`，决策留给 stabilize。`[asr]` 因此新增
  `transformers>=5.13,<6`（pip 增量约 100MB，模型首次运行下载约 1.5GB 至 HF 缓存）。
  并入 `[asr]` 而非可选 extra，是为了让同一条命令在任何安装上产出相同的 stable。
- **词首修正**（`speech/recognition/word_starts.py`）：`[*]` disfluency 块按能量门决定
  融合/删除，再对首词做 VAD interval 与 pause_hint 锚点 clamp。gold 上词首 |err| 中位
  41→18ms。
- **LLM 窗口质量护栏 `max_window_subtitle_tokens`**（`ModelLimits` 默认 10,000，config.toml
  `[chunking]` 可覆盖，`0` 关闭）：单窗 `<asr_result>` 的 token 上限，独立于输出系数——
  窗口过长时翻译质量会掉，哪怕输出装得下。窗口数估算与真实 countTokens 校验两处生效，
  超限走既有的 k+1 重排；快速模式的 auto 判定也以它为第三道门（快速窗口就是全片，
  最容易撞上）。
- `energy.WaveformObserver` 钩子：让第二个信号搭车读取 VAD 已经算好的归一化 block，
  不必再解码/重采样/归一化一轮。不传时 energy 模块的每个输出值逐字节不变。
- `fw-refine` 的 multi-audio batch 设计与本机实测落入 `docs/wt-refine-port.md`：CT2 的
  `real_audio_frames` 改为逐样本、split-encode 批模式、确定性契约，以及模型 × beam × GPU profile
  的 batch size 档位表。迁移本身值 6.3×、batch 再叠 1.8×，故 batch 不阻塞 P0。
- 新增显式 opt-in 的 patched CT2 `fw-refine` checkpoint：greedy/beam=5 以 1-pass
  winner trace 对齐 WT refine，默认收集低成本 path 信号；修复后的 disfluency 保持显式
  开关，启用后同样以 `alignment_events` 透传到 aligned/stable 产物。FineSub 暂不消费。
- `fw_refine_backend.transcribe_batch()`：一次批量解码若干 ≤30s 窗口。split-encode（逐窗口
  encode、只批 decoder），再把每条结果回放进普通 `transcribe()`，因此 segment/词/事件的组装
  只有一份实现。24 个真实生产窗口上文本一致 22/24（18 条连词级时间逐位相同），加速 1.73×。
  调用方的组批策略尚未实现。

### 变更

- **VAD 归一化的峰值限幅由全局缩放改为逐样本 clamp——会改变 VAD 输出。** 旧实现是
  `x * (0.98 / 全局峰值)`，让**单个最响样本**决定施加到整轨的位移：kaguya60 的 0.00029%
  样本把 60 分钟压低 2.18 dB，mia 的 0.00004%（约 25 个样本）把 108 分钟压低 4.12 dB；
  7 条真实分离人声里 4 条触发。而 VAD 判据里有一批绝对 dBFS 阈值，它们能跨文件通用正是
  靠上一步把局部 RMS 对到 −24 dBFS，全局缩放随后又按文件拆掉一部分标定。改为削掉越界样本
  后，weighted 轨上受影响帧从「全部有信号帧」降到 179/4292，越阈帧从约 2000/20000 降到
  0/1。**限幅曾触发的文件重跑会得到不同 segment**（kaguya60 752→753、语音 +4.8s；
  mia 2561→2522、+46.1s），未触发的文件逐字节不变；旧产物重跑即可。同时也删掉了流式
  路径中专为施加全局标量而存在的第二遍 pass。详见 `docs/vad-energy.md`。
- **ASR 固定单 worker，移除单文件分片设计**。`sharding.py`、`ResourceProfile.wt_instances`、
  `--wt-workers`（pipeline 与 vad-asr 两处）、interval ownership 标记与合并、shard partial
  一并删除；GPU profile 现在只决定人声分离实例数，metadata 不再记录 asr workers。
  实测 worker=3 相对 worker=1 在 wt 上仅 1.40×、fw-refine 上仅 1.20×，代价是显存 2.4→6.5 GB；
  换到 fw-refine 后 ASR 已非瓶颈（人声分离占语音段 72%）。回溯点：`dev` 的 `1fcc4e1`。
- **ASR 分组改为按合成后的音频长度规划**：组尾垫料（至多 0.7 秒原始音频 + `--gap` 秒静音）
  此前不计入分组长度，于是按 30 秒规划的组实际可达 31 秒、溢出编码窗口。11 个真实 clip 上
  超窗分组 102 → 56，总组数 388 → 405。**这会改变分组边界，因而改变 ASR 输出**（11 个 clip
  中 9 个分组不同）；旧产物不会自动失效，需要重跑才能得到新分组。`combined_group_duration()`
  语义不变（auto language 短组启发式仍按「说了多少话」判断）。
- `asr-pipeline` 新增开发用 `--asr-backend {wt,fw-refine}`（默认 `wt`，与 `vad-asr` 一致）。
  面向一般用户的文档不介绍该开关。
- ASR checkpoint fingerprint 新增 `asr_backend` 且**无默认值**：两个 backend 对同一段音频给出
  不同词级时间，中断后换 backend 续跑此前会静默复用另一侧的 partial，把两种输出缝进同一份产物。
- `faster-whisper` 与 `ctranslate2` 移出 `asr`，独立为 **`asr-refine`** extra 并精确钉版
  （1.2.1 / 4.8.1，均为当前最新且互相兼容）。fw-refine 不在 `asr-pipeline` 的可达路径上，
  普通用户不必装一份链了 CUDA 的 CTranslate2；同时也消除了 `asr` 与 desktop runtime lock
  之间「lock 缺这两个包」的静默不一致。fw-refine 继承 faster-whisper 内部实现并读取 CT2
  解码轨迹，小版本变动可能悄然改变输出；升级顺序固定为先 faster-whisper 后 CT2——CT2 的
  可选范围由 fw 声明的 `>=4.0,<5` 决定。

### 性能

- **`--vad-silero-assist` 从「比 VAD 本身还贵 4 倍」降到几乎免费**：60 分钟分离人声上
  该 opt-in 此前在 17 秒的 VAD 阶段之上再花 72 秒，现在 CPU 约 3 秒、CUDA 约 1 秒。
  silero 的逐帧 JIT 调用（每 32ms 一次，一小时 112,500 次派发）改为：帧间独立的
  STFT+encoder 整批计算，LSTMCell 的权重驱动全序列 `nn.LSTM`；概率再搭车在 VAD 自己的
  流式 block 上算，省掉第二遍解码与整段波形常驻（0.23 GB/小时）。与逐帧实现的最大概率
  差 1.4e-05，判据阈值零翻转。CUDA 路径显式关闭 TF32（开启会让 112,500 帧中 16 帧越过
  `CAP_SIL_THR`）。

### 修复

- `fw-refine` 在 CTranslate2 缺少该设备的矩阵后端时，给出指向构建要求的可读错误，而不是从库
  深处抛出的 `No SGEMM backend on CPU`。该情况无法从 `get_supported_compute_types()` 查出
  （只有 CUDA 后端的构建对 CPU 仍报 `float32`），只能在首次 encode 处补上下文。
- `fw-refine` 的词切分不再丢弃永远无法解析的 `U+FFFD` token。真实幻觉撞上解码上限时会在半个
  字符处截断，旧实现一直等待补全、循环结束时静默丢弃该 token，使词分组与 one-pass 解码轨迹错位并
  抛 `ValueError`；310 个真实生产窗口里有 6 次触发。同时补上 fw-refine 的退避链——任何失败改退到
  该后端自己的 teacher-force 对齐（`naive_approach` 是 whisper-timestamped 的选项，对 fw-refine 会
  原样重放同一次调用），两次都失败才丢弃该 group，不再终止整个 run。
- recall 临时组的 complement 切片现在继承源 interval 的 shard 归属。此前它新建裸 dict，
  分片合并时以「missing interval ownership」中止**整个 run**；触发条件是 workers ≥ 2 且
  某个 block 命中 recall（≥5s 未覆盖），与 ASR backend 无关。
- Desktop 的 API Key 设置改用现行 CLI provider pool 变量，Windows AI runtime
  lock 重新对齐 Torch/Torchaudio 2.8；新增跨 Desktop/CLI 契约测试，避免两侧再次漂移。
- Desktop 完成页只展示实际存在的产物并暴露 run metadata；WebView 重载会恢复仍在
  运行的任务，翻译模式明确提示 Gemini 媒体片段上传。
- Desktop 默认 LLM level 和后处理 profile 范围与生产 pipeline 对齐；新增独立
  `desktop/VERSION` 作为桌面发布版本的单一来源。

## [0.2.0] - 2026-07-30

### 新增

- ASR 新增单文件 Whisper Timestamped 分片、分组 checkpoint、运行时 metadata、
  GPU stage gate、stall watchdog 与资源用量记录；4/8/12/16GB profile 会在文件内部
  分配 separator 和 WT 并发。
- 字幕分句改为全局 DP，并新增分割点金标准、标注工具和系统化评测资料。
- LLM harness 新增可配置 API key pool、sticky retry 后的组合冷却，以及更完整的
  token budget、任务报告和搜索证据处理。
- 新增 `config.example.toml`、桌面 launcher 资源配置和 Windows token counter 更新。

### 变更

- 生产代码重组到 `asr_playground` namespace，明确 media、speech、subtitles 和
  workflows 边界；命令行入口和打包清单同步迁移。
- Batch 从文件级 ASR 并发改为单文件独占 profile、文件内分片并发，避免两层并发相乘。
- 桌面应用同步外观控制与 UI 刷新，并在构建 bootstrap 时优先使用 conda env-root Python。
- OpenCC 转简加载器与本地 token counter 改为跨调用复用；ASR 模型从共享 checkpoint
  直接构建 FP16 实例，降低重复加载开销。

### 修复

- 修复 wheel 漏装 `batch`、`gpu_stage_gate`、`run_metadata`、`segment_split` 和
  `wt_shard` 顶层模块，以及 license metadata 无法在声明的 setuptools 下限构建的问题；
  增加顶层源码与 packaging 清单一致性测试。
- ASR checkpoint schema 升至 v2；旧 partial 明确失效并从头重跑，sharded merge
  遇到缺失 interval ownership 的结果会显式报错，不再静默丢字幕。
- `segment_split` 对有文本但没有 word timestamps 的 segment 合成一条带来源标记的
  segment-span word；无法安全归一化时保留原输入，不再从全局 DP 输出中消失。
- Reference ingest 在迁移到统一 batch workflow 前，先与普通 batch 一样固定每任务
  `wt_workers=1`，避免文件级并发与 shard 并发相乘。
- Pipeline 的 LLM round 汇总和 task report 现在遵循显式 `task_artifact_dir`；batch
  同一 logical run 的后续 pass 会继承已执行 stage，stage metadata 不再混出
  `reused` 加旧 `elapsed_sec` 的矛盾记录。
- 字幕渲染在时间轴后处理前修复 cue 重叠，保证不丢文字。
- 修复 separator dotted 临时文件识别、Gemini key 全部跳过时的错误类型，以及
  flash gap/end pad、RPM 失败计数等重试与边界问题。

### 变更

- `--wt-workers` 明确为开发/不安全 benchmark 覆盖参数；生产调度继续由 GPU profile
  和 batch runner 决定。
- 补齐 run metadata、WT sharding、segment split 和 packaging 测试的 pytest 域 marker。

## [0.1.1] - 2026-07-27

Prompt version: `zh-subtitle-correction-csv-v65`。

### 新增

- 新增 Windows Desktop 应用，提供任务管理、资源管理、运行时设置与日志查看等桌面工作流。
- Pipeline 新增 `--name`；视频任务默认使用高质量多模态模型，并在不可用时自动降级。

### 变更

- Prompt 升级到 `zh-subtitle-correction-csv-v65`：删除 CapableA、BasicC 及 BasicC 的 JSONL 输出支线，现行变体为 capableB/C + basicA/B。
- 单窗口 query、correction 与 fast round 1 的目标字幕序号每窗重置为 `1..N`，只读前文按时间顺序编号为 `1-M..0`；harness 校验后映射回稳定源序号，oneshot、replay、benchmark 与任务反馈同步采用该契约。
- 改进搜索证据包和研究阶段，减少冗余上下文并提高可用证据密度。
- 完善 ASR 语言历史、分组 checkpoint 与 Whisper fallback，扩展救援阶梯和尾段回交策略。
- ASR 依赖更新至 PyTorch 2.8 系列。

### 修复

- Pipeline 与最终 SRT 输出改为原子写入，避免中断时留下不完整文件。
- 修复 clip 预取线程安全问题，并补充 Pipeline 失败诊断信息。

## [0.1.0] - 2026-07-23

首个 beta 版本。Prompt version: `zh-subtitle-correction-csv-v63`。

### 功能

- 本地长音频转字幕完整流水线：人声分离 → VAD + Whisper ASR 对齐 → ASR 稳定化 → SRT 输出
- 实验性 LLM 纠错与翻译后处理（Gemini），支持 6 档 preset（route × level）、fast 模式、多轮搜索调查
- 批量运行（三阶段流水线并行，单项失败隔离，断点续跑）
- 本地知识库（自动采集/统一更新/精修对照）
- URL 输入支持（yt-dlp 下载 + 自动 ID 映射）
- 词级字幕输出
- SRT 后处理（繁简转换、短轴延长、标点清理）
- GPU 显存档位（8/12/16GB）自适应
- 流式 VAD 与流式 ASR 对齐（内存上界恒定，支持任意时长音频）
- LLM session resume + 纠错窗口中途 resume
- Prompt 变体系统（capableA/B/C + basicA/B/C）

### 依赖

- Python >= 3.12
- 核心流水线：torch~=2.9.0, torchaudio~=2.9.0, numpy, soundfile, whisper-timestamped, onnxruntime, audio-separator, numba
- LLM harness：httpx, yt-dlp, opencc-python-reimplemented
- 开发：pytest, pytest-xdist, sudachipy, sudachidict_core

### 已知限制

- LLM 纠错翻译层为实验性功能，默认不包含在生产 stage 中（需 `--stage translated-srt` 或 `final-srt` 显式启用）
- 仅提供 Windows 预编译 token counter 二进制；Linux/macOS 回退到免费 countTokens API 或启发式
- 无 GPU 时回退 CPU（速度显著下降）
