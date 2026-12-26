# 转写后端选择（`--asr`）

默认情况下，FineSub 在本机跑「人声分离 → Whisper 识别 → 二次校验 → 稳定化」这套完整流程（`--asr local`）。
如果你的显卡不够强、素材是耳语/ASMR、或者想直接拿更准的多人说话人标签，可以用 `--asr` 把转写换成**本地一体模型（`moss-local`）**或**云端转写服务**。

```powershell
# 本地显卡跑开源 MOSS（免费、不上传，需要 RTX 30 系及以上 8 GB 显存，或 16 GB 内存的 Apple Silicon Mac）
finesub input.mp4 --asr moss-local --language ja

# 云端 Qwen-Audio 3.1（最便宜，约 0.11 元/小时）
finesub input.mp4 --asr qwen --language ja

# 云端 MAI-Transcribe-2.5（综合最准，经 Vercel 每月有 5 美元免费额度）
finesub input.mp4 --asr mai2 --language ja
```

> **提示**：上面命令默认只出原文字幕（`-raw.srt`）；要一并纠错翻译出中文字幕，加上 `--stage final-srt`。
>
> **隐私提醒**：选择云端后端时，音频会上传给对应服务商（首次上传前会打一行 `Warning:` 提示）。`local` 与 `moss-local` 全程在本机完成，不上传音频。

## 一张表帮你选

| 后端（`--asr`） | 一句话特点 | 专名认出率（中／日／英） | 费用参考 | 60 分钟参考耗时 | 适合谁 |
| --- | --- | --- | --- | --- | --- |
| `local`（默认） | 本机 Whisper + 人声分离，全能稳定 | 51% / 31% / 68% | 免费 | 约 3–5 分钟 | 有 N 卡、不想上传音频、最通用的选择 |
| `moss-local` | 本机开源 MOSS，自带说话人、中文表现优秀 | 67% / 27% / 64% | 免费 | 约 2–5 分钟 | 有 RTX 30 系以上 8 GB N 卡或 16 GB 内存的 Apple Silicon Mac，处理中文或耳语素材 |
| `mai2` | 微软 MAI-Transcribe-2.5，字准与召回综合第一 | 79% / 40% / 71% | 2026-12-31 前优惠约 0.10 美元/时，2027 年起预计约 0.36 美元/时（Vercel 每月送 5 美元） | 约 1 分钟 | 追求极速与最高识别准确率、电话/杂音录音 |
| `qwen-asr`（短名 `qwen`） | 阿里云 Qwen-Audio 3.1，日语时间轴极准且最便宜 | 92% / 34% / 71% | 约 0.11 元/时 | 约 7–8 分钟 | 预算极省、日语时间轴要求高（注意：电话录音里较容易把两人合并成一行） |
| `scribe` | ElevenLabs Scribe v3，多人角色区分好、专名稳 | 77% / 43% / 81% | 免费约 4.5 时/月，付费约 0.20 美元/时 | 约 1.5–3 分钟 | 多人游戏配音、有较多专有名词的素材 |
| `moss-pro`（短名 `moss`） | MOSI 云端 MOSS Pro，说话人区分顶尖 | 没测 | 每 Key 每天 1.25 时免费，超出 2 元/时 | 约 5–10 分钟 | 多人播客/对谈，不想在本地跑大模型 |
| `gemini-transcribe`（短名 `gemini`） | Google Gemini Transcribe 1，复用现有 Gemini Key | 68% / 46% / 71% | 免费档每个 Google Cloud 项目每天 300 次（约 32 时） | 约 6 分钟（含本机对齐约 2 分钟） | 已经有 Gemini Key，不想再注册别家平台 |

> **专名认出率口径**（2026-12 测）：把 2019–2022 年公开的游戏角色、VTuber、流行语等名字（中、日、英各约 200 个）用合成语音念给各家听，数写对几个（好猜的名字也算，每格误差约 ±7 个百分点；`moss-pro` 没测）。2025 年以后才出的中文新名，各家普遍掉到约三到五成多（Qwen 例外，2025 年春前约八成）；日、英文看不出明显下降。新词写错多半在 LLM 纠错阶段靠知识库修回（MAI2、Scribe v3 的热词表接口暂未接入）。
>
> 想长期固定某一个后端，在 `config.toml` 里写 `[asr]` 下的 `backend = "mai2"` 即可。

### 几个特殊场景的避坑建议

- **耳语、ASMR、极轻声素材**：用 `moss-local`（无卡用 `gemini-transcribe` 或 `moss-pro`）。默认 `local` 的人声分离会把耳语当噪声滤掉；极难辨清的 ASMR 上各家都会漏掉大段，两家 MOSS 可能中途停下、后面全空。
- **主播压着背景动画/节目说话（陪看）**：优先用 `local` 或 `mai2`。`moss-local` 与 `moss-pro` 往往只转背景节目、忽略主播压声说的话。
- **中文素材**：显卡够用直接选 `moss-local --language zh`，中文识别字准明显好于默认 Whisper（详见 [中文素材处理](chinese.md)）。
- **直播唱歌 / 节目插歌**：默认开启的唱歌检测（`--song-rescue auto`）会尝试补转云端/MOSS 漏掉的歌（结果仍可能有局部缺口）；不需要补歌可传 `--song-rescue off`。
- **语种提示与边界抽查**：用 `moss-pro` / `qwen-asr` 时建议显式传 `--language`（程序需靠它拦截整段译成别的语种）。用 `scribe` 转超过 8 分钟的音频，建议抽查 8 分钟接缝处有无漏人或时间错位。

> 源码安装用户若只需云端转写（不装本机 Whisper 栈），见 [从源码安装「只用云端转写」](source-install.md#只用云端转写)（安装版已自带全部云端依赖）。

## 各家 Key 怎么配（含防扣费提醒）

把对应的环境变量写进 `.env`（怎么新建和查看见 [环境变量与 API Key 详解](env.md)）；大陆网络若直连海外网关不通，在 `config.toml` 配置 `[api] proxy`，见 [网络代理：`[api] proxy`](model-routing.md#网络代理api-proxy)。

### 微软 MAI2（推荐走 Vercel 免费额度）

MAI2 支持三条线路，配哪条走哪条（优先级：Vercel → OpenRouter → Azure）：

```text
# 线路 1：Vercel AI Gateway（绑卡后每月送 5 美元免费额度；2026-12-31 优惠期内约够转 50 小时，2027 年起约 14 小时）
FINESUB_KEY_VERCEL_STT=vck_...

# 线路 2：OpenRouter（https://openrouter.ai/keys；单次请求大小有限，长音频按 50 分钟一段转，另两条线路约 2 小时一段）
FINESUB_KEY_OPENROUTER_STT=sk-or-...

# 线路 3：自己的 Azure Speech 资源
FINESUB_AZURE_SPEECH_ENDPOINT=https://<资源名>.cognitiveservices.azure.com
FINESUB_KEY_AZURE_SPEECH=...
```

> **Vercel 免费额度与防扣费**（按 2026-12 Vercel 说明整理，以当前计费说明为准）：Vercel AI Gateway 是**先充值后用**的——**不买 Credits 就不会从卡上扣，额度不够时请求通常会直接被拒（HTTP 402）**。注册 [Vercel](https://vercel.com)（免费 Hobby 套餐即可）并给默认团队绑定付款方式后，在左栏 **AI Gateway → API Keys** 创建 Key，每月自动赠送 5 美元额度；**不要点击购买 Credits，也别开启 Auto-reload**（一旦主动充值或自动扣购，每月免费赠额即失效）。
>
> **经 Vercel 转写时，被微软当成脏话的字会变成星号**，正常的词也会误伤（如人名「ピエロ」变成`ピ**`），Vercel 目前没有开关。FineSub 会自动把星号前后的一小段音频经 Vercel 发给 Fish Audio 补字（用同一把 Key，2026-12 标价 0），多数能补回，补不准的留着星号并提示几处；不想发就加 `--asr-repair off`（补漏转也一起关掉）。想要完整原文，改走 OpenRouter 或 Azure。

### 阿里云 Qwen-Audio 3.1（`qwen-asr`）

在阿里云百炼（**仅支持北京地域**）创建 API Key 并开通按量付费，写入 `.env`（最多 3 把）：

```text
QWEN_ASR={"main":"sk-..."}
```

### ElevenLabs Scribe v3（`scribe`）

在 [ElevenLabs API Keys](https://elevenlabs.io/app/settings/api-keys) 建 Key，权限勾选 **Speech to Text** 与 **User: Read**，最多配 3 把（付费 Key 放最后）：

```text
ELEVENLABS={"main":"sk_...","paid":"sk_..."}
```

> **防意外扣费**：**池里最后一把 Key 当作付费 Key**，即使余额预估不足也会直接上传——开了按量付费就会扣费，免费档则会直接被拒。

### MOSS Pro（`moss-pro`）

在 [platform.moss.cn](https://platform.moss.cn/app/api-keys) 建 Key：

```text
MOSS_PRO={"main":"sk-..."}
```

> **防意外扣费**：每把 Key 每天送 1.25 小时免费额度（北京时间零点刷新）；用完后默认从启用池里**最后一把 Key 的账户余额扣费**。不想自动扣费，在 `config.toml` 里关闭：
>
> ```toml
> [asr]
> moss_pro_paid = false
> ```

### Gemini Transcribe 1（`gemini-transcribe`）

直接复用 `GEMINI_FREE`，次数与 LLM 纠错分开算；免费档每个 Google Cloud 项目每天 300 次（约 32 小时，太平洋时间零点刷新）。

> **免费额度用完想接着付费转**：默认免费额度用完就停，第二天重跑接着转。想改用 `GEMINI_PAID` 的 Key 继续，在 `config.toml` 写 `[asr]` 下的 `gemini_transcribe_paid = true`；计费与 402 的规则见 [云端转写限速、402 与缓存规则](../reference/asr-and-diarization.md#云端转写限速402-与缓存规则)。

## 本地 MOSS（`--asr moss-local`）要求

- **显卡要求**：NVIDIA 显卡、计算能力 ≥ 8.0（RTX 30 系及以上或 A100）且显存 ≥ 8 GB（`standard` 档及以上）；或 Apple Silicon Mac、内存 ≥ 16 GB（实验支持，只在 48 GB 的 M5 Pro 上跑过）。**无 CPU 回退**——不符合会在开工前直接报错停下。
- **首次下载与编译**：约 1.7 GB MOSS 权重 + 约 1.8 GB 对齐模型 + 约 1.1 GB 分句模型（+ 约 1.6 GB Whisper，若尚未下载）；N 卡首次解码还需编译 GPU 内核，会多等一会儿。
- **Mac 上的差别**：不再借 Whisper 精修存疑的切点（不下载那 1.6 GB），少数行的起止会差零点几秒；文字与说话人用的是同一份模型与同一套规则。
- **务必传 `--language`**：未指定时会打 `Warning:`，英语等素材可能整份被转成别的语种。

> **补漏转、强制对齐、换后端续跑、一体转写重叠字幕与 `moss-diarization-aligner` / `--asr-transcript` 组合模式**：完整规则与 JSON 契约见 [转写后端与说话人分离细节](../reference/asr-and-diarization.md)。底层实测数据与切窗算法见开发者文档 [docs/joint-asr.md](../../joint-asr.md)。
