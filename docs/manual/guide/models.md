# 模型一览与选型

一条完整的 FineSub 流程涉及四类模型：**人声分离 → 语音识别（ASR）→ 二次校验 → LLM 纠错翻译**（以及可选的说话人分离）。

**一句话结论：默认组合就是调得最稳的推荐组合。** 除非你有明确需求（例如换云端转写、改用本机订阅），不需要动模型。

## 1. 本地语音识别（Whisper）

默认 `large-v3-turbo`（约 1.6 GB），整条管线的参数都按它标定，**推荐保持默认**。

`--model`（批量写在 manifest 行的 `"model"` 键）也接受其他 faster-whisper 别名（如 `large-v3`、`tiny`）、Hugging Face 仓库 ID 或本地目录，但都没有实测优势，也不经过默认模型的镜像加速与校验，由 faster-whisper 自己下载。`large-v3` 实测与默认模型质量持平而慢约 3.9 倍。

> **Apple Silicon（实验）**：源码安装的本地识别默认走 MLX，只认默认的 `large-v3-turbo` 或 MLX 格式的 Hugging Face 仓库 / 本地目录，CTranslate2 格式的模型（如 `large-v3`）会被拒绝，`--asr-decode-batch` 在 MLX 上也不起作用。要用它们，加 `--device cpu` 改走 CTranslate2 CPU。

> 换用 `large-v3` 级大模型需要至少 `standard` 档（`entry` 档 3 GB 空闲显存放不下）；在 `standard` 档（8 GB 卡）上第二模型校验会失去编译加速（若同时开 `--asr-decode-batch 8`，校验还会挪到 CPU），`standard_large_vram` 档（10 GB 空闲显存，`auto` 对应 12–23 GB 卡）起才能两者全速同驻显卡。

## 2. 人声分离与二次校验（固定模型）

| 模型 | 体积 | 作用 |
| --- | ---: | --- |
| BS-RoFormer (`ep_317_sdr_12.9755`) | 约 0.64 GB | 剥离 BGM 与游戏音效，仅保留人声（不可更换；输入已是纯人声可用 `--no-separate` 跳过） |
| Qwen3-ASR-0.6B | 约 1.5 GB | `--qwen-verify` 的二次听写裁判，用于过滤幻觉与修补坍缩/漏句（可用 `--qwen-verify off` 关闭） |

## 3. 说话人分离与本地一体转写（按需下载）

按需自动下载（默认只跑 `raw-srt` 或 `intermediate` 档时不会下载；**`quality` 档跑到 LLM 阶段会自动开启说话人分离并首次下载**）：

- **说话人分离（`--diarize`）**：默认下载 NVIDIA Nemotron-3 + WeSpeaker（约 450 MB，可商用），详见 [说话人分离](diarization.md)。
- **本地一体转写（`--asr moss-local`）**：下载开源 `MOSS-Transcribe-Diarize`（约 1.7 GB，Apache-2.0，需 RTX 30 系以上 8 GB 显卡，或 16 GB 内存的 Apple Silicon Mac），详见 [转写后端选择](asr-backends.md)。

## 4. 各家 LLM 纠错翻译体验

以下是实际做字幕时的体感参考（非严格学术跑分）：

| 后端 / 模型 | 能否听音看画 | 实际体验 |
| --- | :---: | --- |
| **Gemini 3.8 Flash / Gemini 4 Hydrogen / Gemini 4 Helium**（API 或 agy） | ✅ 音频 / 视频（Hydrogen 视频未实测，Helium 照 Hydrogen 填、未实测） | **主力首选**。质量稳、能直接听音频修同音词，免费 API 额度也能日常用 |
| **Gemini 3.5 Flash Lite** | ✅ | 能力偏弱，仅用于 `efficiency` 便宜档或快速粗纠 |
| **Claude（Sonnet / Opus，经 Claude Code 或 agy）** | ❌ 纯文本 | 质量不错但 token 消耗偏高；Haiku 不推荐用于知识库更新 |
| **Codex（GPT-6 Luna / 6.1 Terra / 6.2 Sol）** | ❌ 纯文本 | 纯文本可用；Luna 合并偏保守且不推荐用于知识更新，Terra 尚未实测、Sol 只做过小规模试用，可手动绑定 |
| **GPT-6.3 Astra（经 Codex）** | ✅ 音频 / 视频（视频的画面由它按需取帧） | 听得准：带音频纠错比纯文本好得多，也是目前唯一带音频认人比纯文本好的模型（`--diarize judge-audio`）；只在日语对谈上小规模试过，额度消耗高。要先给 FineSub [单独登录 Codex](agent.md#codex-单独登录)，用 `--llm-model local-codex-gpt-6_3-astra` 点名 |
| **DeepSeek（经 dsh 或自定义 API）** | ❌ 纯文本 | 仅纯文本按窗口跑，性价比高但响应较慢 |
| **Muse Ember 1.1**（OpenCode 的限时免费模型） | ❌ 纯文本 | 没有按字幕任务评测过；免费额度小，见[用法](agent.md#5-使用-opencode-的免费模型) |

### 两条选型必知

1. **出厂的 Gemini API、agy 里的 Gemini 和 Codex 的 GPT-6.3 Astra 能听音频、看画面。** 其他后端（包括经 OpenRouter 转接的 Gemini）都是纯文本，使用时记得带 `--llm-media text`（或在自定义预设的 `defaults` 里设为 `media = "text"`）。
2. **免费 Gemini 档的两个代价**：
   - **知识更新为尽力而为**：准备任务与知识更新都走免费强模型（每模型每天 20 次请求，且**无 lite 后备**以免静默降质），带准备任务时会先耗掉次数，免费档容易在知识更新阶段用尽当天次数。
   - **原生联网搜索（`--llm-retrieval native`）受限**：免费 3.x 与 4 Hydrogen、4 Helium 均不支持原生联网，出厂默认免费组跑 `native` 会在启动校验时报错；可配付费 Key，或显式绑定出厂的 `gemini-native-search` 组（含免费 2.5 Flash，但其能力档「低」达不到纠错与知识更新要求的「中」），否则默认走 Exa 本地检索即可。

> 模型统一缓存在安装目录的 `models/` 下（会优先复用本机已有的 Hugging Face 缓存）。搬盘与清理方法见 [硬件、磁盘与维护](resources.md)。
