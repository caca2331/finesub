<div align="center">

<img src="docs/manual/assets/hero-banner.svg" alt="FineSub — 把长音频与直播录像转成时间轴对齐的中文字幕" width="100%" />

<p>
  <a href="https://pypi.org/project/finesub/"><img src="https://img.shields.io/pypi/v/finesub?color=38bdf8&label=PyPI&style=flat-square" alt="PyPI Version" /></a>
  <a href="https://github.com/caca2331/finesub/releases"><img src="https://img.shields.io/github/v/release/caca2331/finesub?color=818cf8&label=Release&style=flat-square" alt="Latest Release" /></a>
  <a href="https://github.com/caca2331/finesub/stargazers"><img src="https://img.shields.io/github/stars/caca2331/finesub?color=f59e0b&label=Stars&style=flat-square" alt="GitHub Stars" /></a>
  <img src="https://img.shields.io/badge/Python-3.12%2B-34d399?style=flat-square" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-64748b?style=flat-square" alt="Platform" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-blue?style=flat-square" alt="License GPLv3" /></a>
</p>

<p>
  <strong>把直播录像、切片、播客与访谈，在自己电脑上转成时间轴对齐的中文字幕。</strong>
</p>

<p>
  <a href="docs/manual/quickstart/index.md"><strong>快速上手</strong></a> ·
  <a href="docs/manual/index.md">完整功能手册</a> ·
  <a href="examples/README.md">实战示例与对比</a> ·
  <a href="CHANGELOG.md">更新日志</a> ·
  <a href="https://github.com/caca2331/finesub/discussions">社区讨论</a>
</p>

</div>

<details>
<summary><strong>English Summary</strong></summary>

**FineSub** is a local CLI tool that turns long audio and video (livestreams, clips, podcasts, interviews) into time-aligned Chinese subtitles.

- **Clean speech recognition**: strips background music and sound effects first, filters out common silent-segment hallucinations, and breaks speech into natural subtitle lines. You can run Whisper or MOSS locally, or switch to cloud transcription services (MAI-Transcribe-2.5, Qwen-Audio 3.1, ElevenLabs Scribe, MOSS Pro, Gemini Transcribe 1).
- **Optional AI correction & translation**: lets an LLM listen to the audio (or inspect video frames) to fix misheard names and slang and translate into Chinese, using either the Gemini API or local AI CLI subscriptions (Antigravity, Codex, Claude Code, etc.), backed by a local knowledge base for recurring names and translation style.
- **Multi-speaker & watch-along support**: optional speaker separation (default route is commercially usable) and side-track support for background anime/movie subtitles and live chat.

Install on Windows x64 with `uv tool install finesub`; Linux and macOS install from source. Full documentation is in Chinese.

</details>

---

## 为什么用 FineSub

普通的语音转文字工具在处理长视频、带 BGM 的游戏直播或多人对谈时，常出现纯音乐里编台词、句子切得太碎、听错人名和生硬机翻。FineSub 把人声分离、语音识别、清理断句和 AI 纠错翻译串成了一条本地命令行流程：

- **时间轴对齐与幻觉过滤**：先剥离 BGM 与音效，再做语音识别与第二模型二次核对，滤掉纯音乐或静音段里常编出的假台词，同时合并碎片短句、按自然停顿切分超长句。
- **可选用 LLM 听音频纠错翻译**：大模型可直接结合音频（按需也可看画面）修正近音误听与专有名词，译成口语化中文，并附带逐行置信度表（`-annotated.csv`），方便优先抽查模型自评把握较低的行。
- **可积累的本地知识库**：加 `--knowledge update` 或把人工精修稿回喂，符合写入条件的专名、口头禅与翻译约定可入库，后续任务命中该条目时可供模型参考。
- **本地与云端自由搭配**：本地识别不按时长收费，可直接产出原文字幕；中文纠错翻译可配 Gemini API（含每日免费额度）或调用本机已登录的 Antigravity / Codex / Claude Code 等订阅工具；转写阶段也可按需切换本地 MOSS、微软 MAI2、阿里云 Qwen-Audio、ElevenLabs Scribe 等后端。

## 效果一眼看懂

以下图示与表格为脱敏后的效果示意（完整样板见 [实战示例](examples/README.md)）：

![原生 Whisper 与 FineSub 效果对比示意](docs/manual/assets/before-after-timeline.svg)

| 原始语音识别（raw ASR） | FineSub 多模态纠错翻译后 | 改了什么 |
| --- | --- | --- |
| `ほんまに?新書に変わってる。あ、ほんとだ。` | 真的吗？换成新衣服了。啊，真的耶。 | 结合听感把近音误听「新書」修正为「新衣装」 |
| `ネジがやっぱ分かりやすいな` | 发条果然很明显呢。 | 结合上下文与游戏术语译出 |
| `ごめんごめん 怖どらないで` | 抱歉抱歉，别害怕。 | 结合听感修正口语吞音误听并口语化翻译 |

> 想看完整的前后对比、置信度筛选和陪看旁轨演示？直接打开 [实战示例](examples/README.md) 或浏览器打开 [交互式效果对比页](examples/showcase/index.html)。

## 工作流程

![FineSub 字幕生成管线总览](docs/manual/assets/pipeline-overview.svg)

## 3 步快速开始

> 这里是精简版命令；首次上手请以 [快速上手](docs/manual/quickstart/index.md) 为准（含完整避坑说明）。Linux / macOS 与 AMD / Intel 显卡请看 [从源码安装](docs/manual/guide/source-install.md)。

### 1. 安装（Windows x64）

```powershell
# 没有 uv 先跑：winget install astral-sh.uv，装完重开一个新终端
uv tool install finesub
finesub doctor
```

首次运行任务时会自动在 `%LOCALAPPDATA%\FineSub` 下载隔离的 Python 运行环境、FFmpeg 与识别模型（建议预留至少 20 GB 空间），无需手动安装 Python 或 CUDA。`finesub doctor` 怎么看详见 [安装 FineSub](docs/manual/quickstart/install.md)。

### 2. 配一把免费 AI Key（或用本机订阅）

中国大陆用户需先开启可访问 Google 的代理，并在 `%LOCALAPPDATA%\FineSub\user-data\config.toml`（没有就新建）写好 `[api]` 下的 HTTP 代理端口（例如 `proxy = "http://127.0.0.1:7890"`）。

在 [Google AI Studio](https://aistudio.google.com/apikey) 申请免费 Key，写进 `%LOCALAPPDATA%\FineSub\user-data\.env`（目录或文件不存在就新建）：

```text
GEMINI_FREE={"main":"AIza你的密钥"}
```

保存后在 PowerShell 运行 `finesub keys`，能看到打码后的 `GEMINI_FREE` 即表示文件配置正确。详细步骤、代理写法见 [接入 AI 纠错翻译](docs/manual/quickstart/setup-ai.md)；改用本机已登录的 AI 订阅见 [用本机 AI 订阅跑](docs/manual/guide/agent.md)。

### 3. 跑出第一份中文字幕

在 PowerShell 里先 `cd` 到视频所在文件夹（或把视频文件拖进窗口得到完整路径），拿一段 3–5 分钟的短视频试跑：

```powershell
finesub 试跑.mp4 --language ja --extra-info "主播某某，游戏实况切片" --stage final-srt
```

> 也支持直接传 B 站 / YouTube 链接（同样带上 `--language`，例如 `finesub "https://www.bilibili.com/video/BVxxxx" --language ja --stage final-srt --name "试跑切片"`，详见 [参数调优参考](docs/manual/guide/tuning.md#输入下载与运行环境)）。

跑完后终端会打印任务目录，里面的 **`<输入名>.srt`** 就是成品中文字幕。如果中途断网或免费额度用尽，**原样再跑同一条命令**就会接着上次的进度继续。完整试跑与播放器加载说明见 [跑出第一份中文字幕](docs/manual/quickstart/first-subtitle.md)。

## 完整功能一览

跑通第一份字幕后，按你的场景在 [完整功能手册](docs/manual/index.md) 里按需查阅：

| 功能 | 一句话说明 | 手册入口 |
| --- | --- | --- |
| **产物与抽查** | 用 `-annotated.csv` 优先抽查低置信行、精修回喂、单步重跑 | [运行产物与阶段控制](docs/manual/guide/outputs.md) |
| **多引擎转写** | 自由切换本机 Whisper、本地 MOSS、MAI2、Qwen-Audio、Scribe、MOSS Pro、Gemini Transcribe 1 | [转写后端选择](docs/manual/guide/asr-backends.md) |
| **说话人分离** | 多人对谈自动分轨防跨人合并，支持按人导出原文（默认 `nemotron3` 路线组件均可商用） | [说话人分离](docs/manual/guide/diarization.md) |
| **中文只纠错** | 判定为中文的素材切为「只纠错、不翻译、统一简体」（一体转写须给 `--language zh`），输出忠实版与润色版 | [中文素材处理](docs/manual/guide/chinese.md) |
| **陪看与弹幕旁轨** | 喂入作品字幕与直播弹幕，辅助区分作品台词、参考弹幕理解梗 | [背景媒体与直播弹幕](docs/manual/guide/side-tracks.md) |
| **学习型知识库** | 沉淀主播专名、一键拉取游戏官方专名表、固定翻译风格、多人共享词库 | [知识库与翻译风格](docs/manual/guide/knowledge.md) |
| **批量流水线** | 一次传多文件或任务清单（`tasks.jsonl`），支持运行中加任务、插队与断点续批 | [批量处理](docs/manual/guide/batch.md) |
| **本机 AI 工具** | 支持调用本机 Antigravity / Codex / Claude Code / CodeBuddy（已有订阅或额度）、dsh（DeepSeek Key）及 OpenCode（免费模型）运行 LLM 层 | [用本机 AI 订阅跑](docs/manual/guide/agent.md) |
| **用外部 Agent 驱动** | 通过自然语言 Prompt 让 Claude Code / Codex / Antigravity / Cursor 替你配置、跑任务、抽查与排错 | [让 AI Agent 替你调用与维护](docs/manual/guide/use-with-agent.md) |
| **自定义模型** | 接入 DeepSeek、OpenRouter 或自建 OpenAI / Anthropic 兼容端点 | [接入自定义模型与端点](docs/manual/guide/custom-models.md) |

## 环境要求

| 阶段 | 要求 |
| --- | --- |
| **本地人声分离 + 语音识别** | 推荐 NVIDIA RTX 20 系及以上显卡（显存 ≥ 4 GB，推荐 ≥ 8 GB，驱动 ≥ 580）、内存 ≥ 8 GB；没有能用的显卡时开工前会停下：改用云端转写，或加 `--device cpu` 用 CPU 跑（约慢 10 倍） |
| **LLM 纠错翻译** | 无需显卡，内存 ≥ 4 GB；安装版自带 FFmpeg，源码安装需自行安装含 `libx264` 的 FFmpeg |

WSL2 + NVIDIA 为官方支持；原生 Linux、AMD / Intel 显卡与 macOS 为实验支持（走源码安装）。完整型号表、搬盘与卸载见 [硬件、磁盘与维护](docs/manual/guide/resources.md)。

## 相关项目与生态

- **[Nonoka Sub X](https://github.com/Ricori/nonoka-sub-x/)** —— 第三方图形字幕工作站，内置 FineSub 引擎，带多轨时间轴、波形、ASS 实时渲染与压制。
- **[Yanami Sub](https://github.com/tuzibuqiahuluobo/yanami-sub)** —— 基于 FineSub 的第三方 Windows 桌面字幕工作台，提供图形界面、批处理与知识库管理。
- **[audio-overlap-removal](https://github.com/caca2331/audio-overlap-removal)** —— 从混合录音里剔除已知参考音轨（如陪看动画原声），支持 `--subtitle` 的版本可同步输出对齐后的旁轨字幕。
- **[FlowOCR](https://github.com/caca2331/FlowOCR)** —— 识别视频画面中的硬字幕、名牌与对话框等文字，与 FineSub 的语音字幕互补。

## 反馈与开发

- 遇到报错先看 [故障排查速查表](docs/manual/guide/troubleshooting.md)，或跑一次 `finesub doctor`。
- 需要反馈问题或提建议，欢迎提交 [GitHub Issue](https://github.com/caca2331/finesub/issues)（附上 `finesub doctor` 输出与日志，**上传任务目录前请注意隐去个人路径与敏感音频**）。
- FineSub 默认收集匿名用量数据（模型、开关、耗时、token 用量与错误类别，不含字幕、文件名、路径、网址与 Key）来改进项目；`finesub telemetry off` 关掉，收什么、怎么看见 [匿名用量数据](docs/manual/guide/telemetry.md)。
- 想参与开发或查阅底层架构，请看 [开发者说明](README_DEV.md) 与 [docs/README.md](docs/README.md)。

## 致谢

- 感谢 B 站 UP 主 [因果交流電灯-](https://space.bilibili.com/389007) 对本项目的推广。
- 感谢 B 站 UP 主 [希娜小姐应援会](https://space.bilibili.com/2096478794) 的字幕组精修字幕，为本项目的评测与调优提供了宝贵的参照。

## Star History

<a href="https://www.star-history.com/#caca2331/finesub&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=caca2331/finesub&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=caca2331/finesub&type=Date" />
    <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=caca2331/finesub&type=Date" width="100%" />
  </picture>
</a>

---

## 开源许可

- 代码基于 [GPL-3.0-or-later](LICENSE) 开源（自 0.5.0 起；0.4.x 及更早版本仍适用 MIT 许可）。
- `src/finesub/llm/prompt_templates/` 下的提示词模板采用 [CC BY-SA 4.0](src/finesub/llm/prompt_templates/LICENSE.md) 许可。
