# 让 AI Agent 替你调用与维护 FineSub

如果你手头有 **Claude Code**、**Codex**、**Antigravity**、**Cursor** 等能执行终端命令和读写文件的编码 Agent，完全不用自己背命令行参数、手写 `config.toml` / `tasks.jsonl`，或者翻目录删中间文件——直接用自然语言发 Prompt，让 Agent 替你调用和维护 FineSub。

> **先分清两件事**：
> - **[用本机 AI 订阅跑](agent.md)**：FineSub **内部**调用你电脑上的 agy / Codex / Claude Code 来做字幕纠错和翻译（替代 API Key）。
> - **本页（通过 Prompt 驱动 Agent 操作 FineSub）**：**你**用自然语言指挥外部编码 Agent，让它替你执行 `finesub` 命令、写配置、组批量清单、抽查 `-annotated.csv`、局部重跑和排错。

## 安装版与源码版怎么配合 Agent

- **安装版用户（用 `uv tool install finesub` 安装，本机没有源码仓库）**：
  在你的视频文件夹里打开编码 Agent 即可，它可以直接运行 `finesub`、`finesub doctor` 和 `finesub --help`。涉及进阶参数、重跑清理表或 `config.toml` / `model_catalog.toml` 写法时，把 FineSub 的**精确参考入口页**地址贴进 Prompt，让它先读再动手：
  - 在线文档站：`https://caca2331.github.io/finesub/reference/`
  - GitHub 源码页：`https://github.com/caca2331/finesub/blob/main/docs/manual/reference/index.md`
- **源码仓库用户（已 clone 仓库）**：
  在仓库根目录打开 Agent，它可以直接读取本地的 [精确参考总入口](../reference/index.md) 和 [`agent-tasks/`](../../../agent-tasks/README.md)，并用 `python -m finesub.pipeline` 等模块入口操作（源码仓库没有 `finesub` 命令，PATH 上的 `finesub` 属于安装版）。注意**不要在同一个任务上混用安装版 `finesub` 和源码入口**（两者读写的数据目录不同）。

## 写好 Prompt 的四条要点与三条安全护栏

### 四条要点

1. **说清交付目标**：要原文字幕（`raw-srt`）还是中文字幕（`final-srt`）、视频语言（如 `--language ja` / `zh`），以及主播名或作品背景（供 `--extra-info` 使用）。
2. **写明后端与预算偏好**：想只用免费 Gemini Key、本机订阅（如 `agy-hybrid`），还是指定转写后端（如云端 `mai2` / `qwen`，或本机 `moss-local`）。
3. **涉及写配置或花付费额度，先出计划再跑**：让 Agent 先跑 `finesub doctor` / `finesub keys`，或先生成 `config.toml` / `tasks.jsonl` 与拟执行命令给你过目，你确认后再执行。
4. **复杂规则直接指给它读参考页**：不要让 Agent 凭记忆猜选项名或删除清单，直接加一句「先读 FineSub 参考入口 `docs/manual/reference/index.md`（或在线地址）按需查对应参考页再操作」。

### 三条安全护栏

- **不要把明文 API Key 直接贴进 Agent 对话**：让它生成带占位符的 `.env` 模板并告诉路径，你自己粘贴保存后，安装版再让它跑 `finesub keys` 验证（默认打码输出；源码运行无此命令，跑一次任务确认即可）。
- **防止静默花付费额度**：在 Prompt 里明说「涉及任何云端 `--asr` 或非免费 LLM / 搜索前先向我确认」。
- **保护两类不可逆文件**：在 Prompt 里叮嘱不要删除 `<名字>-cloud/`（已付费云端转写缓存），也不要覆盖你手改过的精修字幕副本。

## 可直接抄改的 Prompt 示例

> 安装版用户在没有本地仓库时，把下面示例里所有 `docs/manual/...` 路径换成对应的在线文档链接即可；源码仓库用户把示例里的 `finesub` 换成对应的 `python -m` 入口（对照见 [精确参考总入口](../reference/index.md)）。

### 1. 首次环境排查、配代理与 5 分钟试跑

```text
帮我检查本机 FineSub 环境并跑通第一份中文字幕试跑：
1. 先运行 `finesub doctor` 和 `finesub keys`（源码运行跳过此步），告诉我缺什么以及当前配置目录在哪。
2. 如果需要，在 user-data 目录下按 UTF-8 无 BOM 帮我建 `config.toml` 配好 HTTP 代理 `http://127.0.0.1:7890`，并建好 `.env` 模板（留占位符，我填完 Gemini 免费 Key 后再通知你）。
3. 用 ffmpeg 从 `D:\Videos\直播录像.mp4` 无损截取前 5 分钟成 `试跑.mp4`，然后给我一条 `--language ja --stage final-srt` 的试跑命令，我确认后再执行。
```

### 2. 单视频定制：日语陪看 + 旁轨字幕与弹幕

```text
先读 FineSub 精确参考 `docs/manual/reference/index.md` 里的旁轨与转写参考，再帮我处理陪看录像：
- 录像：`D:\Videos\ep01.mp4`（日语直播，主播星野灯陪看动画《某某》第 1 集）
- 动画原文字幕：`D:\Videos\anime.ja.srt`（官方日文字幕、原话、人名准确），动画第 0 秒对应录像第 125 秒，录音里听得到原声
- 弹幕文件：`D:\Videos\stream.live_chat.json`，切片从回放第 10 分钟开始
请先用 `finesub side-tracks add` 组好 `ep01-tracks.json`，把完整命令列给我确认后，再用 `--llm-difficulty quality --chat-condense llm --stage final-srt` 运行。
```

### 3. 批量处理：扫目录生成 `tasks.jsonl` 并续批

```text
先读 `docs/manual/reference/rerun-and-batch.md` 里的批量清单契约。
扫描 `D:\Videos\十月切片\` 下所有 `.mp4` 文件，生成 UTF-8 无 BOM 的 `tasks.jsonl`：
- 路径统一用正斜杠，给每项设不冲突的 `name`
- 文件名带「中文」的设 `"language": "zh"` 和 `"asr": "moss-local"`，其余设 `"language": "ja"`
- 同场直播的分段（前缀相同）放进同一个 `group`
先展示生成的 `tasks.jsonl` 给我确认，再执行 `finesub --manifest tasks.jsonl --stage final-srt`。如果中途有失败项，跑完汇总失败原因并告诉我能否用 `--resume-batch` 续跑。
```

### 4. 配置模型路由 / 接入自定义端点或本机订阅

```text
先读 `docs/manual/reference/routing-and-custom-models.md`（以及涉及本机订阅时读 `agent-and-runtime.md`）。
帮我把 FineSub 改成：
- 优先使用免费 Gemini Key，免费额度用完自动切本机 Antigravity（agy）订阅；
- 或者帮我在 `model_catalog.toml` 与 `config.toml` 里接入 DeepSeek（`https://api.deepseek.com`，`deepseek-reasoner`，纯文本 `media = "text"`），在 `.env` 里预留 `FINESUB_KEY_DEEPSEEK` 占位符。
改前先备份现有 `config.toml`，改完列出 diff 并说明怎么验证。
```

### 5. 局部重跑、抽查 `-annotated.csv` 与整理主播笔记入库

```text
帮我做三件事（操作前先按 `docs/manual/reference/index.md` 查对应参考页）：
1. 上次 `D:\Videos\ep01.mp4` 出的字幕偏长，我想改用 `--split-length-scale 0.8` 重跑识别和翻译。请按完整重跑清理表只删需要重算的产物，**保留 `-vocal.ogg` 和任何 `-cloud/` 目录**，列出待删文件让我确认后再删并重跑。
2. 跑完后读取任务目录里的 `-annotated.csv`（`|` 分隔，UTF-8），筛选出所有 `conf` 为 `low` 或 `median`、以及 `spk` 带 `?` 或 `<` 的行，按时间顺序列成核对清单给我。
3. 把我整理的 `D:\Notes\星野灯资料.txt` 按 `knowledge ingest` 三步安全流蒸馏进已有主播条目「星野あかり」，先跑到 `--execute` 把提案念给我看，我点头后再加 `--apply`。
```

### 6. 故障排查

```text
我跑 FineSub 报错了（报错信息见下方）。请先运行 `finesub doctor`（源码运行跳过此步），再查看最新一份运行日志（安装版在 `%LOCALAPPDATA%\FineSub\user-data\logs\`，源码运行在仓库根 `logs/`），对照 `docs/manual/guide/troubleshooting.md` 和 `docs/manual/reference/` 定位根因，给我最小修复步骤；不要自动删我的成品字幕或 `-cloud/` 目录。
```

## 源码仓库专属任务（`agent-tasks/`）

如果你已经 clone 了 FineSub 源码仓库，仓库里还自带两个带专用 Python 脚本的任务包，在仓库目录里用自然语言交代即可触发（它们**只适用于源码仓库**，安装版用户报障请按 [故障排查速查表「提交 Issue 请带齐这些信息」](troubleshooting.md#还是没解决提交-issue-请带齐这些信息) 手动准备日志与产物；任务包不会自动注入上下文——如果 Agent 没读 `AGENTS.md`，直接对它说「先读 `agent-tasks/<目录>/SKILL.md` 再按里面执行」）：

1. **审查一次运行结果（只读诊断，`agent-tasks/run-audit/`）**：
   > 你可以直接说：「审一下这次 run」「帮我诊断一下 `out/demo/` 跑得怎么样」

   Agent 会运行只读摘要脚本检查字幕产物、LLM 问答记录和知识库提案，找出成类问题、异常重试或校验失败的原因，输出带证据的诊断报告，不会改写任何文件。

2. **给问题任务打反馈包（`agent-tasks/feedback-pack/`）**：
   > 你可以直接说：「这次字幕结果不对，帮我打个反馈包」「我想贡献一下我精修好的字幕」

   Agent 会自动把相关任务的字幕、参数、LLM 问答记录和日志打成一个 zip 放到桌面上（**绝不自动上传或发 Issue**），具体收录清单以包内 `MANIFEST.txt` 为准：
   - **报障反馈包（`debug`）**：含人声音频、声纹特征、说话人标签与裁判理由、字幕全文、LLM 每次问答完整记录（**含引用的知识库条目原文**）、失败的本地 Agent 对话现场，以及含用户名的本地绝对路径。包内**不含** `.env` 与密钥文件，但 `config-excerpt.toml` 只按字段名尽力脱敏，**发往公开 Issue 前务必先看一眼 `MANIFEST.txt` 和 `config-excerpt.toml`**。
   - **只贡献精修字幕（`corpus`）**：不含音频和声纹，仅收集你人工精修过的字幕对照。已打包过的任务会记入台账防重复；若精修字幕有改进，可再次打包作为新贡献。

> 任务包清单与约定见 [`agent-tasks/README.md`](../../../agent-tasks/README.md)。
