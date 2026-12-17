# 批量处理与推荐配置样板

手里攒了一周的直播切片、或者同时要处理日语实况和中文播客时，写一份 `tasks.jsonl` 丢给 FineSub 挂机跑是最省心的。

## 1. 看看 `tasks.jsonl` 怎么写

打开同目录的 [`tasks.jsonl`](tasks.jsonl)，每行一个任务，可以混排不同语言、不同转写后端和不同优先级：

- 第 1、2 行放在同一个 `"group": "stream-2026-12"` 里，约束两项在 LLM 阶段按提交顺序串行执行（若上集成功写入知识库且下集命中该条目，下集即可读到新内容）；
- 第 3 行是中文播客，指定 `"language": "zh"` 和 `"asr": "moss-local"`，自动走「只纠错不翻译、统一简体」；
- 第 4 行设了更高的 `"priority": 10`，在待调度队列中优先派发（不影响已在运行中的任务，也不保证最先完成）。

> **运行前请先替换路径与链接**：样板 `tasks.jsonl` 里填的是占位本机路径（`D:/media/...`）和占位 URL（`BVxxxxxxxxxx`），请先复制一份并替换成你自己的文件路径或真实链接再运行。

启动批量流水线：

```powershell
finesub --manifest examples/walkthrough-batch/tasks.jsonl --stage final-srt
```

如果中途电脑关机或免费额度用尽，第二天直接跑一条：

```powershell
finesub --resume-batch
```

## 2. 顺手参考推荐配置 `config.recommended.toml`

同目录附带了一份带注释的常用配置样板 [`config.recommended.toml`](config.recommended.toml)，涵盖：
- 国内网络 HTTP 代理设置
- 免费 Gemini API 与 Antigravity（agy）订阅混用
- 字幕长度与停留时间微调

复制为你本机的 `%LOCALAPPDATA%\FineSub\user-data\config.toml` 后按需删改即可。完整批量控制技巧见 [批量处理手册](../../docs/manual/guide/batch.md)。
