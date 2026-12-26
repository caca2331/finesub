# 上手总览

FineSub 是一个本地命令行工具，用于**把长视频或音频转成时间轴对齐的中文字幕**。

第一次使用按下面三步跑通第一份字幕即可（首次运行会自动下载运行环境与识别模型，建议预留至少 20 GB 磁盘空间）：

1. **[安装 FineSub](install.md)** —— 安装 Windows 命令行版并用 `finesub doctor` 确认状态。
2. **[接入 AI 纠错翻译](setup-ai.md)** —— 配置网络代理（如在大陆）与免费 Gemini API Key。
3. **[跑出第一份中文字幕](first-subtitle.md)** —— 拿一段 3–5 分钟短片试跑，拿到成品 `.srt` 字幕。

## 电脑要求

| 环节 | 最低要求 | 推荐配置 |
| --- | --- | --- |
| 本地人声分离 + 语音识别 | 无独显时改用云端转写，或加 `--device cpu` 用 CPU 跑（约慢 10 倍）；GPU 加速需 NVIDIA RTX 20 系及以上、显存 ≥ 4 GB、驱动 ≥ 580、内存 ≥ 8 GB | NVIDIA RTX 20 系及以上显卡，显存 ≥ 8 GB，驱动 ≥ 580，内存 ≥ 8 GB |
| AI 纠错与翻译 | 无需显卡，内存 ≥ 4 GB，能访问对应 AI 服务 | 配好免费 Gemini Key（或本机 AI 订阅） |

不确定自己显卡型号、显存或驱动版本？打开 PowerShell 运行 `nvidia-smi` 即可查看（顶部显示 `Driver Version`，下方显示显卡名与显存大小）。

> 其他情况：没有独立显卡想改用云端转写，见 [转写后端选择](../guide/asr-backends.md)；Linux、macOS 或 AMD / Intel 显卡用户，请走 [从源码安装](../guide/source-install.md)；不想记命令或手写配置、想直接让 Claude Code / Codex / Antigravity 替你操作，见 [让 AI Agent 替你调用与维护 FineSub](../guide/use-with-agent.md)。

准备好了就开始第一步：[安装 FineSub →](install.md)
