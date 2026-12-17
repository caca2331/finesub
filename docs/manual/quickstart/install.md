# 1. 安装 FineSub

## Windows 用户（推荐）

FineSub 在 Windows x64 上通过 `uv`（Python 包管理工具）安装命令行入口；第一次运行任务（或运行 `finesub setup`）时，会自动在 `%LOCALAPPDATA%\FineSub` 下载隔离的 Python 运行环境、FFmpeg 与识别模型（建议预留至少 20 GB 磁盘空间），不需要你自己安装 Python 或 CUDA。

1. 如果电脑上还没有 `uv`，打开 PowerShell 运行：

```powershell
winget install astral-sh.uv
```

装完后**关掉当前窗口，重新打开一个新的 PowerShell**，让系统识别 `uv` 命令。

2. 在新的 PowerShell 里安装 FineSub：

```powershell
uv tool install finesub
```

> 首次运行任务时会询问一次模型与任务目录放在哪，直接回车默认放 C 盘；如果 C 盘空间紧张，或你的 Windows 用户名含中文，请先看 [首次安装选盘](../guide/resources.md#首次安装选盘与避开中文用户名路径)。

## 验证安装

运行一次状态检查：

```powershell
finesub doctor
```

刚装完、还没跑过任务时，正常会打印各目录路径与组件状态，类似下面这样：

```text
home         C:\Users\<用户名>\AppData\Local\FineSub
user-data    C:\Users\<用户名>\AppData\Local\FineSub\user-data
data         C:\Users\<用户名>\AppData\Local\FineSub
...
runtime      missing
uv           C:\Users\<用户名>\.local\bin\uv.exe
integrity    not checked (runtime not ready, a development environment, or no readable lock)
activity     idle
download     ...
env-keys     none
ffmpeg       missing
git          missing (optional: no longer used (knowledge base is SQLite))
yt-dlp       missing (installed on demand: URL input)
...
Run `finesub setup` to provision what is missing.
```

- **正常现象**：刚装完时 `runtime`、`ffmpeg` 显示 `missing`，末尾提示 `Run finesub setup to provision what is missing.` 都是正常的——它们会在你第一次跑字幕时自动下载（想现在提前下好也可直接跑一次 `finesub setup`）。`git`、`yt-dlp`、`tokcount`、`kb-phonetic` 标着 `optional` 或 `installed on demand`，显示 `missing` 或 `absent` 不影响本地文件跑字幕。
- **需要处理的情况**：
  - 提示「无法将 `finesub` 识别为 cmdlet」：重开一个 PowerShell，或运行 `uv tool update-shell` 后再重开窗口。
  - `uv` 一行显示 `missing (...)`：系统找不到 `uv`，请确认已按上一步装好并重开终端。
  - 出现 `paths` 行提示路径含非 ASCII / 中文字符：请先按 [首次安装选盘](../guide/resources.md#首次安装选盘与避开中文用户名路径) 把 `FINESUB_HOME` 设到纯英文路径再继续。
  - 跑过 `finesub setup` 或首跑之后，如果 `runtime` 仍显示 `missing (...)` 或 `integrity` 提示 `与锁不一致`，运行 `finesub setup --repair` 修复。

> 其他情况：Linux / macOS 或 AMD / Intel 显卡请走 [从源码安装](../guide/source-install.md)；日后升级、搬盘与彻底卸载见 [硬件、磁盘与维护](../guide/resources.md)。

下一步：[接入 AI 纠错翻译 →](setup-ai.md)
