# 硬件、磁盘与维护

这页讲清楚 FineSub 的显卡支持范围、文件存在哪、C 盘满了怎么搬盘、`config.toml` 怎么配，以及怎么清理和彻底卸载。

## 平台与显卡支持

| 平台 + 硬件 | 安装方式 | 支持等级 | 说明 |
| --- | --- | --- | --- |
| Windows x64 + NVIDIA | 安装版（`uv`）或源码 | **官方支持** | RTX 20 系及更新（GTX 1650/1660 等部分卡也支持），**驱动须 ≥ 580**（CUDA 13.0），无需另装 CUDA |
| Windows x64 + CPU | 安装版（`uv`）或源码 | **官方支持** | 无显卡或老卡建议用[云端转写后端](asr-backends.md)；本地分离与识别要加 `--device cpu` 才在 CPU 上跑，结果准确但约慢 10 倍 |
| WSL2 + NVIDIA | 源码安装 | **官方支持** | 复用宿主机 NVIDIA 驱动 |
| 原生 Linux + NVIDIA | 源码安装 | 实验支持 | 支持完整 GPU 链路，欢迎反馈实测结果 |
| Windows / Linux + AMD | 源码安装 | 实验支持 | 支持 RX 7000 / 9000 系与 **Strix 系列 APU**（Linux 另含 RX 6800 / 6900）；ROCm 沿用 `--device cuda` |
| Windows + Intel Arc | 源码安装 | 实验支持 | 支持 **Arc A / B 系独显与带 Arc 核显的 Core Ultra**（Iris Xe / UHD 等老核显不支持），用 `--device xpu`；仅人声分离等部分阶段上卡 |
| macOS（Apple Silicon）+ MLX | 源码安装 | 实验支持 | 本地识别默认走实验性 MLX 后端（显式 `--device cpu` 走补丁版 CTranslate2 CPU），`--asr moss-local` 与 `moss-diarization-aligner` 用 Mac 的 GPU（内存 ≥ 16 GB），不做人声分离；人声分离、说话人分离、强制对齐与 Qwen 校验也都用它（M5 Pro 上分离约 4 分钟每小时音频）；也可搭配[云端转写后端](asr-backends.md) |

> 没有显卡、驱动太旧，或显卡太老（GTX 10 系及更早）时，要跑人声分离或本地识别的任务会在开工前停下并说明原因，不会自动改用 CPU：换云端转写，或加 `--device cpu`。只有识别用不了显卡时（Intel 卡，或 CTranslate2 装错了版本）照跑，开工前提示识别在 CPU 上、约为音频时长的 1–2 倍。Mac 上没装 MLX 或系统用不了 Metal 时同样停下。AMD / Intel 多卡环境变量与双栈判定细节见 [搬盘、平台与显卡细节](../reference/agent-and-runtime.md#搬盘平台与显卡细节)。

### 显卡档位（`--gpu-tier`）

默认 `auto` 按**显卡总显存（四舍五入标称容量）减去预估系统预留**自动选档（实测空闲显存仅用于打印告警），一般不用手动调：

| 档位 | 需要空闲显存 | 内存 | 分离并发段数 | `auto` 对应显卡 |
| --- | ---: | ---: | ---: | --- |
| `cpu` | 不用显卡 | 8 GB | 1 | 无可用显卡（分离与本地识别会停下，写明 `--gpu-tier cpu` 或 `--device cpu` 才跑） |
| `entry` | 3 GB | 8 GB | 1 | < 8 GB 显存（基础 GPU 加速） |
| `standard` | 6.5 GB | 8 GB | 2 | 8–11 GB 显存（Intel 平台 `auto` 封顶此档；显式 `--gpu-tier` 不受此限） |
| `standard_large_vram` | 10 GB | 8 GB | 2 | 12–23 GB 显存（给大模型二次校验留足显存） |
| `high` | 10 GB | 8 GB | 3 | ≥ 24 GB 显存 |

> `--gpu-tier cpu` 与 `--device cuda`（或 `xpu`）互相矛盾会报错；显存略低于档位要求时只会告警、不会自动退回 CPU，真遇到 OOM 关掉其他占显存的程序或手动降一档即可。

## 数据存在哪，C 盘满了怎么搬盘

安装版把数据分成三块：

- **个人数据 `user-data`（十几 MB，永远在 `%LOCALAPPDATA%\FineSub\user-data\`）**：`.env`、`config.toml`、`model_catalog.toml`、`knowledge\`、`tasks.json`、`logs\`。**不随 `FINESUB_HOME` 或搬盘移动**，多个安装共用这一份；直接删掉整个 `%LOCALAPPDATA%\FineSub` 会把 API Key 和知识库一并删光。
- **运行环境 `runtime`（约 4 GB，永远在安装目录 `FINESUB_HOME` 下，默认 `%LOCALAPPDATA%\FineSub`）**：Python 3.12 与锁定的依赖。它与下载缓存同盘时共用存储，**不能单独搬**——拆到不同盘会多占约 4–5 GB。
- **大文件（`models` / `cache` / `tasks` / `agent-capsules`，约 12 GB+）**：默认也在安装目录下，可随时整块搬盘。

### 首次安装选盘（与避开中文用户名路径）

C 盘空间紧，或 **Windows 用户名含中文**（系统非 UTF-8 代码页下部分底层库可能读错路径，只搬大文件不够，运行环境也必须离开中文路径），请在**第一次安装前**把安装目录整体指到纯英文路径：

```powershell
# 1. 设用户环境变量，然后开一个新终端（之后一直保留，删掉会让程序回 C 盘重装 runtime）
[Environment]::SetEnvironmentVariable("FINESUB_HOME", "D:\FineSub", "User")
# 2. 在新终端照常安装即可
```

### 装好后搬盘、查看与撤回

```powershell
finesub relocate --show              # 查看当前各目录位置与占用大小
finesub relocate D:\FineSub          # 搬走 models / cache / tasks / agent-capsules（runtime 留原处）
finesub relocate --reset             # 搬回安装目录
```

- **已装好后也想把 `runtime` 迁离 C 盘**：先 `finesub relocate D:\FineSub` 搬大文件 → `finesub uninstall`（已迁走的大文件默认保留，只删 C 盘 `runtime`）→ 按上节把 `FINESUB_HOME` 设成同一个 `D:\FineSub` 并开新终端 → 下次运行自动在新盘重装 `runtime` 并复用旁边的大文件。
- **手工剪贴提醒**：**绝不要把整个 `%LOCALAPPDATA%\FineSub` 挪走**（会找不到 `user-data`）；如果只手工挪了大文件目录，双击新目录里的 `register-location.cmd` 补登记即可。

### 从 0.4.x 旧桌面端迁移

- **个人数据**：`user-data` 自动共用，不用导出（`.env` 同一 Windows 账户照常解密）。
- **模型与缓存**：**卸载旧桌面端之前**先跑 `finesub relocate D:\FineSub` 挪到干净目录，避免被桌面卸载器一并删掉；运行环境（约 4 GB）不复用，CLI 首次运行会自己重装。
- **提示「记录的数据目录已不存在」**：把旧目录里的 `models`、`cache`、`tasks` 挪进一个干净文件夹（不要包含旧应用和 runtime），再双击 `register-location.cmd` 或运行 `finesub relocate <该文件夹>`。

## 配置文件 `config.toml`

装好时默认没有 `config.toml`，按需在 `%LOCALAPPDATA%\FineSub\user-data\` 下新建即可（源码运行在仓库根，完整模板见 [`config.example.toml`](../../../config.example.toml)）。**只需写你想改的键**，未写的保持默认，**命令行显式选项始终优先于配置**；保存时确保精确文件名 `config.toml`（不要带 `.txt`）且为 UTF-8 编码，下次运行即生效。

| 配置节 | 管什么 | 详看哪一页 |
| --- | --- | --- |
| `[api]` | 远程 API 全局 HTTP 代理 | [模型路由与代理](model-routing.md) |
| `[asr]` | 默认转写后端、补段的替补、补漏转、强制对齐、唱歌检测、MOSS Pro 与 Gemini 转写的扣费开关 | [转写后端选择](asr-backends.md) / [命令行选项全表](../reference/cli-options.md) |
| `[llm]` | 预设、路由绑定、执行策略、本机 Agent 并发/超时、重试、风格、弹幕浓缩 | [模型路由](model-routing.md) / [本机 Agent 与运行环境参考](../reference/agent-and-runtime.md) |
| `[chunking]` | 覆盖准备任务分块与纠错窗口的字幕 token 上限（`0` 关闭） | [命令行选项全表](../reference/cli-options.md#分块上限覆盖与窗口失败边界) |
| `[providers]` / `[pools]` | 开关某家 API 服务、挑选和排序 Key 池 | [环境变量与 API Key](env.md) |
| `[segmentation]` / `[vad]` / `[separator]` / `[postprocess]` | 字幕长短、Silero 辅助、人声分离开关、停留时间与空条 | [参数调优](tuning.md) / [命令行选项全表](../reference/cli-options.md) |
| `[run]` | 重试用尽后是否带着问题继续（`accept_flawed`） | [重试用尽之后](../reference/rerun-and-batch.md#重试用尽之后) |
| `[share]` | 共享知识库远端地址与签名公钥 | [知识库](knowledge.md) / [自建共享库](share-server.md) |
| `[runtime]` | 安装版运行环境健康校验与自动修复 | [运行环境核对、重建与新版本提醒](../reference/agent-and-runtime.md#运行环境核对重建与新版本提醒) |
| `[cli]` | 开关新版本提醒（`update_check = false`） | [运行环境核对、重建与新版本提醒](../reference/agent-and-runtime.md#运行环境核对重建与新版本提醒) |
| `[telemetry]` | 开关匿名用量数据（`enabled = false`） | [匿名用量数据](telemetry.md) |

> `--language`、`--stage`、`--model` 在 `config.toml` 里没有键，只能放命令行或批量 manifest；`--knowledge`、`--llm-media`、`--llm-retrieval`、`--llm-difficulty`、`--llm-continuity` 可写进预设的 `defaults`，见 [模型路由](model-routing.md#核心开关一览)。

## 升级、清理与彻底卸载

- **一键安装或升级**（没有 uv 时也能一步装好）：
  ```powershell
  # 已有 uv 直接升级：
  uv tool upgrade finesub

  # 或用一键脚本安装/升级（升级前先看 CHANGELOG.md 开头的「升级前请注意」）：
  powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/caca2331/finesub/main/cli/install.ps1 | iex"
  ```
- **彻底卸载**：**一定要先跑 `finesub uninstall`，再跑 `uv tool uninstall finesub`**（卸完壳命令就没了）：

| 命令 / 开关 | 删除范围与保留规则 |
| --- | --- |
| `finesub uninstall`（默认） | 删 `runtime`；若大文件**未迁移且未共用**，一并删 `models` / `cache` / `agent-capsules`；**已迁移或共用的大文件默认保留**；始终保留成品字幕与 `user-data` |
| `--keep-big-data` | 即使未迁移也保留 `models` / `cache` / `agent-capsules` |
| `--purge-big-data` | 强制删除 `models` / `cache` / `agent-capsules`（含已迁移或共用的库） |
| `--purge-tasks` | 一并删除 `tasks` 里的成品字幕 |
| `--purge-user-data` | 一并删除 `user-data`（设置、API Key、知识库、日志，不可恢复） |

```powershell
# 只卸程序，保留成品字幕、API Key 和知识库
finesub uninstall
uv tool uninstall finesub

# 彻底清空：连成品字幕、个人数据与已迁移的大文件一起删
finesub uninstall --purge-tasks --purge-user-data --purge-big-data
uv tool uninstall finesub
```

- **下载缓存小贴士**：`cache\uv` 与 `runtime` 硬链接共用存储，**单独删缓存几乎不省空间**（要先删 `runtime` 再清缓存）；校验失败留下的 `<文件名>.part.bad` 可随时删除。

> 下载镜像环境变量（`FINESUB_DOWNLOAD_REGION` 等）、`[runtime]` 自动校验/修复、`[cli] update_check`、杀毒白名单、AMD/Intel 平台细节与源码数据目录隔离，见 [硬件平台细节、下载镜像与运行环境维护](../reference/agent-and-runtime.md#硬件平台细节下载镜像与运行环境维护)。更多开发向说明见 [README_DEV.md](../../../README_DEV.md)。
