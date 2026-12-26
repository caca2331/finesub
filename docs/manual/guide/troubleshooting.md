# 故障排查速查表

遇到问题先跑两条通用诊断命令：
- **`finesub doctor`** —— 检查运行环境、路径、密钥状态和文件完整性（怀疑装坏了直接跑 `finesub setup --repair`）。
- **`--log-level verbose`** —— 打印各阶段详细耗时与恢复细节；完整日志始终保存在 `user-data\logs\` 下。

下面按你看到的现象直接找解决办法：

## 安装、下载与启动

| 现象 | 怎么办 |
| --- | --- |
| 报缺少 CTranslate2，或版本只显示 `4.8.1`（无 `+finesub`） | 安装版跑 `finesub setup --repair`；源码安装见 [安装补丁版 CTranslate2](source-install.md#安装补丁版-ctranslate2) |
| 源码安装后显卡没启用，`torch.__version__` 不带 `+cu130` 等后缀 | 装成了 CPU 版 torch，按 [从源码安装](source-install.md) 从对应索引重装 torch 三件套 |
| 传 URL 报找不到 `yt-dlp` 或下载报 403 / 412 | 安装版会自动换上最新的 yt-dlp（每天最多查一次），隔天再试；源码安装跑 `uv pip install -U yt-dlp`。仍被限流就先手动把视频下到本地再喂文件（把标题写进 `--extra-info`） |
| 下载模型或运行环境很慢 / 卡住 | 检查网络代理，或按 [下载镜像与手动覆盖](../reference/agent-and-runtime.md#下载镜像与手动覆盖) 调整镜像 |
| 报模型文件找不到，但文件明明在（路径含中文） | **只搬大文件目录不够**，运行环境仍在中文路径下；按 [首次安装选盘](resources.md#首次安装选盘与避开中文用户名路径) 把 `FINESUB_HOME` 设到纯英文路径（如 `D:\FineSub`）并重装运行环境 |
| 提示运行环境「与锁不一致」/ 反复重建 / 手装包消失 | 重建会移除直接装进 `runtime` 的包，文件反复消失多半被杀毒软件隔离；见 [运行环境核对、重建与新版本提醒](../reference/agent-and-runtime.md#运行环境核对重建与新版本提醒) |

## 显卡与显存

| 现象 | 怎么办 |
| --- | --- |
| 开工前停下，提示 `need a GPU, but it cannot be used`；或提示检测到显卡但无法使用 | N 卡确认驱动 **≥ 580**；AMD / Intel 走 [从源码安装](source-install.md)；也检查是否被 `CUDA_VISIBLE_DEVICES` / `ZE_AFFINITY_MASK` 藏了卡；GTX 10 系及更早的老卡用不了：换[云端转写](asr-backends.md)，或加 `--device cpu` 用 CPU 跑（约慢 10 倍） |
| 提示 `unverified-accelerator`（实验支持组合） | 仅提示该阶段跑在未验收的平台/显卡上，不改变行为；结果异常时加 `--device cpu` 对照，见 [平台与显卡支持](resources.md#平台与显卡支持) |
| 提示空闲显存不足 / 运行中 CUDA OOM 中止 | 关掉占显存的程序、手动用 `--gpu-tier entry` 降一档，或加 `--device cpu`，见 [显卡档位](resources.md#显卡档位--gpu-tier) |
| AMD 双卡机误用核显（提示 `amd-device-choice`） | 按提示设环境变量 `HIP_VISIBLE_DEVICES=<独显编号>` 后重跑 |
| RTX 30 / 40 系报 `FlashAttention is built for ... only` | 设 `FINESUB_CT2_FLASH_ATTENTION=off`，按 [完整重跑清理表](../reference/rerun-and-batch.md#完整重跑清理表) 删掉识别及下游产物重跑（先另存手改字幕），见 [补丁版 CTranslate2](source-install.md#安装补丁版-ctranslate2) |

## 字幕与识别效果

| 现象 | 怎么办 |
| --- | --- |
| **跑完只有原文字幕 `-raw.srt`，没有中文** | 默认停在 `raw-srt`。原命令加上 `--stage final-srt` 再跑一次即可接着翻译，不重跑识别 |
| **字幕文件全空** | 多为 CTranslate2 异常：安装版跑 `finesub setup --repair`，源码版重装补丁 wheel |
| 字幕太长或太碎 | 调整 `--split-length-scale`（如 `0.8` 变短），见 [参数调优](tuning.md#调整字幕长短) |
| 专有名词、人名反复听错 | 在 `--extra-info` 写清背景、拉取[游戏专名表](knowledge.md#游戏专名列表)或收录进[知识库](knowledge.md) |
| 语言判错（整段被当成另一种语言） | 显式传 `--language`；混语素材尝试 `--lang-redecode on`，见 [命令行选项全表](../reference/cli-options.md#识别侧常用选项) |
| **云端转写报 `kept answering in a script that is not …`** | 某一段被写成了别的语言。原命令再跑一次会重试那一段；报错引的文字若就是原话，加 `--accept-flawed` 照收；不是就加 `--asr-fallback gemini-transcribe` 换一家补那一段，见 [重试用尽之后](../reference/rerun-and-batch.md#重试用尽之后) |
| 幻觉、复读没被清掉 | 检查稳定化档位 `--asr-stabilize-profile` 或云端补漏转 `--asr-repair`，见 [命令行选项全表](../reference/cli-options.md#识别侧常用选项) |
| **改了参数重跑，结果一模一样** | FineSub 按产物是否存在跳过已完成阶段，必须先删掉对应阶段和下游产物，见 [完整重跑清理表](../reference/rerun-and-batch.md#完整重跑清理表) |
| 想快速核对模型改了什么、哪些行没把握 | 打开 `-annotated.csv` 筛选 `conf` 为 `median` / `low` 的行，见 [核对指南](outputs.md#用--annotatedcsv-抽查低置信行) |

## AI 纠错、额度与本机订阅

| 现象 | 怎么办 |
| --- | --- |
| 提示没有可用的 API Key | 检查 `.env` 路径与文件名（别存成 `.env.txt`），跑 `finesub keys` 核对，见 [环境变量与 API Key](env.md) |
| 启动时打了几条路由告警 | 检查模型组候选过滤、Key 与代理状态，见 [一次调用是怎么选出模型的](../reference/routing-and-custom-models.md#一次调用是怎么选出模型的) |
| 连不上 Google / 429 额度耗尽 | 大陆网络在 `config.toml` 配 `[api] proxy`；免费额度用尽可等次日续跑、换 `--llm-difficulty efficiency`、或改用 [本机 AI 订阅](agent.md) |
| 报「联网搜索有 … 条没搜成」后停下 | 网络恢复或额度重置后原命令再跑；不想等就加 `--accept-flawed` 继续，见 [有搜索没搜成时](env.md#有搜索没搜成时) |
| 充值/换号后 Key 仍被跳过 | 跑 `finesub quota` 查看冷却项，用 `finesub quota thaw --all` 提前解冻 |
| 某窗口反复失败导致任务停止 | 重试与对半拆窗（最多拆一次）都用尽后才会停止；可换更强模型或调大 `--llm-output-scale` 切小窗口，见 [命令行选项全表](../reference/cli-options.md#llm-侧常用选项)；不想为这一窗停下，加 `--accept-flawed` 重跑，见 [重试用尽之后](../reference/rerun-and-batch.md#重试用尽之后) |
| 本机 Agent 无法启动、报 hook 错误或残留现场文件 | 跑 `finesub agent-ping` 探测、`finesub agent-clean` 清理现场，详见 [各工具补充边界、探测与现场清理](../reference/agent-and-runtime.md#各工具补充边界探测与现场清理) |

## 知识库、批量与配置

| 现象 | 怎么办 |
| --- | --- |
| 改了 `rendered/` 里的 Markdown 没立刻生效 | 改动会在**下一次跑纠错任务**时自动收割入库 |
| 跑完任务知识库没更新 | 默认 `--knowledge read` 只读不写，需要写入请加 `--knowledge update` |
| `--style` 提示找不到条目 | 需先创建风格条目，见 [风格条目](knowledge.md#风格条目--style记住一套翻译习惯) |
| `config.toml` 写了好像没生效 / 报 `has no setting named` | 确认文件不在 `.txt` 后缀、为 UTF-8 且放在正确目录；拼写错误照告警改，注意 `[llm.bindings]` 需写进某个预设下，见 [模型路由](model-routing.md) |
| 搬盘或从旧桌面端迁移后模型重下 / 提示数据目录不存在 | 手工挪走大文件后双击 `register-location.cmd` 补登记；旧桌面端迁移步骤见 [从 0.4.x 旧桌面端迁移](resources.md#从-04x-旧桌面端迁移) |
| 批量续跑 `--resume-batch` 被拒 | 超过 7 天需显式带批次 ID；**活批与异目录即使给 ID 也会被拒**，需等其结束或切回原目录，见 [失败、中断与 `--resume-batch` 精确规则](../reference/rerun-and-batch.md#失败中断与---resume-batch-精确规则) |

## 还是没解决？提交 Issue 请带齐这些信息

到 [GitHub Issues](https://github.com/caca2331/finesub/issues) 新开一条，附上下面四样能最快定位：

1. 你运行的完整命令（隐去私人路径）。
2. `finesub doctor` 的完整输出。
3. 报错或 `Warning:` 的完整原文。
4. 任务目录里的 `<名字>-metadata.json`（若涉及 LLM 阶段，一并附上 `.llm-artifacts/task-report.md` 与 `user-data\logs\` 下对应日志）。

> **隐私提醒**：如果打包整个任务目录发给开发者，注意包里包含人声音频与本机路径（不含 API Key），发往公开 Issue 前请先确认是否涉及隐私。
