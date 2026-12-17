# 批量处理

FineSub 没有单独的批量子命令——给 `finesub` 传多个输入，或者传一份任务清单（如 `tasks.jsonl`），就自动进入批量流水线模式。

```powershell
# 直接传多个文件
finesub ep01.mp4 ep02.mp4 ep03.mp4 --language ja --stage final-srt

# 用清单文件，逐项定制参数
finesub --manifest tasks.jsonl --stage final-srt
```

批量模式下，下载（×2）、本地语音识别（×1，独占显卡）、LLM 纠错（×2）三段流水线重叠推进，整批耗时远低于逐个串行跑；云端转写（`--asr` 非本地）另开 2 路并发。

> **小心同名文件**：批量运行的产物默认落在当前目录的 `out/<输入名>/`。如果不同批次里都有叫 `video.mp4` 的文件，务必在 manifest 里给每项起不同的 `"name"`，否则后一批会直接复用前一批的成品。

## 编写 `tasks.jsonl` 清单

每行一个完整的 JSON 对象（UTF-8 **无 BOM** 编码），`source` 必填。完整样板可参考 [`examples/walkthrough-batch/tasks.jsonl`](../../../examples/walkthrough-batch/tasks.jsonl)。

```json
{"source": "https://www.bilibili.com/video/BVxxxxxxxxxx", "name": "ep01-pv", "language": "ja"}
{"source": "D:/直播录像/第2回.mp4", "language": "ja", "extra_info": "主播四月一日，原神实况"}
{"source": "D:/播客/访谈.wav", "language": "zh", "asr": "moss-local", "priority": 5}
```

- **路径写法**：Windows 路径建议统一用正斜杠 `D:/目录/文件.mp4`（反斜杠必须双写 `\\`）。
- **逐项覆盖参数**：逐项管线选项都能写进行里，去掉 `--`、横杠改下划线（例如 `--llm-difficulty quality` → `"llm_difficulty": "quality"`，`--no-separate` → `"separate": false`），行内优先于命令行默认。
- **三个批量专用键**：`source`（必填）、`priority`（数字越大越先跑，默认 `0`）、`group`（同一 `group` 名在 LLM 阶段按顺序一次跑一个，适合同一场直播的分段或要让后一集立刻读到前一集刚入库的新词）。

## 中断与一键续批

- **单项失败不拖垮整批**：失败项会自动按阶段重试一次，其余项照常完成；按一次 `Ctrl+C` 等当前步骤收尾后优雅退出，连按两次立刻退出。意外断电后已完成的阶段产物同样全部保留。
- **一键续跑未完成的批次**：

```powershell
# 自动接着跑最近一个未完成的批次（不用记 ID）
finesub --resume-batch

# 或者指定批次 ID，并在续跑时显式改参数（例如换到没显卡的机器）
finesub --resume-batch 20261212-101500 --device cpu

# 停机后顺便追加几个本地文件（必须写出批次 ID）
finesub --resume-batch 20261212-101500 ep11.mp4 ep12.mp4
```

> **中途加任务、插队、撤回与完整续批规则**：运行期可通过 `out/batch/<批次 ID>/queue.jsonl` 查进度、往 `control.jsonl` 追加指令控队；完整的允许/禁放键清单、PowerShell 5.1 中文避坑、`--resume-batch` 覆盖优先级与日志位置见 [批量清单、控制面与断点续批](../reference/rerun-and-batch.md#批量清单控制面与断点续批)。
