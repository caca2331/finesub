# 参数调优参考

绝大多数任务保持默认参数就是最稳的选择。这一页只留最常动到的四件事：**字幕长短、停留时间、直接传视频链接、大致耗时**；全部识别侧与 LLM 侧命令行选项表及默认值见 [命令行选项与配置全表](../reference/cli-options.md)。

> **重要提醒**：FineSub 按文件是否存在跳过已完成阶段。**改完参数直接重跑不会重新算已做完的步骤**——先按 [重跑与产物清理规则](../reference/rerun-and-batch.md#重跑与产物清理规则) 删掉对应阶段和下游文件，再重跑。

## 调整字幕长短

觉得单条字幕太长或太碎，加 `--split-length-scale`（范围 `0.6–1.6`，默认 `1.0`），或在 `config.toml` 里固定：

```powershell
# 数值越小字幕越短，越大越倾向保留长句
finesub input.mp4 --language ja --stage final-srt --split-length-scale 0.8
```

```toml
[segmentation]
length_scale = 0.8
```

它会同时缩放识别分句与 LLM 合并的字数/时长上限；LLM 只合并、不拆长句。与风格条目 `[字幕长度]` 的优先级以及续跑锁定规则见 [字幕长短与停留时间的锁定规则](../reference/cli-options.md#字幕长短与停留时间的锁定规则)。

## 调整字幕停留时间

每条字幕说完后默认多停留 `0.3` 秒，不会与下一条重叠。

然后，仍然显示得太短的字幕会延长到按字数算的最短时长：每字 `0.1` 秒，至少 `0.6` 秒、至多 `1.2` 秒（先加停留、再看够不够，不会在最短时长上再加 `0.3` 秒）。云端一体转写带说话人的任务里，夹在别人话中间的一声「嗯」「对」下一句紧接着开始、停留拉不长它，这一步让它与别人的那句同时显示，同一个人自己的字幕之间仍不重叠；本地识别的任务这一步不分人（开了说话人分离也一样），只往下一句之前的空隙里长。

最后，与下一条间隔不足 `0.3` 秒的短空隙会自动合上，防止闪烁。

可在 `config.toml` 里调整（都须 `≥ 0`；`min_display_seconds` 是最短时长的下限，写 `0` 关闭这一步）：

```toml
[postprocess]
end_extend_seconds = 0.5
flash_gap_seconds = 0.3
min_display_seconds = 0.6
```

> 三者在导出 SRT 时生效：**只重导原文**删 `-raw.srt`；**只重导译文成品**只删成品 `.srt`（留着 `-translated.srt`，不重跑 LLM）。

## 输入下载与运行环境

- **直接给链接**：B 站、YouTube 链接可以直接当输入，同样带上 `--language`，最好再用 `--name` 起个短名，例如 `finesub "https://www.bilibili.com/video/BVxxxx" --language ja --stage final-srt --name 试跑切片`。安装版第一次给链接时会自动装上下载用的 yt-dlp；源码安装要自己 `uv pip install yt-dlp`。
- **`-o` / `--output <SRT 文件路径>`**：指定成品 SRT 文件路径（如 `-o D:\字幕\试跑\input.srt`），同任务其余产物一并落在该文件所在目录。
- **`--no-download-video`**：给 URL 时只下音频省空间（注意：与 `--llm-media video` 冲突，若既不下视频也没给 `--llm-video`，会在下载后直接报错）。

## 大概要跑多久

以 23.5 分钟日语视频为例，在 RTX 5070 Ti 上跑到 `raw-srt` 约需 **1 分 40 秒**（约 14 倍实时，其中人声分离约占四成、识别约占六成）。
没有显卡、加 `--device cpu` 全程用 CPU 跑大约慢 10 倍；LLM 阶段耗时主要取决于免费额度限速与窗口数，跑完后可在 `-metadata.json` 与 `.llm-artifacts/task-report.md` 里查看每步实际耗时。

> 需要查完整的识别侧/LLM 侧选项表、默认值、`[chunking]` 分块上限与重试拆窗规则？见 [命令行选项与配置全表](../reference/cli-options.md)（运行环境 `[runtime]` 开关见 [运行环境核对、重建与新版本提醒](../reference/agent-and-runtime.md#运行环境核对重建与新版本提醒)）。
