# 说话人分离（`--diarize`）

多人播客、联机直播或访谈里，开启说话人分离能让 FineSub 分清「每一句是谁说的」，避免把两个人的台词错并进同一条字幕。

> **先说清成品长什么样**：最终的译文字幕 `<名字>.srt` **本身不带人名或标签**，旁边的 `<名字>.ass` 按说话人上色（见 [ASS 字幕](outputs.md#ass-字幕)）。说话人标签记录在 `-annotated.csv` 的 `spk` 列里，便于核对或二次按人分轨；命令行直接按说话人分轨导出（`--speaker-tracks`）目前针对的是**识别原文**。

## 怎么开启

```powershell
# 只做声学分人（不跑 LLM 时）
finesub input.mp4 --diarize acoustics

# 跑到 quality 档中文字幕：自动开启 judge-text，不用手写 --diarize
finesub input.mp4 --language ja --stage final-srt --llm-difficulty quality
```

`--diarize` 有四个档位：

| 档位 | 做什么 | 默认什么时候启用 |
| --- | --- | --- |
| `off` | 不分说话人 | 默认（`raw-srt` 或 `intermediate` / `efficiency` 档） |
| `acoustics` | 本机声学分人 + 逐行置信标 + 日语行内换人拆行 | 需手动指定 |
| `judge-text` | 声学分人 + **LLM 说话人裁判**（读字幕复核谁在说） | **跑到 LLM 阶段的 `quality` 档默认启用** |
| `judge-audio` | 同上，且让裁判边读字幕边听音频 | 需手动指定（只有 GPT-6.3 Astra 在两窗日语对谈上试下来比 `judge-text` 准；别的模型不一定更准，且更费额度） |

- 首次启用会自动下载约 **450 MB** 的默认模型（NVIDIA Nemotron-3 + WeSpeaker），之后复用。
- 1 小时音频在 GPU 上只需约 **30 秒**（显存约 1 GB）；M5 Pro 的 Mac 上约 1.5 分钟；无 GPU 时在 CPU 上约需 12 分钟。
- 声学分离失败（如下载中断）时会打印 `Warning:` 并继续出字幕，不会卡死任务。
- **LLM 裁判的前提与费用**：`judge-text` / `judge-audio` 需跑到 LLM 阶段（`--stage translated-srt` 以上）才生效，正常每窗口多一次 LLM 调用；最值得开的是**声学层把几个相近声音并进一条轨**的素材（多角色配音、剧情）。

## 开启后字幕会发生哪些变化

1. **声学换人拆行（日语）**：识别有时会把两个人紧挨着说的话挤进同一行，声学层听得清换人点时会自动拆成两行。不想要这种改动，加 `--no-diarize-split` 即可。
2. **约束跨人合并**：对相邻两行带有不同有效主轨的换人处，LLM 纠错被要求不要跨人合并；若模型在普通纠错中仍并了，程序会打一行告警并照收这次回答。
3. **LLM 裁判会改动字幕**：开了 LLM 说话人裁判后，`quality` 档和一体转写任务走**三个 pass**（先改说话人与定形状，再按人纠错翻译，最后通读校对）；`intermediate` 档本机识别则在纠错时顺带认人。完整走法与限制见 [三个 pass 与一步纠错兼认人](../reference/asr-and-diarization.md#三个-pass-与一步纠错兼认人)。

## 按说话人导出分轨（`--speaker-tracks`）

如果你打算把每个人的台词放进不同轨道做多色字幕，可以导出按说话人拆开的**识别原文**（已完成任务带上该选项原样重跑即可补导出，不重算上游）：

```powershell
finesub input.mp4 --diarize acoustics --speaker-tracks both
```

- 可选值：`off`（默认）/ `srt` / `ass` / `both`。
- 产物保存在任务目录的 `<名字>-speakers/` 下：`srt` 为每条轨一份（如 `<名字>-speakers-s1-Ema.srt`、`<名字>-speakers-其他1.srt`、`<名字>-speakers-other.srt`）；`ass` 为**单份** `<名字>-speakers.ass`（每条轨一个样式，配色同 [ASS 字幕](outputs.md#ass-字幕)，`other` 为灰色）；重叠行会分别写进对应各份。没有名字的小轨（说话不到 20 秒且不到全片 5%）默认几条并成一份 `<名字>-speakers-其他1.srt`（ASS 里是 `其他1` 样式），整组拖到对的人那里即可；`--no-small-track-lanes` 让它们各自成份。`other` 仍是没挂上任何轨的行，和 `其他N` 不是一回事。重新导出只清掉匹配的 `<名字>-speakers-*.srt` 与 `<名字>-speakers.ass`，自己的校对副本请避开这个前缀。
- 如果想把**成品中文字幕**按人拆轨，可读取 `-annotated.csv` 里的 `spk` 列自行拆分（仓库附带零依赖参考解析脚本 [`examples/spk_cell.py`](../../../examples/spk_cell.py)）。

## 读懂 `spk` 列

打开 `-annotated.csv`，`spk` 列由以下记号拼成（**取主轨**：有 `<` 时只看左边，没有看整格；取第一个成员并去掉后面的 `?`、`~`、`(…)`、`*`）：

| 写法 | 意思 |
| --- | --- |
| `s1` | 轨编号，每份产物从 `s1` 起编：先是主要的轨，再是小轨（说话不到 20 秒且不到全片 5%），各按出场先后（**编号不是人**：同一个人可能被拆成多条轨，长录音里一条轨也可能中途换人） |
| `s1-Ema` | 同一条轨，LLM 裁判认出它是谁时把名字接在编号后（只在一体转写任务开了裁判、准备任务列出了登场人物时出现） |
| `s1+s2` | 这一行里多条轨都有声音，按覆盖时长排序，最前面是主轨 |
| `s1?` 或 `s1?(s2)` | 声学层对这行把握较低，括号里是第二候选人 |
| `s1~` | 两条轨覆盖时间差不多，主轨说不准（仅未算置信标的任务出现） |
| `s1*` | 原本未挂上轨，按声学线索补上的轨（把握较低，可能误补音乐/音效） |
| `s2<s1` | `<` 左边是 LLM 裁判改后的结果，右边是声学层原判断（没 `<` 不等于裁判同意，可能弃权或该窗失败） |
| `Aki` / 空 | 写了真人名字时显示名字代替轨号；空表示未挂上任何轨（本机识别不开 `--diarize` 时整列为空） |

## 两条使用提醒

- **不要轻易限制 `--diarize-max-speakers`**：留空不限通常最准。实测把上限设成「真实人数 + 1」仍在 24 份素材里让 23 份变差——多出来的轨往往是嘉宾、游戏配音或背景人声，设死上限只会把它们硬塞进主讲人的轨道里。
- **适用边界**：后端只有 `nemotron3`（可商用）；远场会议录音上它的漏检偏多，这类素材请加强抽查。

> 续跑行为矩阵、三个 pass 与一步纠错兼认人的详细边界、以及在 `-diar-rows.json` 手工标真人名字的格式，见 [说话人分离续跑矩阵与标名规则](../reference/asr-and-diarization.md#说话人分离续跑矩阵与标名规则)。

## 模型许可与署名

默认后端（`nemotron3`）全部组件**均可商用**；其中声纹与 PLDA 参数使用 CC BY 4.0 许可，分发时请保留以下署名：

| 组件 | 来源 | 许可 |
| --- | --- | --- |
| Nemotron-3-Diarization | [nvidia/Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | OpenMDW-1.1 |
| WeSpeaker ResNet34 | [pyannote/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM)（Wang 等，ICASSP 2023） | CC BY 4.0 |
| PLDA 参数 | [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) | CC BY 4.0 |
| 转换格式权重 | [spurtcarl/finesub-speaker-embedding](https://huggingface.co/spurtcarl/finesub-speaker-embedding) | CC BY 4.0 |

> 声学能力边界与详细实验结论见开发者文档 [docs/diarization-findings.md](../../diarization-findings.md)。
