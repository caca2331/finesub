# 背景媒体与直播弹幕（旁轨）

主播同步陪看动画、电影或官方发布会时，录音里常混着作品原声；日常直播里，主播也经常突然念一条观众弹幕并接梗。
**旁轨（Side-Tracks）**允许你把**作品字幕**或**直播弹幕**作为只读背景喂给 LLM，大幅提升陪看和互动直播的字幕准确度：

![旁轨工作原理](../assets/side-tracks-flow.svg)

- **分清谁在说**：认出哪些行是背景作品原声台词（在 `-annotated.csv` 里标成 `media`），甚至可以一键从成品字幕里隐藏它们。
- **专名和弹幕有据可查**：主播复述、吐槽作品或念弹幕时，模型可以参照旁轨写准人名、术语和弹幕原文。

> **适用范围**：旁轨只在 **`--llm-difficulty quality` 的翻译任务**中生效（中文只纠错任务不使用），绝不会把整份作品字幕原样塞进成品。能否使用旁轨在任务开工时按档位锁定一次，补加或更换旁轨的续跑规则见 [旁轨锁定、告警恢复与弹幕浓缩细节](../reference/knowledge-and-sidetracks.md#旁轨锁定告警恢复与弹幕浓缩细节)。

## 第一步：制作旁轨文件

使用 `finesub side-tracks add` 把 SRT / VTT / ASS 字幕或弹幕文件打包进一个 JSON 文件（同一个 JSON 文件可以多次 `add` 叠加多条不同 `--id` 的轨）。

### 添加作品字幕轨

```powershell
finesub side-tracks add ep01-tracks.json anime.ja.srt `
  --id anime `
  --label "主播同步观看的动画《某某》第 1 集日语字幕" `
  --language ja `
  --audio present `
  --reliability "官方日语原文字幕，台词与人名专名高度可靠" `
  --offset 125.0
```

- **`--offset`**：作品第 0 秒对应录音的第几秒（中途暂停/快进可拆多条不同 `--id` 的轨）。
- **`--audio`（必填）**：`present`（听得到原声，须开说话人裁判）/ `absent`（完全听不到）/ `partial`（经 [audio-overlap-removal](https://github.com/caca2331/audio-overlap-removal) 消声后可能有残留）。
- **`--reliability`（必填）**：用一两句话说明字幕来源、原话还是译文、人名准不准（若直播与字幕同语言但作品原声是另一语种，务必写明「是某语原声的译文」）。

> **配合 AOR 消声使用**：运行 `audio-overlap-removal 录像.mkv 作品.mkv 干净音轨.flac --subtitle 作品.ja.srt` 会顺带输出已对齐时间线的 `干净音轨-subtitle.srt`（导入旁轨不用写 `--offset`，管线输入用 `干净音轨.flac`、旁轨配 `--audio partial`）。AOR 配合 `--llm-video` 与超长素材的注意事项见 [参考文档](../reference/knowledge-and-sidetracks.md#side-tracks-add-参数aor-与更换规则)。

### 添加直播弹幕轨（`--kind chat`）

支持三种来源，按后缀名自动识别：YouTube 直播回放 `.live_chat.json`（`yt-dlp --write-subs --sub-langs live_chat`）、B 站视频弹幕 XML（暂不支持直播录像墙钟时间弹幕）、以及每条形如 `@观众名: 内容` 的 SRT / VTT / ASS：

```powershell
finesub side-tracks add ep01-tracks.json stream.live_chat.json `
  --kind chat `
  --id chat `
  --label "直播间观众实时弹幕" `
  --language ja `
  --offset -600
```

`--kind chat` 不填 `--audio` 和 `--reliability`；切片从回放第 10 分钟开始时 `--offset` 填 `-600`；整场回放的弹幕文件直接配短切片也没问题，程序只处理转写时间段内的弹幕。导入时会自动过滤表情代码和刷屏并保留全部 Super Chat。

## 第二步：带着旁轨跑管线

```powershell
finesub ep01.mp4 --stage final-srt --llm-difficulty quality --side-track ep01-tracks.json
```

旁轨会自动复制到任务目录（`<名字>-side-tracks.json`），中断续跑时不必再写 `--side-track`。批量处理时把路径写在对应 manifest 行的 `"side_track"` 键里。

## 弹幕浓缩（`--chat-condense`）

热门直播一分钟几百条弹幕，开工前 FineSub 会按分钟筛选出帮得上忙的弹幕（Super Chat 始终保留），结果缓存在 `<名字>-chat-condensed.json`。可通过 `--chat-condense` 或 `config.toml` 的 `[llm]` 下 `chat_condense` 指定方式：

| 模式 | 原理与效果 | 耗时参考（1 小时直播，Gemini 免费档） |
| --- | --- | --- |
| `auto`（默认） | 依次尝试 `decisions` → `llm` → `literal` | 取决于可用模型 |
| `decisions` | 用专用是非题打分模型挑弹幕，质量最好（约 150 字/分） | 约 1 小时（付费档极快，约 0.20 美元/时） |
| `llm` | 用轻量普通模型挑选并补充字面匹配（约 110 字/分） | 约 7 分钟 |
| `literal` | 纯本地按主播后续台词字面匹配（约 90 字/分），不调模型 | 几秒，免费 |

赶时间且只用免费 Gemini Key 时，建议直接加 `--chat-condense llm`。续跑锁定、失败回退冷却与窗口计费边界见 [弹幕浓缩（`--chat-condense`）细节](../reference/knowledge-and-sidetracks.md#弹幕浓缩--chat-condense细节)。

## 隐藏背景作品台词

默认情况下，识别出的作品台词（`-annotated.csv` 里 `type = media`）也会保留在成品字幕中（`note` 里的「据旁轨」由模型自填，没写不代表没参考旁轨）。如果你**只想在成品字幕里保留主播自己的话**：

1. 若运行中提示了 `side-tracks-media-suspect`（可能把主播台词误标成了作品台词），先按 [误判恢复步骤](../reference/knowledge-and-sidetracks.md#开工锁定与告警恢复) 核对列出的行，避免误藏主播台词。
2. 在所用的风格条目「档案」节加上一行（显式写 `显示` 可覆盖）：

```markdown
[背景媒体台词] 不显示
```

这一行**只影响成品导出**（`.srt` 与 `-translated.srt`），`-annotated.csv`、`-corrected.srt` 与 `-pass2-*` 里依然保留这些行。修改后如果已经跑完过任务，删掉成品 `.srt` 和 `-translated.srt` 再重跑同一条命令，FineSub 会直接从已有窗口记录重新导出成品，不花额外额度。
