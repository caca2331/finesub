# 进阶实战：多人陪看直播（说话人分离 + 作品字幕 + 直播弹幕）

陪看动画、电影或官方发布会是最难做字幕的场景之一：录音里混着主播、连麦嘉宾和作品原声，主播还会时不时念观众弹幕。

这篇示例演示如何用 **`quality` 档 + 旁轨（Side-Tracks）** 将三类信息组合到同一流程中（同目录素材与产物均为脱敏演示数据）：
1. 区分说话人轨迹并标记背景作品台词（主播 `s2`、嘉宾 `s3`、动画原声 `media`）。
2. 主播复述作品专名或念弹幕时，模型可参考作品字幕与浓缩弹幕辅助纠错和翻译。
3. 成品字幕可按需通过风格设置隐藏标记为 `media` 的动画原声台词（开启前建议先复核日志中的 `side-tracks-media-suspect` 告警，避免误藏主播自己的话）。

![旁轨工作原理](../../docs/manual/assets/side-tracks-flow.svg)

---

## 第 1 步：把作品字幕和直播弹幕打包成旁轨

同目录下准备了两份样例素材：
- 动画原文字幕：[`bg-anime.srt`](bg-anime.srt)
- 直播弹幕 XML：[`live-chat.xml`](live-chat.xml)

假设动画从录像第 12 秒开始播放（`--offset 12.0`），弹幕与录像从头对齐（`--offset 0`）：

```powershell
# 1. 加入背景动画字幕轨（录音里听得到动画原声，所以 --audio present）
finesub side-tracks add watchalong-tracks.json bg-anime.srt `
  --id anime `
  --label "同步观看的原创短片《星海回响》日语原文字幕" `
  --language ja `
  --audio present `
  --reliability "官方日语原文字幕，人名与台词完全准确" `
  --offset 12.0

# 2. 加入直播间弹幕轨
finesub side-tracks add watchalong-tracks.json live-chat.xml `
  --kind chat `
  --id chat `
  --label "直播间观众实时弹幕" `
  --language ja `
  --offset 0
```

---

## 第 2 步：用 `quality` 档运行管线

```powershell
finesub watchalong.mp4 --language ja --stage final-srt `
  --llm-difficulty quality `
  --side-track watchalong-tracks.json `
  --chat-condense llm
```

- `quality` 档会自动开启说话人分离与 LLM 说话人裁判（`judge-text`），并走完整的三个 pass；
- `--chat-condense llm` 用普通轻量模型浓缩每分钟弹幕（在已测的 Gemini 免费档限速条件下，1 小时直播约 7 分钟，明显快于免费档 `decisions` 的约 1 小时）。

---

## 第 3 步：看懂产出里的 `media` 行与 `spk` 标签

打开 [`watchalong-annotated.csv`](watchalong-annotated.csv)：

```text
# type|position|duration|gap|corrected|translation|conf|char_count|spk|note
media|1|2.6||クロノス機関の記録はすべて消去された|克罗诺斯机关的记录已全部清除|high|14.0|s1|据旁轨判定为作品台词
sub|2|2.1|0.2|うわっ、クロノス機関ってここで出てくるの！？|哇，克罗诺斯机关是在这里登场的吗！？|high|16.5|s2|据旁轨修正专名「クロノス機関」
sub|3|1.8|0.1|待って、今のBGMめっちゃ良くない？|等等，刚才那段 BGM 不是超好听吗？|high|14.5|s3<s2|裁判按台词语境改判为嘉宾 s3
sub|4|2.4|0.4|「作画が劇場版」ってコメント来てる、ほんとそれ！|弹幕说「作画堪比剧场版」，真的就是这样！|high|17.5|s2|参考弹幕旁轨写入「作画が劇場版」
```

演示样例中重点看这三列：
- **第 1 行 `type = media`**：展示说话人裁判对照作品字幕将背景原声标为 `media` 的格式；
- **第 3 行 `spk = s3<s2`**：表示声学层原判 `s2`，LLM 说话人裁判根据上下文改判为嘉宾 `s3`；
- **第 4 行 `参考弹幕旁轨`**：展示模型参考同时间段浓缩弹幕（如 `live-chat.xml` 中的 `作画が劇場版レベルで草`）辅助理解主播口述与翻译的写法。

如果你想让最终成品 [`watchalong.srt`](watchalong.srt) **不显示动画原声台词**，只需在所用风格条目的「档案」节写上 `[背景媒体台词] 不显示` 即可。
