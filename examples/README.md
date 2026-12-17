# FineSub 实战示例与效果演示

这里放了几组**代表性场景的演示样板**，严格按照 FineSub 真实的产物格式（`.srt`、`-annotated.csv`、`task-report.md`、`tasks.jsonl`、旁轨字幕与弹幕 XML）整理，并附带一个离线可直接打开的交互式网页对比器。所有样例中的字幕文本、耗时、token 与调用统计均为脱敏或示意数据，用于直接看懂产物结构与工作流，不代表某次单一实跑的原样输出。

## 先看效果：交互式对比页

- **[`showcase/index.html`](showcase/index.html)** —— 用浏览器直接打开（无需联网），可交互切换：
  1. **原生 Whisper vs FineSub 稳定化 vs LLM 纠错翻译**三栏对照（点击每条看改动理由）
  2. **`-annotated.csv` 核对器模拟**（按 `high` / `median` / `low` 置信度筛选、悬停解读 `spk` 标签）
  3. **陪看旁轨与弹幕模式预览**（一键开关「显示/隐藏背景作品台词」）

## 按场景手把手走一遍

| 示例目录 | 演示场景 | 包含的样例文件 |
| --- | --- | --- |
| **[日语游戏直播切片实战](walkthrough-ja-stream/README.md)** | 核心主流程：运行主命令出字幕 → 用 CSV 优先抽查低置信行 → 精修回喂知识库 | `demo-raw.srt` · `demo-corrected.srt` · `demo.srt` · `demo-annotated.csv` · `task-report.md` |
| **[多人陪看 + 旁轨与弹幕实战](walkthrough-multi-speaker-sidetrack/README.md)** | 进阶场景：`quality` 档说话人分离 + 背景动画字幕 + 直播弹幕浓缩 | `bg-anime.srt` · `live-chat.xml` · `watchalong-annotated.csv` · `watchalong.srt` |
| **[批量处理与推荐配置](walkthrough-batch/README.md)** | 多集混跑：日/中混合 `manifest.jsonl` 与可直接参考的 `config.toml` 模板 | `tasks.jsonl` · `config.recommended.toml` |
| **[知识库迷你样板](knowledge/README.md)** | 知识库条目骨架（主播 / 作品 / 翻译风格） | `streamer/` · `common/` · `style/` |
| **[`spk_cell.py`](spk_cell.py)** | 零依赖 Python 脚本：解析 `-annotated.csv` 的 `spk` 列做自定义分轨 | `spk_cell.py` |
