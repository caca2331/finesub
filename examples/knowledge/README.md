# 知识库样板（examples/knowledge）

主仓库追踪的**迷你知识库骨架**，用于说明条目格式与 index 约定；**不是**运行时默认读取的 `knowledge/`。

生产知识库仍在仓库根的 `knowledge/`（主 git 忽略，目录内嵌独立 git，见 `docs/knowledge.md`）。

## 内容

| 路径 | 说明 |
| --- | --- |
| `common/原神.md` + `common/index.md` | 题材/作品类样板 |
| `streamer/四月一日べレト.md` + `streamer/index.md` | 主播类样板 |
| `style/default_style.md` | 翻译风格样板（`--style` 点名的那类条目） |

现行知识库以 `knowledge.sqlite` 为真相源，直接把样板 Markdown 拷进 `knowledge/` 不会入库。想把样板导入本地库试用，请先用 `knowledge new` 建好同名条目，再通过 `knowledge edit --file` 导入内容（源码运行把 `finesub knowledge` 换成 `python -m finesub.llm.knowledge`）：

```powershell
finesub knowledge new streamer "四月一日べレト" --intro "个人势日本女仆 VTuber"
finesub knowledge edit "四月一日べレト" --file examples/knowledge/streamer/四月一日べレト.md
```

样板正文含第三方作品/人设专名，仅作格式参考。
