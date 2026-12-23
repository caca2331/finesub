# 知识库与翻译风格

语音识别最容易出错的地方，就是主播的名字、口头禅、游戏角色和圈内梗。FineSub 内置了一套**本地知识库**，专门记住这些长期有效的专有名词和翻译习惯，让你剪得越多、字幕越准。

## 知识库放在哪

- **安装版**：`%LOCALAPPDATA%\FineSub\user-data\knowledge\`
- **源码运行**：仓库根目录下的 `knowledge/`

目录里你只需要认识两样东西：
- `knowledge.sqlite`：权威数据库（带版本修订记录，**不要**用外部工具直接改它）。
- `rendered/`：自动生成的 Markdown 文本副本，**可以直接用编辑器修改**，下次跑纠错时 FineSub 会自动收割你的改动。

## 条目分三类

用 `finesub knowledge new <类别> <名字> --intro "一句话简介"` 新建条目（源码运行把 `finesub knowledge` 换成 `python -m finesub.llm.knowledge`）。`common` 类用 `--type` 标成 `游戏 / 动画 / 社区 / 其他`；条目名写素材里的**原文本名**（日文主播写日文名），常用中文名或简称用 `--alias` 登记（可写多次）：

| 类别 | 放什么 | 怎么触发使用 |
| --- | --- | --- |
| `streamer` | 主播档案、口头禅、自称、观众称呼、常聊的关系人 | `--extra-info`（或视频标题）逐字命中条目名/别名时整条带上（最多 8 条），命中条目内某条术语行/别名时只带那一行；或由准备任务自动挑选 |
| `common` | 作品（游戏、动画）、社团与社区，连同角色名与地名术语 | 同上（单个角色不单建条目，写在所属作品里） |
| `style` | 一套翻译口味、标点与断句习惯 | 用 `--style <名字>` 指定，或在 `config.toml` 里固定（不写时默认 `--style auto`） |

- **建完条目后，记得在 `--extra-info` 写上条目名或别名**：字幕里提到名字本身**不会**自动带上条目（尤其短素材走 `--llm-fast` 快速模式时）。
- **新主播起步例子**（不先建直接跑 `--knowledge update` 也可由 AI 视证据自建，但条目名与别名将由 AI 决定）：
  ```powershell
  finesub knowledge new streamer "星野あかり" --intro "日本游戏实况主播" --alias "星野灯" --alias "阿灯" --alias "Akari"
  finesub input.mp4 --stage final-srt --extra-info "星野灯 联动回" --knowledge update
  ```

### 主播条目在 `rendered/` 里长什么样

建好主播条目后，打开 `rendered/streamer/<主播名>.md` 可以直接手填口头禅、梗和关系人（文件里每节都自带注释说明）。一份最小可用的主播条目大概长这样：

```markdown
# 星野あかり
日本游戏实况主播，主打动作 RPG 与杂谈

## 档案
- [本名] 星野あかり（ほしの あかり）/ 星野灯 / Hoshino Akari
- [别名] 星野灯、阿灯、あかりん、Akari
- [人设] 嘴硬心软的吐槽役，自称游戏高手但经常翻车
- [外观] 蓝发双马尾，常戴星星发卡

## 直播内容
- 主打动作 RPG 实况与深夜杂谈

## 频道用语
- [自称] あかり|我||自称时译作「我」，第三方提及时译作「阿灯」
- [问候语] おはあかり|早安阿灯||每场开播固定打招呼，固定译法
- [结束语] おつあかり|辛苦啦阿灯||每场下播固定道别，固定译法
- 天才ムーブ|天才操作|神ムーブ|翻车时嘴硬自夸的口头禅，弹幕常拿来反讽
- 伝説の初見|传说级初见||把玩过很多遍的关卡硬说成初见的直播间常用梗

## 特点
- [语体] 偏口语常体，吐槽时语速快、带一点关西腔尾音
- [音色] 偏亮声线，激动时音调明显拔高

## 人际关系
- マネちゃん|经纪人酱||主播常提到的幕后经纪人
```

> 精确行文法（内置 `[标记]` 清单、四列竖线格式、`<!-- 人改版 -->` 与 `knowledge ack`）见 [知识库行文法、CLI 速查与编辑边界](../reference/knowledge-and-sidetracks.md#知识库行文法cli-速查与编辑边界)；三类条目的格式样板见 [`examples/knowledge/`](../../../examples/knowledge/README.md)。

## 游戏专名列表

剪辑热门游戏直播时，不需要手敲几百个角色和地名——直接拉取维护者整理好的官方日 / 中 / 英专名表（已收录原神、崩坏：星穹铁道、绝区零等）：

```powershell
finesub knowledge glossary fetch 原神
```

- 首次拉取自动装日语读音库 `kb-phonetic`（用于匹配语音识别听偏的同音词；源码用 `pip install -e ".[kb-phonetic]"`；没联网或读音库没装上时名单照样能按原文匹配，再跑一次原命令即可补装）。`--extra-info` 写到游戏名或准备任务认出即自动启用（中文只纠错不加载）；重跑原命令即可更新（0.7.1 旧格式原神名单需重拉），正在跑的任务继续用开工那份。你自己的词条优先于名单；名单只读、不进 `rendered/`、不随共享库同步。

## 读写控制：`--knowledge` 三档

- `--knowledge read`（**默认**）：只读、不让 AI 自动写回知识；但任务启动前仍会收录你在 `rendered/` 里尚未入库的人工编辑。
- `--knowledge update`：读库，并在任务结束后把本次新发现的人名、误听和术语沉淀回知识库（可用 `--task-summary "说明"` 交代本次想调整的方向）。
- `--knowledge none`：完全不读也不写（也不会收录 `rendered/` 编辑）。

> **中文素材例外**：纯中文视频（`--language zh`）会读取库里的定名和背景，但开 `--knowledge update` **不会做翻译任务那套知识更新**，`--refined-srt` 精修回喂也会被忽略，详见 [中文素材处理](chinese.md#知识库说话人与风格)。

## 修改与维护知识库的四条路

所有会调用 AI 改库的维护命令默认都走**「三步安全流」**：不加参数先看拟问内容 → `--execute` 调 AI 给建议（不写库）→ `--execute --apply` 才真正写入。

1. **直接编辑 `rendered/` 里的 Markdown**：最直观，改完保存，下一次跑纠错任务启动时自动收录入库。
2. **随任务自动学习**：主命令加 `--knowledge update`（同样可直接加 `--refined-srt` 与 `--task-summary`）。
3. **喂入现成资料让 AI 蒸馏**：把主播资料、百科或术语表整理进**已有**条目（新主播/作品请先 `knowledge new`；网页/PDF 须先另存为 UTF-8 文本，不能直接给网址）：
   ```powershell
   finesub knowledge ingest --subject "四月一日べレト" --material 资料.txt --execute         # 先看提案
   finesub knowledge ingest --subject "四月一日べレト" --material 资料.txt --execute --apply # 确认后写库
   ```
   （完整三步安全流与收录判据见 [外部材料蒸馏入库](../reference/knowledge-and-sidetracks.md#外部材料蒸馏入库knowledge-ingest-操作规范)。）
4. **把精修好的字幕回喂（最推荐）**：复制一份成品副本并人工微调后跑回喂，让它精准学到「机器听错了什么、你最后怎么译的」：
   ```powershell
   finesub knowledge-update <任务目录>\<名字>.srt --refined-srt <精修副本.srt> --execute --apply
   ```
   （精修稿是最优先参照，但人工修改并不等于机器出错，AI 只从中提炼误听、译名与成类做法。）

> AI 改写或删掉你写过的行时会在下方留下 `<!-- 人改版 -->` 注释保留旧版（认可当前版本用 `finesub knowledge ack`）；随时想看命中统计跑 `finesub knowledge report`；未核实的音译中文定名会在纠错联网时查证，也可跑 `finesub knowledge verify --execute --apply` 单独核查。全部 `knowledge` 子命令速查见 [常用知识库命令速查](../reference/knowledge-and-sidetracks.md#常用知识库命令速查)。

## 风格条目（`--style`）：记住一套翻译习惯

想让译文保持固定口味（例如「口语活泼、保留日文敬称、句尾少用句号、字幕偏短」），建一个 `style` 条目（新建时自动预先拷入**出厂默认风格**的约定与例子，此后归你自由改删）：

```powershell
finesub knowledge new style "日常吐槽风" --intro "口语活泼的直播切片翻译风格"
```

在生成的 Markdown 里写清规则即可（`[适用范围]` 写具体，方便自动选风格）。档案节里常用四个特殊字段：
- `[字幕长度] 偏短 / 标准 / 偏长` —— 调整 LLM 合并长度比例（对应 `0.8 / 1.0 / 1.25`）。
- `[语气词] 保留 / 标准 / 精简` —— 整行只有语气词、附和的字幕留多少（翻译任务）：`保留` 附和、应答都留，只删纯垫词（「えー」「あの」）；`标准`（没写时）再删不带信息的附和、应答，尤其与别人同时说、夹在别人两句话中间的「うん」「へえ」；`精简` 整行的附和、应答、感叹都删。回答别人问话的应答、口癖与笑点三档都留，句中的垫词、口吃怎么处理写在约定里。也可用 `--filler-tier` 或 `config.toml` 的 `[llm] filler_tier` 设，优先级与锁定见 [风格条目规则](../reference/knowledge-and-sidetracks.md#风格条目的优先级自动选择与写回条件)。
- `[任务] 中文纠错` —— 标记该风格用于[中文素材只纠错](chinese.md#知识库说话人与风格)（两边都用写 `[任务] 翻译、中文纠错`；需人工维护，AI 不会自动增改）。
- `[背景媒体台词] 不显示` —— 陪看任务中隐藏[旁轨](side-tracks.md#隐藏背景作品台词)识别出的作品台词（可写 `显示` 覆盖）。

使用时通过命令行指定，或在 `config.toml` 里设为默认：

```powershell
finesub input.mp4 --stage final-srt --style "日常吐槽风"
# 叠用多套风格用逗号分隔（与主播/作品同名时写 style/名字）：
finesub input.mp4 --stage final-srt --style "日常吐槽风,某字幕组"
# 仅本次临时加一条要求（不进知识库）：
finesub input.mp4 --stage final-srt --extra-style "人名保留日文原文"
```

```toml
[llm]
style = "日常吐槽风"
style_mode = "read"   # read（默认）/ update / none
```

不写 `--style` 时默认由模型自动挑一套风格（禁用自定义风格用 `--style-mode none` 或 `--style ""`）。

## 和别人共用一个知识库

可以用社区或字幕组维护的共享库拉取现成词条、投稿新词条（**不会自动拉取或上传**）：

```powershell
# 拉取内置共享库（无需注册；一次合入远端全部条目，无逐条预览）
finesub knowledge-share pull

# 首次投稿前注册一次拿凭据，再勾选条目并投稿
finesub knowledge-share register
finesub knowledge-share mark 星野あかり     # 勾选分享（勾选子条目会连带上级条目；unmark 撤销）
finesub knowledge-share push 星野あかり     # 投稿，等维护者审核
```

不写 `--remote` 默认连内置共享库。想默认连自建库，在 `config.toml` 里配置：

```toml
[share]
remote = "https://你的共享库地址"
signing_key = "<维护者给的公钥>"   # 可选；不写时首次拉取签名快照会自动记住其公钥，之后只认它
```

同一字段本地与远端同时改过时，拉取会**保留本地版本**并记下远端版本，绝不静默覆盖：

```powershell
finesub knowledge-share conflicts                               # 查看未决冲突
finesub knowledge-share conflicts --repair --execute --apply    # 让 AI 逐条重判（同样三步安全流）
```

想自己搭建一个共享库服务端，请看 [自建共享知识库](share-server.md)。

> 手工编辑 `rendered/` 的并发锁与容错边界、风格 `[字幕长度]` 优先级与写回条件、`efficiency` 档限制、以及共享库换地址/换密钥/手工关闭冲突，见 [知识库、资料吸收与旁轨参考](../reference/knowledge-and-sidetracks.md)。底层数据结构见开发者文档 [docs/knowledge.md](../../knowledge.md)。
