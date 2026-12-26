# docs/ 怎么分

分界是读者：

- **`docs/manual/`——写给使用者。** 装在哪、怎么配、怎么搬、出了问题看什么。可以提到
  模块名，但不要求读者读得懂代码；命令一律给能直接粘的形式。
  只写用户要做的决定和操作：读完会因此做出不同选择或操作的留下，能帮用户做选择的读数也留、注明口径；原理、阈值、读数、实验过程
  放进 `docs/` 根下的开发者文档，手册留一句结论加链接。命令与路径默认按 `uv tool install` 装的 `finesub` 写，源码写法作补充（owner 2026-11-09）；进阶用户要用的选项与配置也留在手册。同一件事在手册里只讲全一处，别处一行加链接。选项全表、契约、重跑清理与边界规则这类要精确查的只写 `manual/reference/`（也是外部 agent 替用户操作时读的入口），`manual/guide/` 留给人看的说明与选择，一行链过去（owner 2026-12-16）。`README.md` 的「文档」一节
  链的就是这些。
- **`docs/` 根下——写给开发者和维护者的现行规范**：行为契约、算法、产物字段、测试与运维说明。默认读者能读源码，也会去读；
  术语不解释第二遍。（不按领域给整个 `docs/` 分目录，避免跨分支引用冲突；按需读取的台账/决策与实验/历史记录分别收在 `docs/ledgers/` 与 `docs/experiments/`。单份文档太大时怎么拆，见下面「写文档的规矩」第 7 条。）
- **`docs/ledgers/`——活台账与决策记录**（按需查阅）：已定取舍、不做的理由与重开条件、各领域未完成工作唯一入口。
- **`docs/experiments/`——实验基线、优化探索与历史记录**（按需查阅）：实测数据、换机基线、标定报告与已移除特性的回溯材料。

同一个话题两边都有，是正常的，不是重复：`manual/guide/resources.md` 说「模型装在哪、怎么删」，
`README_DEV.md` 说「哪些产物是记录、哪些可删、谁来删」。**分界是读者，不是主题。**

## 写文档的规矩

1. **先写给人。** 结论、限制、要人决定的放前面；只供 agent 的执行细节放末尾，标题写
   「Agent 参考，人可跳过」，长了就拆出去。
2. **只写现在成立的事。** 失效的内容直接改写，不在旧正文后面追加更正；过程与流水不进正文，
   值得留的教训写明成立条件。
3. **按名字引用。** 引用其他章节用带标题的锚点链接，同一文档内也一样。旧编号保留，但引用要带
   标题；实验、阶段 ID 带名称（「E7（分离器 worker 数）」）。
4. **plan 开头是状态块。** 标题下第一块是引用块，以 `**状态**` 开头，至少回答：做到哪、验证到哪、
   还剩什么、要不要人决定。状态变了就原地改，不追加。
5. **甩出去之前确认接得住。** 写「细节见 X」之前，先去 X 里确认那段真的在。`test_doc_links`
   只验文件、锚点和 `X.md「标题」` 里的名字落得到，验不了那里讲没讲这件事——这是语义判断，按关键词近似的假阳性高到没人会
   维护，所以它是改文档时的复核动作，不是测试。
6. **定了的事写进决策记录。** LLM 层的写进 `ledgers/llm_design_notes.md`，speech、评测与跨层的写进 `ledgers/decisions.md`：
   定了什么、理由、重开条件。follow-up 文档（`ledgers/llm_followups.md`、`ledgers/speech-followups.md`）只放开着的工作，
   不做的条目只留一行、指到它的记录（owner 2026-11-08）。
7. **开发文档以提升 agent 的工作效率为目标**（owner 2026-12-13）：衡量一份开发文档，看 agent 完成开发任务时能否以尽量少的上下文
   与工具调用取得所需的契约，且不遗漏契约；两者冲突时不遗漏优先，拿不准是不是契约的内容留在正文。正文写读文档比读代码明显省事的：一类是代码做了什么，写到实现重写后仍然成立的行为与契约一层
   （做什么、在什么条件下走哪条路、谁优先、不变量、跨模块流程、签名看不出的语义、失败与降级），不逐步转述实现；
   一类是代码里没有的：理由、否掉的方案、故意不做的事与禁止的改法。在定义处一读即知的常量、字段与签名写成
   `` `src/<路径>.py::Symbol` `` 指针；实测读数进 `experiments/`，正文留结论与链接。
   小标题带代码里的名字，让一次搜索就命中。单份文档先这样瘦身，仍超约 40 KiB、且常见任务只用其中一块时，拆成同名目录：
   索引页留在原路径（触发词 → 子文件 → 代码入口，几 KB），子文件平铺一层（瘦不动仍超限时在同一目录里再拆），地图只登记索引页（`test_doc_links` 要求索引页链到每个子文件）；
   跨主题的规则只在一个子文件写全，别处一句结论加链接。拆分在没有并行分支大改该文档时一次在 `dev` 上做完，同步全仓引用。
   拆分所得的子文件以 5–15 KiB 为宜；超过 20 KiB 的子文件须在开头的说明块中保留一行「待瘦身」（由 `test_doc_links` 校验），
   修改该文件时应一并按本条瘦身所改的章节，文件不超过 15 KiB 时删除该行。

## 文档地图

被跟踪的 `docs/*.md` 全量清单，按领域分组。每行：文档 + 一句话主题 + 状态标注。
状态标主类，两类兼有的写成 `A · 含 B`：

- **规范**——现行行为契约，改行为前先读。**项目「已完成」算规范，不算历史**
- **台账**——活的未完成项与决策记录，现状以它为准
- **设计稿**——未落地方案，只作参考
- **实验记录**——实测数据与探索过程，数字可能已过时
- **历史**——描述的东西**已从代码里移除**，只用于回溯

### 面向使用者

| 文档 | 主题 | 状态 |
| --- | --- | --- |
| `../README.md` | 用户入口：现代门面、效果对比、3 步快速开始、功能总览与生态项目 | 规范 |
| `manual/index.md` | `manual/` 自己的三级总索引（快速上手 / 完整手册 / 精确参考 + 实战示例），`test_doc_links` 盯着全量覆盖 | 规范 |
| `manual/quickstart/index.md` | 第一级快速上手总览：硬件底线与 3 步路线图 | 规范 |
| `manual/quickstart/install.md` | 第一级安装：Windows `uv tool install finesub` 与 `finesub doctor` 怎么看（其他平台、一键脚本与升级链到第二级） | 规范 |
| `manual/quickstart/setup-ai.md` | 第一级接入 AI：先确认能访问 Google，再申请免费 Gemini Key、写 `.env`（订阅与其他接法链到第二级） | 规范 |
| `manual/quickstart/first-subtitle.md` | 第一级跑出第一份中文字幕：试跑一小段、找成品 SRT、播放器加载与断点续跑 | 规范 |
| `manual/guide/outputs.md` | 运行产物：`--stage` 六阶段、文件留删分类、`-annotated.csv` 抽查、改字幕与常用重跑 | 规范 |
| `manual/guide/asr-backends.md` | 转写后端选择：`local` / `moss-local` / 云端 5 家 / `moss-diarization-aligner` 对比、Key、计费与防扣费 | 规范 |
| `manual/guide/diarization.md` | 说话人分离：`--diarize` 四档、按人导出原文、`spk` 列速查与商用许可署名 | 规范 |
| `manual/guide/chinese.md` | 中文素材：只纠错不翻译、忠实版 vs 润色版、统一简体、推荐 `moss-local` | 规范 |
| `manual/guide/side-tracks.md` | 背景媒体与直播弹幕（旁轨）：作品字幕（含 AOR）、弹幕浓缩（`--chat-condense`）、隐藏作品台词 | 规范 |
| `manual/guide/batch.md` | 批量处理：多输入、`tasks.jsonl` 清单写法、断点续批 `--resume-batch` | 规范 |
| `manual/guide/knowledge.md` | 知识库与翻译风格：条目三类、游戏专名列表、四条修改途径、风格条目、精修回喂与共享 | 规范 |
| `manual/guide/telemetry.md` | 匿名用量数据：收什么、不收什么、什么时候发、怎么看待发数据、怎么关 | 规范 |
| `manual/guide/share-server.md` | 自建共享知识库：Cloudflare 信箱形态与 VPS 服务端、签名密钥、三步审核与搬家备份 | 规范 |
| `manual/guide/models.md` | 模型一览与选型：Whisper / 分离器 / 说话人 / 本地 MOSS / 各 LLM 后端使用体验 | 规范 |
| `manual/guide/model-routing.md` | 模型路由与代理：常用配方、出厂预设、难度档与核心开关、`[api] proxy` | 规范 |
| `manual/guide/custom-models.md` | 接入自定义模型与端点：`model_catalog.toml` 与 OpenAI/Anthropic 兼容端点的最小闭环 | 规范 |
| `manual/guide/agent.md` | 用本机 AI 订阅跑：Antigravity / Codex / Claude Code / dsh / CodeBuddy / OpenCode 启用、防自动扣费与清理 | 规范 |
| `manual/guide/tuning.md` | 参数调优参考：字幕长短、停留时间、直接传视频链接与耗时参考 | 规范 |
| `manual/guide/env.md` | 环境变量与 API Key 详解：`.env` 账户加密、key 池、各家 Key 申请与 `finesub quota` 解冻 | 规范 |
| `manual/guide/resources.md` | 硬件、磁盘与维护：显卡支持与五档位、搬盘、`config.toml` 配置节总表、升级清理与卸载 | 规范 |
| `manual/guide/source-install.md` | 从源码安装：uv / pip、Linux / macOS / AMD / Intel 平台说明、补丁版 CTranslate2 安装与自检 | 规范 |
| `manual/guide/use-with-agent.md` | 让 AI Agent 替你调用与维护 FineSub：通过自然语言 Prompt 驱动外部编码 Agent（含 6 组示例）与源码任务包入口 | 规范 |
| `manual/guide/troubleshooting.md` | 故障排查速查表：按症状直达对应手册页 + 提 Issue 准备清单 | 规范 |
| `manual/reference/index.md` | 精确参考总入口（Agent 操作路由页）：硬不变量 + 按用户诉求直达各参考页的触发词表 | 规范 |
| `manual/reference/cli-options.md` | 命令行选项与配置全表：识别侧与 LLM 侧完整选项表、`[chunking]` 覆盖与对半拆窗边界 | 规范 |
| `manual/reference/rerun-and-batch.md` | 重跑清理与批量控制面：产物依赖链、完整重跑清理表、`tasks.jsonl`/`control.jsonl`/`--resume-batch` 精确契约 | 规范 |
| `manual/reference/asr-and-diarization.md` | 转写后端与说话人分离细节：补漏转、强制对齐、`moss-diarization-aligner`、`--asr-transcript`、说话人续跑矩阵与三个 pass | 规范 |
| `manual/reference/routing-and-custom-models.md` | 模型路由与自定义端点参考：出厂模型 ID、路由引擎与覆盖顺序、`model_catalog.toml` 配置键、Decisions 与窗口硬门槛 | 规范 |
| `manual/reference/agent-and-runtime.md` | 本机 Agent、运行环境与 Key 池参考：`local_agent_*`、`agent_session`、各 CLI 边界、下载镜像、`[runtime]`、AMD/Intel 细节与 Key 池规则 | 规范 |
| `manual/reference/knowledge-and-sidetracks.md` | 知识库、资料吸收与旁轨参考：`rendered/` 行文法、命令全表、`knowledge ingest` 操作规范、风格与旁轨锁定/告警恢复 | 规范 |
| `../docs-site/` | 文档站：VitePress 把 `manual/`、`examples/` 与 `CHANGELOG.md` 同步成可全文搜索的中文站（`npm --prefix docs-site run docs:build`），由 `.github/workflows/docs.yml` 发到 GitHub Pages；手册本身仍是在 GitHub 上直接可读的 Markdown，只改 `manual/`，不改生成物 | 规范 |

### 开发与维护总入口

| 文档 | 主题 | 状态 |
| --- | --- | --- |
| `../README_DEV.md` | 开发原则、资源约束、canonical artifact tree、reuse/resume 规则、agent checklist | 规范 |
| `architecture.md` | 架构地图：数据流与入口，每个模块的 owner 文档与「动它之前必须知道的」（✱ 标着有测试钉住的约束） | 规范 |
| `test-runs.md` | 跑哪些测试：什么时候跑什么、改动对应哪组测试、命令、CI 跑不到只能本机跑的两条 | 规范 |
| `testing.md` | 测试的组织方式与守卫：域标记的划分、结构守卫、测试替身、设备解析与子进程弹窗的验证手法 | 规范 |
| `data-index.md` | 数据与基线索引的**规则那一半**：三类划分、跟踪标注的口径与警告、只存在于文档的实测基线。逐条清单（含 BV 号与本机路径）在本地 `data/index.md`，不进 git | 规范 |
| `bench-discipline.md` | **动性能前先读的那一份**（短）：一个数字算数的六个条件、`tools/bench/discipline.py` 的强制项、以及「本机不是干净测量环境」这条读数前提。2026-09-03 从 `experiments/bench-baselines.md` [第一节 删掉这条规则](experiments/bench-baselines.md#一删掉这条规则别的信号能覆盖吗--不能)搬出 | 规范 |
| `ledgers/decisions.md` | speech、评测尺子与跨层工程上已经定了的事，一条一节：定了什么、理由、重开条件（LLM 层的在 `ledgers/llm_design_notes.md`）；两份 follow-up 的「明确不做」指到这里。专题文档自己的取舍一节（`asr-align.md`、`joint-asr.md`、`segmentation-gold.md` 等）留在原处 | 台账 |
| `experiments/bench-baselines.md` | 2026-08-27 换机后重取的本机基线与实验记录（第二到第二十八节，编号从「二」起，一律不重编号）。哪些结论已经关闭也记在里面 | 实验记录 |

### 语音链路（VAD / ASR / 分句 / 分离器）

| 文档 | 主题 | 状态 |
| --- | --- | --- |
| `vad-energy.md` | energy VAD 本体：处理流程、流式=内存契约、峰值 clamp 取舍、`WaveformObserver` 钩子、Python API | 规范 |
| `vad-asr.md` | VAD→ASR 组合阶段：CLI（含 `--vad-silero-assist`）、数据流、aligned JSON 字段契约、失败行为 | 规范 |
| `asr-align.md` | interval→aligned ASR：解码配置、词级映射、异常救援阶梯、覆盖率救援、语言票翻转重解与全局语言审计、输出字段语义、词首修正、组批预取（默认关） | 规范 |
| `asr-backends.md` | ASR 后端契约：解码选项只在 `asr_backend.DECODE_OPTIONS` 声明、后端拒绝未知选项、必须支持与挂能力标记两种身份、不可用时加载前报错；新后端（如 MLX）的入场条件 | 规范 |
| `mlx-refine.md` | Apple Silicon 实验性 MLX trace 后端、窗口降级与时间戳契约 | 规范 |
| `joint-asr.md` | 一体转写（`--asr`，`speech/joint/`）的开发者文档：云端三家模型实测的行为、生产补了什么、设计取舍与理由（跳过本地阶段、按话轮分句、MOSS Pro 的 Silero 定时与续调补调、声纹合并说话人、本地记账、说话人只用模型自己的标签、重叠规则只管有键的行）；本地 MOSS（为什么接与读数、开源 MOSS 的已知行为、显卡与进程状态、救援各条与阈值来历、解码器与显存、开发开关与等价重放）；改的时候容易踩的 | 规范 |
| `asr-stabilize.md` | aligned→stable：profiles/metrics/tags/CLI、时间轴格式契约、resume 规则（profile 3 pre-merge 移除的缘由记录在内） | 规范 |
| `segmentation-split.md` | 分句规范：全局 DP 打分、gap 调整、字段继承与幂等 | 规范 |
| `segmentation-gold.md` | 分割点金标准：必切/禁切/宜切判据、时间轴锚定、打分口径。审计分割质量前先读 | 规范 |
| `gpu-profiles.md` | 五档映射（`cpu`/`entry`/`standard`/`standard_large_vram`/`high`，`cpu` 是策略档）、厂商（AMD 走 `torch.cuda` 的三处差异、Apple 识别走 MLX）、`auto` 定档与上限、最大窗口实测与并发依据 | 规范 · 含实测 |
| `experiments/separator-optimization.md` | BS-Roformer 推理效率探索（E0–E11）：已采纳 AMP+编译路径、交付两模式、已否决方案 | 实验记录 |
| `diarization-findings.md` | **说话人声学能力边界的真相源**，按主题组织：各后端（默认 Nemotron-3 + vbx，2026-12-13 删掉的研究后端 DiariZen / Sortformer）的质量与人工代价、轨不等于人的四种失败、可复现性与数值敏感性、重叠、>4 人、「是不是同一个人」、分离与编码、LLM 层、尺子与测量纪律、撤回的读数。过程记录已归档（本地），第 13 节列了去哪找 | 规范 · 含实测 |
| `batch-scheduler.md` | 三 bin（download×2 / asr×1 / llm×2）的并发语义、llm bin 准入、运行期队列面与控制面、`--resume-batch` 与批次身份、产物唯一性、失败与中断语义。`scheduler.py` / `batch_state.py` 的 owner；2026-09-03 从 `experiments/wt-parallelism.md` 整节搬出 | 规范 |
| `ledgers/speech-followups.md` | speech 侧未完成工作的索引（对称于 `ledgers/llm_followups.md`）：开着的工作按说话人分离、识别与稳定化、一体转写、硬件与分发分组，每条一行；定了的（不做、暂缓，一条一行，指到 `ledgers/decisions.md`）；搁置的小项（还开着、但次要、没有触发证据）。⚠ **公开侧的状态以本文为准**（状态只写在这里、只改这里）；逐项证据、判据与展开在维护者的本地计划里（那里的状态格是注明日期的历史，不同步），不随公开快照发布 | 台账 |
| `experiments/wt-parallelism.md` | 单文件 WT 分片（已移除）：回溯点、仍成立的结论（asr 恒 1 的并发实测依据、stdio 背压根因、intra-op 线程预算）。**现行 batch 契约已搬去 `batch-scheduler.md`** | 历史 |
| `experiments/wt-refine-handoff.md` | CT2 WT refine 研究交接入口（已合入 dev）：一页结论、当前实际行为、研究过程、P0–P3 待办（算法契约在 `wt-refine-port.md`） | 台账 · 含实验记录 |
| `wt-refine-port.md` | WT refine→FW/CT2 详细算法契约、multi-audio batch 设计与档位表、质量实测 | 规范 |
| `experiments/wt-refine-validation.md` | 13-group 信号与局部隔离验证结果 | 实验记录 |
| `gemini-transcribe.md` | 外部转录模型 Gemini Transcribe 1（生产 `--asr gemini-transcribe`）与前一个模型 35t 的调用规则：两条通道各自的配额与撞限形态、单次请求的 TPM 上限、互斥开关、按词数切窗、Live 的四条必须、拿它做仲裁的纪律；生产的切窗（每窗至多 540 s、切在停顿上）与补漏转在 `joint-asr.md`，按词数切窗是调查时的做法 | 规范 |

### LLM harness

| 文档 | 主题 | 状态 |
| --- | --- | --- |
| `llm_harness_behavior.md` | LLM 运行时 canonical 总入口，是一页索引：跨主题硬红线，加「触发词 → 主题文件 → 代码入口」表。主题文件平铺在 `llm_harness_behavior/`，由索引页链到，不在这里逐个登记 | 规范 |
| `llm_harness_routing.md` | 路由 dev 侧：模型事实/池/路由链、thinking 档位换算、模型配置与限流。使用者向见 `manual/guide/model-routing.md`、`manual/reference/routing-and-custom-models.md` | 规范 |
| `llm_harness_research.md` | 本地检索代理（Exa→Parallel→Nimble→Tavily→Gemma4 grounded 降级链）、准备任务（一条对话，按轴收放请求通道；取代了旧的 r1/r2 两轮）、超长素材分块调查 | 规范 |
| `llm_local_agent.md` | Agent 执行后端唯一入口：各家 one-shot transport 契约、durable task 协议、tier 冻结、会话档位接线（[§12.1 会话形态](llm_local_agent.md#121-会话形态四档已决定什么还差什么接在哪)） | 规范 |
| `llm_agent_tool_protocol.md` | agent 工具化协议现行规格：工具表与 request id、必读块台账、审计包、各家 driver 接线 | 规范 |
| `experiments/llm_local_agent_experiments.md` | 长驻会话准则与实测：会话复用 A/B、缓存写入门槛成因与复测、Claude Code 反向信号 | 实验记录 |
| `llm_local_agent_runtime.md` | 执行环境卫生：episode 落点、capsule 是一次性 episode、滚动上限 20 与清理 | 规范 |
| `llm_local_agent_agy.md` | agy 专属：catalog 行、音频必须容器化、视频分辨率不可调、`read_file` 准入硬门 | 规范 |
| `llm_prompts.md` | prompt 模板/碎片、`prompt_compose` 组装表、PROMPT_VERSION 语义 | 规范 |
| `ledgers/llm_design_notes.md` | LLM 层的架构意图与决策记录：路由 durable 决策与理由、预算公式推导、知识更新、行文法 v3、三个 pass 等各项「…的决策记录」，`ledgers/llm_followups.md`「明确不做」各条的理由与重开条件，已退役的 capability tier，口语颗粒的取舍，实测沉淀的 harness 原则（speech、评测与跨层的在 `ledgers/decisions.md`） | 规范 |
| `ledgers/llm_followups.md` | LLM 未完成实验/设计唯一入口：按 harness / Agent / A/B / 知识库 / 前端分节，每条一行、带触发条件或重启前提；不做与暂缓的只留一行指到决策记录，次要的在末尾「搁置的小项」；已完成项不留正文（2026-09-02 整理前的原文在维护者的本地归档里） | 台账 |
| `knowledge.md` | 知识库一切：结构、`--knowledge` 三态、feedback v3、统一更新、风格条目、条目的长度与子条目；两个翻译台账已退役（留着退役记录） | 规范 |
| `provider-adapters.md` | 自定义 provider（OpenAI-compat/Anthropic 纯文本）：adapter 契约，与一份 2026-08-11 的供应商行为调研 | 规范 · 含实验记录 |
| `prompt-iterate.md` | 纠错 prompt 迭代方法论：定位与唯一机制、四变体、session_replay 协议、失效模式 | 规范 |
| `session_replay.md` | replay 协议：3 个 session（`correction` / `prepare-task` / `correction-request`）的 fixture/validation 契约、补中间态落盘 | 规范 |
| `experiments/merge-calibration.md` | 合并软门槛标定：默认不并、gap/字数先验、flash-lite thinking=0 | 实验记录 |
| `experiments/llm-token-usage.md` | LLM 阶段各任务的 token 用量（Hydrogen medium 为参考）、按 Hydrogen 价格加权与参考金额、粗估公式与 `tools/llm_usage/` 估算器；未发布，等遥测校准 | 实验记录 |
| `experiments/llm-harness-calibrations.md` | `llm_harness_behavior/` 各主题文件引用的实测读数：fast 首条消息多算量、超时与熔断调用次数、修复轮与两档重试通过率、退化重做触发率、整窗 / 译文错位与占位答案的检测标定、三个 pass 花费倍数、只纠错、说话人裁判、旁轨与弹幕浓缩的读数 | 实验记录 |

### 分发、前端与跨前端

| 文档 | 主题 | 状态 |
| --- | --- | --- |
| `reporting.md` | `finesub.reporting` owner 文档：八个事件契约、级别与 renderer、各阶段上报口径、LLM 段事件词表 | 规范 |
| `download-routes.md` | `finesub_bootstrap` 下载族 owner 文档：地区解析、镜像降级、cn lock 约束、marker 四态、续传 | 规范 |
| `ct2-distribution.md` | patched CT2 打包与分发（面向维护者）：自包含 wheel、为何发 Release、CI 多平台构建与发布（macOS CPU / Linux CUDA / Windows CUDA / ROCm）、资产不覆盖、CUDA 主版本边界 | 规范 |
| `telemetry.md` | 用量遥测的开发者文档：数据从哪来、去敏的规矩、按运行采集的口径、发送、加字段时改哪里。用户向在 `manual/guide/telemetry.md`，收集端在 `deploy/telemetry-worker/README.md` | 规范 |
| `cross-frontend-lease.md` | 跨前端租约（已完成）：user-data 闸门、独立租约、sidecar、崩溃判活；[§4 已定的问题与边界](cross-frontend-lease.md#4-已定的问题与边界) 是三条已定的不做与一条并发说明 | 规范 |

### 私有笔记：`plans/`、`archive/`、`reports/`

这三个目录在 `dev` 上被跟踪（worktree 与 clone 都拿得到），但由 `scripts/publish-main.ps1` 的
`$PrivatePaths` 从每次公开快照里剥掉，公开 clone 里没有，**因此不进上面的地图**，公开文档也不点名、
不链接里面的文件（`test_doc_links.py` 既不扫它们的链接、也不要求它们进地图）。

- `plans/` 放进行中的计划与四份私有台账（外部对照的证据、重构押后项、已结案计划的去处、随发版要做的事），索引在仓库根的 `AGENTS.local.md`。
  计划结案时先蒸馏，再删掉，原文从 git 历史取回；只有原文本身还要回查的（例如 owner 原话锚点仍是裁决依据）才挪进
  `archive/`，并在开头写明为什么留、现在该读哪里。
- `archive/` 是退出日常指导、但原文还有回查价值的旧材料，`reports/` 是调研与实验报告原件。

分界线：`docs/` 根与 `ledgers/`、`experiments/` 放**公开的契约、活台账与实测记录**。所以 `ledgers/llm_followups.md` 与 `ledgers/speech-followups.md`（都是「还没做的是哪些」）
随公开快照发布。一份私有笔记只要还有公开侧要读的东西，就先按现有体裁送回家：现行行为进规范、
未决进台账、踩坑进规范的 ⚠，仍约束后续修改的取舍理由（为什么这么做、为什么不做 X 及其前提）进 owner 文档。往里迁文档前也一样，先把仍然成立的事实提回被跟踪的
公开文档，同一次修好断链。

## 找东西

两份索引，两个读者。**本文件的地图**是全量清单：每份被跟踪的 `docs/` 文档一行，写主题与状态，给做文档维护的人，
也是 agent 找冷门文档的地方。**仓库根的 `AGENTS.md`** 给 agent：只有按任务找入口的短表，加少量**判断提示**
（唯一入口、状态异常、踩坑）与「要翻代码才找得到」的几处。分界写死：**全量清单与描述只在这里，判断提示只在
`AGENTS.md`**；模块级的「动它之前」在 [`architecture.md`](architecture.md)。

除本文件自身外，被跟踪的 `docs/` 下的每一份 md——**根目录、`manual/`、`ledgers/` 与 `experiments/`**——都应当出现在上面的地图里（路径按相对
`docs/` 写，例如 `manual/guide/env.md`、`ledgers/decisions.md`），`test_doc_links.py` 盯着这一条。
