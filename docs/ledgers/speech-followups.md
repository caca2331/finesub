# speech 侧未完成工作（索引）

语音链路（VAD / ASR / 分句 / 分离器 / 第二模型 / 说话人分离 / 一体转写）还没做的事，一处看全。与
[`llm_followups.md`](llm_followups.md) 对称：那份是 LLM 侧的唯一入口，这份是 speech 侧的。

> ⚠ **状态只写在这里。** 第一节就是现行状态，改状态**只改这里**。
> 逐项证据与判据在维护者的本地计划里（**不随公开快照发布**）；
> 那边的状态格记的是**注明日期的判定，不再随进度更新**，所以两边不需要同步。

说话人分离的能力边界、失败模式与实测结论在 [`../diarization-findings.md`](../diarization-findings.md)，用户向说明在
[`../manual/guide/diarization.md`](../manual/guide/diarization.md)。

## 开着的工作

每条一行：状态、一句话现状、触发条件或下一步、去处。定了不做或暂缓的在[定了的](#定了的不做暂缓)，次要、没有触发证据的在[搁置的小项](#搁置的小项)。

### 说话人分离

| 项 | 状态 | 现状、触发条件与去处 |
| --- | --- | --- |
| **按时段给身份** | 没开工 | 轨会中途换主人 |
| **给本机声学任务的轨起名字，改由 agent 做** | 要做（owner 2026-12-14） | 手册[`asr-and-diarization.md`「说话人分离续跑矩阵与标名规则」](../manual/reference/asr-and-diarization.md#说话人分离续跑矩阵与标名规则)现在教用户在 `-diar-rows.json` 里逐行手写 `speaker.labels`：文件按行排、没有行号，一个人几百行要逐条写，而且 `spk` 列改成按出场编号（`s1`…）之后，显示编号与 rows 里的内部 `track` 对不上。云端任务开了裁判已自动显示名字，这条路只剩本机声学任务用。要做的：`agent-tasks/` 加一份按轨批量写名字、再重渲染 `spk` 列的任务说明；成品写一份显示编号到内部轨号的对照，agent 才找得到行；手册那条改成一句「让 agent 按它做」。同一次把手册里更适合 agent 读的内容（逐字段的 JSON 写法这类）拆出去，手册只留给人的 |
| **裁判的拆行、补字、插行** | 带音频的说话人裁判在生产里开着收数据 | 补出的行不改显示（[`llm_design_notes.md`「带音频裁判不再优化，补出的行不按听到的起止显示（owner 2026-12-06，长期搁置）」](llm_design_notes.md#带音频裁判不再优化补出的行不按听到的起止显示owner-2026-12-06长期搁置)）；与纠错的分工在 [`llm_followups.md`](llm_followups.md) |

### 识别、稳定化与时间轴

| 项 | 状态 | 现状、触发条件与去处 |
| --- | --- | --- |
| **silero 辅助的「无声段切除」切掉安静真话** | 等触发（owner 2026-10-06） | 触发条件：再收到一例安静单人素材整句被切的反馈，或手头攒到 3 份以上这类素材。病例、触发面与改的方向在 [`decisions.md`「silero 辅助的「无声段切除」暂不改」](decisions.md#silero-辅助的无声段切除暂不改等触发2026-10-06)；脚本、逐份表与听审清单在本地 `data/silero-carve-surface-2026-10/` |
| **CPU 全链路跑完之后收尾挂死** | 等复现（2026-09-08 一次，未定位） | 现场：`--device cpu --gpu-tier cpu` 跑完 11.1 分钟素材，aligned 已完整序列化进 `.part`（157 段、`total_sec` 725.8），之后进程 0% CPU、95 线程、5.2 GB 常驻挂了 57 分钟，`.part` 始终没被 rename；杀掉之后 `.part` 内容完好可用。下次复现直接开 `ASR_STALL_WATCHDOG_SEC=60`（日志落点 `ASR_STALL_WATCHDOG_LOG`），它周期性 dump 全线程栈。证据只缩到「aligned 写完之后的收尾」：最后一条产出是 `peak_mem exceeds the cpu tier limit` 告警，之后只剩 `watchdog.disarm()`（join 有 2 s 上限）与 `os.replace`，都解释不了一小时。别照 `ct2-patches/README.md` 的「Ruy 析构死锁」直接归因：同一趟里 `model_pool.close()` 已经成功过一次 |
| **被墙时仍会逐次等超时的语音侧加载** | 记一笔（2026-11-09） | Hugging Face 上的模型加载（分句模型、`--asr-aligner` 的对齐器；都经模型清单取，分句模型一次失败之后本进程不再试）没接连不上的判定；现行判定只管 API 调用与下载（[`../llm_harness_behavior/transport-and-timeouts.md`「连不上的 Host 与代理隧道」](../llm_harness_behavior/transport-and-timeouts.md#连不上的-host-与代理隧道)）。35t Live 的 websocket 与 urllib 调用拆不开 connect 时限，定了不动（[`llm_design_notes.md`「连不上的 host 与离线 tokcount 的决策记录」](llm_design_notes.md#连不上的-host-与离线-tokcount-的决策记录2026-11-09)） |
| **CT2 的窗口在完整段之后跟一个 EOT 结尾的尾段时整窗退回 teacher-force** | 记一笔（2026-12-11，审外部 PR 时读代码查出，未实测） | 补丁 0008 的 trace 为这个尾段多给一个 span（[`../wt-refine-port.md`](../wt-refine-port.md) 里「最后一个 early-EOT span 也会单独 flush」只在 trace 层成立）；faster-whisper 的切分却丢掉这个尾段、回到最后一个词的结尾重解，`_align_pending_segments` 见 span 比段多一个，整窗改走 teacher-force。这类窗口里前面完整段的 one-pass 结果也一起作废，改用 teacher-force 的词时间，多花一次对齐的时间，不丢字。MLX 后端（在审的 PR）在同类窗口上不建这个 span、走 one-pass，两边的回退率在这类窗口上天然不同。修法候选：Python 侧丢掉多出来的这个 span（执行形态，A 类）；让 CT2 保留尾段是改分段（B 类，先定指标）。再看：要比两个后端的回退率，或 teacher-force 的耗时成了问题 |

### 一体转写

现行行为在 [`../joint-asr.md`](../joint-asr.md)。

优化的主要对象是本地 MOSS 与一次转一大段的 API（MOSS Pro、MAI2），35t 次要（owner 2026-11-19）；换成 Gemini Transcribe 1 后照旧（owner 2026-12-15：「T1从质量上来看，有了一些进步，但算不上很大的跃进」）。所以实验要砍范围或额度时先砍 Gemini 的格；Gemini 的读数照报，但不拿它替别家做决定。

| 项 | 状态 | 现状、触发条件与去处 |
| --- | --- | --- |
| **MAI2 按自己的标签切开的短行，改标成同一人后不再合回** | 要做（owner 2026-12-17：「这个 DP 的拆行以及 LLM 合并那边的合并规则，稍后再处理」） | MAI2 返回的 phrase 本身就在它自己的说话人标签变化处断开（提瓦特放送局一集：3,454 处断在换标签处，同标签只 36 处）；我们的行 DP 把这些接缝的 98% 留作切点（接缝奖励 4.5，接缝处切开的代价 −3.5 抵得过短行罚分的上限 3.5，所以 DP 从不跨接缝合并）；MOSS 之后把两边改标成同一个人，也不再合回，于是留下成串的一两字短行。agent 提的方向（未定）：MOSS 改标之后，按新标签重新判一次这些接缝能不能合。LLM 侧的合并规则已先做完（短碎片在前在后都能并，[`llm_design_notes.md`](llm_design_notes.md)「语气词档位与短碎片合并的决策记录」），这一项量的时候以它为基线 |
| **Vercel 能关掉脏话过滤之后，删掉 Fish 补字** | 待触发（owner 2026-12-22：「以后如果发现 Vercel 增加了对应的开关的话，这一处就可以不需要了」，所以补字也不再深入研究、不加单独的开关） | 触发：Vercel 网关的 `providerOptions.azure` 收 `profanityFilterMode`（现在带上就回 400）。做法：`mai2.vercel_body` 带上 `UNMASKED`，删掉 `fish.py`、`mask_fill.py` 与它们的接线、测试和文档；`masks.py`（星号当成字来分行）留着，旧缓存与别家的打码仍要用。现行为见 [`../joint-asr.md`「打码的词」](../joint-asr.md#打码的词) |
| **MAI-Transcribe-2.5 的行边放宽与单行过长** | 候选（2026-12-03） | `MAI2_EDGE_PAD`（每行两头各放 0.1 s）的理由是 2 每字恒 79 ms、行首晚行尾早；2.5 的词时长中位数约 0.12 s，日语独白一段上含放宽的行首早约 0.11 s（原始几乎准时），电话上行首仍偏晚，证据只有一段。2.5 的单行过长的行在多人节目与电话上多了约三成，原因没查。触发：再有 2.5 的人工计时素材，或用户反馈行首提前、行偏长。读数见 [`../joint-asr.md`](../joint-asr.md) 的 MAI2 一节 |
| **`moss-diarization-aligner` 的声纹置信标在生产裁判上没量过** | 待触发（2026-12-15 接进生产时记） | 「低」档标（[`../joint-asr.md`「给别家的行配说话人（`--asr moss-diarization-aligner`）」](../joint-asr.md#给别家的行配说话人--asr-moss-diarization-aligner)的取舍表）只在 Muse Ember 上量过收益，阈值 −0.20 与说明段里的比例（七成挂错、挂错时「像」约九成指对）取自同一批 22 个任务；生产默认的裁判（Hydrogen）没跑。样本外只有不经裁判的标记读数（line-flags 测试集：「低」74% 挂错，挂错时「像」81% 指对，说明段的「约九成」偏高，没改是为了保持量过的那段 prompt）。要做：新素材或给 line-flags 测试集配第二套行，先把切窗规则写死（不看真值、不看标记密度），不带标与带标两臂在 Hydrogen 上各一轮，约 160 次调用。**触发**：换生产默认的裁判、改说明段，或见到 aligner 任务的裁判照「像」改错 |
| **重叠 cue 的合并规则按 ASR 再调，英文的门控** | 候选（2026-11-24） | 三个门槛与句末门控是在 MAI2 的 11 个日语窗上挑的；Scribe 很少把一句话切给插话，门控之后几乎不合；门控去掉的里也有漏合（「けど。」）；英文的半角「.」是照日文类推，没量过。`moss-diarization-aligner` 上放宽停顿门槛（0.1 → 0.3 s）与用 MOSS 自己的信号（前一段写完时接着写对收段的 log 概率差 κ，两段合写对分写的 log 概率差 Δ）替代或补充停顿与插话两个门槛，在 MAI-2.5 的日语电话上都没量出好处，没改（owner 2026-12-09）；Scribe、35t 的行上值不值得量没定 |
| **多人同时说话处的词时间戳偏差** | 以后再说（owner 2026-11-24 记下） | 不给重叠的 ASR 在几个人同时说话处给的词级时间戳天然有偏差，可以试着校准：MOSS 不给词级时间戳，但它的段时间、强制对齐、声学边界这类手段都可以研究。与 `moss-diarization-aligner` 分开的另一件事 |
| **`moss-diarization-aligner` 的行内换人拆行（S'+）与插话行改标只在日语上量过** | 观察（2026-12-15 接进生产） | S'+ 与两条改标规则（P-root、A A B → A B B）的门槛都是在 hina 的 MAI-2.0 行与 CALLHOME 日语电话上选、验的；MAI-2.5（生产今天的 `mai2`）的行上粘连与这两种插话形状有多常见没量过（A A B → A B B 在 hina 的 MAI-2.5 行上一次没触发），别的语言照样跑、不另设闸门。S'+ 让对齐那一步变慢：生产代码在 hina 4 集上约是不拆时的 1.65 倍，只当参考（owner 2026-12-11 定不另量，别的转写跑起来时他自己看）。触发：别的语言或 MAI-2.5 的行上出现成批的误拆、漏拆或改错，或对齐耗时成了瓶颈。现行行为在 [`../joint-asr.md`「给别家的行配说话人」](../joint-asr.md#给别家的行配说话人--asr-moss-diarization-aligner)，S'+ 的取舍在 [`decisions.md`「`moss-diarization-aligner` 拆开两个人粘成的一行」](decisions.md#moss-diarization-aligner-拆开两个人粘成的一行s2026-12-12) |
| **`moss-diarization-aligner` 现转的行在 GPU 道上等 API** | 观察（2026-11-24） | 批处理里这个后端走 GPU 道，第一步调 API 的几分钟也占着它（`GPU_LOCK` 只包第二步，等的时候卡是闲的）。成了瓶颈再把第一步挪到网络道 |
| **Gemini Live 补长空档：取字截短、Gemini 挪走的句子**（量自 35t） | 不再修（35t 自身的局限，owner 2026-12-04：「适当的做一下就好，毕竟3.5T 本身也不是主要路线」） | 已修两处（2026-12-04）：`live.py` 先发 60 s、其余按 3 倍实时，几分钟长的空档不再在回答中途被 1011 断开；强制对齐器把 Live 补回的几秒文字摊到远离人声处时（hina-70 一个字摊 44 s，真正的位置在 310 s 前后），空档长过 60 s 时补字从第一个每字超过 1 s 的单元起不插（`gemini_transcribe._unspread`；短空档里同样的拉长多是句尾一个字，补得对，不截）。试过不修的：长空档改交 35t 标准调用重问（`on` 也花每天的请求数），三处 100–500 s 的空档重问回来都只有两头那几句，35t 漏掉的还是同一段，撤回。剩下两种：① 取字截短：宽窗的长回答按 35t 两边已有的字定位，右边取回答里最早一个 ≥ 2 字的匹配（`repair.anchored`），电话里「うん」「そう」到处都有，callhome-2096 第一处空档（4–182 s，Live 回了约 1160 字）只插进开头 23 个单元，第二处（184–485 s）判成 unheard。② 35t 把长段静音之后的头几句放到文件开头（hina-70、73）或晚 180 s（callhome-2096），那几句留在错的位置；Live 在原处补回的那几句被对齐器摊坏、按上面的截断不插，所以那两集不再重复；不对齐（`--asr-aligner off`、只装 `[cloud]`）或对齐器排对了位置时仍会补第二遍。再看：35t 成了主要路线之一，或长段漏转在用户反馈里常见。修法候选：长空档在停顿处切成一两分钟分别问 Live；右边的锚从回答尾部找。产物在主 checkout 的 `data/asr-table-2026-12/g35t-live/`（hina-70、73、callhome-2096；重问那一版在 `g35t-live-reask/`，一口气发送的在 `g35t-live-burst/`） |
| **Gemini 整窗不带说话人的声纹配人**（量自 35t） | 默认关，待判 | `repair.SPEAKERLESS_BY_VOICE`（不是用户选项）：读者包看不见说话人，要在有逐行说话人真值的整集上、碰上整窗不带说话人时判；判完删掉这个开关（[`../joint-asr.md`「退化的修补」](../joint-asr.md#退化的修补)） |
| **Scribe 的三个没试的旋钮** | 候选（2026-11-11） | keyterms：把知识库里的人名、专名送给 Scribe（另加费，价目表 $0.05 / h 与参数说明 +20% 不一致）；两条触发（专名漏写率比 MAI2 高 1.5 倍、输窗里专名听错占 1/3）都不成立，只在 hina 对 MAI2 的输窗里专名占 6 / 16。要试先重转 hina 3 集 + 中文 1 份（约 3 h）。`diarization_threshold`（默认约 0.22）调低可能分开 CALLHOME 两通只给一个标签的、hina-70 并掉的人，要重转，文字也会变。服务端切段（>8 分钟的文件切最多 4 段）的接缝没定位，hina-73 那次坍缩是不是在接缝上不知道；owner 2026-11-21 定相信服务端的切分（「可以相信服务器上的切分的处理已经是他们优化过了的了」），这一条不再查 |
| **ElevenLabs 免费档没实测的两件** | 不专门测，遇到再看（owner 2026-11-11） | 免费档的订阅接口给刷新时间已实测（2026-11-11）；每小时积分按 2222 起算，owner 认可这个量级、由调用后的修正兜着。没测的：调用刚返回时已用积分是否已更新（没更新时只是不修正换算率）；额度用完时转写接口回什么——429 现在按限流重试三轮后报错停下、不换 key，若它表示额度用完，没开 User: Read 的 key 会让任务停下而不是换下一把。哪次真碰到，看那次的报错与 `.state` 的 `cloud_asr` 里 `elevenlabs/scribe_v3/<key>` 一行（[`../joint-asr.md`](../joint-asr.md) 的设计取舍表里 Scribe 的 key 池一行） |
| **MOSS Pro 的空档补调停在半路时，剩下的不再补** | 没见过，不修（2026-11-21） | 本地 MOSS 的补转窗出过这种，已修：剩下的当新空档再补（[`../joint-asr.md`「本地 MOSS 的救援」](../joint-asr.md#本地-moss-的救援)）。MOSS Pro 每个 ≥30 s 的空档只补调一次，补调自己停在半路时剩下的不再问；本机缓存里 10 次补调没有一次是写了一部分又停的（6 次空答，在音乐与静音上），而再问要花额度（owner 2026-10-30：只补检测得到的缺陷）。同类的结构错误（段间多空格、段中 EOS）在 MOSS Pro 上看不到：回答是服务端解析好的段，`text` 由段拼成，服务端丢的段只以空档出现、由补调接住。再看：补调回来的段停在空档结尾前 ≥30 s、剩下那段 Silero 听到 ≥3 s 说话 |
| **MOSS 段内的字时间把句末停顿放偏，分句模型多切的那一刀落在上面** | 没修（owner 2026-11-19：「那是时间戳精度要修的，与分句关系不大」） | 分句模型让 MOSS 两家的行多在句末切开，新切点两侧的行边有一部分误差 > 0.5 s 或早开、晚收 > 0.3 s：日语留出集 15 条、中文 4 源 18 条（MAI2 尺子，中文 17 条在 Silero 定时的段里），对齐器与 Whisper 重定只管送去对齐的长段，管不到这些。再看：要动 S5b（Silero 在段内按字分配时间）的时候；读数在维护者的私有报告里 |
| **MOSS 把几个人同时说的话排成先后** | 没有修法 | 11 窗人声剪段里约 12 行：几个人一齐说「ありがとうございます」被 MOSS 排成三段先后，最后一段 24 字只剩 1.48 s。是 MOSS 自己的段时间，段外的事对齐器管不到 |
| **写错语言的段：切半重问与换引擎补段没在真实坏样本上验过** | 待触发（2026-12-22 接进生产时记） | 切半重问对真的 MOSS Pro 有没有用没量过（没有额度，也没有坏样本；原样重问已知的两例都没救回来）；MAI2、Scribe 当 `--asr-fallback` 只有单元测试，Gemini Transcribe 1 只在 hina-67 一份上试过。触发：再碰到这种失败，或 MOSS Pro 有了额度。多数用户不会配两家后端，换引擎先保持现状（owner 2026-12-22）。现行行为见 [`../joint-asr.md`「写错文字的块怎么重试」](../joint-asr.md#写错文字的块怎么重试) |
| **整份输出为空时不报错** | 候选（2026-12-09） | MOSS Pro、`moss-local` 整份输出为空时只打一行 `SRT contains no segments`，任务照常完成。音乐基准上出现在纯歌单素材（MOSS Pro 中英歌单的原始回答为空，`moss-local` 英文歌单解析失败）。做法候选：整份为空而语音检测或唱歌检测有足够的声音时打 `Warning:` |
| **Qwen 分窗拼接没认出错位的重复段** | 候选（2026-12-09，只见一例） | 音乐基准英文「说话—歌—说话」那份：一窗把歌后约 30 s 的说话提前约 60 s 写进歌的时段，下一窗又在正确时间写了一遍，SRT 里这段话出现两次，拼接的去重没认出（时间对不上）。再看：再见到一例，或用户反馈 Qwen 有重复的话 |
| **Whisper 重定偶尔整段解不出** | 没查 | MOSS Pro 一份中文讲座送去对齐的 66 段里 3 段报 `word token groups do not consume the decoded text tokens`（`fw_refine.align_span_words`），按设计留对齐器的时间、`aligner_whisper.decode_error` 记第一条。再看：这类段多起来，或要让 Whisper 也接住它们的时候 |
| **Whisper 重定、Gemini 的强制对齐与分离器、本机 Whisper、说话人分离混跑的批没有实测** | 观察（2026-12-07；Gemini 的对齐 2026-12-16 进门） | 单个任务里的耗时与显存已实测（[`../joint-asr.md`「设计取舍」](../joint-asr.md#设计取舍)里强制对齐那一行：30 分钟日语素材 32 s，显存在对齐器卸掉之后多约 2.2 GiB）；与分离器、本机 Whisper、说话人分离同批时只有 `GPU_STAGE_GATE` 闸门的单元测试，没在真实的混合批上看过排队多等了多久、有没有撞显存。再看：下一次在卡上跑带 `--asr moss-local` / `moss-pro` / `gemini-transcribe` 的混合批时顺手记 |

### 硬件与分发

| 项 | 状态 | 现状、触发条件与去处 |
| --- | --- | --- |
| **encoder flash attention 在 RTX 30 / 40 上的实卡验证** | 等拿到这两代卡的验收记录 | 开着时的正确性只在 RTX 5070 Ti 上验过（走 compute_90 PTX 的 JIT）；RTX 30 / 40 跑的是 flash kernel 的 sm_86 / sm_89 SASS，从没执行过，而它们正是默认开的主要用户（owner 2026-10-10：照现状发、在 CHANGELOG 注明）。做法：同一段特征分别开 / 关 flash 调 `encode()`，比 encoder 输出的余弦与最大差，应在 fp16 噪声量级（RTX 5070 Ti 上 cos 0.99958）；再跑两份夹具看文本 |
| **分离器 AOTI 构建期间，同进程的 SDPA 只剩一个后端** | 记一笔（2026-11-13，修 issue #19 时查出） | 构建包时 `sdpa_kernel` 罩住 export 与 compile，这段时间里同进程别处的 SDPA 调用（例如批处理里与之重叠的 Qwen 裁判）只看得到那一个后端，可能报 `No available kernel`。只在还没有包、要首次构建的那一趟才有这一窗；运行期已改成直接调算子（[`../experiments/separator-optimization.md`「E8：在编译路径上复测此前被否的 E1–E3（2026-08-03）」](../experiments/separator-optimization.md#e8在编译路径上复测此前被否的-e1e32026-08-03)）。**触发**：有人在首次构建的那一趟里报这个错 |
| **多张 Intel 卡时的「更大的卡」提示** | 等真机（2026-11-13） | 程序总用 0 号 Intel 设备，核显排在 Arc 独显前面时分离会落在核显上；AMD 已有一次性的 `amd-device-choice` 提示（[`../gpu-profiles.md`「厂商：AMD 与 Apple」](../gpu-profiles.md#厂商amd-与-apple2026-09-17)），Intel 还只在手册里写了 `ZE_AFFINITY_MASK`。做法照 AMD 那条，但两张卡的枚举顺序与 `total_memory` 读数要在真机上看过才写得对。**触发**：拿到有两张 Intel 卡的机器的验收记录或反馈 |
| **声纹与 Silero 改掉 TorchScript 格式** | 要做，升到 torch 2.16 之前（2026-12-24） | torch 2.16 删了 `torch.jit.load`，这两个模型的权重就是 TorchScript，不换就最高到 2.15。可走 `torch.export` 或 ONNX；换完要重核声纹余弦与 Silero 分段。2.15 起也没有 cu130 构建，那时连补丁版 CTranslate2 要不要重编一起看（[README_DEV「torch 版本范围」](../../README_DEV.md#torch-版本范围)） |
| **Intel 的 torch 停在 2.11** | 等有 Intel 卡的人跑一次（2026-12-24） | 索引上有 2.14.1+xpu 与配套包；`[asr-win-xpu]` 没跟着升，因为现在这版在真卡上跑过、新版没有 |
| **Mac 上本地 MOSS 的行时间少一步 Whisper 重定** | 候选（2026-12-23） | 长段只做强制对齐，它没把握的边界不再由 Whisper 重定（那一步要 CUDA 的 CTranslate2）。9 份素材上文字相同的 3517 行对 Windows：起点差超过 0.1 s 的 6.5%、超过 0.3 s 的 2.1%。要补就看 MLX Whisper 或 CTranslate2 的 Apple GPU 后端能不能给出同样的逐 token 对齐 |
| **CTranslate2 的 Apple GPU 后端能不能取代 MLX Whisper** | 候选（2026-12-23） | CTranslate2 4.9.0 起有实验性的 `device="mps"`。它若能带上我们的补丁，就能把 beam、批解码与上一行缺的重定带回 Mac，少维护一个识别后端。先用官方 wheel 试跑一段看速度，再决定要不要移植补丁 |
| **AMD 的 CT2 变体** | 等反馈 | 收到验收记录或问题报告怎么办、下次升级上游 CTranslate2 时没人反馈就删哪些，都在 [`decisions.md`「AMD 的 CT2 变体」](decisions.md#amd-的-ct2-变体盲编也发布没人反馈就在下次升级-ct2-时删2026-09-17) |

## 定了的（不做、暂缓）

每条都是量过或核实过之后定的。每条一行：定了什么 → 它的决策记录；理由与重开条件只写在记录里，动手前先读。

- 分离器分块权重改三角权重（已撤回），以及 FP8、手写 GEMM、真 batch、换 checkpoint、TensorRT、16 kHz 分离 → [`decisions.md`「分离器分块权重不改三角权重」](decisions.md#分离器分块权重不改三角权重2026-08撤回)
- 歌声的补救：用唱歌检测、不分离人声，门槛 10 s，本地 MOSS 不走 prompt，歌的重问余量与 Qwen 不发人声 → [`decisions.md`「歌声的补救用唱歌检测，不分离人声」](decisions.md#歌声的补救用唱歌检测不分离人声2026-12-10)
- 把 Silero 提升为基础检测器 → [`decisions.md`「不把 Silero 提升为基础检测器」](decisions.md#不把-silero-提升为基础检测器2026-08)
- Silero 换 6.3 → [`decisions.md`「Silero 停在 6.2.1，不换 6.3」](decisions.md#silero-停在-621不换-632026-12-24)
- 向 Whisper 主解码器注入术语（`initial_prompt` / `hotwords`）→ [`decisions.md`「不向 Whisper 主解码器注入术语」](decisions.md#不向-whisper-主解码器注入术语2026-08-31)
- 拿外部 DER 数字当目标 → [`decisions.md`「不拿外部发表的 DER 数字当说话人分离的目标」](decisions.md#不拿外部发表的-der-数字当说话人分离的目标2026-08)
- 凭机器参考的 CER 给 ASR 底座定级 → [`decisions.md`「不凭机器参考的 CER 给 ASR 底座定级」](decisions.md#不凭机器参考的-cer-给-asr-底座定级2026-09-07)
- 靠改 Whisper 权重修幻觉、复读、提前收尾与时间戳 → [`decisions.md`「不靠改 Whisper 权重修幻觉、复读、提前收尾与时间戳」](decisions.md#不靠改-whisper-权重修幻觉复读提前收尾与时间戳2026-11-07)
- 往 CT2 加 CUDA graph capture → [`decisions.md`「不往 CT2 加 CUDA graph capture」](decisions.md#不往-ct2-加-cuda-graph-capture2026-08)
- 靠第二模型比字删疑似幻觉、证据一两个字不算否决、删极短复制段 → [`decisions.md`「疑似幻觉不靠第二模型比字删除，也不删极短复制段」](decisions.md#疑似幻觉不靠第二模型比字删除也不删极短复制段2026-10-1718)
- 坍缩行的重解换文字、扰动与采样重试、「两端有支持」 → [`decisions.md`「坍缩行的阶梯：重解只取时间，不收重试与「两端有支持」」](decisions.md#坍缩行的阶梯重解只取时间不收重试与两端有支持2026-10-2911-03)
- 坍缩行挪过去之后，被压住的行叠着留着 → [`decisions.md`「坍缩行挪过去之后，被压住的行叠着留着」](decisions.md#坍缩行挪过去之后被压住的行叠着留着2026-11-03)
- 让 Qwen3-ASR-1.7B 接管产出文字的调用 → [`decisions.md`「不让 Qwen3-ASR-1.7B 接管产出文字的调用」](decisions.md#不让-qwen3-asr-17b-接管产出文字的调用2026-11-08)
- 用 MOSS 解码器的 attention 给字定时间 → [`decisions.md`「不用 MOSS 解码器的 attention 给字定时间」](decisions.md#不用-moss-解码器的-attention-给字定时间2026-11-09)
- 强制对齐的长段，段首段尾换回 Silero → [`decisions.md`「强制对齐的长段，段首段尾不换回 Silero」](decisions.md#强制对齐的长段段首段尾不换回-silero2026-11-09)
- 本地 MOSS 为 WSL2 与 Linux 专属的库做优化 → [`decisions.md`「本地 MOSS 不为 WSL2 与 Linux 专属的库做优化」](decisions.md#本地-moss-不为-wsl2-与-linux-专属的库做优化2026-11-10)
- 本地 MOSS 中文行首比 Pro 晚约 0.08 s，不改 → [`../joint-asr.md`「本地 MOSS」](../joint-asr.md#本地-moss)
- 文本侧 LID 作第三票（P16）→ [`decisions.md`「不做文本侧 LID 第三票」](decisions.md#不做文本侧-lid-第三票p16)
- 组批（A1，`--asr-decode-batch`）默认开 → [`decisions.md`「组批默认关，推荐值按模型分」](decisions.md#组批默认关推荐值按模型分a12026-09)
- `collect_gaps` 扩探测面覆盖碎片化缺口 → [`decisions.md`「`collect_gaps` 不扩探测面」](decisions.md#collect_gaps-不扩探测面2026-10-0611-09)
- 字幕空当里漏掉的话由 LLM 层去补 → [`decisions.md`「字幕空当补漏：LLM 层不做，归 speech 侧」](decisions.md#字幕空当补漏llm-层不做归-speech-侧2026-10-16)
- vbx 聚类的声纹换模型或改喂法 → [`decisions.md`「vbx 聚类的声纹不换模型、也不改喂法」](decisions.md#vbx-聚类的声纹不换模型也不改喂法2026-11-08)
- 默认路径的多人串轨换用 MOSS 的说话人 → [`decisions.md`「默认路径的多人串轨不换用 MOSS 的说话人（2026-12-06，长期搁置）」](decisions.md#默认路径的多人串轨不换用-moss-的说话人2026-12-06长期搁置)
- Whisper 链路上收益有限、又要先量要权衡的改进（其他语言上的分轨与置信标、静音长段上的误听、两处坍缩检出合一、语言票阈值标定等九项）→ [`decisions.md`「Whisper 链路不再做小幅、要量要权衡的改进（2026-12-05）」](decisions.md#whisper-链路不再做小幅要量要权衡的改进2026-12-05)
- 只出 `-raw.srt` 的运行默认开声学说话人分离（暂缓）→ [`decisions.md`「只出 `-raw.srt` 的运行不默认开声学说话人分离」](decisions.md#只出--rawsrt-的运行不默认开声学说话人分离暂缓2026-10-15)
- Whisper 链路里修耳语（分离器的救援、换原始轨解码）→ [`decisions.md`「Whisper 链路不修耳语，交给一体转写」](decisions.md#whisper-链路不修耳语交给一体转写2026-11-10)
- MOSS 在听不清的耳语上提前收尾、Silero 当闸门的救援接不住 → [`../joint-asr.md`「本地 MOSS 的救援」](../joint-asr.md#本地-moss-的救援)
- Soniox 接进生产（暂不接，值得观察）→ [`decisions.md`「Soniox 暂不接进生产（2026-11-21）；Qwen-Audio 3.1 已接（2026-12-04）」](decisions.md#soniox-暂不接进生产2026-11-21qwen-audio-31-已接2026-12-04)
- 一体转写模型整体替代生产链路 → [`decisions.md`「一体转写模型不整体替代生产链路」](decisions.md#一体转写模型不整体替代生产链路2026-09-2610-13)
- 一体转写的分块之间、补转窗按重叠或声纹锚点连说话人，补转窗按上下文认人 → [`decisions.md`「一体转写的分块之间不靠重叠或声纹锚点连说话人」](decisions.md#一体转写的分块之间不靠重叠或声纹锚点连说话人2026-11-1621)
- 一体转写任务的裁判加一列本机声学说话人分离的编号（暂缓）→ [`decisions.md`「一体转写任务的裁判不加声学编号一列」](decisions.md#一体转写任务的裁判不加声学编号一列暂缓2026-12-15)
- `moss-diarization-aligner` 的 S'+ 只在句末标点加分的变体 → [`decisions.md`「`moss-diarization-aligner` 拆开两个人粘成的一行」](decisions.md#moss-diarization-aligner-拆开两个人粘成的一行s2026-12-12)
- 不带说话人标签的后端接对齐器时先跑声纹、当 P-root 的第二意见 → [`decisions.md`「不带说话人标签的后端不为 P-root 先跑声纹」](decisions.md#不带说话人标签的后端不为-p-root-先跑声纹2026-12-13)
- `moss-diarization-aligner` 段间的声纹合并门槛降到 0.80 → [`decisions.md`「`moss-diarization-aligner` 段间的声纹合并门槛维持 0.9」](decisions.md#moss-diarization-aligner-段间的声纹合并门槛维持-092026-12-15)

## 搁置的小项

还开着，但次要、没有触发证据，第一节不再列。每条一行：是什么、为什么搁置、什么情况下再看。攒得多了再拆成单独的文件（owner 2026-11-10）。

- **本地 Whisper 任务的最短显示不和别人的字幕同时显示**：按字数的最短显示（`[postprocess] min_display_seconds`）在带说话人的一体转写任务里可以与别人的那句同时显示，本地 Whisper 任务（`--asr local`，开不开 `--diarize`）的行不带说话人分组键，只往下一句之前的空隙里长。owner 2026-12-18 定先不做：要把本地的说话人当分组键一路传进后处理。再看：本地多人素材上短附和仍一闪而过的反馈。
- **分轨导出的 ASS 里给 cue 打上置信标**：标记已经在 `-annotated.csv` 与 `-diar-rows.json` 里，分轨 SRT 正文不加标。再看：有人要在字幕编辑器里按标复核。
- **Qwen 裁判的生命周期收进一个对象**（owner 2026-09-25：不单独立项，下次实质改动裁判的放置或设备选择时顺手做，例如 A 卡、I 卡的裁判分支）：`run_vad_asr` 今天用三个可空局部变量（`redecode_referee`、`tail_referee`、`referee_warm`）手工交接同一个裁判。收成每次 run 一个的对象，这套交接第一次能用假裁判做行为测试，替掉 `test/test_asr_context.py` 里用 `inspect.getsource` 查接线的守卫。做时：[`../asr-align.md`「referee 设备（五个问题，不是一个）」](../asr-align.md#referee-设备五个问题不是一个)给三个调用点各自的策略，要原样搬进去；预热仍与 Whisper 解码并行；`test/test_function_size.py` 的 docstring 反对横切 `run_vad_asr`，按概念切要回应它。A 类改动，但在高危语音区。
- **本地 MOSS 丢了读点的重解只做日语**（2026-11-19）：中文不做是因为本地 MOSS 的中文段本来一句一段、不带标点（是另一种风格，不是这个退化）；英文没量过。再看：英文长素材上本地 MOSS 也交来长串不带逗号的段时。
- **本地 MOSS 长空档窗与主解码重复半句**（2026-11-23）：长空档窗把跨出空档结尾的句子整句收下，主解码在空档之后也写了这句的后半，成品里重复（hina-73 片头的「予告番組の」，4 集验收里只此一处）。要按字去重才修得了，规则复杂一截。再看：重复的半句多起来时。
- **本地 MOSS 的短空档窗写空**（2026-11-23）：hina-44 的 2309.4–2316.3 s 有说话，短空档窗一个字也没留下，整趟解码在那里写了 19 字；长空档窗的两条修法（跳段检查、锚点）都管不到短窗。同类写空的短窗另有 7 个，别的切法在同处也没写，多半是 Silero 把笑声、配乐当成了说话。再看：短窗写空丢掉的真话多起来时。
- **长空档窗的跳段检查在非人声上没直接验过**（2026-11-23）：Silero 把笑声、配乐当成成片说话时，强制从那里起段可能让模型编字。三处底下没有说话的对照空档与验收的 4 集里，它都没在非人声上触发过。再看：`hole-skip` 之后写出的字对不上音频时。
- **Silero 6.2.1 在混音上偶尔卡在「没人说话」**（2026-12-24）：一份 10 分钟的 CALLHOME 电话直接听混音，只听到 5% 的说话时间；音量乘 0.25、0.5、2 或 4 就恢复，每 10 秒重置一次状态恢复一部分，去掉低频没用。11 份素材里只有这一份，先分离人声就没有，所以默认的 Whisper 链路不受影响；直接用混音上的 Silero 定时、判空档的一体转写会受影响。再看：一体转写整份行时间很差或漏转没被补、而 Silero 几乎一段都没听到时；可试的修法是听到的太少就换个音量再听一遍。
- **本地 MOSS 后段 prompt 的示例给日语以外的语言**（owner 2026-11-22）：后段主解码现在只在日语上加示例（[`../joint-asr.md`](../joint-asr.md) 设计取舍表「本地 MOSS 的后段」那一行）。中文量过、没配，搁置（owner 2026-12-05：加标点本身不是坏事，只是不值得再去量副作用）：中文不带标点时多是字幕体、段都短，34 份中文剪段的 101 个后段里真正妨碍分行的只有 1 段，示例主要会改写法；再看：某类中文素材上长过一行又没标点的段明显变多，或下游要中文统一写标点时。英文等没量，做法照日语那份：平常的话、不带专名、纯文字，先数退化的后段、够了再比。
- **用 prompt 里的示例引导转写风格**（owner 2026-11-22 的猜测）：示例像早期 LLM 的续写一样，也许能引导断句的位置、段的碎片化程度，以及填充词、附和这类内容写不写（转写的忠实度）。要量的是成品的行而不只是标点。
- **自然语言 prompt 的一体转写都值得试示例**（owner 2026-11-22）：MOSS Pro 与别的接受自然语言 prompt 的一体转写（区别于 Whisper 那种前缀）也可能吃这一套；先查各家文档允许什么 prompt。
- **本地 MOSS 的默认 prompt 译成各语言**（owner 2026-11-05 的想法）：现在只有 `en` 用英文 prompt，其余用上游的中文 prompt；中文 prompt 也能转日语，只验过中英日。
- **本地链路与云端深度融合**（owner 2026-10-30：不是简单地把本地的文字换成云端的，而是更深入的融合；暂且不做，只是一个想法）。最浅的一种是生产分句 + mai2 文字替换：切点与时间不动，6 集里 5 集 CER 比生产低约 2 个点（相对约 −20%，少的是汉字错字），对谈密集的节目里还写下了生产漏掉的附和、抢话；但会在静音里幻觉（一集的 28 秒静音里写了 26 秒印尼语），替换前要按生产的 VAD 与能量滤掉静音里的字；代价是云端依赖、约 $0.10/h。
- **补转窗的上下文统一**（owner 2026-11-19：重叠只用来提高转写本身的质量；各家补转窗的上下文统一，先量加上下文的价值）：本地 MOSS 已统一（2026-11-20）：每一侧带 10 s 再延到段边界，窗口解出的整段替换窗里已有的段，见 `../joint-asr.md`「本地 MOSS 的救援」。其余各家还不一样：MOSS Pro 补问空档不带上下文；MAI2 自己重问与 Scribe 坍缩重转各 10 s；35t Live 宽窗是两边已有的话各约 5 s。量过的是本地 MOSS 与 35t Live（只送前后 1 s 时读者判 15 赢 38 输，宽窗之后 14 赢 6 输，`../joint-asr.md`「退化的修补」）；MOSS Pro 的 0 s 没量过，量要花额度。
- **35t 与 MOSS Pro 的补歌没实测**（2026-12-10）：两家的闸门已换成加看唱歌检测，music-bench 上只有 35t 一份离线重放（当时的信号是分离人声）；35t owner 定了不实跑，MOSS Pro 的免费额度自 2026-11-25 起报 402。再看：MOSS Pro 额度恢复，或有人反馈这两家漏歌。
- **Scribe 的坍缩检查认不出「挤成一团」**（2026-12-09）：现有判据是 ≥ 15 个零时长的词摊在 ≥ 15 s 上；Tiny Desk 的尾段是一行跨 41 s、其后 46 个 la 挤进 0.76 s，形状相反，没认出。只见过这一处。再看：真实素材上再遇到这种形状。
- **本地链路里的重叠处按人分别转写**：云端任务已经按人各自成行、交付时重叠，本地链路仍只有一路 Whisper，重叠处另一人的话只能丢。MOSS 重叠段的文字召回只在中文远场会议上测过，融合之前要先有日语带文字的重叠真值。

## 相关

- 维护者的本地计划（**不随公开快照发布**）：各项的逐项判据、验收与证据出处（状态格是注明日期的历史，现行状态看本文）。
- [`decisions.md`](decisions.md)：speech、评测与跨层已经定了的事。
- [`../bench-discipline.md`](../bench-discipline.md)：量之前先读；[`../experiments/bench-baselines.md`](../experiments/bench-baselines.md)：量到了什么。
- [`llm_followups.md`](llm_followups.md)：LLM 侧的同类入口。⚠ 两边的待办**不要混在一起排期**：这边的瓶颈是素材与显卡时间，那边是额度与 prompt 迭代。
