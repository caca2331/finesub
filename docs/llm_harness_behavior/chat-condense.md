# 弹幕轨与浓缩管线

- **职责**：弹幕轨（`kind = chat`）格式与导入转换、纠错前按桶浓缩三路（Decisions / 通用 LLM / 字面匹配）、请求拆分与限流冷却语义、模型组末尾 `literal` 回退、`<stem>-chat-condensed.json` 续跑与窗口外扩切片。
- **改这里时还要看**：旁轨总文件契约、准入资格与预算口径见 [`side-tracks.md#旁轨格式预算与-media-行`](side-tracks.md#旁轨格式预算与-media-行)，模型组路由与限流冷却见 [`../llm_harness_routing.md`](../llm_harness_routing.md)，`HostBreaker` 宿主熔断见 [`transport-and-timeouts.md#连不上的-host-与代理隧道`](transport-and-timeouts.md#连不上的-host-与代理隧道)，跨任务 sidecar 续跑索引见 [`resume-and-invalidation.md`](resume-and-invalidation.md)。
- **主代码入口**：`src/finesub/llm/side_tracks/chat.py::convert`、`src/finesub/llm/side_tracks/condense.py::run`、`src/finesub/llm/side_tracks/condense.py::condensed`。
- **关键搜索词**：`--chat-condense` `chat_condense` `-chat-condensed.json` `seen_span` `chat-track-unseen` `SPLIT_TOKENS` `DECISION_BLOCKED_CODES` `LITERAL_MEMBER` `ends_in_literal` `chat-condense-fallback` `chat-condense-recorded` `chat-condense-free-tier` `chat-condense-uncalibrated` `CHAT_BEFORE` `CHAT_AFTER` `shown_author` `LLM_LANES`

---

## 弹幕格式与转换

弹幕轨只进纠错窗口；**说话人裁判（`src/finesub/llm/stages/speaker_judge/task.py::_media_tracks` 只取媒体轨）、pass 3 校对、准备任务与知识更新均不读弹幕轨**。任务准入资格与媒体轨相同（仅 `quality` 翻译任务，见 [`side-tracks.md#旁轨格式预算与-media-行`](side-tracks.md#旁轨格式预算与-media-行)），不陪看的纯直播也可单独使用弹幕轨。

### 数据格式约束（`KIND_CHAT` / `SideItem`）

- 校验规则（`src/finesub/llm/side_tracks/tracks.py::_track`、`_chat_item`）：
  - 轨级**禁止**写 `audio` 与 `reliability`（写了硬报错）；`SideTracks.audios` 仅统计媒体轨。
  - 条目只有 `start`（写了 `end` 硬报错，`SideItem.end` 恒为 `None`），可选 `author`、`count`（合并条数 ≥ 1）、`paid`（Super Chat 原样金额）。
  - 文字为空的条目丢弃，**带 `paid` 的 SC 除外**。

### 导入转换与确定性清洗（`src/finesub/llm/side_tracks/chat.py::convert`）

- **支持格式**（`finesub side-tracks add --kind chat`，按扩展名由 `src/finesub/llm/side_tracks/chat.py::read_chat` 分派）：
  - yt-dlp `.live_chat.json`（`read_youtube`）：仅读 `addChatItemAction` 中的 `liveChatTextMessageRenderer` 与 `liveChatPaidMessageRenderer`——顶栏 ticker 重复嵌入的 SC、会员、贴纸、撤回占位均忽略；表情 run 取 `shortcuts[0]`，无 shortcut（肤色、国旗）丢弃。
  - B 站视频弹幕 `.xml`（`read_bilibili`）：取 `<d p="秒,...">` 首段作为相对视频秒数；**暂不读直播回放的墙钟时间弹幕**。
  - `@作者: 内容` 字幕文件 `.srt` / `.vtt` / `.ass`（`.ssa`）（`read_subtitle_chat`）。
- **开播前清洗**：YouTube 将开播前聊天钳在 0 ms（仅 `timestampText` 为负），旧管线字幕压在 0 s，因此文件内时间 = 0 一律视为开播前丢弃；加上 `--offset` 后落于 0 之前的同样丢弃。
- **确定性过滤管线**（`convert`）：去频道与标准表情代码（`_EMOJI_CODE_RE`）→ 过滤纯笑声/刷屏与标点（`flooding`，SC 豁免）→ 超 `MAX_CHARS` 截断并加 `ELLIPSIS` → 同一个 `CHAT_BUCKET_SECONDS` 桶内文本相同的普通弹幕合并（`count` 累加，时间与 `author` 取首条；**SC 不合并**）。其余全量写入 `-side-tracks.json`，不在导入阶段截断数量。

---

## 60 秒桶浓缩与失败回退

纠错开工前、切窗口之前执行（`src/finesub/llm/correction_translation.py::_condensed_side_tracks`），串行运行在准备任务与说话人裁判之前。`--research-only --execute` 同样先跑浓缩并消耗同等额度，以保证准备任务与纠错切出相同的窗口边界。

### 桶范围与可见跨度（`seen_span` / `chat-track-unseen`）

- 按任务时间轴 `floor(start / CHAT_BUCKET_SECONDS)` 分桶（`src/finesub/llm/side_tracks/tracks.py::CHAT_BUCKET_SECONDS`）。
- **仅处理窗口可见的桶**（owner 2026-11-24，避免整场弹幕配切片时白等）：由 `src/finesub/llm/side_tracks/condense.py::seen_span` 将转写首尾外扩边缘垫音 `src/finesub/media/clips.py::CLIP_EDGE_PAD_SECONDS` 及弹幕切片外扩 `CHAT_BEFORE` / `CHAT_AFTER`。与该跨度不相交的桶不问、不记、不给窗口。
- **零可见桶不落盘**：若新任务没有任何可见桶，不选路、不写 `-chat-condensed.json`（免得修正 `--offset` 后被旧记录锁死在字面匹配）；有弹幕却零可见桶的轨打提示 `chat-track-unseen`（owner 2026-11-28）。
- **SC 豁免**：Super Chat 一律保留、不参与模型提问、不计字数。

### 三条浓缩路线与 `auto` 选路（`--chat-condense`）

配置键 `[llm] chat_condense`（`src/finesub/settings.py::CHAT_CONDENSE`），路由解析见 `src/finesub/llm/side_tracks/condense.py::_route`。各路的门槛线与常量是弹幕实验第三轮在开发集上冻结的，目标是每桶约 150 字；改动须重跑那轮实验（脚本见 `condense.py` 开头）。

- **`auto` 选路次序**：`RoleClient.decision_targets()`（`src/finesub/llm/client.py::RoleClient.decision_targets`）有可用行 → `decisions`；否则 `RoleClient.condense_targets()` 有可用行（策略放行、agent CLI 就绪且额度未尽、API 有未日锁 key）→ `llm`；否则 → `literal`。显式指定 `decisions` 或 `llm` 而无可用行时，开工前直接报 `ChatCondenseError`。
- **Decisions 路（`decisions`）**：
  - 每桶发一次（大桶拆分见下文），共享输入为标准 + 桶前 `TRANSCRIPT_BEFORE` 至下一桶结束的转写（`-stable.json` 按任务选定拆行的 `start.1f|text`），每条非 SC 弹幕一道是非题（`c<整轨编号>`）；判据存于 `chat_condense_decisions_v1.toml`（Gemini 放题内 `criteria`，OpenAI / System One 拼在题干后；`src/finesub/llm/provider_transports.py::decision_body`）。
  - 按概率排序，不钳位（同分沿用 `tie_order`）、去近似重复（`alike >= ALIKE_LIMIT`），按 `DECISIONS_LADDER` 阶梯线保留（`ladder_count`，无保底无上限；阈值来源与核对读数见 [`../experiments/llm-harness-calibrations.md#弹幕浓缩阈值冻结与通用-llm-试跑`](../experiments/llm-harness-calibrations.md#弹幕浓缩阈值冻结与通用-llm-试跑)）。串行逐桶提问。
- **通用 LLM 路（`llm`）**：
  - 每桶经 `RoleClient.complete` 调任务组 `CHAT_CONDENSE_LLM`（`src/finesub/llm/routing/model_routes.py::CHAT_CONDENSE_LLM`；API 与本地 agent 统一入口，模型组照常回退）。单任务内 system 逐字不变（`chat_condense_llm_v1.toml`，内含示例以满足前缀缓存门槛）；user 为桶内非 SC 弹幕（同文标 `×n`）+ 同 Decisions 的转写。
  - 回复按 `LISTING_ROW` 逐行解析（`parse_listing`）：非法行或非本桶编号丢弃并计入 `chat_condense_response.bad_lines`，同编号取首次；`NONE` 表全不留。
  - 保留策略（owner 2026-11-23，`llm_kept`）：模型列出的全留（按把握排序、去近似重复），再补充字面匹配会留且与已留不近似重复的条目；分数记 `把握 / 5`，未列者记 `0`。
  - **少弹幕跳过模型（`settled`）**：按轨道顺序去近似重复后非 SC 弹幕 ≤ `LITERAL_BAR.floor` 的桶不调模型，直接用字面匹配结果，记录仍按 `llm` 路落盘（`model` 空、分数全 `null`）。
  - **并发与缓存预热**：并发 `LLM_LANES` 路请求（`_made`，经 `run_context.bind_llm_worker` 绑定上下文），主线程按完成顺序落盘；OpenAI 兼容与 Anthropic 路的冷前缀首请求串行先发（`src/finesub/llm/prompt_cache.py::warm_prefix`，Gemini 不等）。
- **字面匹配路（`literal`）**：计算弹幕与后续 `CHAT_BUCKET_SECONDS` 内转写行的规范化最长公共子串占比（`containment`：弹幕 < `LITERAL_MIN_CHARS` 或公共段 < `LITERAL_MIN_RUN` 算 0），排序去重后按 `LITERAL_BAR` 保留（`literal_count`）。

### 请求拆分与 429 冷却（`SPLIT_TOKENS` / 禁止 429 再拆小）

- **预先拆分**（`src/finesub/llm/side_tracks/condense.py::_Asker.parts`）：仅 Decisions 路。用任务 token 计数器估算整次请求，取三者最大份数并按题轮流分配（`dealt`）：
  1. 估数 ÷ `SPLIT_TOKENS` 向上取整（防触免费档每分钟 TPM 墙）；
  2. 题数 ÷ 组内可达行最小 `max_questions`（默认 `src/finesub/llm/provider_transports.py::DECISION_QUESTION_LIMITS`）；
  3. 含每题计费余量 `QUESTION_OVERHEAD` 的估数对抗组内最小 `max_input_tokens`（`_input_limit`，若轮询分摊后最重一份仍超限则递增份数）。
- **429 重试用尽绝不再拆小重问**（owner 2026-11-24）：429 时下层 `run_keyed` 已逐把轮换 key 并把用尽的 key 打入 `src/finesub/llm/rate_limit.py::COMBO_COOLDOWN_SKIP_SECONDS` 冷却；异常冒到浓缩层意味着该行所有 key 均已冷却，再拆小同样发不出去（单请求超免费档上限已被 `SPLIT_TOKENS` 预拆拦住）。因此该桶直接判失败，冷却期间后续桶亦不发请求直接失败；服务端出错（5xx、超时）时，这次请求不换 key，这一桶算失败，只冷却那一把 key；下一桶换别的 key 接着问，这一行只有一把 key 时后面的桶才同样失败。

### 失败判定与模型组末尾 `literal` 回退（`LITERAL_MEMBER` / `ends_in_literal`）

- **路由回退边界**：Decisions 路**仅当天额度耗尽（`FailureKind.QUOTA`）**才在模型组内走下一行（`src/finesub/llm/client.py::RoleClient.decide`；无 key 或全部日锁的行直接跳过）；通用 LLM 路沿用 `complete` 的常规回退。
- **桶失败条件**（`src/finesub/llm/side_tracks/condense.py::_Asker._part`、`_Lister.ask`）：内容拦截（HTTP 400 且错误码在 `src/finesub/llm/provider_transports.py::DECISION_BLOCKED_CODES`）、请求被拒、回答完全读不出（Decisions 拆分的任一份返回空结果；通用 LLM 无合法行且无 `NONE`）、限速重试用尽、超时、连不上（见 [`transport-and-timeouts.md#连不上的-host-与代理隧道`](transport-and-timeouts.md#连不上的-host-与代理隧道)）或 key 全冷却、模型组无可用行。仅缺个别题的回答不判桶失败，缺题按未留计（分数 `null`）。
- **失败后处理（看模型组末尾 `LITERAL_MEMBER`）**（owner 2026-11-24）：
  - **末尾写了 `literal`**（`src/finesub/llm/routing/model_routes.py::LITERAL_MEMBER`、`ModelGroup.ends_in_literal`；只能置于浓缩任务组所绑模型组的末位且前至少一模型，路由不走它，出厂 `decisions-default`/`condense-llm-default` 均带）：失败桶自动退回字面匹配并记 `fallback` 原因，结束时汇总告警一次 `chat-condense-fallback`。
  - **末尾未写 `literal`**（自定义组或单模型合成的 `target:` 组）：立即停止派发新桶，等已在途的桶收完落盘后报 `ChatCondenseError` 中止（确保未登录/断网在首桶即停），续跑接着补。因续跑仍问记录里的模型组，报错引导用户给该组补 `literal` 或删除 `-chat-condensed.json`（`_literal_way`），而非改格子绑定。

---

## 浓缩续跑与窗口切片

### 产物、续跑与读侧降级（`-chat-condensed.json` / `condensed`）

- **产物文件**：`<stem>-chat-condensed.json`（`src/finesub/llm/side_tracks/condense.py::FILE_SUFFIX`），置于 `-stable.json` 旁，列于 `src/finesub_bootstrap/artifacts.py::RECORD_SUFFIXES`，清理不删。每做完一桶即经 `.part` 原子替换落盘（`_write`）。
- **续跑契约**（`src/finesub/llm/side_tracks/condense.py::run`；跨任务 sidecar 总表见 [`resume-and-invalidation.md`](resume-and-invalidation.md)）：
  - 文件头记录解析后的 `route`（永不为 `auto`）、`model_group` 与 `complete` 标记；每桶按 `(track, bucket)` 存弹幕内容哈希 `digest`（含时间/文字/作者/条数/金额，不含整轨编号）、`route`、`model`、`prompt_version`、`scores`、`kept` 与 `fallback`。
  - 续跑沿用记录里的 `route` 与 `model_group`（无视当前 preset 改绑）；若 `--chat-condense` 传入不同路线则提示 `chat-condense-recorded`。
  - 仅重做缺失或 `digest` 不符的桶——**已退回字面匹配的桶不重试**；**prompt 升版不作废已完成桶**，仅提示 `chat-condense-prompt-version`。
  - 若仍有待做桶但记录的模型组已无可用行：该组以 `literal` 结尾则剩余桶全部退回字面匹配（记原因 `_NO_ROW_LEFT`），否则（或组已从路由删除）开工前报 `ChatCondenseError`；全部已完成时不检查模型组。
  - 文件损坏无法读取时告警 `chat-condensed-unreadable` 并按无记录重做。
- **读侧降级与 dry-run**（`src/finesub/llm/side_tracks/condense.py::condensed`、`_chat_condense_preview`）：
  - 仅当记录 `complete = True` 且桶 `digest` 匹配时采用记录结果；其余桶或未完成记录一律现场按字面匹配计算。dry-run 与成品后补跑说话人裁判（`src/finesub/llm/correction_translation.py::_judge_finished_task`）共用此读侧，确保窗口弹幕长度口径一致。
  - dry-run 不调模型、不落盘，额外写出首桶双路预览请求 `chat-condense-0001.json`（优先挑非 `settled` 桶，`first_request`），计划写入 `chat_condense` 来源并提示 `chat-condense-preview`。

### 提示、进度与记账

- 首选行为 Gemini 免费档时，提示 `chat-condense-free-tier`（数据可能用于改进产品）。
- Decisions 路首选行或实际答题行的模型不是 `CALIBRATED_MODEL`（`gemini-decision-2`，门槛线就按它标定）时提示 `chat-condense-uncalibrated`，整次至多一次；第一代 `gemini-decision-1` 也算没标定。
- 进度挂在 `translated-srt` 阶段下报「桶弹幕」，附路线与模型（Decisions 另按首选行 `tpm`/`rpm` 估分钟数，`_estimate_minutes`）。
- 每次调用记 `chat_condense_response`（失败记 `chat_condense_call_error`），在 `task-report.md` 三本 token 账中单列 `chat condense` 阶段（见 [`outputs-and-artifacts.md#元数据与任务报告`](outputs-and-artifacts.md#元数据与任务报告)）。

### 窗口外扩切片与预算折衷（`CHAT_BEFORE` / `CHAT_AFTER` / `shown_author`）

- **外扩切片**：`src/finesub/llm/side_tracks/tracks.py::SideTrack.overlapping` 对 `KIND_CHAT` 按 `[clip_start - CHAT_BEFORE, clip_end + CHAT_AFTER)` 取条目（主播念弹幕滞后于弹幕出现，观众回应滞后于主播发言），渲染、规划、agent 校验器与窗口哈希共用同一实现；外扩条目在剪辑时间轴上可为负秒。
- **行渲染与作者裁剪**（`src/finesub/llm/side_tracks/tracks.py::_row`、`shown_author`）：格式 `start|author|count|text`。
  - `author` **仅渲染 SC 的作者**，普通弹幕留空（owner 2026-12-01：作者名约占弹幕块三成 token，只在主播念到的名字被写错时有用，而主播念的多是 SC 的名字；测量见 [`../experiments/llm-harness-calibrations.md#弹幕作者名占比与外扩切片预算误差`](../experiments/llm-harness-calibrations.md#弹幕作者名占比与外扩切片预算误差)）；原名仍完整保留在文件与浓缩 `digest` 中。`shown_author` 对 `@` 开头按 YouTube handle 去掉 `@` 与尾部 `_HANDLE_SUFFIX`（3 位小写字母/数字），其余原样。
  - `count == 1` 留空；SC 在文字前加 `paid_mark`（`【SC 金额】`）。
- **预算与已知少计**：同媒体轨按浓缩后条目计（输入全额、不进输出估计、`1 / GUARD_SHARE` 进质量护栏）。规划阶段按条目 `start` 归到单段，不计入外扩区间导致的相邻窗重复（刻意不改四处规划口径，少计量级小且由 `k+1` 全局重排兜底；估算见 [`../experiments/llm-harness-calibrations.md#弹幕作者名占比与外扩切片预算误差`](../experiments/llm-harness-calibrations.md#弹幕作者名占比与外扩切片预算误差)）。
