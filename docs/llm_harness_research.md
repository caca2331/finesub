# 本地检索代理与背景调查

> 从 [`llm_harness_behavior.md`](llm_harness_behavior.md) 拆出（2026-08-16，原文 930 行）。
> 那份仍是 harness 运行时行为的总入口；本文是它的一块，单独成篇是因为读者不同。

## 本地检索代理

gemini-3.x 免费层级不开放 `google_search` grounding（实测立即 429），所以纠错/调查模型不直接启用联网工具；检索由 `finesub/llm/web_search.py` 在本地执行，含 **search**（网页搜索）与 **extract**（单 URL 深度整页提取）两类。Gemma4 用 `gemma-4-26b-a4b-it` + 通用 Search grounding 免费配额（约 1500 RPD），区别于 Gemini 3 免费层级专用 grounding 0 RPD：

- search 顺序：Exa → Parallel → Nimble → Tavily → Gemma4 grounded（`GEMINI_FREE`）。排序依据见下面「各家与 Exa 的接近程度」。
- **前四家各有两个入口，先免 key、再用 key**（`web_search._Door`；owner 2026-12-25）：免 key 入口当作排在最前的一把特殊 key，它被拒或出错就问同一家的 key，都不行才换下一家，key 的额度因此留到需要时才花。默认都开，`[providers] <名字> = false` 把一家的两个入口一起关掉。
  | 服务 | 免 key | 有 key |
  | --- | --- | --- |
  | Exa | MCP `web_search_advanced_exa`（`type: auto`，引导语作 `objective` 与 `highlightsQuery`，不要 summary），约 1 s | `/search`（`type: deep`，highlights + summary），约 22 s |
  | Parallel | MCP `web_search`（引导语作 `objective`） | `/v1/search`（同样的 `objective`，`mode` 用默认的 `advanced`） |
  | Nimble | `/v2/search`，不带 `Authorization` | 同一接口，Bearer |
  | Tavily | `/search`，`X-Tavily-Access-Mode: keyless` | 同一接口，Bearer；都用 `auto_parameters` + `include_answer=advanced` |
  - Parallel 与 Nimble 带 key 的写法只照官方文档写成，没有 key，没真机跑过。
  - 免 key 入口出错只重发一次，超时（20 s，`KEYLESS_TIMEOUT_SECONDS`）不重发：后面还有别的入口。
- 任何入口零条结果（读网页则是空正文）都按失败处理，继续问下一个：端点可能不打招呼就改格式，空的「成功」会被读成「网上查不到」。
- extract 顺序：Exa（免 key 用 MCP `web_fetch_exa`，引导语作 `query`；有 key 用 `/contents`，summary + highlights）→ Tavily `/extract`（`chunks_per_source=5`，同样先免 key）→ Gemma4 grounded（prompt 中先把 URL 百分号转义还原为标准字符；没找到该页就答 `PAGE_NOT_FOUND`；它这么答、或来源里没有目标网站的域名，都按失败处理）。Parallel 与 Nimble 只接了搜索，不做整页提取。
- **Gemma4 一次只搜一条**：prompt 直接给出搜索词，要它搜一次、按来源逐行列要点、照原文的语言写，关掉思考（`thinkingLevel: minimal`），不做多轮搜索与总结。26B 上 2026-12-25 比过的写法（真实的生产查询；当天 Google 过载，八成以上请求回 503，每种只收到几份到十几份回答）：
  - **五条一批**：不思考时 4 批都只搜了其中 1–2 条；旧提示词（思考、带总结与 JSON）五条都搜，一批 75–103 s，超过这里的时限。
  - **逐句摘录**：盲评与逐行列要点分不出高下（11 条），篇幅更长，约四分之一的回答超过 20 s。
  - **不提「照原文语言」**：会把日文内容改写成英文。加上之后读回答，歌词、配音名单都是原文；4 条查询的盲评看不出分数变化。
  - **「搜完就停」不可行**：Google 只返回来源链接和「答案的哪一句出自哪条来源」，不返回网页文字，模型不写就没有内容。
  - 模型换成 26B，是因为 31B 开不开思考都慢：有回应的 15 次里 13 次在 50–152 s，且多半是空回答。
  - 它常丢掉那次搜索（空回答，或没有来源的正文），多半很快就返回，按可重试处理。
- 没有本地兜底：全部失败则返回错误结果，任务怎么处理见[有搜索没搜成时](#有搜索没搜成时)。
  search 曾有一层免 key 的 DuckDuckGo HTML 抓取兜底，**0.5.0 移除**：页面一改它就静默解析出空结果，
  而「零条结果的成功」读起来正是「网上查不到这个」——那是检索最不能编造的一个答案。
  本地 search/extract 之后可接开源本地检索 MCP。
- key pool：`.env` 的 `GEMINI_FREE` / `GEMINI_PAID` / `EXA_KEYS` / `PARALLEL_KEYS` / `NIMBLE_KEYS` /
  `TAVILY_KEYS` 只保存 `{name:key,...}`；根目录 `config.toml` 的 `[pools]` 按名字
  筛选和重排，[`config.example.toml`](../config.example.toml) 为模板。空/缺失 pool
  默认取 Gemini Free 前 2 把、四家搜索服务各前 3 把，Gemini Paid 默认全取且无推荐
  上限；显式 pool 超过推荐数只告警、不截断。`[providers]` 可逐家关闭；Gemma4 复用选定的 Gemini Free pool。没有可用入口
  或被关闭的 provider 静默跳过（不产生 fallback 事件）。
- **被拒绝时怎么办**（`web_search._KeyUnusableError`）：
  - 401 / 402 / Tavily 的 432、433：Key 无效或余额用完，重发结果一样，立即锁定这把 key、换下一把，都锁了换下一家。
  - 403：不锁 key，重试一次，仍不行这条查询换下一把或下一家。它说不清是谁的问题：Exa 对触犯内容政策的查询也回 403，Gemini 有有效 key 偶发 403、随后又成功的用户报告，代理也会自己回 403。
  - 429：按 `max_retries` 退避重试后再锁；Gemma4 总是先到时间上限（见下面「Gemma4 的时间更短」），所以不锁：那可能只是按分钟的限额；当天额度真用完时，代价是每条查询白等约 7.5 秒。
  - 免 key 入口被拒（任何一种状态）：对方用 `Retry-After` 说几秒内就好的，等一下再问，最多两次（`KEYLESS_WAIT_SECONDS`、`KEYLESS_WAITS`）；其余按它说的时长搁置，没说就 1 小时。Exa 几条同时发就回 429 + `Retry-After: 1`，也会在 200 里以工具报错说 rate limit；Nimble 是每日额度，UTC 零点恢复；Tavily 连发十来条就限流（都是 2026-12-25 实测）。Exa 文档说免 key 不接受代理或 IPv6 过来的连接，回 403，所以这里的 403 也搁置。
  - key 的锁定时长一律 1 小时（`DEFAULT_KEY_LOCK_SECONDS`），记在 runtime state 文件里（源码 checkout 默认 `<root>/.state`，可用 `FINESUB_STATE_FILE` 指向另一个文件，wheel 无 checkout 时使用用户 state 目录下的文件）。余额会在充值或每月 1 日恢复，按日的限额也会过去；到点再问一次只是一个很快的请求，锁一天则让最好的一家缺席一天。
- **其余错误**先分类（`web_search._worth_retrying`，即共用的 `api_http.is_retryable_http_error` 加 Gemma4 丢掉搜索的那种）：没收到响应、408/409/425/429/5xx 在同一把 key 上按 `max_retries` 退避重试，超时只重试一次（`TIMEOUT_RETRIES`，见下面超时那条）；确定性的错误（400 之类的其余 4xx、回答里没有可用内容）不重试，直接回退下一 provider。全部失败则该 query/URL 记为"搜索失败/提取失败"，流程继续，不中断任务。
- **引导语（guided query）**：search query 与 extract URL 均可带一句话引导语——对 search 映射到 Exa 的 `highlights.query`、Parallel 的 `objective` 与 Gemma4 prompt 里要列的要点（Nimble 与 Tavily search 无对应即忽略），对 extract 映射到 Exa `highlights.query` / Gemma4 prompt / Tavily extract `query`；只影响网页重点提取方向，不改变搜索关键词。
- `search_many`/`extract_many` 按 `(query|url, 引导语)` 去重、按上限截断（准备任务 `min(16, 8 + sqrt(raw字幕片段数)//10)` 条 / 每纠错窗口 8 条；extract 只由 harness 对 `--extra-info` 里用户给的 URL 发起，模型不再指定提取目标，见下），并做 1.5s 限速（Exa 的 10 qps 限制远宽于此）。Gemma4 grounded 的调用与模型调用记在同一个进程级限流器里、按 key 分桶（每把免费 key 各有自己的 RPM/TPM）；agent 工具会话的 MCP server 在整个进程里复用同一个检索客户端，所以一次 `web_search` 单子里的几条查询、`batch` 连发的几次调用也守 1.5s 间隔与 Gemma4 的窗口——此前每次工具调用都新建客户端，两样都从零算（2026-11-07）。
- **时限**：每个请求 `DEFAULT_SEARCH_TIMEOUT_SECONDS = 60s`，各家共用（未进 `config.toml`）。30s 落在 Exa 自身的耗时分布之内：2026-09-16 一次调查密集的任务里 15 条 Exa 查询有 6 条读超时，且全部在重试时以 24.5–30.0s 成功，天花板切掉的是正要返回的健康调用。代价在另一头：provider **卡死不响应**时每次都要等满一个超时，所以超时只在同一把 key 上重试一次（`TIMEOUT_RETRIES = 1`），一家的 key 最多等两个超时，约 120s；它的免 key 入口排在前面，时限 20s、超时不重试，所以一条查询换到下一家前最多约 140s。
- **Gemma4 的时间更短**：单个请求 20s（`GEMMA4_TIMEOUT_SECONDS`）；一条查询从第一次请求起 35s 后不再重试，上一条刚失败过就只给 15s，直到有一条成功（`GEMMA4_RETRY_SECONDS`、`GEMMA4_FAILING_RETRY_SECONDS`）。Google 过载时大半请求回 503，而 agent 的一次工具调用里各条查询依次问、总共只有几分钟（agy 是 3 分钟），每条都走完整个退避会超时，还一直占住单线程的 MCP server。前面几家没有这种上限：Exa 深度搜索一条约 22s（2026-12-25，32 条的中位数），一次五条约两分钟。
- 结果按 query 分组渲染（provider、标题、URL、摘要，含长度截断）后注入 `<search_results>` 块；query section 用 `--- query: ... ---`，深度提取 URL section 用 `--- 深度提取 url: ... ---`，避免 Markdown `###` 标题与正文错位。图片及其 URL 在清洗阶段丢弃。
- **模型不指定提取目标**（2026-09-09 起）。搜索 loop 删除后，`extract` 只剩 harness 对 `--extra-info` 里用户给的 URL
  做的预提取（≤8 个，`retrieval=local`，准备任务首条消息前）；准备任务与纠错窗的请求通道里模型能发的只有 search query（可带引导语）与词条请求。
  旧 loop 的「extract 只能选已展示过的 URL」白名单（`normalize_url_key` 与 `rejected_extract_urls`）随之删除——它守的通道
  已不存在。search query 从不设此限：它只发往检索各家，注入攻击者没有接收端。

### 各家与 Exa 的接近程度

下表的 Exa 指有 key 的深度搜索，其余各家是免 key（Parallel、Nimble）或有 key（Tavily）时的结果。2026-12-25 用 40 条真实的生产查询（准备任务与纠错窗发出过的）问了各家，每家每条一次，其中 32 条 Exa 也有结果、可比：

| 服务 | 它给的结果里 Exa 也给了的 | 同一网站也算 | Exa 说到的事实它也说到（0–10） | 单独看有多大用处（0–10） | 耗时中位数 |
| --- | --- | --- | --- | --- | --- |
| Parallel | 31% | 52% | 8.2 | 8.6 | 0.6 s |
| Nimble | 24% | 42% | 8.3 | 8.9 | 1.1 s |
| Tavily | 13% | 30% | 7.6 | 7.2 | 5.3 s |

Gemma4 只比了 13 条（当天 Google 过载，85 次请求只答成 13 次，其余多是 503）：同样这 13 条上，Exa 的事实它说到 5.3、Tavily 6.4、Nimble 7.0，它的来源网站倒有 55% Exa 也给了；答成的中位数 7.4 s。说得最少、又最不稳定，所以排最后。

前两列的相邻差距，按查询重抽样的 95% 区间都不含 0；后两列由 `gemini-3.5-flash-lite` 盲评（不告诉它是哪家），Parallel 与 Nimble 分不出高下。Exa 自己隔一段时间再问一遍，给出的网页也只有约三分之一相同。

**免 key 的 Exa**（默认第一个被问的）另比过 15 条，盲评办法相同，参照是有 key 的深度搜索：

| 结果 | 参照说到的事实它也说到 | 单独看有多大用处 |
| --- | --- | --- |
| Exa 免 key（正式代码的写法） | 8.0 | 8.3 |
| Exa 深度搜索，更早一次的记录 | 7.0 | 7.0 |
| Parallel 免 key | 6.5 | 7.1 |

没看出先用它会损失质量。证据不厚：只有 15 条，每家只给裁判看了前约 2100 token（生产每条最多注入 4000，深度搜索的内容更长），深度搜索那一臂取得更早，「参照说到的事实」因此偏向同一天取的免 key 结果。平均分比 Parallel 高，但差距主要靠少数几条，不当作定论。与上表的分数不能互比（查询与同场候选不同）。

没接 **Brave**：没有免费档（每月 5 美元额度但要绑卡），条款不允许把搜索结果存下来或做成数据库，而检索结果要写进任务产物、结论要进知识库。重开条件：条款改了，或有允许存储的套餐。

### 已验证的 API 响应结构（Exa/Tavily 有 key 的 2026-07-04，其余 2026-12-25 实测；Parallel、Nimble 只测过免 key）

各接口均已打通（HTTP 200），响应字段与 `web_search.py` 的解析一致；清洗后只保留文本，`image`/`images` 一律丢弃。

| 接口 | 顶层键 | `results[0]` 字段 | 解析取用 |
| --- | --- | --- | --- |
| Exa `/search`（`type:"deep"`） | `requestId, resolvedSearchType, results, searchTime, costDollars` | `id, title, url, highlights[], summary, image` | `title` / `url` / `summary`+`highlights`（`_exa_snippet`） |
| Exa `/contents`（extract） | `requestId, results, statuses, costDollars, searchTime` | `id, title, url, author, highlights[], summary, image` | `title` / `summary`+`highlights` |
| Exa MCP `web_search_advanced_exa` | `result.content[].text`（一段 JSON，同 `/search`） | `id, title, url, publishedDate, author, highlights[], image` | 同 `/search`，没有 `summary` |
| Exa MCP `web_fetch_exa` | `result.content[].text`（纯文本） | `# 标题`、`URL:` 等几行、空一行、正文 | 标题与正文 |
| Tavily `/search`（`include_answer=advanced`） | `query, follow_up_questions, answer, images, results, auto_parameters, response_time, request_id` | `title, url, content, score, raw_content` | `title` / `url` / `content`，顶层 `answer` | 
| Gemma4 grounded `generateContent` | `candidates, usageMetadata` | `groundingMetadata.groundingChunks[]`, 正文 | `groundingChunks.web.title/uri` 作来源（title 是域名，uri 是 Google 的跳转链接）；正文整段作 `answer` |
| Parallel `tools/call web_search` | `result.content[].text`（一段 JSON） | `title, url, publish_date, excerpts[]` | `title` / `url` / `excerpts` |
| Nimble `/v2/search` | `results` | `title, url, description` | `title` / `url` / `description` |
| Tavily `/extract`（`chunks_per_source=5`） | `results, failed_results, response_time, request_id` | `url, title, raw_content, images` | `raw_content`（回退 `content`）；`failed_results` 用于报错 |

要点：`type:"deep"` 被 Exa 接受（返回 `resolvedSearchType`）；`include_answer=advanced` 实测返回非空 `answer`；guided query 经 `highlights.query` 生效（Exa summary/highlights 会围绕引导语聚焦）。Gemma4 返回必须含 grounding chunks，否则不把未接地模型正文注入。Exa 接口返回 `costDollars`，属计费/额度调用。

### 有搜索没搜成时

一个准备任务（分块时是一块）或一个纠错窗的查询只要有一条没搜成，任务就停下（`web_search.settle_searches` 抛 `SearchUnservedError`）；`--accept-flawed` 开着时缺着这几条的结果继续，且不写知识库（owner 2026-12-25）。一条就停，是因为一条查询要几家都答不上才算没搜成，后面的多半也搜不成。

- **没搜成与没搜到分开**（`QuerySearchResult.unserved`）：断网、限流、额度用尽、key 被拒是没搜成；只要有一家正常回答了「没有结果」（回答里有结果列表、列表是空的，后备原因记 `no_results`），这条查询就算搜过。回答的格式认不出时算没搜成，理由同上面「零条结果按失败处理」；Gemma 4 没给来源时也算，分不出是真没有还是丢了那次搜索。写进 prompt 的标记也不同：「（没有搜到结果）」与「（搜索失败：…）」。
- **两种执行形态都管**：batched 在回填之后判；本机 Agent 经 harness 的 `web_search` 搜的，读会话事件里的 `unserved`（`web_search.unserved_searches`），会话结束后判；同一条查询在会话里重搜成了就不算。放行时，修复轮沿用它接着的前几轮的标记，另起的会话（换会话重试、拆半的另一半）重新算。模型自带的搜索（`native`）失败时 harness 看不到，不管。
- **停下之后**：batched 的请求回复已进 checkpoint，重跑只重新搜索、不重问；Agent 会话的回答不进 checkpoint（`search_failed`），重跑整个重做。
- **放行之后的记录**：准备任务的背景标 `flawed`（原因 `search_failed`），对应的行记进 `ContextPack.unsearched_source_ids`；窗口记录带 `unsearched`（`window` 是自己的搜索，`preparation` 是背景的），另写 `correction_window_unsearched`。前者与 `scope: window` 的窗列进任务报告「Accepted With Flaws」。不计入 `FlawedBatchError`：搜索不通说明不了模型有问题。
- **不写知识库**：这样的窗不留任务反馈，知识更新按记录把它的行整窗剔除（`knowledge.materials.load_unsearched_windows`），以后同一窗有了搜索正常的回答就恢复，续跑沿用放行过的窗时会重写一次记录；一个窗都不剩时跳过更新（`skipped: no_windows`）。
- **分块准备时**：没搜成的那一块只剔除它自己的窗口，知识更新也不读它的通用背景（`ContextPack.searched`）；它定的名字仍在全片名字表里，别的块的窗口与知识更新读得到。

## 准备任务（一条对话，按轴收放请求通道）

准备任务（`stages/prepare_task.py`，2026-09-09 起取代旧的 r1/r2 两轮 + 多轮搜索 loop）在 `research` 任务组上跑，角色标签
`general_capable`。输入是带窗口标记的紧凑字幕文本（`源序号|文本`，边界处插入 `--- window N ---`）、用户额外信息、
`retrieval=local` 下由 harness 预提取的 `--extra-info` URL（≤8 个，`<note_url_extracts>`），以及知识开启时的各类别 index
与按备注命中预注入的词条（≤8 条）。哪些请求块出现由 `retrieval` 与知识索引实况决定、与 `media` 无关——逐档表见
[`llm_harness_behavior/switches-and-task-graph.md`](llm_harness_behavior/switches-and-task-graph.md)「准备任务与请求通道」；这里只讲这条对话本身。

- **首条消息**：完整任务 + 交付契约 + 「获取缺失输入」一节（三种形态：batched 请求通道 / agentic 自取 / 无外部证据，
  `fragment_prepare_{request_channel,agentic_acquire,no_evidence}_v1`）。模型要么直接交付 `<context_pack>`，要么只输出
  `<analysis_notes>`（≤1500 token）与请求块：`<requested_entries>` / `<keep_entries>`（有索引时；
  request/keep canonicalize 后各≤8、合计≤12，keep-first，超限从 request 尾部丢弃；下游没有请求能力的档位 request 直接 12）、
  `<search_queries>`（仅 `local`；上限 `min(16, 8 + sqrt(原始段数)//10)`，可带 ` >> 引导语`）。
- **回填**：harness 从本地 KB 加载词条全文、执行一轮本地搜索，把两者作为下一条 user 消息追加（`prepare_task_results_v1`；
  模型的请求回复原样作为 assistant 消息放回历史，REST 适配器因此仍只发一段合法历史）。回填只有一次：第二条回复必须交付，
  再提请求按解析失败处理、走同一重试预算，不会有第二次回填。
- **交付**：`<context_pack>` JSON——`general_context` 注入所有窗口；harness 把模型按窗口 id 给出的 `window_contexts`
  绑定为 `{window_id, first_source_id, last_source_id, context}` 区间后落盘。`retrieval=native` 的交付调用自身开原生搜索
  工具；`none` 且无索引时 prompt 要求 `sources` 写 `[]`、自行推断的译名在 `note` / `rule` 标「未核实」，仍未覆盖的疑点进 `uncertainties`。采集反馈时（`--knowledge update`，或参考资料导入）交付还带
  `<task_update_feedback>`；`--style auto` 时带 `<style_selection>`（见 [`knowledge.md`](knowledge.md)）。分块调查时每块
  都看到风格目录、各交一票，汇总按票数（同一处「style 类别」）。
- **执行策略 agentic**（任务链全是 `local_agent`）：请求通道关闭，prompt 改为「用授权的工具自己取、一次回复直接交付」。
- **`native` 对 `local` 的读数**：同一素材、同一模型各取 3 个样本，`native` 认出的背景实体并集是 `local` 的 1.6 倍
  （33 vs 21），专名也更准（一个角色的全名 `local` 给错、`native` 给对）。差别在时序：`local` 的搜索词要在见到内容之前一次定好，
  `native` 能边读边追问。⚠ 不回报来源 URL 的后端（agy）上，模型会编造形似真实来源的链接填进 `sources`（YouTube video id
  写成 `genshin_last_legacy`、`4gamer.net/games/000/G000000`），每次编的都不同，所以 `research._mark_unverified_sources` 给这类
  后端的 `sources` 标未核实（见 [`llm_harness_behavior/switches-and-task-graph.md`](llm_harness_behavior/switches-and-task-graph.md)「会话清单与选模规则」里 native 检索的出处记录一条）。

纠错时按正文 source-id 覆盖匹配窗口笔记：优先拼接完全落入当前窗的旧笔记，否则取包含当前窗的
最小旧笔记；横切旧区间则不注入。拼接上限 8,000 token，截断写
`window_context_truncated` artifact（上限常量与其他注入上限一起在 `config.py`）。
笔记没有区间的 context（模型刚吐出、尚未绑定的中间态，或落盘早于区间寻址的旧产物）
**不可注入**，因此读取时直接判为不兼容：走 `*.invalid[.N]` 备份并重跑准备任务，而不是
只拿 `general_context` 交差——那等于把用户已经付过配额的逐窗笔记静默丢掉。
绑定时窗口 id 不在计划里的笔记无处安放、只能丢弃，此时落 `window_context_bind_report`
并向 stderr 告警：模型把 id 系统性写错会丢光逐窗笔记，而产物看上去完全正常（已绑定、
0 条），上面那道「未绑定即不兼容」的闸恰恰看不见这种情况。

因此 `media=text` 也可以有完整的准备任务；旧的"文本路线不调查、关键词条直塞纠错窗"
路径已经删除。

预算与失败处理：

- 每条消息必须满足 `prompt_input_limit`；超限直接报错，提示先切分音频。不做 map/reduce。
  ✱ 它**不是常量**（2026-09-03 起）：由绑定组的 catalog 行算出，免费 Gemini 上仍是 194000。
- 模型输出标签块/JSON 解析失败时同请求最多再试 5 次（`max_parse_retries=5`，共 6 次调用），仍失败则任务失败（`<context_pack>` 缺失时会尝试直接解析裸 JSON 兜底）。
- 每条回复、usage token 计数和解析错误写入 task artifact（`prepare_task_request` / `prepare_task_response`）；builder 的完整入参落
  `research-prepare-input.json`（`session_replay` 的 `prepare-task` 读它）。
- 首条消息的 URL 预提取块与回填消息的搜索块都接入 content-filter 阶梯（`docs/llm_harness_behavior/validation-retry-and-merge.md`「内容过滤阶梯与采样参数」）。
- 请求回复与交付回复各自是一个 session checkpoint（`prepare-t1` / `prepare-t2`，key 为块 id 或 `main`），中断后按精确输入哈希复用。

**旧形态（2026-09-09 删除）**：r1 提需求 → 本地搜索 loop（Research Contract / Progress / Evidence Pack，最多 3 轮，
`search_judge` 任务组的 judge 逐轮筛证据）→ r2 消化；fast 另有一个把 r1 与每窗查询轮合并的融合轮。三者都是独立 API 调用，
靠 harness 在轮间搬运状态。要回溯它们的正文，看 `f5ba89df` 的父提交（`research.py` / `search_loop.py` / `stages/fast_session.py`
及 `research_round{1,2}_v2` / `search_loop_v1` / `fast_round1_v1` 模板）；取舍依据在
维护者的本地计划里（不随公开快照发布）。

## 超长素材分块调查（2026-08-30 落地，plan W7 / P8）

「超限直接报错」在闸门之上不再成立：调查 transcript（`id|文本` 行）超过分块上限时，研究阶段按
**整数个调查窗口**切块（`plan_research_chunks`，贪心、确定性、绝不切开窗口；单窗超限自成
一块），每块跑完整的准备任务（同一条对话形态），一块接一块：第二块起带上前面各块定下的名字（见下面「后块沿用前块的名字」）。阈值以下沿用单次路径，行为不变；
`retrieval=native` 不进入分块；`retrieval=none` 也按块跑准备任务（只挑词条与整理素材），拼合是确定性的。
194k 的每轮输入硬查仍然在——它现在约束的是单块。

分块上限（`research.research_transcript_cap`）：`config.toml` 的 `[chunking] research_transcript_max_tokens` 写了就用它（`0` 关闭）；
没写取准备任务那一格的规划限额 `ModelLimits.research_transcript_max_tokens`，默认 **50,000**（owner 2026-11-08，原 100,000）；那一格绑定组的 catalog 模型可以各自声明 `prepare_chunk_tokens`，组内取最小、没写的成员按默认计。
按本机产物量（2026-11-08，离线计数器）：日语转写每小时音频约 1.56 万 token（中位数，6.2k–24.2k），50k 约 3.2 小时；
一个满的纠错窗口在 `id|文本` 下约 4.6k，所以一块约 11 个满窗、实际约 12–15 个窗口。

- **Resume**：每块的产物落在 `research-context-cNN.json`（按块输入哈希重放，重跑只补没跑完的
  块）；准备任务的 session checkpoint（key 为块 id）与 exchange 前缀都带块 id，互不覆盖。
  所有块完成后才拼最终 context pack，纠错不会对着半份上下文开跑。
- **拼合是纯函数**：块 id（c01、c02…按素材先后）、顺序、合并说明文字全部固定，不加额外 LLM 归并轮。逐窗笔记按
  互不重叠的 source-id 区间直接串联；各块的 `entities`、`terminology`、`asr_risks`、`speakers` 合成一张「全片名字表」，
  其余字段一块不丢地存成 `{全片名字表: …, c01: …, c02: …}`，context pack 另存每块调查窗口覆盖的首尾 source id
  （`general_chunks`，不含名字表）。单块运行没有名字表与这个字段，形状不变。
- **后块沿用前块的名字**（`general_context.py`；owner 2026-11-08、11-09）：第 k 块（k≥2）的首条 user 消息在转写之前多一个
  `<earlier_chunks>`，是 harness 拼的前 k−1 块名字表加各块的 `global_summary`；准备任务的 system 多一段「分段接续」：
  照用表里的写法与身份，摘要、专属背景里也用，已有的条目不重抄，认为哪条错了照样沿用、把意见写进 `name_disputes`。
  - 名字表**先出现的为准**：按原文键（`name`、`source`）去重，后来的同键条目丢掉；`asr_risks` 是局部的，键是
    `(heard_as, should_be)`，改法不同的都留。所以一份长素材的名字只定一次，与一块的素材一样。
  - 后块的不同意见不进任何纠错、校对或裁判的输入：`name_disputes` 与重抄成另一种身份字段（`entities` 的 `zh`、`type`，
    `terminology` 的 `zh`，`speakers` 的 `role`）而被丢掉的条目记进块记录，全部块跑完后一条告警（`research-name-disputes`）
    列给用户，告警不拦运行。觉得后面的对，把写法写进 `--extra-info` 再跑，准备任务自动重做；改知识库的话要先删掉
    `research-context*.json`（知识库不在复用闸门里）。
  - 带入与全片名字表的上限都是 **8k**（启发式计数器，哪台机器上算都一样，带入文本是下一块输入哈希的一部分）：超了先去掉
    说明字段（`note`、`rule`、`reason`），带入再从最早的摘要丢；条目一条不丢，仍超就整张照给并告警
    （`research-carry-over-cap`、`research-name-table-over-cap`）——名字只在表里，丢条目就丢了某些窗口自己的名字。
  - 续跑：带入文本进块的输入哈希，前面的块交付变了后面的块重跑；第 1 块不带入，哈希不变。
  - 已知的限制：同一个人写成不同的原文键（假名与汉字各成一键）时两条都留，分歧清单也看不见。
  - 不做的：后块改正前块（要把改正同步到前块写的摘要与专属背景、作废指向旧写法的误听，见 `ledgers/llm_followups.md`）；
    块并行（可选的 follow-up，同处）。
- **每个纠错窗口按自己所在的块取通用背景**（`general_context.py`；owner 2026-11-08）：本窗正文与哪几块的区间相交，
  那几块总是给（本块自己超过上限也照给，告警）；别的块按与本块相隔的行数由近到远、等距时靠前的先，逐块加到
  第一块放不下 **20k** 为止，不跳过它去试更远的小块。20k 按实际发出的文本计：`indent=2`、去掉 `speakers`、含合并说明、
  全片名字表与末尾点名本窗所在分段的那句。距离从本块量、不从窗口量，所以同一块的窗口拿到逐字相同的文本，前缀缓存照旧复用，
  跨块时断一次。合并说明告诉纠错模型：可能只列出其中几段；写法以全片名字表为准，各段摘要与本窗专属背景里写得不同时照名字表。
  组装时按块各告警一次哪几块的窗口丢了哪几块（`research-general-chunks-dropped`）。窗口或块的区间在当前字幕里定位不到时，
  该窗回退到整片视图并告警（`research-general-unplaced`），不会变成没有本块。
- **整片视图**（`ContextPack.general_text_whole`）只给知识更新：它一次处理多个窗口，没有本块；名字表加各块按块序拼、超 20k 从尾部整块丢。
- **pass 3 校对与说话人裁判**按同一份选块：校对的各列表与摘要按窗选（窗口的源序号取自成品行的 `source_ids`），
  两处的名字都读全片名字表（`general_blocks` 把它排在选中的块之前），摘要按窗选、本块在前，1600 字截掉的是最远的块。这两处渲染的是列表与摘要，
  沿用纠错 JSON 的 20k 选块结果是近似。
- 旧的合并形状（顶层有「合并说明」）加载即报错：续跑时它按读不了的准备结果挪到一边、重跑准备任务，`--context-file` 给它直接报错。
- `<keep_entries>` 按块序并集去重后取前 `KB_TRANSFER_MAX_ENTRIES`（local；none 用窗口总额）。
- **块一律串行**（2026-11-09 起，`continuity=parallel` 也一样）：后块要前块的名字。块间共用一个 ExchangeLogger /
  SessionCheckpointStore / WebSearchClient。
