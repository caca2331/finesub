# 自定义 provider 与文本 adapter

> **要接一个自己的 endpoint，先去** [`manual/guide/custom-models.md`「接入自定义模型与端点」](manual/guide/custom-models.md)：
> 该写哪几列、key 放哪、怎么绑格子、第一版的三条硬限制，都在那儿。**本文不讲怎么配**——
> 它是实现契约与供应商行为差异的调研台账，写给要改 adapter、或要判断「这家为什么这么回」
> 的人。两份是同一件事的两半，分界是读者不是主题。

状态：已实现第一刀（纯文本），另有三种 Decisions 接口（见[Decisions 接口](#decisions-接口)）。实现在 `src/finesub/llm/provider_transports.py`（两个薄传输）+
`llm_runtime.chat_complete` 的按 provider 分派；用户声明入口是数据根的 `model_catalog.toml`
（事实）+ `config.toml` 的 `[llm.model_groups]` / `[llm.presets]`（编排）——样例见
`config.example.toml`，有一致性测试防漂移。
不用 litellm（D19：会丢 `thinkingLevel`、结构化 `quotaId`、cached-token usage 三处精度）。

## 供应商行为调研（2026-08-11，Sonnet 调研代理产出，已按实现取舍裁剪）

关键事实（★ = 已在实现中消化）：

| 主题 | OpenAI 官方 | DeepSeek | Anthropic |
| --- | --- | --- | --- |
| ★ 模型名 | — | **`deepseek-chat`/`deepseek-reasoner` 已于 2026-07-24 停用**。现为 `deepseek-flash`（V4.1 Flash，不带版本号）与 `deepseek-v4-pro` + thinking 开关：2026-09-12 实测传 `deepseek-v4.1-flash` 返回 `INVALID_REQUEST`，报错原文列出的受支持名只有这两个，所以旧的 `deepseek-v4-flash` 也不在其中 | — |
| ★ reasoning 模型 × 采样参数 | 传 temperature 等 → **400** | 静默忽略 | 新模型（Opus 5/Sonnet 5 等）整体移除采样参数，传了 400 |
| ★ 思考深度 | `reasoning_effort`（none…max，按模型） | `thinking:{type}` 或 `reasoning:{effort}` 两种方言 | `thinking:{type:"enabled",budget_tokens}`（另有 `output_config.effort`） |
| ★ 输出上限参数 | 推理模型（o 系列、GPT-5 一族）拒收 `max_tokens`，回 400 并点名改用 `max_completion_tokens`；非推理模型两个都收 | 官方文档只有 `max_tokens`（2026-11-26 查，不写时默认上限约 4096 是第三方文档的说法） | 不适用（Messages API 的 `max_tokens` 必填） |
| ★ 截断 | `finish_reason="length"` | 同左；另有特有值 `insufficient_system_resource`（资源不足中断，宜重试） | `stop_reason="max_tokens"` |
| ★ 拒答 | `content_filter` | `content_filter` | **`refusal`**（HTTP 200 + stop_reason，可能已部分输出） |
| ★ 限流/余额 | 429；余额尽也是 **429 `insufficient_quota`** | 429；余额尽是 **402** | 429 `rate_limit_error`；过载 **529 `overloaded_error`** |
| ★ cached usage | `prompt_tokens_details.cached_tokens` | 扁平 `prompt_cache_hit_tokens`/`prompt_cache_miss_tokens` | 顶层 `cache_read_input_tokens`/`cache_creation_input_tokens` |
| ★ 思考输出 | 不返回内容，只计数（`completion_tokens_details.reasoning_tokens`） | `message.reasoning_content`（vLLM 已改名 `reasoning`） | `thinking` content block；token 并入 output，另在 `output_tokens_details.thinking_tokens` 计数（传输读进 `reasoning_tokens`） |
| ★ 原生 seed | Chat Completions 有（Responses API 无；确定性弱） | 仅第三方提及，未一手确认 | 无 |
| ★ Messages API | — | — | `x-api-key` + `anthropic-version`；`system` 是顶层参数；`max_tokens` 必填；同角色连续消息服务端自动合并，首条须 user |
| 方言差异 | — | 与 OpenAI 一致（Bearer / `/chat/completions` / `max_tokens`） | — |
| vLLM/Ollama | 未知参数**可能 400 而非忽略**（vLLM 有社区实例）；Ollama 本地默认无认证但要求占位 key | | |

未确认项（用前实测）：DeepSeek 384K max output 的准确性、DeepSeek 错误体字段名、
`reasoning_tokens` 计费口径、OpenAI `xhigh`/`max` 按型号可用性。

## 实现契约（对应 §10.1 七项）

- **归一化目标**：两个传输都输出 OpenAI-ish 形状（`choices[0].message.content` +
  `finish_reason` + 嵌套 `usage` details）——harness 下游（`extract_token_distribution` /
  `extract_finish_reason` / `is_prompt_blocked`）本就双兼容 Gemini 与该形状。
  Anthropic `end_turn→stop`、`max_tokens→length`，`refusal` 原样透传并被
  `is_prompt_blocked` 识别；DeepSeek 扁平 cache/reasoning 字段、Anthropic 的 `output_tokens_details.thinking_tokens` 折进嵌套 details；
  `reasoning_content`/`reasoning`（原始思维链）一律剥除，绝不当可见输出。
- **D18**：非 Gemini 一律**不传采样参数**；重掷扰动是 prompt 末尾 `(seed=N)` 文本
  （provider 无关，`chat_complete` 在分派前统一追加；只在原样重问时追加，见[缓存](#缓存)）。
- **thinking**：抽象档位来自预设级思考旋钮（`[presets.<id>.thinking]`，难度回落、缺省
  medium）；模型在 catalog 的 `thinking` 列声明自己的映射。**缺省是恒等**
  （`true`，这一列留空时也是它）——三家的档位词本来就同名：
  Gemini `thinkingLevel`、OpenAI 系 `reasoning_effort`、Anthropic `output_config.effort`
  都取 low/medium/high（前两者另有 xhigh/minimal 等扩展值）。端点用别的词才写
  `high映射,med映射,low映射` 三个取值覆盖；`false` = 不发思考参数（对未知字段会 400 的
  自建端点的声明式出口）。client 逐候选换算，产物记录映射后实际发出的值。
- **输出上限**：OpenAI 兼容的请求默认把上限写成 `max_tokens`。回 400 / 422、报错里同时点名 `max_tokens` 与 `max_completion_tokens`（OpenAI 推理模型的原话是「不支持 `max_tokens`，改用 `max_completion_tokens`」）时，同一请求改用新名字重发一次；重发成功后，这个端点上的这个模型在本进程里之后都用新名字（按端点 + 模型记，同一个端点或中转站上只有部分模型拒收旧名字）。不默认发新名字：DeepSeek 与 Ollama 的文档没有它（2026-11-26 查），不认识字段就忽略的服务会静默退回它自己更小的默认上限，被拒重发这条路接不住那种情况。只点名 `max_tokens` 的报错（如 DeepSeek 的取值范围错误）原样抛出，不重发；vLLM 的上下文超限报错也同时点名两个名字，会多重发一次、照样被拒后原样抛出，不记住。
- **流式**：两个传输都发 `stream: true`（OpenAI 兼容另带 `stream_options.include_usage`，否则流里
  没有用量），由 `streaming.py` 的拼装器拼回上面的形状。终止标记：OpenAI 兼容是 `[DONE]`，或已见
  `finish_reason` 且已拿到 usage；Anthropic 是 `message_stop`；没等到就当截断。用量取全流最后
  一个非空 `usage`（OpenAI 放在 choices 为空的块、OpenRouter 放在结束块、Gemini 兼容端点每块
  累计）；Anthropic 是 `message_start` 的输入用量加 `message_delta` 的累计输出。只有正文增量算
  可见输出（`first_output_sec`、`partial_chars` 与失败时留下的半截正文只算它）：
  `reasoning_content` / `reasoning`、Anthropic 的 `thinking_delta`（默认 `display: "omitted"`
  时是一个空串）只是让软超时的静默重新计时的字节。
- **失败分类**：非 2xx 抛 `RuntimeError("HTTP <code> <body>")` 走现有关键词分类；流里的报错事件
  （Anthropic `event: error`、OpenAI / OpenRouter 的顶层 `error`）抛同样文本形状的
  `ProviderStreamError`，状态码取语义码：Anthropic 按错误类型（`overloaded_error` 529、
  `rate_limit_error` 429、`api_error` 500 …），OpenAI 系按数字 `code` 或 `insufficient_quota`
  之类的字符串，认不出按 500；
  新增两条映射——**402 → quota**（DeepSeek 余额尽）与 **429 `insufficient_quota` → quota**
  （OpenAI 账户额度尽），组内直接推进而不是原地重试。**日封禁不适用**：strike 依赖
  Gemini 结构化 `quotaId`，其他供应商的 429 归 rate_limit，撞满就退避重试；例外是错误文本明确说的是日额度
（`client.is_daily_quota_error` 认的 `per day`、`daily quota` 等），仍归日封禁。
- **联网搜索**（catalog 计划 D9，2026-11-09）：只在 `retrieval=native` 的调用上发。Anthropic 带
  `{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}`（基础版：带动态过滤的
  `web_search_20260209` 只有较新的模型认，Vertex 与 Azure 上的 Claude 也只有基础版）；拼装器另留
  `server_tool_use`（搜索词）与 `web_search_tool_result`（结果 URL）块，按 `tool_use_id` 记成一次搜索
  一行的检索记录，正文去掉紧挨在每次搜索前面的那段开场白，`usage.server_tool_use.web_search_requests`
  记进调用记录。`pause_turn`（服务端循环跑得久时 API 暂停了它，官方不给同步调用的轮数上限；超过 `max_uses` 的搜索则是
  `max_uses_exceeded` 错误结果、模型照常作答）不续接：抛 `SearchTurnPaused`（不带状态码、`route_failure_kind =
  "transient"`），不原地重试、不进冷却（冷却后的探测撞上它也算服务端答了、冷却结束），候选链换下一个成员——续接要每段各算硬截止、静默备份会重跑
  并重扣搜索费、合计输出会被误判成截断。回复以 `stop_reason = "tool_use"` 结束或带名为
  `web_search` 的客户端 `tool_use` 块，说明端点没在服务端搜，抛 400 的 `ProviderStreamError`，
  这次调用失败、不换成员。OpenAI 兼容方言没有通用开关：模型的 `search_request` 浅合并进请求体顶层，
  加载时拒绝与传输自己写的键同名；检索记录只记一行「开了搜索」。开了搜索的调用不进估算校准的样本：
  返回的输入 token 含搜到的内容。两处已知的不精确：`web_search_requests` 只记在作答的那次尝试上，被静默备份
  替下的请求和因 `pause_turn` 失败的尝试搜过也不计（少计，不影响路由）；主请求触发上面的 400、而静默备份
  正在跑并以硬超时结束时，抛出的是备份的超时，判为 TIMEOUT，会换成员——只在主请求先静默到触发备份时出现，
  后果只是换成员，不会不搜就作答。
- **usage**：报告与校准以 API 返回值为准（缺失记 0 交由现有口径处理）。
- **媒体**：第一刀不做（`supports_audio/video=false` 固定）；纯文本强模型用在音视频素材
  上的路径是 `--media text`。
- **key**：`FINESUB_KEY_<PROVIDER_TIER>`（可用 catalog 的 `key_env` 键覆盖），走 `secrets.py`
  同一条加密 `.env` 路径，不另开明文存放点。
- **声明位置（2026-08-12 起）**：provider 方言与 base_url 是**事实**，写在数据根的
  `model_catalog.toml` 的模型表上（`provider_kind` / `base_url` / `key_env` 三个键），一个表即声明
  provider + fact + target；`config.toml` 只留模型组与预设。旧的 `[llm.providers]` /
  `[llm.models]` 会报错并指向新位置。

## Decisions 接口

Decisions 模型只回答是非题，给出「是」的概率；只用于纠错前的弹幕浓缩（任务组 `chat-condense-decisions`，行为见
[`llm_harness_behavior/chat-condense.md`](llm_harness_behavior/chat-condense.md)）。三种方言（`provider_kind`），实现在
`provider_transports.py` 的 `decide` 一族，不流式（没有正文可等），一次请求的时限 120 s：

| 方言 | 请求体 | 判据 | 认证 |
| --- | --- | --- | --- |
| `decision_gemini` | `{model, input, questions: {名字: {type: "noul", criteria: {true_description, false_description}, instructions}}}`，地址是 `gemini_api_base` + `/decisions`（跟着 `GEMINI_BASE_URL`） | 放进每题的 `criteria` | `x-goog-api-key`，key 用 Gemini 两档的池 |
| `decision_systemone` | `{model, state, questions: {名字: {type: "noul", instructions}}}`，`base_url` 是完整地址 | 接在每题说明后面（「是表示……，否表示……」）：规范里有可选的 `criteria`，兼容它的服务（如 Cloudflare Clef）不一定有 | `auth_header`：`bearer`（默认）/ `api-key` / `x-api-key` |
| `decision_openai` | `{model, input, questions: [{type: "predicate", name, instructions}]}`；只对 `api.openai.com` 加 `prompt_cache_options: {mode: "explicit"}`，别的 OpenAI 格式端点（Azure、Vercel）不加 | 同上 | 同上 |

- **回答**：每题一个概率；拒答或缺的题不在结果里（不当作低分，按没回答处理）。用量：Gemini 读 `total_input_tokens`，另两种读 `input_tokens`。
- **失败**：非 2xx 抛 `ProviderHTTPError`，走上面同一套分类；400 且 `error.code` 或 `error.status`（小写比）在
  `DECISION_BLOCKED_CODES`（`safety`、`prohibited_content`、`blocklist`、`image_safety`、`content_blocked`）里是内容拦截，
  这一桶永久失败。200 却不是 JSON 算临时失败。
- **key、重试、额度、连不上的 host**：与生成调用共用 `llm_runtime.run_keyed`（`chat_complete` 也是它的薄包装），
  `llm_runtime.decide_call` 只多了发请求那一步。`RoleClient.decide()` 走候选链：启用、有 key 且不是每把都锁到当天结束
  （锁是逐把 key 的；否则记 `no_key` / `daily_exhausted` 跳过）、host 没判为连不上；只有当天额度换下一行，限速、临时失败、
  被拒都抛给调用方（浓缩照模型组退回字面匹配或停下）。`decision_targets()` 用同一个判法列出现在能问的行。两者都能给 `group=` 直接走某个
  模型组（浓缩续跑问记下的组）。
- **路由**：Decisions 行的后端是 `decisions`（`api-only`、`agent-text-preferred` 放行，`agent-only` 挡住），不注册成 provider，
  只能进 `chat-condense-decisions` 的模型组，生成行也不能进（`model_routes._check_condense_bindings`）；没绑不回落到
  `default` 预设，只认点名这个任务组的钉法；不参与路由身份（换绑定不作废已交付的窗口）。一次请求最多几题：`max_questions`，
  不写时 Gemini 1000、OpenAI 400。
- **验证到哪**：`gemini-decision-2` 免费档真机跑过（2026-12-16，弹幕浓缩换第二代时一场直播走完整条生产路径，与实验的回答排序相关 0.999）；OpenAI 与 System One 只有按文档写的契约测试，没有真机跑过。

## 缓存

各家都给最近见过的前缀打折，而一条 run 的调用共享很长的前缀：相邻两个纠错窗逐字相同的开头约占七成（system 加全局
context pack，断在 user 里本窗的字幕条数那句）。这里写的是为了让折扣落下来做的几件事，实现都在 `prompt_cache.py`；其余取舍的理由见 [`ledgers/llm_design_notes.md`「付费 API 前缀缓存的决策记录」](ledgers/llm_design_notes.md#付费-api-前缀缓存的决策记录2026-10-24)。
2026-10-24 在 OpenRouter、DeepSeek、Anthropic、Gemini 上各跑过一次，读数见下文[验收读数](#验收读数)。

现行行为（2026-10-24）：

- **记账**：用量分未缓存、缓存读、缓存写三份（`extract_token_distribution` 的 `cache_write_input_tokens`），任务报告的
  Provider 表多一列「of which cache write」。Anthropic 与 OpenAI 新模型的写入比普通输入贵，以前它被折进总数里看不见。
  只有 API 传输报写入：本地 agent 的写入照旧算在未缓存里（CodeBuddy 报的「写入」其实是上游没命中的部分，没有写入溢价；agent 档按订阅计费）。
- **OpenAI 兼容**：每次带 `prompt_cache_key`，值是 system 的哈希：同一份 system 的调用（一条 run 的各窗、同 prompt 的不同 run）
  路由到同一台机器；OpenRouter 也认它作会话键，把同一会话粘在一家上游。有的自建端点见到不认识的字段回 400（FastAPI 一类回 422），
  所以端点回 400 或 422 且报错点名这个字段时，当次去掉它重发一次，本进程里对这个 `base_url` 不再发（被拒的请求不计费）。不另设目录列（owner 2026-10-24：
  目录的列已经够多，能自动判断就自动判断）。
- **Anthropic**：system 后面一个 5 分钟断点，各窗、各 run 都读它。⚠ 跨窗只盖得住 system（约占一窗输入的六成）：全局 context pack
  在 user 消息开头、不在块边界上，Anthropic 读不到它；自动前缀缓存的几家能读到 system 加 pack（约七成）。调用方声明还有下一轮时（纠错窗的请求轮、准备任务带索取的 t1、后面要问窗内校对的纠错窗，
  `RoleClient.complete(followup_expected=True)`），开场的最后一条消息后面再加一个；对话的后一轮（fill、t2、窗内校对、修复轮）在开场末尾（第一条回复
  之前的那条消息）打同一个断点去读它——Anthropic 只从断点往前找条目，后一轮自己不打就读不到。后一轮自己声明还有下一轮时不再多打：它的下一轮重发的是开场，读不到它后面写下的条目。首轮不为修复轮预先写：写一次是 1.25 倍、
  读一次 0.1 倍，下一轮出现的概率要超过约 28% 才回本，而本机 1036 次纠错回复里修复轮约占 13%；第一次修复时才写，需要修一次的窗口约一半
  还要再修，第二次就读得到。带 seed 的原样重问不打尾部断点：下一轮重发的开场不带 seed，那里写下的条目谁也读不到。
- **保活**（2026-11-12）：Anthropic 的条目从写入或上次读到它的那次请求**开始**算 5 分钟，生成时间算在里面（[文档](https://platform.claude.com/docs/en/docs/build-with-claude/prompt-caching)），
  所以第一份回答想了 5 分钟以上，紧跟着的下一轮就读不到（Haiku 5.5 一个整窗想了 360 秒，窗内校对那一轮把约 4.2 万 token 的前缀重新写入）。
  发往 Anthropic 自家 API（host 是 `api.anthropic.com`）的调用发出 240 秒（`KEEPALIVE_SECONDS`）还没结束，就在旁边发一个保活请求，之后每 240 秒一个，调用结束就停：
  同一把 key、同样的 model、system、工具、`output_config` 与断点，消息截到最后一个断点为止（只有 system 打了断点时换成一条占位的 user），`max_tokens: 0`、不流式。
  它只读一次前缀（Opus 5.5 是普通输入的 0.05 倍、Haiku 0.1 倍），不生成；调用结束后下一轮至少还有 60 秒可以开始。
  它不碰失败请求会动的状态（host 能不能连上的记录、key 的停用与限流预约）；连不上、429、5xx 记一次失败、下一个照发；被拒（别的 4xx）或回复显示它没有只读前缀（有写入、没读到、有输出）就不再发，告警一次 `llm-cache-keepalive-stopped`。
  它花的 token 记在那次请求的尝试记录 `keepalive` 里，任务报告的 token 账并进那次调用（调用失败、或换了别的模型才答出来时，记成那个模型没答的尝试；调用结束时还在路上的那一次不计入）；调用自己的 `usage` 不含它，估算校准与限流读的是回答本身。
  Haiku 5.5 直连核过（2026-11-12，间隔压到 30 秒）：两窗各发 6 次、3 次保活，每次都读到整个前缀、写入 0，接着的窗内校对也读到、写入 0；其中不走请求轮的那一窗第一份就写下了开场。
  Anthropic 兼容的第三方端点（DeepSeek、Kimi 等）不发：它们怎么计 `max_tokens: 0`、有没有 5 分钟的条目都不清楚。软超时的备份请求也带自己的保活，与第一份刷新同一个条目，备份很少，不为它去重。
- **并行先暖**：两种付费方言上，同一前缀（端点、key、模型、system 哈希；缓存按账户分）冷的时候，第一个请求先发，同时到的请求等它结束再一起发；
  成功之后 5 分钟（Anthropic 缓存的默认寿命，三家里最短）内算热，不再等。串行从不等；并行每个前缀多等一次调用的时间。
  Gemini 不走这道闸：用它的主要是免费档，命中不省钱，等只费时间。没有前缀缓存的自建 OpenAI 兼容端点也会走闸，开跑时白等一次调用，不为它分辨。
- **seed**：只在原样重问时追加（[`llm_harness_behavior/validation-retry-and-merge.md`「内容过滤阶梯与采样参数」](llm_harness_behavior/validation-retry-and-merge.md#内容过滤阶梯与采样参数)）。首轮带了 seed，修复轮重发的首条
  user 就和发过的那条对不上，缓存断在那里。

各家机制里决定上面做法的几条（2026-10-24 查的官方文档；价格与门槛常变，动手前再查）：

- [DeepSeek](https://api-docs.deepseek.com/guides/kv_cache)：默认自动、存在磁盘上，几小时到几天；命中价约为未命中的 2%
  （[价格](https://api-docs.deepseek.com/quick_start/pricing)）；前缀要先被识别、建缓存要几秒，所以头一两个共享前缀的请求不中。
- [Anthropic](https://platform.claude.com/docs/en/docs/build-with-claude/prompt-caching)：不打断点就不缓存，最多 4 个；
  写 1.25 倍（1 小时档 2 倍）、读 0.1 倍；第一个响应**开始返回后**条目才可读，同时发出的请求各写各的。
- [OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching)：1024 token 起自动缓存，`prompt_cache_key` 只影响路由、
  不保证命中；Responses 的 `previous_response_id` 照样把整条链按输入计费，所以不用它。
- [OpenRouter](https://openrouter.ai/docs/features/prompt-caching)：缓存随上游；命中之后把同一会话粘在那家上游，前提是它的缓存读
  比普通输入便宜。免费模型输入价为 0，文档没提缓存；实测免费模型照样报缓存读（见下文验收读数）。

没做的：Anthropic 上给 context pack 单独打断点（验收那次 pack 约占一窗输入的 7%，省约 6%、只对 Anthropic 有用，代价是渲染层在 pack 边界把 user 消息切成两块；pack 占比超过两成时再议）；Gemini 的 `cachedContents`（按存储时长另计费，隐式缓存够用时不加）；把字幕条数那句挪出提醒段让前缀再长约 6%（改提示位置，
要做质量对照，收益不够）；价格进目录、报告直接出金额（价格变得快，进目录就要有人维护）。

### 验收读数

2026-10-24，每家一次，日语直播素材、纯文本。「第 2 窗起」= 首个纠错窗之后的纠错调用里，缓存读 token 之和 ÷ 输入 token 之和。

| 端点 | 跑法 | 第 2 窗起 | 说明 |
| --- | --- | ---: | --- |
| OpenRouter 免费模型（`nvidia/nemotron-3-ultra-550b-a55b:free`） | 改后串行，10 窗 | 40% | `prompt_cache_key` 不被拒；10 窗里 3 窗首轮读 0，命中不保证 |
| DeepSeek `deepseek-flash` | 改后并行 4 路，5 窗 | 85% | 先暖闸门生效：首窗读 0，后发的两窗各读 13,952；占比被截断后的原样重问抬高，各窗第一次调用约 58% |
| Anthropic `claude-haiku-5-5` | 改后串行，只跑完首窗 | 54%（首窗拆出的两半） | t1 写、t2 整段读回；system 断点被之后每次调用读到；写入进了报告 |
| Gemini `gemini-3.5-flash-lite` 免费档 | 改前、改后串行各一次，3 窗 | 45% → 61% | 改后修复轮读到首轮输入的 95%；改后紧接改前跑，首轮命中可能沾了改前的缓存 |

- 各家各窗第一次调用读到的都约等于 system 那么多（约占一窗输入的 52–58%）：那次 context pack 只有约 2,500 字符，自动缓存比 Anthropic 多读的很少。
- DeepSeek V4.1 Flash 与 Haiku 5.5 不发思考参数时默认思考，两次都把 32k 输出上限用在了思考上（Anthropic 那次因此只跑完首窗）；目录不加「关掉思考」的写法，见 [`ledgers/llm_design_notes.md`「catalog 不加「关掉思考」的写法（owner 2026-12-06）」](ledgers/llm_design_notes.md#catalog-不加关掉思考的写法owner-2026-12-06)。
