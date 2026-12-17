# HTTP 传输、流式超时与宿主熔断

- **职责**：`api_http.HostBreaker` 连不上的 host 判定与 `TunnelWatch` 代理 CONNECT 监测、REST 流式调用两段超时与静默备份对冲、单调时钟硬截止、`api-partial/` 留存、`streaming.py` 拼装例外，以及媒体上传独立重试与取消。
- **改这里时还要看**：API 速率限制、combo 冷却与 key 池轮换见 [`../llm_harness_routing.md`](../llm_harness_routing.md)，窗口校验重试与退化重做见 [`validation-retry-and-merge.md`](validation-retry-and-merge.md)，下载侧路由与 connect 时限见 [`../download-routes.md#1-路线解析`](../download-routes.md#1-路线解析)。
- **主代码入口**：`src/finesub/api_http.py::HostBreaker`、`src/finesub/llm/http.py::stream_within_deadline`、`src/finesub/llm/http.py::hedge_on_silence`、`src/finesub/llm/media_upload.py::upload_gemini_file`。
- **关键搜索词**：`HostBreaker` `HostUnreachableError` `NO_RESPONSE_CONNECT` `host-connect-failed` `host-unreachable` `host-reachable` `TunnelWatch` `CONNECT_TIMEOUT_SECONDS` `api_timeouts` `llm-api-soft-timeout` `llm-api-backup-outcome` `SUPERSEDED` `DeadlineExceeded` `STREAM_INTERRUPTED` `api-partial` `CONSECUTIVE_TIMEOUT_ABORT_COUNT` `UploadCancelled` `gemini-upload-failed`

---

## 连不上的 Host 与代理隧道

被墙、代理未开或代理卡死时，连接阶段失败会按解析出的每个 IP 逐一等满 connect 时限。进程级 `src/finesub/api_http.py::HOST_BREAKER`（`HostBreaker`，按 `(host, route)` 键控，**不持久化到 `.state`**，fork 子进程重置）让同一进程只付一次发现代价并报明原因。**刻意不做 IP/地区预判**：第三方服务与 TUN/系统代理场景下极易误判，连接阶段失败才是直接证据（实测数据见 [`../experiments/llm-harness-calibrations.md#hostbreaker-与-counttokens-本机实测`](../experiments/llm-harness-calibrations.md#hostbreaker-与-counttokens-本机实测)，决策见 [`../ledgers/llm_design_notes.md#连不上的-host-与离线-tokcount-的决策记录2026-11-09`](../ledgers/llm_design_notes.md#连不上的-host-与离线-tokcount-的决策记录2026-11-09)）。

### 连接失败判定、路由与三态告警

- **按类型判定（绝不看文本）**：`src/finesub/api_http.py::is_connect_failure` 只认 `CONNECT_FAILURES`（`httpx.ConnectError`、`ConnectTimeout`、`ProxyError`，沿 `__cause__`/`__context__` 递归查找）以及 `TunnelWatch` 标记的 CONNECT 超时。拿到任何响应（含 4xx/5xx，包括 `HTTPStatusError`）均算连上；读超时、`PoolTimeout`、`DeadlineExceeded` 不算连接失败。
- **路由与代理规则**：`src/finesub/api_http.py::current_route` 优先读 `[api] proxy`（兼容旧 `[llm] proxy`），未设时读 `urllib.request.getproxies()`（环境变量与 Windows 系统代理），均无则直连。`proxy = "direct"` 显式忽略环境代理；**不支持 SOCKS 代理**（`configured_proxy` 直接抛 `ValueError`，owner 2026-11-09，因 socksio 握手无超时易挂死）。切换路由即换新键，立即重新尝试。
- **三态 Warning**：连续失败首次即发 `host-connect-failed`（含 host、路由、异常正文截断）；连续失败满 `UNREACHABLE_AFTER_SECONDS` 判定不可达并打 `host-unreachable` 与建议（两次失败间隔超 `STREAK_GAP_SECONDS` 重算）；拿到响应恢复时打 `host-reachable`。无绑定 reporter 时经 `warn_visibly` 打到 stderr，不静默。

### 可选 vs 必需分支、恢复与候选链交互

- **可选环节（`HostBreaker.gate_optional`：`countTokens`、Exa / Tavily / Gemma4）**：判定后除探测外一律 `SKIP`，直接走替代品（启发式计数、下一检索源并记 `SearchFallbackEvent(reason="host_unreachable")`）。探测间隔从 `PROBE_INTERVAL_SECONDS` 指数翻倍封顶 `PROBE_INTERVAL_MAX_SECONDS`；同一 `(host, route)` 同时最多 1 个探测（由 `HostBreaker.probing` 在该次调用结束时释放，无论成功失败，其他请求成败不释放名额），探测本身不重试。
- **必需环节（`HostBreaker.gate_required`：生成调用、媒体上传）**：无替代品，判定后返回 `ONCE`——每次调用仍试一次、不重试；正在退避中的调用在下次重试前见已判定即停。连接失败告终抛 `HostUnreachableError`（`route_failure_kind="unavailable"`），驱动候选链切往下一个 provider；若该次拿到了响应（429/5xx/400）则照常分类、记配额与换 key。
- **并发恢复**：任何请求拿到响应即调用 `note_reached` 清零判定（无需重启）。发出时刻早于 `last_reached` 的迟到旧失败被丢弃，防止并发旧失败覆盖新成功。
- **生成调用分类 `NO_RESPONSE_CONNECT`**：连接失败记 `NO_RESPONSE_CONNECT`，**不计入连续超时**、不触发连续超时中止、不置 sticky 耗尽、**不启动 combo 冷却**（冷却写 `.state` 跨进程生效，绝不能拿它记「连不上」）；combo 在 `PROBE` 阶段遇连接失败时经 `src/finesub/llm/rate_limit.py::ModelRateLimiter.release_combo_probe` 释放探测名额而不记耗尽。对冲请求中任一条拿到响应头即算连上。
- **host 归属与候选链跳过**：记在实际发往的 host——Gemini 生成调用设了 `GEMINI_BASE_URL` 时记在镜像 host 上，故 Google 不可达不影响镜像重试；媒体上传与 `countTokens` 不走镜像，始终记在 Google 上。同一候选链中某 `(host, route)` 连接失败后（判定前亦然），后续同 host 候选直接跳过（`reason="host_unreachable"`），一条链对同 host 只付一次等待；连接失败不丢已上传的媒体引用。

### Connect 时限与 `TunnelWatch` 代理 CONNECT 监测

- **分层 connect 时限**：`countTokens` 用 `src/finesub/llm/token_budget.py::COUNT_TOKENS_TIMEOUT`，Exa / Tavily 用检索自身短时限，其余（生成调用、Gemma4、上传、云端 ASR）共用 `src/finesub/api_http.py::CONNECT_TIMEOUT_SECONDS`（下载侧同值见 [`../download-routes.md#1-路线解析`](../download-routes.md#1-路线解析)）。connect 时限只管服务端开口前的 TCP / 代理 CONNECT / TLS，绝不截断服务端响应或长思考。
- **`TunnelWatch`（`src/finesub_bootstrap/http_client.py::TunnelWatch`）**：经 HTTP(S) 代理访问 HTTPS 时，httpcore 默认用**读超时**等代理的 `CONNECT` 回话——卡死的代理会拖满硬截止且归为 `ReadTimeout`（不计连接失败）。`api_http_client` 与下载侧 `create_client` 通过 `watch_tunnel` 钩子给每个 HTTPS 请求挂 `TunnelWatch`：仅在等待 `CONNECT` 回话期间将读超时临时改为 connect 时限，隧道建好后恢复，超时由 `in_tunnel_setup` 判为连接失败并在告警中写明「代理没有回应 CONNECT」。它识别 `CONNECT` 请求本身而非事件先后（兼容 `https://` 代理自身前置 TLS）。⚠ **维护约束**：实现依赖 httpcore `trace` 事件名，升级 httpcore 若改名会静默退回旧行为，由 `test_llm_api_reachability.py` 的真 socket 用例守卫。

---

## 流式调用与两段超时

`src/finesub/llm/llm_runtime.py::api_timeouts` 仅管 REST 生成调用（Gemini / OpenAI 兼容 / Anthropic / 检索 Gemma4）；本地 agent 使用 `LOCAL_AGENT_TIMEOUT_SECONDS`，上传 / `countTokens` / Exa / Tavily 各有独立时限。

### 两段超时公式与口径不变量

- **公式**：所有 REST 生成调用走 SSE 流式。硬超时 = `API_TIMEOUT_OVERHEAD_SECONDS + maxOutputTokens / API_TIMEOUT_FLOOR_TOKENS_PER_SECOND`（未传上限按 `API_TIMEOUT_DEFAULT_OUTPUT_TOKENS` 算），软超时 = `hard * API_SOFT_TIMEOUT_FRACTION`；三项可在 `config.toml [llm]` 覆盖：`api_timeout_overhead_seconds`、`api_timeout_floor_tokens_per_second`、`api_soft_timeout_fraction`（声明见 `src/finesub/settings.py`）。检索 Gemma4 硬超时固定 `src/finesub/llm/web_search.py::DEFAULT_GEMMA4_TIMEOUT_SECONDS`，软超时同比例。
- **为什么随输出上限变、不用固定超时**：流式只看得出答案在来，看不出还要多久；思考中的模型出正文前可能一个字节都不发。所以按「最低可接受速度写满本次允许的输出量」定时限。一次尝试最长约软超时 + 硬超时，一窗最坏约三到四个硬超时。取舍理由见 [`../ledgers/llm_design_notes.md`「API 调用改流式的决策记录」](../ledgers/llm_design_notes.md#api-调用改流式的决策记录2026-10-2223)。
- **口径红线**：`maxOutputTokens` 必须是**实际发出的上限**（已按剩余上下文钳位、含思考 token），**绝不能用规划输出估计 `output_reserve`**——回答允许超出规划估计，按估计定时限会腰斩正常长回答。

### 软超时静默对冲 `hedge_on_silence`

`src/finesub/llm/http.py::hedge_on_silence`（owner 2026-10-23）：

- **触发与并行**：按静默时长算（从请求发出起算，收到任意字节含响应头/保活注释/思考摘要/正文即重置）。静默满软超时发 `llm-api-soft-timeout`（报告原请求进度：未收响应头 / 已连上未出正文 / 已出字数），并在**同一 key** 上并行发一条相同备份请求（原请求不断，备份照常占该 key 的 RPM 与 TPM）。不直接断开原请求是因为静默无法区分「模型仍在思考」与「连接已死」。
- **竞胜与记账**：谁先拿到合法回答用谁，另一条立刻取消并记 `SUPERSEDED`，胜出者总记在 attempt 末尾；有过备份的成功调用再发 `llm-api-backup-outcome`。若原请求在备份等限流时已答中，备份不发出，但其限流预约与 `SUPERSEDED` 行照留。原请求记 `backup_sent_sec`，备份记 `backup: true`。最多两条（备份静默不再发第三条）。
- **双败处理**：两条均失败时一对合算为**一次尝试**，按**备份的错误**向下走（退避、换 key、连续超时计数），因其代表对端点更新的观测。
- ⚠ **本地用量盲区（owner 2026-10-23）**：被取消断开的输家拿不到 usage，其已耗 token 不进任何本地用量统计（会话 token 表与 `task-report.md` 成本视图），本地账面可能低于服务商账单。

### 单调时钟硬截止 `stream_within_deadline`

- **硬超时语义**：每条请求从各自发出独立起算，超期断开记 `NO_RESPONSE_TIMEOUT`。**故意不设响应头超时**（实测 Gemini OpenAI 兼容端点思考期间长时间不发响应头，见 [`../experiments/llm-harness-calibrations.md#流式超时与连接时限实测`](../experiments/llm-harness-calibrations.md#流式超时与连接时限实测)），无响应头只算静默。守卫测试在 `test/test_llm_http_deadline.py`（真 socket 的几条要加 `--run-network-mock`）。
- ⚠ **硬超时是整次调用的绝对截止，不是 httpx 的 timeout**：httpx 超时只限单次读写，慢滴字节的服务端永不触发，会长期占槽并阻止连续超时中止。`src/finesub/llm/http.py::stream_within_deadline` 通过三机制守住截止：
  1. **分片等待**：请求在工作线程执行，调用方按 `_JOIN_SLICE_SECONDS` 分片 `join`（绕过 Windows `join(timeout)` 不可中断限制），确保慢 DNS 与 Ctrl+C 都能准点返回并拆流。
  2. **强制拆 socket**：经 httpcore `trace` 捕获 TCP 及替换它的 TLS socket（`wrap_socket` 会使原 socket 失效），到点调基类 `socket.socket.shutdown(SHUT_RDWR)` 唤醒阻塞读（Linux 仅 `close` 无法唤醒），再关 client。⚠ **盲区**：TLS 握手进行中那一小段尚无已返回的 socket 可拆，由 connect 超时（`<= CONNECT_TIMEOUT_SECONDS`）兜底，调用方仍准点返回。
  3. **发前拦截**：`trace` 在连接、TLS、发请求头各前置步检查截止，**过截止直接拒绝往下走**，防止卡在 DNS 的工作线程解卡后在无人等待时触发远端生成。
- **单调时钟判责**：是否超期一律按单调时钟判（消除线程唤醒噪声）；只要截止决定结局，统一抛 `DeadlineExceeded`（`httpx.TimeoutException` 子类、文本含 `"timed out"`，复用超时分类与重试）；截止前的真失败（如 connect 超时）原样抛出。httpx 逐次读超时设同截止仅作兜底。

### 流中断、拼装例外、`api-partial/` 与连续超时中止

- **流中断与流内报错**：缺方言终止标记（中途断连/提前关闭）或服务端同流从头重复输出满 `src/finesub/llm/streaming.py::_REPLAY_CHARS`（Gemma4 实测案例）抛 `StreamInterrupted`（记 `STREAM_INTERRUPTED`，可重试、**不计入连续超时**）。HTTP 200 后流内报错事件映射为真实语义状态码（`ProviderStreamError` / `GeminiAPIError`，如 Anthropic `overloaded_error -> 529`），走常规 HTTP 错误分类。
- **拼装回非流式（`src/finesub/llm/streaming.py`）的两处故意例外**：
  1. Gemini 因 `_BLOCKED_FINISH`（`SAFETY` / `PROHIBITED_CONTENT` / `BLOCKLIST` / `SPII` / `RECITATION`）中途停下时，丢弃已到达正文、交出空回答——前三走拦截处理，后二按空回答处理（防止半截正文绕过 `is_prompt_blocked`）。
  2. `groundingMetadata` 取最后一份，若后一份丢失前一份来源则发 `llm-stream-grounding-replaced` 告警。
- **失败正文留存（`src/finesub/llm/http.py::keep_partial_text`）**：失败 attempt 记 `partial_chars`；收到过正文的连同元信息写入 `<logs>/api-partial/`（文件名记在 attempt 的 `partial_text_file`），按修改时间保留最近 `RETAINED_PARTIAL_TEXTS` 份（与 `RETAINED_FAILED_EPISODES` 同界）。`SUPERSEDED` 不算失败不留存。⚠ **隐私红线（owner 2026-10-23）**：`api-partial/` 含用户素材正文，**绝不纳入反馈包**。
- **连续硬超时中止**：`src/finesub/llm/llm_runtime.py::run_keyed` 在连续 `CONSECUTIVE_TIMEOUT_ABORT_COUNT` 次以 `NO_RESPONSE_TIMEOUT` 结束（对冲一对算一次）后立即抛错中止。

---

## 媒体上传重试与取消

`src/finesub/llm/media_upload.py::upload_gemini_file` / `_upload_gemini_file_rest` 的重试预算独立于 `RoleClient(max_retries=...)`（后者在拿到 media ref 之后才开始计）。

- **三阶段独立重试**：① 上传（start + send + finalize）、② 每次 state GET 轮询、③ 每次 `countTokens` 采样就绪探针，各自最多 `GEMINI_UPLOAD_MAX_ATTEMPTS` 次，退避 `_UPLOAD_BACKOFF_SECONDS` 加随机 jitter；429/503 带纯秒数且 `<= _UPLOAD_RETRY_AFTER_CAP_SECONDS` 的 `Retry-After` 时采用之（HTTP-date 走固定退避）。
- **整体重传、绝不断点续传**：上传阶段每次重试**新建 resumable session 整体重传**（中断后旧 session 状态不明且无 offset 查询），本地文件字节只读一次。finalize 成功后仅重试轮询，不重传、不造远端重复文件；正常 `PROCESSING` 等待不消耗预算；`countTokens` 返回 `400` 是「尚未采样」的正常就绪信号继续等，其余非 200 走统一错误分类（401/403 立即失败，不空等）。
- **可重试判定与超时**：共用 `src/finesub/api_http.py::is_retryable_http_error`（按异常类型与状态码，**不看错误文本**）：无响应传输错误与 408/409/425/429/5xx 重试；其余 4xx、缺 `x-goog-upload-url`、本地文件错误立即失败。超时为 `GEMINI_UPLOAD_TIMEOUT`（connect 取 `CONNECT_TIMEOUT_SECONDS`，均为单次网络操作上限而非总时限）；host 不可达后按必需环节只试一次。
- **取消语义（`UploadCancelled`）**：上传跑在 `WindowClipPrefetcher` 线程；prefetcher 关闭时置位 `_cancel` 事件，上传在尝试间、退避与轮询间隔检查之并抛 `UploadCancelled`。⚠ **在途请求不可打断**：已发出的单次 HTTP 请求仍可能跑满自身超时，取消只保证不再进入下一次尝试。
- **异常透传与镜像提示**：最终失败原样抛出最后一次原始异常（不包一层以保留类型分类），重试后失败打 `gemini-upload-failed` 告警（带尝试次数；若配置了 `GEMINI_BASE_URL`，附注上传直连 Google 不走镜像）。
