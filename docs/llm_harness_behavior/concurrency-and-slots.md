# 任务级并行、窗级并行与 Agent 槽位预算

- **职责**：`continuity=parallel` 两阶段一屏障与 drain-then-raise、并行三链熔断及日额度取舍、三并发旋钮耦合、agent 保底 lane 不变式 I1、动态扇出、`LaneOrdinalPool` 线程上下文绑定与 `conversational` 强制 serial。
- **改这里时还要看**：并行缓存复用、`parallel_entry_set` 与 `serial`/`parallel` 互切告警见 [`resume-and-invalidation.md#l2-纠错窗口续跑与窗口计划`](resume-and-invalidation.md#l2-纠错窗口续跑与窗口计划)，批处理任务调度见 [`../batch-scheduler.md`](../batch-scheduler.md)，知识库并发写与锁见 [`../knowledge.md`](../knowledge.md)，API key 轮换与限流见 [`../llm_harness_routing.md`](../llm_harness_routing.md)。
- **主代码入口**：`src/finesub/llm/stages/correction/parallel.py::run_parallel_windows`、`src/finesub/llm/agent/local_agent.py::AgentSlotBudget`、`src/finesub/llm/run_context.py::TaskSlotAccount`、`src/finesub/llm/run_context.py::bind_llm_worker`。
- **关键搜索词**：`--parallel-windows` `--max-parallel-tasks` `local_agent_max_parallel` `PARALLEL_BREAKER_FAILURES` `AgentSlotBudget` `TaskSlotAccount` `TaskSlotClaims` `MandatoryLaneClaim` `LaneOrdinalPool` `bind_llm_worker` `conversational-forced-serial` `DAILY_STRIKE_COUNT` `departed_at` `AGY_TOOL_SLOT_LOCK_NAME`

---

## 并行纠错与三链熔断

### 两阶段一屏障与 Drain-then-Raise

`continuity=parallel`（`src/finesub/llm/stages/correction/parallel.py::run_parallel_windows`）放弃窗口间链式上下文（prompt 侧 `<previous_advice>` / `<next_advice>` / `<keep_entries>` 整体撤除），以并发纠错窗换墙钟：

1. **回放与预编号**：先展开并回放缓存命中的叶窗；在任何并发派发之前按窗口顺序预分配 exchange 编号块（`ExchangeLogger.reserve_block`，拆分叶共享 base 窗编号块），确保两次运行的文件名确定性一致，与完成顺序无关。
2. **Phase 1（并发请求回合）**：对全部 pending 窗按 base `chunk_id` 去重并发跑请求回合（`previous_advice` 为空；`-a`/`-b` 叶共享一次请求，避免并发竞态写缓存）。
3. **屏障（一次定死词条集）**：知识库开启时先执行一次快照重钉（`repin_generation_rev`），再按「seed 优先 → 被请求窗数降序 → 首次请求窗序」定死会话级 `parallel_entry_set`（上限 `KB_WINDOW_TOTAL_ENTRIES`；parallel 下永不做词条瘦身）。续跑时沿用账本内首次屏障落盘的 `parallel_entry_set`，不按剩余窗口重算缩集（详见 [`resume-and-invalidation.md#l2-纠错窗口续跑与窗口计划`](resume-and-invalidation.md#l2-纠错窗口续跑与窗口计划)）。
4. **Phase 2（并发交付 + Drain-then-Raise）**：预切全部 pending 窗剪辑并并发交付。任一窗失败不中断在途任务——等所有已发车窗口排空、成功窗全部落入续跑账本后，才抛出首个错误（`drain-then-raise`）；全部成功则按窗口顺序提交合并。

### 并行熔断按「会话链耗尽」计数

`src/finesub/llm/stages/correction/parallel.py::PARALLEL_BREAKER_FAILURES` 为并行熔断阈值，**按耗尽的会话链数计，不按窗口计**（两档重试之前一个失败窗就等于一条耗尽的链，阈值按链定价；改按窗口计会让注定失败的批次多花一倍）：

- **双信号汇入同一计数器**：① 同窗校验失败耗尽一条会话链（拆窗/截断属尺寸问题不计）；② 窗口彻底失败（捕获最后一条链走抛错路径、以及未耗链的失败如内容过滤梯耗尽）。
- **跳闸行为**：达到阈值置位 `abort`——尚未开始的窗口不再发车，在飞窗口在**下一次 attempt 边界**停手；已通过的窗口照常写缓存。
- **`--accept-flawed` 开着时**：① 不计，否则默认预算下一个坏窗就耗尽 3 条链、停掉全批；只剩 ② 与「放行的窗过半」（`FlawedBatchError`，立即置位 `abort`，见 [`validation-retry-and-merge.md`「重试用尽之后照收」](validation-retry-and-merge.md#重试用尽之后照收)）。代价：整批都坏时，4 路、默认预算下要花约 48 次调用才停。

### 为何不保证待在日额度以内（Owner 2026-08-19 裁定）

- **不可约地板**：`N` 条并发 lane 在任何熔断信号落地前就已并行启动首链（地板 = `N × 单链调用数`）；信号未达阈值前合法发起的替换链在当下均有依据（实测 4 lane 齐步/错峰读数见 [`../experiments/llm-harness-calibrations.md#并行熔断调用次数实测`](../experiments/llm-harness-calibrations.md#并行熔断调用次数实测)）。
- **超额是路由事件而非失败模式**：多出调用换来 PerDay 429；`src/finesub/llm/rate_limit.py::DAILY_STRIKE_COUNT` 要求连续多次才锁档，且并发同时撞上的多个 429 由 `departed_at` 闸门合算为**一次**观测。锁档后该候选按 `daily_exhausted` 跳过，自动落向下一免费模型直至付费尾。
- **key 用法与 serial 同构**（owner 2026-08-19）：并行不再额外钉 key，配额错误先在同 key 原地 sticky 重试，耗尽才轮换下一 key；仅带媒体的调用仍钉上传文件所属的 key（见 [`../llm_harness_routing.md`](../llm_harness_routing.md)）。
- **否决的更紧方案与用户杠杆**：发起替换链前预留配额虽可压低错峰调用，但会让「两个窗口各只需一次替换」就熔断整个本可跑完的批次——拿真失败换一次配额事件，方向反了。若确需卡死并发上界，杠杆是调小 `--parallel-windows` 或第一档重试数。

---

## 三旋钮、保底槽位与线程绑定

多纠错任务支持同进程并行，但三组并发旋钮语义独立且存在硬耦合：

### 三个并发旋钮与耦合红线

三者均为瞬时占用上限（非配额），均可由用户覆盖：

| 旋钮 | 位置与指针 | 语义与默认 |
| --- | --- | --- |
| 物理上限 | `[llm] local_agent_max_parallel`（`src/finesub/settings.py::LOCAL_AGENT_MAX_PARALLEL`） | 本机 + 订阅同时活跃的 agent CLI 进程数；**按 `driver_id` 每 vendor 一份**进程级 `AgentSlotBudget`（同订阅不同模型共用一池）。agy 的 `.finesub-tool-<slot>` 项目池按 domain root 共享，经锁文件 `AGY_TOOL_SLOT_LOCK_NAME` 跨进程独占。 |
| 准入上限 | `finesub.pipeline --max-parallel-tasks` | 同时活跃的任务总数；纯 API 任务同样受其约束。 |
| 单任务意愿上限 | `--llm-parallel-windows`（模块 CLI `--parallel-windows`） | 单任务在 `continuity=parallel` 下最多并投窗口数；未传时取预设 `parallel_windows`，否则 `1`（owner 2026-08-30 由 4 改 1：任务内并行有质量与 token 效率代价，任务间并行没有）。 |

⚠ **物理上限必须 ≥ 准入上限**：保底格在**任务起步**即预留；若 `local_agent_max_parallel < --max-parallel-tasks`，后续任务会卡在起步的 `reserve` 等前序任务整体结束——连它本可先跑的纯 API 阶段也会一并阻塞。

### 保底 Lane 不变式（I1）与动态扇出

- **起步全可达池预留**：路由链可达 agent 后端的任务在 `run_correction_task` 起步时，经 `src/finesub/llm/run_context.py::default_task_slots` 与 `src/finesub/llm/routing/execution_policy.py::default_agent_slot_budgets` 按 catalog 过近似，在**每个可达 vendor 的 `AgentSlotBudget`** 里各 `reserve` 一格（`TaskSlotAccount` + `TaskSlotClaims` + `MandatoryLaneClaim`）。**禁止只保首池**：调用落到哪家 vendor 按次决定，只保首池会让回落到第二家 vendor 的调用失去保底。纯 API 与 `--test-profile` 任务不占任何预算。
- **不饿死与不等待兑现**：必得 lane 的每次调用在**本池** claim 上锁内一步兑现（`reserved -> held`）、退出摆回（`held -> reserved`），绝不被其他任务的可选扇出饿死——可选调用与无 claim 调用只能争用 `free = limit - held - reserved`。兑现分支从不等待：若持有预约却所有槽位已 `held`，直接抛 `RuntimeError` 暴露账面脱节。
- **嵌套与长驻 host 收尾**：同一任务尾部的知识更新复用当前 `TaskSlotAccount`，绝不二次 `reserve`。`pseudo-conversational` 长驻 host 在创建线程捕获 claim 集，由 supervisor 一次 enter 消费保底、CLI 退出摆回；若 task 结束时 host 仍占着保底，`AgentSlotBudget.retire_reservation` 仅停用 claim，由那次 enter 退出直接释放回 `free`（不炸收尾、不漏 `reserved`）。
- **动态扇出公式**：并行纠错每阶段取 `want = min(claim_cap(), parallel_windows, 待跑数)`，其中 `TaskSlotAccount.claim_cap()` 计算 `1 + floor(min_budget_free / A)`，`A = active_agent_task_count()`（进程内有 agent 需求的活跃任务数，不含纯 API 任务）。池繁忙时 `claim_cap -> 1`，任务自动退化为在保底 lane 上单线顺序执行——**语义仍保持 `continuity=parallel`（advice 已撤），分配器绝不改写 `continuity`**。

### 逻辑 Lane 与跨线程上下文绑定

- **`LaneOrdinalPool`**：`src/finesub/llm/run_context.py::LaneOrdinalPool` 为每个 run 维护逻辑序号 `1..N`（按最小空闲租借），作为 `resume` 对话与 pseudo host 的身份键。序号属于 run 而非 OS 线程或单个线程池——Phase 1 结束高到低释放后，Phase 2 租到同一组 `1..N` 命中同一批会话；串行阶段（research / 知识更新）的 lane 在并行阶段借给池、之后自动取回。
- ⚠ **线程池必经 `bind_llm_worker`**：Python `ContextVar` 不会自动传入新线程。所有 LLM worker `ThreadPoolExecutor` 必须通过 `llm_worker_context()` 快照并配置 `initializer=bind_llm_worker`，显式把知识库 pin、agent session registry、reporter、`TaskSlotAccount` 与 lane 传入 worker（租到 ordinal `1` 的 worker 继承任务必得 lane 的 `TaskSlotClaims`），并在阶段结束后调用 `release_lanes()`。

### `conversational` 强制 Serial 与分块调查边界

- **`conversational` 强制 serial**：纠错格路由到 `conversational` 后端时，`src/finesub/llm/stages/correction/run.py::execute_correction_windows` 强制将 `continuity=parallel` 改写为 `serial` 并发 `conversational-forced-serial` 告警（单人 agent 本质是单队列，扇出只剥 advice 不省墙钟）。`conversational` 不进 driver 槽位预算。
- **分块调查不并行**：超长素材分块调查一律串行（后块依赖前块定名），不在任务内并行面里，见 [`../llm_harness_research.md`](../llm_harness_research.md)。
- **协作面与上限选值**：知识库并发写与单写者队列见 [`../knowledge.md`](../knowledge.md)；batch 组串行 / LPT / 调度序见 [`../batch-scheduler.md`](../batch-scheduler.md)。owner 2026-08-30 裁定不做并发上限标定实验——并发上限属用户偏好（权衡 5h 额度耗尽与墙钟/token 收益），选值指引见 [`../manual/guide/agent.md`](../manual/guide/agent.md)。
