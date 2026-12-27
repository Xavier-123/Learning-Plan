# 第 2 周 · Agent Runtime ｜ 自学课程清单

> 上游路线：[PLAN-Agent学习路线.md](../../PLAN-Agent学习路线.md) · 第一阶段「Agent 核心机制」第 2 周 · 前置：[第 1 周清单](../w1-agent-loop-planning/README.md)
>
> **一句话目标**：在第 1 周那个「能循环的 Agent」外面，包一层自己写的 Runtime——把 FSM 升级为 Run / Turn / Step / Event 四级生命周期，每个 Step 落一次 Checkpoint，进程被强杀后能从断点恢复，且副作用工具不重复执行。
> **时间预算**：约 12～13h ＝ 工作日 5 × 1.25～1.5h（原理阅读 + 把零件造好）＋ 周末 2 × 2.5～3h（集中编码 + 故障注入实验）＋ 40min 复盘。本周阅读量比第 1 周大，标了「选做」的可以整段跳过，动手项不要跳。
> **铁律**：继续裸写。Checkpoint / 调度 / 重试 / 幂等 / 事件流全部自己实现，**不许**用 LangGraph 的 checkpointer / interrupt、OpenAI Agents SDK 的 Sessions / `RunState`、Temporal / Restate / DBOS 之类的 durable execution 引擎代写——它们只出现在 Day 7 的「对照阅读」里。存储只用标准库 `sqlite3`；本周新增依赖只有 `pytest-asyncio`。
> **前置条件**：第 1 周的 `code/` 能跑、`pytest` 全绿、`traces/` 里至少有 1 条 Trace。第 1 周自评没到 ③ 的验收项先补（见第 1 周清单 §7）。

---

## 0. 环境准备（周日前完成，≤ 30 分钟）

- [ ] Python 3.11+（本周是硬要求：`asyncio.TaskGroup`、`asyncio.timeout` 都是 3.11 才有的）
- [ ] 在第 1 周的虚拟环境里 `pip install pytest-asyncio`，并在 `pyproject.toml` 或 `pytest.ini` 里设 `asyncio_mode = "auto"`
- [ ] 把第 1 周代码拷进本周目录演进，第 1 周目录保持冻结：`cp -r ../w1-agent-loop-planning/code ./code`；第 1 周的测试要继续全绿
- [ ] `.gitignore` 追加 `checkpoints/*.db*`、`workspace/`、`__pycache__/`
- [ ] 模型同第 1 周（**不要换**），确认支持 `stream=True` 流式输出；SDK 客户端显式设 `max_retries=0`（原因见 §9 第 14 条）
- [ ] Windows 提醒：`PYTHONUTF8=1`；用默认的 `ProactorEventLoop`（支持子进程）；`loop.add_signal_handler` 在 Windows 上不可用，Ctrl+C 走 `KeyboardInterrupt`
- [ ] 建好周目录：

```
PLAN/w2-agent-runtime/
├── README.md        ← 本清单
├── notes.md         ← 每周固定动作里的笔记（见 §7）
├── code/            ← agent/（第 1 周内核）+ runtime/（本周外壳）+ tests/ + experiments/
├── traces/          ← 事件流留档：强杀恢复 1 条 + 超时重试对照 2 条 + 取消 1 条
├── checkpoints/     ← SQLite 文件 runtime.db（.gitignore；演示用的导出 JSON 放 traces/）
└── workspace/       ← 工具读写的唯一沙箱目录（同第 1 周）
```

---

## 1. 本周结束时要能做到（验收）

| # | 验收项 | 证据 |
| --- | --- | --- |
| A | 能画出自己的 Runtime **组件图**和**生命周期状态图**，准确区分 Run / Turn / Step / Event | 手绘图各 1 张（对照 §4.0、§4.4 自查）；拿任意一条 Trace，2 分钟内把每条事件归到正确层级 |
| B | 现场演示「执行到第 3 步强杀进程 → 重启恢复 → 副作用工具不重复执行 → 任务跑完」 | 一条命令强杀 + 一条命令恢复；`workspace/.exec_audit.jsonl` 里 `mock_charge` 只有 1 笔真实入账；Trace 里有 `side_effect_replayed` |
| C | 能解释「超时之后立即重试」为什么可能导致重复扣费或重复写入，以及你的 Runtime 如何避免 | 用 §5 F3 的对照数据回答（无保护 vs 有保护各入账几笔），不是背结论 |

自评等级沿用总路线的 ①～④（见 §7）。

---

## 2. 一周日程总览

| Day | 主题 | 时长 | 当日产出 | 对应总路线「实践」 |
| --- | --- | --- | --- | --- |
| 1（周一） | Runtime 全景与四级粒度：Run / Turn / Step / Event | 1.25～1.5h | 两张图 + `runtime/types.py` 骨架 | ① |
| 2（周二） | 工具调用生命周期：7 阶段 Tool Pipeline | 1.25～1.5h | `ToolPipeline` + 工具元数据（risk / idempotency / timeout）+ 单测 | ①（接口）、④（超时挂点） |
| 3（周三） | Checkpoint 与 Resume：快照什么、何时写、怎么原子落盘 | 1.25～1.5h | `CheckpointStore`（SQLite + JSON）+ round-trip 与半截文件测试 | ②③ |
| 4（周四） | 幂等性与重试：写前日志、幂等键、退避 + 抖动、三层超时 | 1.25～1.5h | `RetryPolicy` + `SideEffectLedger` + `TimeoutPolicy` + 单测 | ④ |
| 5（周五） | asyncio 并发、流式与取消 | 1.25～1.5h | 3 个小实验脚本（并发 / 取消 / 事件队列 + 流式拼装） | ⑤ |
| 6（周六） | 集中编码 Ⅰ：Runtime 主体 + Checkpoint + 强杀恢复 | 2.5～3h | `Runtime`（start / resume / pause / cancel）、调度主循环、强杀恢复演示 | ①②③ |
| 7（周日） | 集中编码 Ⅱ：重试 / 超时 / 幂等接入 + 并发取消 + 流式 + 故障注入实验 + 复盘 | 3h + 40min | `stream()`、实验表格、Trace 留档、`notes.md`、git tag `w2-agent-runtime` | ④⑤ |

工作日的原则：**读 45～50min，写 35～45min**。每天的小练习都是在给周末造零件——Pipeline、CheckpointStore、Ledger、RetryPolicy 周末直接拼装，不要等到周六再从零写。

---

## 3. 逐日清单

### Day 1（周一）· Runtime 全景与四级粒度：Run / Turn / Step / Event　`1.25～1.5h`

**带着读的问题**：一个「能循环的 Agent」和一个「Runtime」差在哪？Run、Turn、Step、Event 分别对应你第 1 周代码里的什么？谁拥有状态？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| OpenAI Agents SDK 文档，[Running agents](https://openai.github.io/openai-agents-python/running_agents/) | Runner lifecycle 下的 The agent loop、Streaming、Run config 三节 | 15min | 原文 "By default, a run represents one turn in a chat conversation"；`max_turns`（默认 10）数的是 **LLM 调用次数**——它的 turn ≈ 本路线的 Step（模型推理），术语并不统一（见 §4.0 对照表） |
| OpenAI Agents SDK 文档，[Sessions](https://openai.github.io/openai-agents-python/sessions/) | Quick start、Resuming interrupted runs with the same session | 10min | Session 在多次 run 之间自动维护消息历史；暂停时 `result.to_state()` 存下来的 state "tells the runner where to continue"——**会话历史**与**执行进度**是两样东西 |
| [12-Factor Agents](https://github.com/humanlayer/12-factor-agents) | Factor 05「Unify execution state and business state」、06「Launch/Pause/Resume with simple APIs」、12「Make your agent a stateless reducer」 | 20min | 业务状态与执行状态合成一份、放在能被持久化的地方，换个进程照样能续；launch / pause / resume 必须是一等 API；Agent 应是 `(context, message) → context` 的无状态纯函数——这三条就是本周 Runtime 的设计纲领 |
| （选做）Claude Agent SDK 文档，[Sessions](https://code.claude.com/docs/en/agent-sdk/sessions) | Continue, resume, and fork | 10min | "Forking branches the conversation history, not the filesystem"——会话状态恢复了，不等于环境状态恢复了 |

**动手练习「数层级 + 画两张图」（≤ 40min）**

- [ ] 打开第 1 周的一条 Trace，给每条事件标层级：`run_started` / `run_finished` → Run；`llm_call` / `tool_result` → Step；`state_changed` / `replan` → 由 Step 触发的事件。数出这个 Run 有几个 Step、几次工具调用
- [ ] 在 `notes.md` 画两张图（先自己画，再对照 §4.0、§4.4）：① 组件图；② Run 生命周期状态图（含 pause / resume / cancel / 强杀）
- [ ] 新建 `code/runtime/types.py`，只写 dataclass 与 Enum（§4.2），不写方法逻辑；每个类上方一行注释说明「它拥有什么、不拥有什么」
- [ ] 把第 1 周计划里的 `Step` 改名为 `PlanStep`（§4.1 改名表），跑第 1 周的测试确认全绿
- [ ] 三问记进 notes：消息历史归谁拥有？DAG 进度归谁拥有？「恢复」恢复的到底是哪个对象的状态？

**自测**

1. 一句话分别定义 Run / Turn / Step / Event，并各举一个你第 1 周代码里的对应物。
2. Session 与 Run 的区别是什么？一次 Run 跨多个 Turn 会发生在什么场景？
3. 为什么要把「Agent 定义」和「运行时状态」分成两个对象？（提示：谁能被序列化、谁要在崩溃后被重建）
4. OpenAI Agents SDK 说的 "turn" 和本路线的 "Turn" 是一回事吗？读别人的文档时该怎么对齐术语？

---

### Day 2（周二）· 工具调用生命周期：7 阶段 Tool Pipeline　`1.25～1.5h`

**带着读的问题**：第 1 周的 `Registry.execute` 是一个大函数——校验、执行、截断混在一起。为什么在 Runtime 里必须把它拆成阶段？每个阶段失败时，Run 该怎么走？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| OpenAI Agents SDK 文档，[Lifecycle](https://openai.github.io/openai-agents-python/ref/lifecycle/) | `RunHooks` 方法表 | 10min | 钩子分两个粒度：Run / Agent 级（`on_agent_start` / `on_agent_end` / `on_handoff` / `on_llm_start` / `on_llm_end`）与工具级（`on_tool_start` / `on_tool_end`）；它们是**观察者**，不能改参数、不能拒绝 |
| Claude Agent SDK 文档，[Hooks](https://code.claude.com/docs/en/agent-sdk/hooks) | Available Hooks 表 + PreToolUse / PostToolUse 的输出字段 | 20min | PreToolUse 返回 `permissionDecision`（`allow` / `deny` / `ask` / `defer`）、`permissionDecisionReason`、`updatedInput`（能改写参数，如给路径加 `/sandbox` 前缀）；PostToolUse 能 `additionalContext` / `updatedToolOutput`；"By default, the agent waits for your hook to return before proceeding"——它是**阻塞的决策点**，超时的 PreToolUse 直接拦截 |
| 你第 1 周的 `agent/tools.py` | `Registry.execute` | 10min | 列出现在混在一起的职责（校验 / 执行 / 捕获异常 / 截断），标出哪些该拆成独立阶段 |
| （选做）Anthropic，[Writing Tools for Agents](https://www.anthropic.com/engineering/writing-tools-for-agents)（第 1 周读过） | 复习「给模型返回有意义的上下文」与工具返回体大小两段 | 10min | 这些要求落在 Pipeline 的「序列化 / 截断」阶段 |

**动手练习：`runtime/tools.py` 的 `ToolPipeline`（≤ 45min）**

- [ ] 给 `ToolSpec` 加元数据：`risk` / `idempotency` / `timeout_s` / `retry` / `parallel_safe` / `check`（§4.5）；handler 统一改成 `async def handler(args, ctx)`
- [ ] 把 `Registry.execute` 拆成 `ToolPipeline.execute(call, ctx)`，阶段顺序照 §4.5：解析 → 校验 → 权限 → 执行前 Hook → 执行 → 序列化 / 截断 → 执行后 Hook → 生成 tool 消息（幂等登记周四再加，先留 `# TODO w2-d4`）
- [ ] 每个阶段失败都抛带阶段名的类型化异常（如 `PipelineError(stage="validate", ...)`），最外层统一转成 `ok=False` 的 Observation——只有「权限 ask」和「结果未知」两种情况向上抛，让 Runtime 改变 Run 状态
- [ ] 权限策略做最简版：`{read_only: "auto", write: "ask", destructive: "deny"}`，策略表可配置；`ask` 先只抛 `PermissionRequired(call)`（周六接 pause）
- [ ] 执行阶段用 `asyncio.timeout(spec.timeout_s)` 包住；文件类同步 handler 用 `asyncio.to_thread()` 包一层
- [ ] 单测（`pytest-asyncio`）：校验失败时 handler **没有**被调用；`deny` 时 handler 没有被调用；执行前 Hook 能改参数；超长输出被截断且带 `…[truncated]`；执行后 Hook 抛错不影响结果

**自测**

1. 参数校验和权限检查谁先做？为什么？（提示：拒绝一个本来就不合法的调用，该给模型什么反馈）
2. 执行前 Hook 能做哪三件事？各举一个真实用途。
3. 「结果序列化 / 截断」为什么放在执行后 Hook 之前？
4. 工具超时的时候，你其实不知道它有没有执行成功——这让后续哪个阶段变得危险？
5. 观察者式钩子（OpenAI Agents SDK 的 `on_tool_start`）和决策式钩子（Claude Agent SDK 的 PreToolUse）分别适合放什么逻辑？

---

### Day 3（周三）· Checkpoint 与 Resume：快照什么、何时写、怎么原子落盘　`1.25～1.5h`

**带着读的问题**：快照里到底要存什么才能恢复？写到一半被杀，文件只有半截怎么办？恢复时从哪个点继续？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| LangGraph 文档，[Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers) | Why use checkpointers → Core concepts（Checkpoints、Super-steps）→ Replay → Durability modes | 20min | checkpoint 是「每个 super-step 的状态快照」，`tasks` 字段记着待执行任务；"persists writes at the node (task) level"——同一步里已成功节点的结果存下来，恢复时不重跑；Replay 一节：interrupts "are always re-triggered during replay"、"The interrupted node starts again from its beginning"——中断所在的节点会**从头重跑**，这对你的 Step 设计意味着什么？ |
| SQLite，[Write-Ahead Logging](https://www.sqlite.org/wal.html) | 全读 | 15min | 「先写日志、再改主库」如何换来原子提交；`synchronous=NORMAL` 与 `FULL` 的区别；进程被杀和机器断电分别会不会丢最后一次提交 |
| Anthropic，[Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) | Environment management、Getting up to speed | 10min | Checkpoint 之外还有「环境状态」：每个会话结束时留下干净、可交接的工作区（git commit + 进度文件 + 启动脚本），下个会话先做端到端检查再继续 |
| （选做）Kiran Prakash，[Long-horizon agents and durable execution](https://martinfowler.com/articles/durable-execution-agents.html) | 全文 | 20min | 跑几天几周的 Agent 本质上是分布式系统；durable execution 靠「记录每步输入输出 + 重放未完成的部分」续跑；Runtime 负责吸收崩溃 / 重试 / 长等待，Harness 负责需要业务判断的部分 |
| （选做）SQLite，[Atomic Commit](https://www.sqlite.org/atomiccommit.html) | 概述 + 流程图 | 15min | 一次提交在磁盘上到底发生了什么；为什么「原子」和「持久」是两个属性 |

**动手练习：`runtime/checkpoint.py`（≤ 45min）**

- [ ] 定义 `CheckpointStore` 接口：`save(run_id, snapshot) -> int`（返回递增的 `ckpt_seq`）、`load_latest(run_id) -> dict | None`、`load(run_id, ckpt_seq)`、`list_runs() -> list[RunSummary]`
- [ ] 先实现 `JsonFileStore`：写到同目录临时文件 → `flush` + `os.fsync` → `os.replace` 覆盖目标；每个 Run 保留最近 N 份
- [ ] 再实现 `SqliteStore`（单文件 `checkpoints/runtime.db`，`PRAGMA journal_mode=WAL`）：表 `checkpoints(run_id, ckpt_seq, reason, taken_at, run_status, snapshot_json, PRIMARY KEY(run_id, ckpt_seq))`；`save` 在一个事务里完成；单连接 + `asyncio.Lock` 串行写，读写放进 `asyncio.to_thread`
- [ ] 写 `RunMachine.snapshot()`（§4.3）：把 Run / 内核状态 / Plan 进度 / messages / steps / completed_tool_calls / meta 组装成纯 dict；确认里面**没有任何**客户端、队列、handler 对象
- [ ] 测试 ① round-trip：任意时刻 `save` → `load_latest` → `from_snapshot` → 与原对象逐字段相等
- [ ] 测试 ② 半截文件：对 `JsonFileStore`，手动把目标文件截成一半 → `load_latest` 要么回退到上一份完整快照，要么报清晰错误，不能返回损坏数据
- [ ] 测试 ③ WAL 恢复：子进程里 `save` 后直接 `os._exit(1)` → 父进程重新打开，能读到那条快照
- [ ] 快照加 `schema_version`；版本不匹配时 `from_snapshot` 直接报错，不要「尽量加载」

**自测**

1. Checkpoint 里为什么除了消息历史，还要存「已完成但尚未回填的工具结果」？
2. 为什么 Checkpoint 不能写在 `finally` 里？
3. `os.replace` 为什么是原子的？SQLite WAL 模式下，进程被杀和机器断电分别会丢什么？
4. LangGraph 恢复 interrupt 时「节点从头重跑」——如果你把「写文件」和「等待审批」放在同一个 Step 里，会发生什么？
5. Checkpoint 恢复的是 Runtime 的内部状态；`workspace/` 里的文件靠什么恢复？（提示：参考 Anthropic 文章里的 git commit / 进度文件）

---

### Day 4（周四）· 幂等性与重试：写前日志、幂等键、退避 + 抖动、三层超时　`1.25～1.5h`

**带着读的问题**：工具超时 ≠ 工具没执行。「超时 → 立刻重试」什么时候会重复扣费 / 重复写入？哪些错误可以重试、哪些不能？本地做到「恰好一次」为什么不可能，那又能做到什么？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| OpenAI Agents SDK 文档（重读两段）：[Sessions](https://openai.github.io/openai-agents-python/sessions/) 的 Core session behavior 末尾、[Running agents](https://openai.github.io/openai-agents-python/running_agents/) 的 Inspect completed work after a turn limit | 这两小段 | 5min | 官方的两条警示：run 在工具执行中被取消 / 超时后，下一轮 "may be missing a tool call and its output"，重试可能造成重复副作用（原文举的例子是退款）——应 "check the service before retrying, reuse idempotency keys if supported"，且 **"a new tool call ID won't identify the original operation"**；另一条："Tools can finish even if the agent runs out of turns"——turn 用尽时工具可能已经执行完了，所以要先查发生了什么再重试。这就是验收 C 要你解释的现象 |
| AWS Builders' Library，[Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/) | 全读 | 15min | 幂等键由谁生成、服务端怎么去重、保存多久；上一个请求还在「处理中」时重复请求该怎么回应；「处理成功但响应丢了」怎么补救 |
| AWS Builders' Library，[Timeouts, retries, and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/) | 全读 | 15min | 超时值该怎么定（基于延迟分布，而不是拍脑袋）；重试为什么会引发重试风暴；为什么要限制重试总量（令牌桶） |
| AWS Architecture Blog，[Exponential Backoff And Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/) | 全读 | 10min | no jitter / full jitter / equal jitter 三个公式，看图理解「抖动把并发重试打散」 |
| （选做）Stripe，[Idempotent requests](https://docs.stripe.com/api/idempotent_requests) | 全读 | 10min | 一个真实支付 API 的幂等键语义：同键同参返回同结果、同键不同参报错、键有有效期 |

**动手练习：`runtime/policy.py` + `runtime/ledger.py`（≤ 40min，周末再接入 Runtime）**

- [ ] 错误分类：定义 `TransientError` / `PermanentError` / `UnknownOutcomeError`；写 `classify(exc, tool) -> ErrorClass`，把 SDK 的 `APIConnectionError` / `RateLimitError` / `InternalServerError` 归为 transient，`BadRequestError` / 校验错误 / 权限拒绝归为 permanent
- [ ] `RetryPolicy` + `backoff(attempt, rng, policy)`（§4.6）；单测：full jitter 的延迟落在 `[0, min(max_delay, base × multiplier^(attempt−1))]`；固定种子可复现；permanent 错误不重试
- [ ] `TimeoutPolicy(tool_s, step_s_llm, step_s_tool, run_s)`，带一个 `step_s(kind)` 取值方法；配置加载时断言 `tool_s ≤ step_s_tool ≤ run_s`，并检查 `step_s_tool ≥ tool_s × max_attempts + 退避总和`，不满足就打印警告
- [ ] `SideEffectLedger`（SQLite 表 `side_effects`，§4.4）：`begin(key, name, args) -> "new" | "intent" | "unknown" | "completed"`、`complete(key, result)`、`mark_unknown(key)`；`begin` 用 `INSERT OR IGNORE`，`rowcount == 0` 说明已有记录
- [ ] 在 `ToolPipeline` 的「执行前 Hook」之后、handler 之前接入 `begin`（只对 `risk ≠ read_only` 的工具）；handler 正常返回后 `complete`；超时 / 取消 → `mark_unknown`
- [ ] 单测：同键第二次 `begin` 返回 `completed` 且不执行 handler；同键不同参报错而不是回放；`intent` 悬空时按 §4.6 恢复决策表分流
- [ ] 新增工具 `mock_charge(amount, reason)`（`by_key`）：模拟支付接口，内部按幂等键去重，并把「真实入账」追加到 `workspace/.exec_audit.jsonl`——验收 C 的对照组就靠它

**自测**

1. 超时之后，那次调用有哪三种可能的真实状态？为什么不能直接当失败？
2. `file_write(mode="overwrite")` 为什么可以算天然幂等，而 `append` 不行？`create` 呢？
3. full jitter 的公式是什么？没有抖动时一群客户端会怎样？
4. 三层超时应该满足什么大小关系？如果工具级超时 × 重试次数超过了 Step 级超时，会发生什么？
5. 幂等键为什么不能在每次重试时重新生成？恢复或 Re-plan 之后，新的 `tool_call_id` 为什么识别不了原来的操作？
6. 写前日志（`intent`）解决了什么问题？**没**解决什么问题？（提示：杀在「写完 intent、还没执行」之间）

---

### Day 5（周五）· asyncio 并发、流式与取消　`1.25～1.5h`

**带着读的问题**：模型一次返回 3 个 tool call，怎么并发执行且结果顺序正确？取消一个正在跑的工具到底发生了什么？`CancelledError` 为什么不该随便吞掉？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| Python 文档，[asyncio — Tasks](https://docs.python.org/3/library/asyncio-task.html) | `asyncio.create_task`、TaskGroup、`asyncio.timeout`、Cancellation、Shielding from cancellation | 20min | `asyncio.timeout` 到期时**先取消任务再抛 `TimeoutError`**；取消是协作式的——协程可以捕获 `CancelledError` 做清理，但必须重新抛出；TaskGroup 里一个子任务失败，其余会被取消 |
| Nathaniel J. Smith，[Timeouts and cancellation for humans](https://vorpus.org/blog/timeouts-and-cancellation-for-humans/) | Cancel tokens 一节（level-triggered）、Who else can benefit → asyncio，以及文中 `finally` 里 `ws.close()` 卡死的例子 | 15min | 取消是「状态」还是「一次性事件」的区别，asyncio 属于后者；"if you think you need to use shielding then you almost certainly should rethink what you're trying to do"；被取消时在 `finally` 里 `await` 会发生什么 |
| OpenAI Agents SDK 文档，[Streaming](https://openai.github.io/openai-agents-python/streaming/) | 全读 | 10min | 三类事件：`RawResponsesStreamEvent`（模型原生增量）/ `RunItemStreamEvent`（一个条目完整生成后）/ `AgentUpdatedStreamEvent`；"A streaming run is not complete until the iterator ends"；`cancel()` 默认立即停、`cancel(mode="after_turn")` 是干净地停；"Cancellation cannot undo tool effects that have already happened"；"Raw events can contain fragments of tool arguments" |
| Python 文档，[asyncio — Queues](https://docs.python.org/3/library/asyncio-queue.html) | 全读 | 5min | `Queue(maxsize=N)` 满了 `put()` 会等待——这就是背压的最小实现 |

**动手练习（≤ 40min，独立小脚本放 `code/experiments/`，周末并入 Runtime）**

- [ ] `async_tools.py`：用 `asyncio.TaskGroup` 并发跑 3 个 sleep 不同时长的假工具（1s / 2s / 1.5s），结果按**发起顺序**回填；再让其中一个抛错，观察其余任务被取消、异常以 `ExceptionGroup` 抛出；换 `asyncio.gather` 对比：一个失败时其余是否还在跑
- [ ] 把 `file_read` 用 `asyncio.to_thread()` 包成异步；`python_exec` 改用 `asyncio.create_subprocess_exec` + `asyncio.timeout`，超时后 `proc.kill()`（能被真正停掉的只有子进程）
- [ ] `cancel.py`：启动一个 5s 的假工具 → 1s 后 `task.cancel()` → 工具在 `except CancelledError` 里打印清理日志后**重新抛出**；再写一个反例：吞掉 `CancelledError` 继续跑，观察取消「失败」；最后试在 `finally` 里 `await asyncio.sleep(1)`，记录被取消时它的表现
- [ ] `events.py`：`asyncio.Queue(maxsize=8)`，生产者每 10ms 发一个事件，消费者每个事件处理 100ms；观察队列填满后生产者被挂起（背压）；把 `maxsize` 改成 0（无界）再观察队列长度
- [ ] `stream_tool_calls.py`：用 `stream=True` 发一次带工具的请求，按 `chunk.choices[0].delta.tool_calls[i].index` 拼接 `id` / `function.name` / `function.arguments` 分片；流结束后与非流式调用对比 `arguments` 是否等价（新版 `openai` 的 `client.chat.completions.stream(...)` 上下文管理器可直接拿到最终结果，以你安装的版本为准）

**自测**

1. `asyncio.gather` 与 `asyncio.TaskGroup` 在一个子任务失败时的行为差异？各适合什么场景？
2. 工具内部写 `except Exception` 为什么捕获不到取消？捕获到 `CancelledError` 以后应该怎么做？
3. 「取消是请求，不是命令」——对工具实现意味着什么？正在写一半的文件该怎么处理？
4. `asyncio.to_thread` 里跑的工具，超时之后线程在干什么？这会让「超时后重试」出什么问题？
5. token 增量、事件流、最终结构化结果三者是什么关系？哪个才应该进 Checkpoint？

---

### Day 6（周六）· 集中编码 Ⅰ：Runtime 主体 + Checkpoint + 强杀恢复　`2.5～3h`

- [ ] **骨架（10min）**：按 §4.1 建 `runtime/` 包；第 1 周的 `agent/` 作为内核被 Runtime 调用（FSM / DAG / 提示词 / 工具不变）
- [ ] **types + context（20min）**：补齐 `types.py`；`RunContext`（`run_id` / `session_id` / `workspace` / `rng` / `emit` / `request_permission`）；所有类型 `to_dict` / `from_dict`
- [ ] **Run 状态机（20min）**：`run_state.py`，表驱动（§4.4）；非法转移抛 `IllegalTransition`；每次转移发 `run_state_changed`；`INTERRUPTED` 只能由 `resume()` 在「最新快照仍是 RUNNING / CANCELLING」时赋予
- [ ] **EventBus（15min）**：`events.py`：`emit()` 先落盘（durable 事件）再入有界队列；`subscribe(run_id, replay=True)` 先订阅、再回放 JSONL、再切实时，按 `seq` 去重；`llm_delta` 事件 `durable=False` 只走流
- [ ] **调度主循环（50min）**：`scheduler.py`，照 §4.8：`next_step()` 推导（待执行工具步 → 新的 LLM 步 → 结束）；工具批用 `TaskGroup` 并发，**全部完成后按发起顺序回填**；Step 级 + Run 级超时；预算检查；安全点检查。今天先只让 ReAct 模式跑通
- [ ] **Checkpoint 接入（15min）**：每个 Step 提交后 `save(reason="after_step")`；确认快照里的 `step_seq` 就是「已落盘」的那一步
- [ ] **resume（35min）**：`Runtime.resume(run_id)`：加载最新快照 → 重建 `RunMachine` → 事件 `seq` 接续 → INTERRUPTED 判定 → 对待执行工具调用查 ledger（`completed` 回放 / 其余按决策表）→ 继续
- [ ] **强杀演示（25min）**：`AGENT_CRASH_AT=after_tool:mock_charge` 跑 T8（§5.1，`mock_charge` 正好是第 3 步）→ 进程 `os._exit(1)` → `python -m runtime.cli resume r_T8_kill_1` → 跑完；核对 `.exec_audit.jsonl`（`mock_charge` 真实入账 1 笔）与 Trace（1 条 `side_effect_replayed`、没有第二次执行）；再用真实模型跑 1 遍留档
- [ ] **测试**：`pytest` 全绿（含第 1 周全部用例）；新增：非法 Run 转移抛错；resume 后消息历史合法（每条带 `tool_calls` 的 assistant 消息后面都跟着配对齐全的 tool 消息）

> 卡住了：先让「单 Step 串行 + 每 Step 落盘 + resume」这条最短路径跑通，再加并发和暂停。恢复演示是本周的心脏，周六结束前必须看到它跑起来。

---

### Day 7（周日）· 集中编码 Ⅱ：重试 / 超时 / 幂等接入 + 并发取消 + 流式 + 故障注入实验 + 复盘　`3h + 40min`

- [ ] **接入 Pipeline（30min）**：Tool Pipeline 接进调度器；权限 `ask` → 落 Checkpoint → `PAUSED`；`resume(run_id, approval="approve:<tool_call_id>")` 开启新 Turn 并放行该调用；`deny` 则把「权限被拒」作为 Observation 回填
- [ ] **重试与三层超时（35min）**：`RetryPolicy` 接到 LLM 调用与工具调用；只对白名单错误重试；`usage.retries` 计入总预算；`UnknownOutcomeError` → `PAUSED(reason="unknown_outcome")`，CLI 给出 `done / retry / cancel` 三个选项
- [ ] **pause / cancel（25min）**：`pause()` 置标志、在下一个安全点停下并落 Checkpoint；`cancel()` → `CANCELLING` → 取消所有 Task → 在途副作用 `mark_unknown` → 落最终 Checkpoint → `CANCELLED`；Ctrl+C（`KeyboardInterrupt`）默认走 `pause`
- [ ] **流式（25min）**：`stream()` 异步生成器；LLM 增量转成 `llm_delta` 事件（`durable=False`），流结束再提交 assistant 消息并发 `llm_call`；CLI `watch <run_id>` 实时打印事件流
- [ ] **故障注入实验（40min）**：按 §5 跑，F1 / F3 / F6 / F8 必做，其余选做；除 F1 的演示版外全部用 `FakeLLM` + 假工具，不花钱、可复现
- [ ] **Trace 留档**：F1（强杀恢复）、F3（有 / 无保护各 1 条）、F6（取消）的 `.events.jsonl` + 最终 Checkpoint 导出的 JSON
- [ ] **复盘（40min）**：写 `notes.md`、跑测试、`git commit` 并打 tag `w2-agent-runtime`、按 §7 自评
- [ ] （选做，25min）**Plan-and-Execute 接入 Runtime**：`PlanStep` 进度已在快照的 `plan` 字段里；Scheduler 在 `EXECUTING` 阶段按 `ready_steps()` 逐个 PlanStep 跑 ReAct 子循环
- [ ] （选做，25min）**对照阅读**：[OpenAI Agents SDK – Human-in-the-loop](https://openai.github.io/openai-agents-python/human_in_the_loop/)（看它怎么「把审批状态保存在服务端」「给待办任务做版本号」）、Running agents 页的 Durable execution integrations 一节（Temporal / Restate / DBOS / Dapr / Airflow）；对照自己的 Checkpoint + ledger，写 3 条「它们多做了什么、为什么」

---

## 4. 项目规格（周末集成的目标形态）

> 这里给的是**接口骨架与约束**，不是实现。实现是你的作业。代码块是伪代码级规格：类型名、字段名、阶段顺序要照做，函数体自己写。

### 4.0 四级粒度与术语对照

```
Run      一次完整任务运行：start() 创建，终态为 DONE / FAILED / CANCELLED；Checkpoint 以 Run 为单位存取
└─ Turn  一轮「输入 → 模型 → 工具 → 模型 → … → 最终回答 / 请求审批」；本周默认一个 Run 只有一个 Turn
   └─ PlanStep   计划里的一步（第 1 周 DAG 的节点，Plan-and-Execute 模式才有）
      └─ Step    执行层最小单元：一次模型推理 或 一次工具执行；每个 Step 结束写一次 Checkpoint
         └─ Event  已发生事实的不可变记录（llm_delta / tool_result / run_state_changed / checkpoint_saved …）
```

ReAct 模式没有 PlanStep，Turn 里直接是 Step。一次 LLM 推理产出 N 个 `tool_calls`，就是紧随其后的 N 个 `kind=tool` 的 Step。

**术语对照**（读别人的文档前先对表，别被同名词带偏）：

| 本路线 | OpenAI Agents SDK | LangGraph | 说明 |
| --- | --- | --- | --- |
| Run | run | 一次 graph invoke | SDK 原文 "By default, a run represents one turn in a chat conversation" |
| Turn（一轮用户 / 模型交互） | 一个 run 的默认范围 | — | |
| Step（一次模型推理 / 工具执行） | **turn**（一次 LLM 调用，`max_turns` 默认 10）/ item | super-step / task | SDK 的 turn ≠ 本路线的 Turn |
| Event | `RawResponsesStreamEvent` / `RunItemStreamEvent` / `AgentUpdatedStreamEvent` | — | raw ≈ `llm_delta`（不落盘）；item ≈ `llm_call` / `tool_result`（落盘） |
| Session | `SQLiteSession`（跨 run 自动维护历史） | thread | |
| Checkpoint | `RunState`（`result.to_state()`） | checkpoint / `StateSnapshot`（含待执行 `tasks` 与已完成节点的 writes） | |

**组件图（参考版，Day 1 先自己画）**：

```
  调用方（CLI / 测试 / 以后的 API 层）
    │  start() / stream() / pause() / resume() / cancel()
    ▼
┌───────────────────────────── Runtime ─────────────────────────────┐
│                                                                   │
│  AgentDefinition ── 不可变：prompt + 工具 + 策略 + 第 1 周 FSM 规则  │
│        │ 每个 Run 配一份 RunContext                                  │
│        ▼                                                          │
│  Scheduler ──► Step 执行 ──► LLMClient（流式）                      │
│     │  ▲                └──► ToolPipeline ──► 工具 handler          │
│     │  │ next_step() /                     │ intent / complete      │
│     │  │ commit_step()                      ▼                        │
│     │  │                            SideEffectLedger（SQLite）       │
│     │  │                                                          │
│     │  ├── snapshot() ──► CheckpointStore（SQLite / JSON）          │
│     │  └── emit(event) ──► EventBus ──► Trace(JSONL) + 有界队列 ──► stream() 订阅者
│     ▼                                                             │
│  RunMachine（内存里的运行时状态：Run / Turn / Step / messages / Plan）│
└───────────────────────────────────────────────────────────────────┘
     │ 读写文件                        ▲ 工具 handler 真实执行时追加一行
     ▼                                │
  workspace/ ───────────────────►  workspace/.exec_audit.jsonl（独立于 Runtime 的「事实记录」）
```

`.exec_audit.jsonl` 由工具 handler 自己写，Runtime 不碰它。它是演示「副作用到底执行了几次」的独立证据——不信 Runtime 自己的账，信工具自己留下的痕迹。

### 4.1 模块划分

```
code/
├── agent/                  # 第 1 周留下的「内核」：FSM / DAG / 提示词 / 工具 handler
│   ├── types.py            #   Message / ToolCall / ToolResult / PlanStep / Plan
│   ├── fsm.py  dag.py  llm.py  tools.py  trace.py  replay.py
├── runtime/                # 本周新增的「外壳」
│   ├── types.py            # Run, Turn, Step(执行层), Event, RunStatus, Budget, Usage, Risk, Idempotency
│   ├── context.py          # RunContext
│   ├── policy.py           # Policy / RetryPolicy / TimeoutPolicy / backoff()
│   ├── run_state.py        # RunMachine：生命周期状态表 + snapshot() / from_snapshot()
│   ├── scheduler.py        # 主循环：next_step 推导、安全点、预算、三层超时
│   ├── tools.py            # ToolPipeline：7 阶段；ToolSpec 元数据
│   ├── checkpoint.py       # CheckpointStore：SqliteStore / JsonFileStore
│   ├── ledger.py           # SideEffectLedger
│   ├── events.py           # EventBus：有界队列 + Trace(JSONL) + 回放
│   ├── runtime.py          # Runtime 门面：start / stream / pause / resume / cancel
│   ├── recovery.py         # resume 时的幂等决策（§4.6 恢复决策表）
│   └── cli.py              # python -m runtime.cli run|resume|watch|pause|cancel|list
├── tasks/                  # 沿用第 1 周任务集；新增 mock_charge 相关的故障任务
├── experiments/            # Day 5 的 asyncio 小实验 + §5 的故障注入脚本（FakeLLM）
└── tests/
```

**与第 1 周代码的对接**（照表改名 / 搬家，别复制出两份真相）：

| 第 1 周 | 第 2 周 | 变化 |
| --- | --- | --- |
| `agent/types.py` 的 `Step` / `Plan` | `PlanStep` / `Plan` | 计划节点改名，把 `Step` 让给执行层——否则「每个 Step 结束写 Checkpoint」说不清是哪个 Step |
| `Registry.execute()` | `runtime/tools.py` 的 `ToolPipeline.execute()` | 一个大函数拆成 7 个阶段（§4.5） |
| `TraceRecorder` | `runtime/events.py` 的 `EventBus` | 仍然写 JSONL，但多了一个有界队列向外推事件 |
| `FSM`（INIT / PLANNING / EXECUTING / …） | `RunMachine.agent_state` | 降级为 Run 内部的「内核状态」；外壳是 Run 生命周期（§4.4） |
| `run(task, max_steps)` 同步循环 | `Runtime.start()` → `Scheduler._execute()` 异步主循环 | `asyncio` + 三层超时 + Checkpoint |
| `agent/replay.py` | `EventBus.subscribe(replay=True)` / `cli watch` | 回放 = 先读 JSONL，再接实时队列 |

### 4.2 核心数据类型（`runtime/types.py`）

```python
# 只放数据，不放行为。所有类型都要能 to_dict() / from_dict() round-trip。

class RunStatus(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"            # 主动暂停：在安全点停下，状态完整，可 resume
    INTERRUPTED = "interrupted"  # 被动中断：进程被杀 / 崩溃，重启后由 resume() 推断出来
    CANCELLING = "cancelling"    # 已请求取消，正在收尾
    CANCELLED = "cancelled"
    DONE = "done"
    FAILED = "failed"

class StepKind(StrEnum):
    LLM = "llm"          # 一次模型推理
    TOOL = "tool"        # 一次工具执行（一个 tool_call）
    PLAN = "plan"        # Planner / Replanner 调用
    REFLECT = "reflect"  # Reflector 调用

class StepStatus(StrEnum):
    PENDING = "pending"; RUNNING = "running"; DONE = "done"
    FAILED = "failed"; CANCELLED = "cancelled"; SKIPPED = "skipped"

class Risk(StrEnum):
    READ_ONLY = "read_only"; WRITE = "write"; DESTRUCTIVE = "destructive"

class Idempotency(StrEnum):
    NATURAL = "natural"   # 同参数重做，结果状态相同（只读、覆盖写）
    BY_KEY = "by_key"     # 靠幂等键在工具 / 外部服务侧去重（支付、发请求）
    NONE = "none"         # 重做会多出一份副作用（追加写、发邮件）

@dataclass
class Budget:             # 上限（来自配置，运行中不变）
    max_steps: int = 40
    max_llm_calls: int = 25
    max_total_retries: int = 6
    max_wall_s: float = 600.0

@dataclass
class Usage:              # 已消耗（随运行累加，进 Checkpoint）
    llm_calls: int = 0
    tool_calls: int = 0
    retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_ms: int = 0      # 跨 resume 累加 → Run 级超时用它算剩余时间

@dataclass
class Run:                # 纯数据，落盘的主体
    id: str
    session_id: str
    task: str
    agent_version: str    # prompt_version + tool_versions 的摘要
    status: RunStatus = RunStatus.CREATED
    turn_idx: int = 0
    step_seq: int = 0     # 已提交且已落盘的最大 Step 序号；恢复点 = step_seq + 1
    budget: Budget = field(default_factory=Budget)
    usage: Usage = field(default_factory=Usage)
    ctx_version: int = 0  # 消息历史每变一次 +1
    rng_seed: int = 0
    rng_draws: int = 0    # 恢复时重新播种并跳过这么多次抽样，抖动序列才可复现
    granted: list[str] = field(default_factory=list)   # 已被人工放行的 tool_call_id
    error: str | None = None   # FAILED / CANCELLED 的原因码：budget / run_timeout / fatal …

@dataclass
class Turn:
    idx: int
    input: str            # 首轮是任务指令；审批轮是 "approve:<tool_call_id>" 之类
    first_step_seq: int
    last_step_seq: int | None = None

@dataclass
class Step:               # 执行层最小单元
    seq: int
    kind: StepKind
    status: StepStatus = StepStatus.PENDING
    tool_call_id: str | None = None   # kind=tool 时必填；name / arguments 不在这里重复存
    attempts: int = 0
    idempotency_key: str | None = None   # 副作用工具：f"{run_id}:{tool_call_id}"
    error: str | None = None

@dataclass(frozen=True)
class Event:              # 已发生事实的不可变记录
    seq: int              # 单调递增；resume 后接着上次的往后编
    ts: str               # 带毫秒的 ISO 8601
    run_id: str
    type: str
    step_seq: int | None = None
    turn_idx: int | None = None
    payload: dict = field(default_factory=dict)
    durable: bool = True  # False = 透传事件（llm_delta）：只走流，不落盘
```

`RunMachine` 是内存里那个「活的」聚合根：持有一个 `Run`、`turns`、`steps`、`messages`、Plan 进度与 `agent_state`，负责 `next_step()` 推导、`commit_step()` 提交、`snapshot()` / `from_snapshot()` 往返。`Run` 只是被它持有的纯数据。

### 4.3 Checkpoint 快照结构

下面这份快照取自一个「并发工具批执行到一半」的时刻：模型一次给了 3 个 `file_read`，前两个已完成、还没回填，第三个还在跑：

```json
{
  "schema_version": 2,
  "run_id": "r_T4_1",
  "ckpt_seq": 5,
  "taken_at": "2026-12-30T10:00:00.123+08:00",
  "reason": "after_step",
  "run": {
    "status": "running", "turn_idx": 0, "step_seq": 3, "ctx_version": 2,
    "budget": { "max_steps": 40, "max_llm_calls": 25, "max_total_retries": 6, "max_wall_s": 600.0 },
    "usage":  { "llm_calls": 1, "tool_calls": 2, "retries": 0, "prompt_tokens": 1830, "completion_tokens": 96, "wall_ms": 4210 },
    "rng_seed": 42, "rng_draws": 3, "granted": [], "error": null
  },
  "turns": [ { "idx": 0, "input": "读三个文件分别求和，把最大的和写入 max.txt", "first_step_seq": 1, "last_step_seq": null } ],
  "agent_state": "executing",
  "plan": null,
  "messages": [
    { "role": "system", "content": "…" },
    { "role": "user", "content": "读三个文件分别求和，把最大的和写入 max.txt" },
    { "role": "assistant", "content": null, "tool_calls": [
      { "id": "call_7", "name": "file_read", "arguments": { "path": "data/a.txt" } },
      { "id": "call_8", "name": "file_read", "arguments": { "path": "data/b.txt" } },
      { "id": "call_9", "name": "file_read", "arguments": { "path": "data/c.txt" } } ] }
  ],
  "steps": [
    { "seq": 1, "kind": "llm",   "status": "done", "attempts": 1 },
    { "seq": 2, "kind": "tool",  "tool_call_id": "call_7", "status": "done", "attempts": 1 },
    { "seq": 3, "kind": "tool",  "tool_call_id": "call_8", "status": "done", "attempts": 1 }
  ],
  "completed_tool_calls": {
    "call_7": { "name": "file_read", "ok": true, "output": "12 7 30", "error": null },
    "call_8": { "name": "file_read", "ok": true, "output": "5 5 5",   "error": null }
  },
  "meta": {
    "model": "<你的模型名>", "temperature": 0, "prompt_version": "w1-v3",
    "tool_versions": { "file_write": "2" }, "agent_version": "w2-runtime-0.3"
  }
}
```

恢复时从这里能直接推出：下一步是执行 `call_9`（最后的 assistant 消息里有 3 个调用，`completed_tool_calls` 里已有 2 个），三个都齐了再按 `call_7 / call_8 / call_9` 的顺序回填。

**规则**

- `messages` 是对话的唯一事实来源；`completed_tool_calls` 只是「并发工具批里已完成、还没回填」的结果暂存区。整批完成后按发起顺序一次追加 N 条 tool 消息，然后清空它、`ctx_version += 1`
- **不要存「待执行工具列表」**。待执行 = 最后一条带 `tool_calls` 的 assistant 消息里的调用 − `completed_tool_calls` 的键 − 已回填的 tool 消息。存了就会和真实状态不一致
- **不要存**：LLM 客户端、事件队列、`asyncio.Task`、线程、handler 函数。这些在 `resume()` 时按 `meta.agent_version` 重建——这正是「Agent 定义」与「运行时状态」要分开的原因
- 快照只反映**已提交**的状态：先在内存里 `commit_step()`，再 `save()`。崩溃在 `save` 之前，这一 Step 恢复后会重做，由 ledger 兜底不重复副作用（§4.6）
- `schema_version` 不匹配 → `from_snapshot()` 直接报错，不要「尽量加载」
- 恢复的是 Runtime 的内部状态；`workspace/` 里的文件不会自动回到某个时刻。选做：每次写 Checkpoint 时对 `workspace/` 打一次 git commit，把 commit hash 记进 `meta.workspace_commit`

### 4.4 Run 生命周期与 SideEffectLedger

```
 CREATED ──start()──► RUNNING ───────────────────────► DONE          （模型给出最终回答）
                        │  │
                        │  ├── cancel() / Run 级超时 ──► CANCELLING ──清理完成──► CANCELLED
                        │  │                                  └──(reason=run_timeout)──► FAILED
                        │  ├── 预算耗尽 / 不可恢复错误（Step 边界）────────────────────► FAILED
                        │  │
                        │  └── pause / 权限 ask / 结果未知（安全点 + 落 Checkpoint）──► PAUSED
                        ▲                                                            │
                        └────────────────── resume(approval 或 继续) ────────────────┘
                                                                                     └── cancel() ──► CANCELLING

 进程被杀：RUNNING ──✕（来不及留下任何转移记录）
   重启 → resume() 发现最新快照仍是 RUNNING / CANCELLING → 标记 INTERRUPTED ──resume()──► RUNNING
                                                                              └──cancel()──► CANCELLING
```

```python
RUN_TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.CREATED:     frozenset({RunStatus.RUNNING, RunStatus.CANCELLING}),
    RunStatus.RUNNING:     frozenset({RunStatus.PAUSED, RunStatus.CANCELLING, RunStatus.DONE, RunStatus.FAILED}),
    RunStatus.PAUSED:      frozenset({RunStatus.RUNNING, RunStatus.CANCELLING}),
    RunStatus.INTERRUPTED: frozenset({RunStatus.RUNNING, RunStatus.CANCELLING}),
    RunStatus.CANCELLING:  frozenset({RunStatus.CANCELLED, RunStatus.FAILED}),
    RunStatus.CANCELLED:   frozenset(),
    RunStatus.DONE:        frozenset(),
    RunStatus.FAILED:      frozenset(),
}
```

| # | 从 | 触发事件 | 守卫条件 | 到 |
| --- | --- | --- | --- | --- |
| 1 | CREATED | `start()` | — | RUNNING |
| 2 | RUNNING | `pause()` 请求 | 到达安全点，且 Checkpoint 已写入（`reason="on_pause"`） | PAUSED |
| 3 | RUNNING | 权限检查结果为 `ask` | Checkpoint 已写入（`reason="permission"`） | PAUSED |
| 4 | RUNNING | 副作用工具结果未知 | 已 `mark_unknown`，Checkpoint 已写入（`reason="unknown_outcome"`） | PAUSED |
| 5 | RUNNING | `cancel()` / Run 级超时 | — | CANCELLING |
| 6 | RUNNING | 模型给出最终回答，内核状态到 DONE | — | DONE |
| 7 | RUNNING | 预算耗尽 / 不可恢复错误 | 发生在 Step 边界，无在途工作 | FAILED |
| 8 | PAUSED / INTERRUPTED | `resume()` | 最新快照可加载且 `schema_version` 匹配 | RUNNING |
| 9 | PAUSED / INTERRUPTED | `cancel()` | — | CANCELLING |
| 10 | CANCELLING | 所有 Task 已结束、在途副作用已标记、最终 Checkpoint 已写 | `reason = cancel` | CANCELLED |
| 11 | CANCELLING | 同上 | `reason = run_timeout` | FAILED |

实现要求：`RunMachine.transition(to, reason)` 查表，非法即抛 `IllegalTransition`；每次转移发 `run_state_changed` 事件。`DONE` / `FAILED` / `CANCELLED` 是终态。

- **`INTERRUPTED` 不是「转移」出来的，是「发现」出来的**。进程被强杀时没有任何代码有机会运行，所以不可能在临死前写下「我中断了」。`resume()` 看到最新快照的状态还是 RUNNING / CANCELLING，而自己又是一个刚启动的进程，就能断定上一条命没来得及告别
- **安全点**只有两种位置：① Step 边界（上一个 Step 已提交并落盘）；② 副作用工具执行之前（ledger `begin` 之前）。`pause` 只在安全点生效，`cancel` 不等安全点

| | `pause()` | `cancel()` |
| --- | --- | --- |
| 生效时机 | 下一个安全点 | 立即发出取消请求（协作式，等工具清理完） |
| 在途工具 | 等它跑完 | 收到 `CancelledError`，清理后必须重新抛出 |
| SideEffectLedger | 无影响 | 在途的副作用标 `unknown` |
| 之后的路 | `resume()` 原地继续 | 终态；想续跑就从最后一个 Checkpoint 复制出一个**新** Run |

**SideEffectLedger**（写前日志 + 去重记录，与 Checkpoint 同在一个 SQLite 文件里）：

```sql
CREATE TABLE IF NOT EXISTS side_effects (
  idempotency_key TEXT PRIMARY KEY,   -- f"{run_id}:{tool_call_id}"
  run_id          TEXT NOT NULL,
  tool_name       TEXT NOT NULL,
  args_hash       TEXT NOT NULL,      -- sha256(canonical_json(args))；同键不同参 → 报错，不回放
  status          TEXT NOT NULL CHECK (status IN ('intent', 'completed', 'unknown')),
  result_json     TEXT,               -- completed 时写入，用于回放
  created_at      TEXT NOT NULL,
  updated_at      TEXT NOT NULL
);
```

协议（`risk ≠ read_only` 的工具都记——只读工具重做无差别，不记）：

1. **执行前** `begin(key, name, args)`：`INSERT OR IGNORE` 一行 `status='intent'` 并**提交**，然后才允许调用 handler——这就是「写操作先落日志再执行」。`rowcount == 0` 说明已有记录，读出来返回它的状态
2. **执行后** `complete(key, result)`：改成 `completed` 并存结果
3. **超时 / 取消 / 非 natural 工具的执行期异常**：`mark_unknown(key)`——不知道副作用有没有发生，如实记下
4. 恢复或重试时再 `begin`：已有 `completed` → 直接回放 `result_json`，不执行；已有 `intent` / `unknown` → 走 §4.6 的恢复决策表

---

### 4.5 Tool Pipeline：元数据、阶段与工具清单

```python
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict                      # JSON Schema
    handler: Callable[[dict, RunContext], Awaitable[Any]]
    risk: Risk = Risk.READ_ONLY
    idempotency: Idempotency = Idempotency.NATURAL
    timeout_s: float = 10.0               # 工具级超时默认值
    retry: RetryPolicy | None = None      # None → 不重试
    parallel_safe: bool = True            # 写同一文件的工具设 False
    check: Callable[[dict], Awaitable[bool]] | None = None   # none 类工具可选：恢复时探测副作用是否已发生
    before_hooks: tuple[Hook, ...] = ()
    after_hooks: tuple[Hook, ...] = ()
```

| 阶段 | 做什么 | 失败 / 拒绝时 |
| --- | --- | --- |
| ① 参数解析与校验 | 按 `name` 查 Registry；`arguments` 解析与 JSON Schema 校验 | 不执行。未知工具名 / 校验失败都转成可操作的 Observation（列出可用工具、指出出错字段），不重试 |
| ② 权限检查 | 按 `risk` 查策略表（`auto` / `ask` / `deny`）；`granted` 里的 `tool_call_id` 直接放行 | `deny` → `permission_denied` 作为 Observation；`ask` → 抛 `PermissionRequired`，Runtime 落 Checkpoint 并 PAUSED |
| ③ 执行前 Hook | 改写参数、路径白名单、脱敏、注入幂等键 | Hook 抛错视为拒绝 |
| ③′ 幂等登记 | 仅 `risk ≠ read_only`：`ledger.begin()`；已有 `completed` → 回放结果，不执行（natural 的写也不必重做） | 已有 `intent` / `unknown` → 走 §4.6 恢复决策表 |
| ④ 执行 | `asyncio.timeout(spec.timeout_s)` 包住 handler；同步工具 `to_thread`，子进程工具 `create_subprocess_exec` | 超时 / 异常按 §4.6 分类 |
| ⑤ 结果序列化 / 截断 | 转 JSON、超限截断并标 `…[truncated]`（大结果落盘 + 指针是第 3 周的事） | — |
| ⑥ 执行后 Hook | 审计、指标、附加说明（只读结果，不改结果） | Hook 抛错只记事件 |
| ⑦ 写回消息 | `ledger.complete()`（副作用工具）；生成 `role="tool"` 消息，**等整批完成后按发起顺序**追加 | — |

**本周工具清单**（沿用第 1 周的 5 个，新增 1 个）：

| 工具 | risk | idempotency | parallel_safe | timeout | 行为约定 |
| --- | --- | --- | --- | --- | --- |
| `calculator` | read_only | natural | ✓ | 5s | 纯函数，重做无差别 |
| `file_read` | read_only | natural | ✓ | 5s | 只读；`to_thread` 包装 |
| `mock_search` | read_only | natural | ✓ | 3s | 可注入「延迟 / 超时 / 限流」，重试实验用 |
| `file_write(overwrite)` | write | natural（同参重写，结果相同） | ✓（不同路径） | 5s | 同一次调用重做安全 |
| `file_write(append)` | write | none | ✗ | 5s | 重做会重复追加 → 结果未知时停下问人 |
| `file_write(create)` | write | none + `check` | ✗ | 5s | `check`：目标存在且内容与待写内容一致 → 视为已完成 |
| `python_exec` | write（可能写文件） | none | ✓（各自工作目录） | 10s | 子进程执行，超时 `kill()`；不是沙箱（第 4 周处理） |
| `mock_charge` | write | by_key | ✓ | 2s | 模拟支付：按幂等键去重；真实入账追加到 `.exec_audit.jsonl`；可注入「入账成功但响应超过工具超时」 |

### 4.6 超时、重试与幂等决策

**三层超时**（必须满足 `tool_s ≤ step_s ≤ run_s`，且 `step_s ≥ tool_s × max_attempts + 退避总和`）：

| 层 | 包住什么 | 默认 | 到期后 | 例 |
| --- | --- | --- | --- | --- |
| ① 工具级 | 一次 handler 调用（一个 attempt） | 10s | 取消该工具 Task；子进程 `kill()`；副作用工具 → ledger `unknown` | LLM 60s、文件 5s、`python_exec` 10s |
| ② Step 级 | 一个 Step 全程：LLM 的一次完整流式调用，或工具的全部 attempt + 退避 + Hook | LLM 120s / 工具 30s | 不再重试，Step → FAILED，按下面重试决策表收尾 | 工具 5s × 3 次 + 退避 ≈ 17s → Step 给 30s |
| ③ Run 级 | 整个 Run 的墙钟时间，**跨 resume 累计** | 600s | 取消所有 Task → CANCELLING → FAILED(`run_timeout`) | — |

内层超时到期时，`asyncio.timeout` 取消的是**当前 Task**；只要你在内层把它接住（转成 `TimeoutError` 处理掉），外层不受影响。没接住，它就会一路穿到外层——所以 Step 级超时和 Run 级超时都只在各自的层面被捕获一次。

```python
@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3                 # 含首次
    base_delay: float = 0.5
    max_delay: float = 8.0
    multiplier: float = 2.0
    jitter: Literal["full", "equal", "none"] = "full"
    retry_on: tuple[type[Exception], ...] = (TransientError,)            # 可重试错误白名单
    no_retry_on: tuple[type[Exception], ...] = (PermanentError, UnknownOutcomeError, BudgetExceeded)

def backoff(attempt: int, rng: random.Random, p: RetryPolicy) -> float:
    cap = min(p.max_delay, p.base_delay * p.multiplier ** (attempt - 1))
    if p.jitter == "full":  return rng.uniform(0, cap)                   # sleep = random(0, min(cap, base × 2^attempt))
    if p.jitter == "equal": return cap / 2 + rng.uniform(0, cap / 2)
    return cap
```

**重试决策表**（运行中，某次工具 / 模型调用失败了怎么办）：

| 情况 | 分类 | 处理 |
| --- | --- | --- |
| 连接错误 / 429 / 5xx（模型调用、只读工具） | transient | 同参数重试，指数退避 + full jitter，计入 `usage.retries` 与总预算 |
| 模型调用超时 | transient，但**可能已计费** | 重试 ≤ 2 次；每次超时都按「已消耗」记一笔估算 Token；连续超时 → FAILED |
| 参数校验失败 / 权限拒绝 / 文件不存在 | permanent | 不重试；作为 Observation 回喂模型，让它自己改 |
| natural 工具超时或异常 | transient | 直接重试 |
| `by_key` 副作用工具超时 | 结果未知，但可去重 | 带**同一个**幂等键重试；耗尽后 ledger 仍是 `unknown` → 以 `UnknownOutcomeError` 收尾 |
| `none` 副作用工具超时 / 取消 / 执行期异常 | 结果未知 | 不重试 → PAUSED(`unknown_outcome`)；有 `check` 先探测 |
| 预算耗尽（steps / retries / wall） | budget | FAILED(`budget`)，落 Checkpoint |
| Run 级超时 | budget | CANCELLING → FAILED(`run_timeout`) |

Step 失败之后是回喂、重试还是 Re-plan，沿用第 1 周清单 §4.6 的决策表；本周只是在它上面多加了「结果未知」这一类。

**恢复决策表**（`resume()` 或重试时，`ledger.begin()` 发现已有记录）：

| ledger 里的状态 | 含义 | 工具的幂等性 → 动作 |
| --- | --- | --- |
| 无记录 | 上次根本没开始执行 | 正常执行 |
| `completed` | 上次已成功，结果已存 | 直接回放 `result_json`，**不执行**；发 `side_effect_replayed` |
| `intent` | 上次写完了意图，不确定 handler 有没有跑 | natural → 重做；by_key → 同键重试；none → 有 `check` 先探测，否则 PAUSED 等人工确认 |
| `unknown` | 上次执行了，但超时 / 取消 / 异常，结果不明 | 同 `intent` |

写前日志把「不确定窗口」缩到了「写完 `intent` 到 handler 产生副作用」之间，但**没有消灭**它：杀在这个窗口里，本地无法区分「做了」和「没做」。能做到的是——natural 的放心重做、by_key 的交给外部去重、none 的停下来问人。这就是「至少一次 + 幂等 ≈ 有效一次」。

### 4.7 Event 事件清单（JSONL，一行一个事件；在 §4.2 的 `Event` 结构里）

| 事件 | 层级 | 落盘 | payload 关键字段 |
| --- | --- | --- | --- |
| `run_started` / `run_resumed` / `run_interrupted` | Run | ✓ | `task, model, prompt_version, agent_version, budget` / `from_ckpt_seq` / `last_ckpt_seq` |
| `run_state_changed` | Run | ✓ | `from, to, reason` |
| `run_paused` / `run_cancel_requested` | Run | ✓ | `reason ∈ {user, permission, unknown_outcome}` / `reason` |
| `run_finished` | Run | ✓ | `status, error, llm_calls, tool_calls, retries, prompt_tokens, completion_tokens, wall_ms` |
| `turn_started` / `turn_finished` | Turn | ✓ | `turn_idx, input` / `turn_idx, first_step_seq, last_step_seq` |
| `checkpoint_saved` | Run | ✓ | `ckpt_seq, step_seq, reason, bytes` |
| `state_changed` / `plan_created` / `replan` / `reflect` | 内核 | ✓ | 同第 1 周 |
| `llm_delta` | Step | ✗ | `step_seq, delta_text, tool_call_index, delta_args`（量大，只走流） |
| `llm_call` | Step | ✓ | 同第 1 周 + `attempts, retries` |
| `tool_retry` | Step | ✓ | `step_seq, tool_call_id, attempt, delay_s, error_class, error` |
| `side_effect_intent` / `side_effect_done` / `side_effect_replayed` / `side_effect_unknown` | Step | ✓ | `tool_call_id, name, idempotency_key`（done / replayed 另带 `result_preview`） |
| `permission_requested` / `permission_decided` | Step | ✓ | `tool_call_id, name, args_preview, risk` / `decision ∈ {approve, deny}` |
| `tool_result` | Step | ✓ | 同第 1 周 + `attempts, idempotency` |
| `step_status` | Step | ✓ | `step_seq, kind, status, attempts, error` |

`seq` 单调递增；`ts` 用带毫秒的 ISO 8601。第 8 周的轨迹 Schema 和第 9 周的评测平台会直接复用这套字段，`run_id` / `model` / `prompt_version` / `agent_version` 现在就要有。

### 4.8 Runtime 接口与主循环（伪代码）

```python
class Runtime:
    """对外只有 5 个动词；实现在 scheduler.py / run_state.py / recovery.py。"""
    async def start(self, task: str, *, run_id: str | None = None, session_id: str = "default") -> RunHandle:
        """CREATED → RUNNING；在后台 Task 里执行，立即返回句柄。"""

    def stream(self, run_id: str) -> AsyncIterator[Event]:
        """先回放该 Run 已落盘的事件，再无缝切到实时队列（按 seq 去重）。"""

    async def pause(self, run_id: str, reason: str = "user") -> None:
        """置 pause 标志；在下一个安全点停下并落 Checkpoint → PAUSED。"""

    async def resume(self, run_id: str, *, approval: str | None = None) -> RunHandle:
        """加载最新 Checkpoint；PAUSED / INTERRUPTED → RUNNING；approval 是新 Turn 的输入。"""

    async def cancel(self, run_id: str, reason: str = "user") -> None:
        """→ CANCELLING：取消所有 Task、在途副作用标 unknown、落最终 Checkpoint → CANCELLED。"""
```

调度主循环（`scheduler.py`）：

```python
async def _execute(self, m: RunMachine) -> None:
    m.transition(RunStatus.RUNNING, reason="start" if m.run.step_seq == 0 else "resume")
    remaining = m.run.budget.max_wall_s - m.run.usage.wall_ms / 1000        # Run 级超时跨 resume 累计
    try:
        async with asyncio.timeout(remaining):                               # ③ Run 级超时
            while (batch := m.next_batch()) is not None:                      #    [llm] / [tool, tool, …] / None
                if m.pause_requested:                                         #    安全点 ①：Step 边界
                    await self.checkpoint.save(m.snapshot(reason=m.pause_reason))
                    m.transition(RunStatus.PAUSED, reason=m.pause_reason); return
                m.check_budget()                                             #    超了抛 BudgetExceeded
                if len(batch) == 1:
                    await self._run_step(m, batch[0])
                else:
                    async with asyncio.TaskGroup() as tg:                     #    并发执行；一个失败 → 其余被取消
                        for s in batch: tg.create_task(self._run_step(m, s))
                m.append_tool_messages_if_batch_complete()                   #    全部完成后按发起顺序一次回填
            m.transition(RunStatus.DONE, reason="final_answer")              #    内核状态到 DONE 才走这里
    except TimeoutError:                                                      #    Run 级超时
        await self._cancel_and_finalize(m, to=RunStatus.FAILED, error="run_timeout")
    except BudgetExceeded as e:
        await self._finalize(m, RunStatus.FAILED, error=f"budget:{e}")

async def _run_step(self, m: RunMachine, step: Step) -> None:
    """执行一个 Step 并落盘。并发批里多个 _run_step 同时跑，checkpoint.save 内部用 asyncio.Lock 串行化。"""
    try:
        async with asyncio.timeout(self.policy.timeouts.step_s(step.kind)):  # ② Step 级超时
            if step.kind is StepKind.TOOL:
                await self.pipeline.execute(m.tool_call_of(step), m.context)  #    ① 工具级超时在 pipeline 里
            else:
                await self._call_llm(m, step)                                 #    流式 → 拼装 → 提交 assistant 消息
    except TimeoutError:
        step.status, step.error = StepStatus.FAILED, "step_timeout"          #    不再重试，按 §4.6 收尾
    m.commit_step(step)                                                      #    先提交（内存）
    await self.checkpoint.save(m.snapshot(reason="after_step"))              #    再落盘 ← 唯一的恢复点
    await self.bus.emit(Event(type="step_status", step_seq=step.seq, payload=...))
```

故障注入开关 `AGENT_CRASH_AT`（Day 6 与 §5 用；只在 `_run_step` 和 Pipeline 里各查一次环境变量）：`after_tool:<工具名>` 在 ledger 写完 `completed`、Checkpoint 还没写时 `os._exit(1)`；`before_tool:<工具名>` 在 ledger 写完 `intent`、handler 还没执行时；`step:<seq>` 在指定 Step 提交后、落盘前。用 `os._exit` 而不是 `sys.exit`——前者不跑 `finally` 和 `atexit`，才是「强杀」。

工具执行（`runtime/tools.py`，对应 §4.5 的阶段）：

```python
async def execute(self, call: ToolCall, ctx: RunContext) -> ToolResult:
    spec = self.registry.get(call.name)                                   # ① 解析与校验
    args = self._validate(call, spec)
    if self._authorize(spec, args, ctx) is Decision.ASK:                  # ② 权限
        raise PermissionRequired(call)
    args = await self._run_before_hooks(spec, args, ctx)                  # ③ 执行前 Hook
    key, tracked = f"{ctx.run_id}:{call.id}", spec.risk is not Risk.READ_ONLY   # 只读工具不记
    if tracked:                                                           # ③′ 幂等登记（写前日志）
        prior = await self.ledger.begin(key, spec.name, args)
        if prior.status == "completed":
            await ctx.emit("side_effect_replayed", tool_call_id=call.id)
            return ToolResult.from_json(prior.result_json)
    attempt = 0
    while True:                                                           # ④ 执行 + 重试
        attempt += 1
        try:
            async with asyncio.timeout(spec.timeout_s):                   #    工具级超时：只包 handler 这一次调用
                raw = await spec.handler(args, ctx)
            break
        except CancelledError:                                            #    来自 cancel() / 外层超时：必须向上抛
            if tracked: await self.ledger.mark_unknown(key)
            raise
        except TimeoutError:                                              #    超时 ≠ 失败
            if tracked: await self.ledger.mark_unknown(key)
            err = (UnknownOutcomeError(f"{spec.name} timed out") if spec.idempotency is Idempotency.NONE
                   else TransientError(f"{spec.name} timed out"))
        except ToolInputError as e:                                       #    工具声明：副作用发生前就失败了
            err = PermanentError(str(e))
        except Exception as e:                                             #    其余异常
            err = (TransientError(str(e)) if spec.idempotency is Idempotency.NATURAL
                   else UnknownOutcomeError(f"{spec.name} raised {type(e).__name__}"))
        if isinstance(err, (UnknownOutcomeError, PermanentError)) or attempt >= spec.retry.max_attempts:
            raise err
        delay = backoff(attempt, ctx.rng, spec.retry)
        await ctx.emit("tool_retry", tool_call_id=call.id, attempt=attempt, delay_s=delay)
        await asyncio.sleep(delay)
    result = self._serialize_and_truncate(raw)                            # ⑤ 结果序列化 / 截断
    await self._run_after_hooks(spec, result, ctx)                        # ⑥ 执行后 Hook（只审计）
    if tracked: await self.ledger.complete(key, result)                   # ⑦ 写回之前先把账记平
    return result
```

恢复（`recovery.py`，由 `Runtime.resume()` 调用）：

```python
async def resume(self, run_id: str, *, approval: str | None = None) -> RunHandle:
    snap = await self.checkpoint.load_latest(run_id)          # 没有快照 → 报错；不要静默新建一个 Run
    m = RunMachine.from_snapshot(snap, agent=self.agent)      # 版本不匹配 → 直接报错
    self.bus.reopen(run_id, append=True)                      # 事件 seq 接着上次的往后编
    if snap.run.status in (RunStatus.RUNNING, RunStatus.CANCELLING):
        m.transition(RunStatus.INTERRUPTED, reason="found_running_on_restart")   # 「发现」出来的中断
    for call in m.pending_tool_calls():                       # 推导：最后一条 assistant 的 tool_calls − 已完成
        prior = await self.ledger.begin(f"{run_id}:{call.id}", call.name, call.arguments)
        if prior.status == "completed":
            m.commit_tool_result(call.id, ToolResult.from_json(prior.result_json))   # 回放，不执行
            await self.bus.emit(Event(type="side_effect_replayed", ...))
        elif prior.status in ("intent", "unknown"):
            m.resolve_unknown(call, spec=self.agent.tools[call.name])  # 按 §4.6 恢复决策表：重做 / 同键重试 / PAUSED
    if approval is not None:
        m.start_turn(approval)                                # 审批是新 Turn 的输入；approve:<id> 进 granted
    return self._spawn(m)                                     # PAUSED / INTERRUPTED → RUNNING
```

---

## 5. 故障注入实验：恢复、幂等与超时

> 对应第 1 周的「对比实验」。本周比的不是两种模式，而是**有保护 vs 没保护**：恢复机制到底避免了多少重复副作用，三层超时到底有没有按设计收尾。

### 5.1 场景表（`experiments/`）

演示任务 **T8**（加进 `tasks/`）：「读取 `price.txt`，并用 `mock_charge(25, 'deposit')` 支付定金」——两个调用互不依赖。`FakeLLM` 脚本：第 1 轮返回 `tool_calls = [file_read(price.txt), mock_charge(25, deposit)]`，第 2 轮返回最终回答。于是 Step 1 是模型推理、Step 2 是 `file_read`、**Step 3 是 `mock_charge`**，正好对应验收里的「执行到第 3 步强杀」。故障注入开关 `AGENT_CRASH_AT` 的三个取值见 §4.8 末。

| ID | 场景 | 注入方式 | 考察点 | 期望结果 |
| --- | --- | --- | --- | --- |
| F1 必做 | 副作用刚执行完、Checkpoint 还没写时进程被强杀 | T8 ＋ `AGENT_CRASH_AT=after_tool:mock_charge`：ledger 写完 `completed`、`checkpoint.save` 之前 `os._exit(1)` | 恢复 + 副作用不重复 | resume 后跑完；`.exec_audit.jsonl` 中 `mock_charge` 真实入账 1 笔；Trace 有 1 条 `side_effect_replayed`，没有第二次执行 |
| F2 选做 | 写前日志已写、handler 还没执行时被杀 | `AGENT_CRASH_AT=before_tool:<工具名>` | `intent` 悬空 | overwrite（natural）→ 重做；`mock_charge`（by_key）→ 同键重试，入账仍 1 笔；append（none）→ PAUSED 等确认 |
| F3 必做 | 支付工具「入账成功，但响应超过了工具超时」 | `mock_charge` 第一次调用入账后 sleep 8s，工具超时 2s | 超时 ≠ 失败（验收 C） | 有保护（by_key）：重试带同一幂等键，真实入账 1 笔；无保护（`NAIVE_RETRY=1`，每次重试用新键）：真实入账 ≥ 2 笔 |
| F4 选做 | 重试风暴：10 个 Run 同时遇到限流 | `FakeLLM` 前 10s 一律返回 429 | 退避 + 抖动 | 记录 `jitter=none` / `full` 两种配置下的请求总数、全部成功耗时 |
| F5 选做 | Run 级超时 | 工具 sleep 30s，`run_s=10` | 三层超时收尾 | ≈10s 后 FAILED(`run_timeout`)；工具 Task 被取消；在途 none 副作用标 `unknown`；最终 Checkpoint 存在 |
| F6 必做 | 工具执行中途 cancel | 2s 后 `cancel()`，工具需 10s | 取消语义 | 工具清理日志出现；状态 CANCELLING → CANCELLED；若工具跑在 `to_thread` 线程里，留下「线程仍在跑」的证据 |
| F7 选做 | 消费者很慢 | `watch --slow`（每个事件处理 300ms） | 背压 | 阻塞策略下 Run 变慢、事件不丢；统计 `llm_delta` 在总事件数中的占比 |
| F8 必做 | 并发 vs 串行 | 3 个 `file_read` 各注入 1s 延迟 | 并发收益 + 回填顺序 | 并发耗时 ≈ 1s 而非 3s；tool 消息顺序 = `tool_calls` 发起顺序 |

`FakeLLM` 是一个脚本化的假模型：按预设返回 `tool_calls` / 文本 / 429 / 超时。除 F1 额外用真实模型跑 1 遍留档外，其余实验都用它——不花钱、可复现、可以放心 `os._exit`。

### 5.2 控制变量

- 每次运行前重置 `workspace/`（复制 `tasks/<id>/initial/`），删除 `checkpoints/` 里对应 Run 的快照、ledger 记录与 Trace
- 同一场景至少跑 3 次（涉及并发的 F8 跑 5 次），报均值与最差值
- F3 的「有保护 / 无保护」只差一个开关（是否复用幂等键），其余配置完全相同
- 涉及随机的实验固定 `rng_seed`；对比抖动策略时两臂用同一批种子

### 5.3 记录指标（从 Trace 与 ledger 自动汇总，不要手填）

| 场景 | Run | 恢复点 `ckpt_seq` | 重做的 Step | 回放的结果 | handler 真实执行次数 | 真实入账笔数 | 终态 | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | 1 | | | | | | | |
| F3 | 有保护 | — | | | | | | |
| F3 | 无保护 | — | | | | | | |
| F8 | 并发 | — | | | | | | |
| F8 | 串行 | — | | | | | | |

`handler 真实执行次数` 以 `.exec_audit.jsonl` 为准（工具自己写的），再和 ledger 对一遍——两边不一致就是 bug。

### 5.4 要用数据回答的问题（写进 `notes.md`）

1. F1 强杀时，最后一条持久化的事件是什么？恢复后重做了哪些 Step、回放了哪些结果？`mock_charge` 为什么没有第二次入账？
2. F3 无保护版本「超时后立即重试」多入账了几笔？有保护版本为什么只有 1 笔？如果 `mock_charge` 是 `none` 类工具，你的 Runtime 会怎么做？
3. F8 并发相对串行省了多少时间？回填顺序是怎么保证的？
4. F6 cancel 之后有没有线程还在跑？你怎么观测到的？这对「取消后再恢复」意味着什么？
5. （选做）F4 里 full jitter 相比 no jitter，请求总数和恢复耗时各变化多少？

---

## 6. Trace 留档与回放

- [ ] `traces/<run_id>.events.jsonl` + 对应最终 Checkpoint 导出的 JSON（`python -m runtime.cli export <run_id>`）
- [ ] 必留：F1（强杀恢复）1 条；F3 有保护 / 无保护各 1 条；F6（取消）1 条
- [ ] `python -m runtime.cli watch <run_id> --replay` 能完整回放；能看到 `run_interrupted` → `running` 与 `side_effect_replayed`
- [ ] 失败案例也留 1 条（F5 的 Run 级超时）——第 9 周做失败分类会用到

---

## 7. 周日复盘清单（每周固定动作）

- [ ] `notes.md` 用自己的话写清 3 件事：① 本周核心机制的一句话解释；② 踩过最大的一个坑；③ 一个没搞懂或想深挖的问题；再附 §5.4 的实验结论
- [ ] Trace 留档完成（§6）
- [ ] `pytest` 全绿（含第 1 周全部用例）
- [ ] `git commit` 并打 tag `w2-agent-runtime`
- [ ] 对照验收逐条自评（20 分钟）：

| 验收项 | ① 只知道名词 | ② 能跑通代码 | ③ 能讲清原理与 tradeoff | ④ 能处理异常并给出实测数据 |
| --- | --- | --- | --- | --- |
| A 组件图 + 生命周期图 + 四级粒度 | | | 目标：合上资料画出，任一事件能归层 | 目标：能说出 OpenAI Agents SDK / LangGraph 的术语与你的对应关系 |
| B 强杀 → 恢复 → 副作用不重复 | | | 目标：讲清恢复点在哪、回放的是什么 | 目标：F1（及 F2）数据 |
| C 超时重试的重复扣费 / 重复写入 | | | 目标：讲清三种可能状态与两张决策表 | 目标：F3 对照数据 |

没到 ③ 的条目，第 3 周开头先补。

---

## 8. 自测题库（答案要点见 §8.1）

1. 一句话分别定义 Run / Turn / Step / Event，并说明包含关系。
2. OpenAI Agents SDK 文档里的 "turn" 指什么？和本路线的 Turn 是一回事吗？
3. Session 与 Run 的区别？Checkpoint 与 Trace 的区别？
4. 第 1 周的 Agent 状态（FSM）与 Run 生命周期是什么关系？`pause` 会改变 Agent 状态吗？
5. Checkpoint 里必须有哪些内容？哪些东西不能存？
6. 为什么 Checkpoint 不能写在 `finally` 里？
7. `os.replace` 为什么能保证 JSON 快照的原子性？SQLite WAL 下进程被杀与断电分别丢什么？
8. 待执行的工具调用为什么要「推导」而不是存一份？
9. Tool Pipeline 的 7 个阶段是什么？参数校验和权限检查谁先？
10. 执行前 Hook 能做什么？为什么说它是阻塞的决策点？
11. 三层超时各包住什么？应该满足什么大小关系？内层超时会不会连带取消外层？
12. 超时之后，那次调用有哪三种可能状态？为什么不能直接当失败？
13. full jitter 与 no jitter 的公式？为什么要有抖动？
14. 哪些错误可以重试、哪些不可以？模型调用超时为什么要「记一笔已计费」？
15. 幂等键该怎么生成？为什么恢复 / Re-plan 后新的 `tool_call_id` 识别不了原来的操作？
16. natural / by_key / none 三类工具分别怎么重试、怎么恢复？
17. 写前日志解决了什么？没解决什么？
18. `asyncio.to_thread` 里的工具能被取消吗？超时后线程在干什么？
19. 为什么 `except Exception` 捕获不到 `CancelledError`？捕获到以后该怎么做？
20. `asyncio.gather` 与 `TaskGroup` 在一个子任务失败时的差别？
21. pause 与 cancel 的区别？安全点怎么定义？
22. token 增量、事件流、最终结构化结果三者是什么关系？`llm_delta` 为什么不落盘？
23. LangGraph 恢复 interrupt 时「节点从头重跑」，这对你的 Step 设计意味着什么？
24. 恢复时发现最新 Checkpoint 的状态是 RUNNING，说明什么？
25. SDK 自带重试与你的 `RetryPolicy` 会怎样叠加？

### 8.1 答案要点

1. Run：一次完整任务运行，有生命周期与终态；Turn：一轮「输入 → 模型 → 工具 → … → 回答 / 请求审批」；Step：一次模型推理或一次工具执行，是 Checkpoint 的粒度；Event：已发生事实的不可变记录。Run ⊃ Turn ⊃ Step（Plan-and-Execute 下中间还有 PlanStep），每个动作都发出 Event。
2. SDK 的 turn 是一次 LLM 调用（`max_turns` 默认 10），≈ 本路线的 `Step(kind=llm)`；它的 run ≈ 本路线单 Turn 的 Run。不是一回事，读文档先对 §4.0 的表。
3. Session 是跨 Run 的对话身份与消息历史，Run 是一次执行。Trace 是「发生了什么」的追加日志，细粒度、可回放；Checkpoint 是某一时刻的完整状态快照，用来快速恢复。前者是账本，后者是存档。
4. Run 是外壳（能不能恢复 / 暂停 / 取消），Agent 状态是内核（任务逻辑走到哪）。pause 是外壳行为：落 Checkpoint 时把内核状态原样存下，不改变它。
5. 必须有：Run 的状态与计数（预算、用量、`step_seq`）、内核状态、Plan 进度、消息历史、Step 列表、已完成未回填的工具结果、随机种子与上下文版本、模型 / 提示词 / 工具版本、`schema_version`。不能存：客户端、队列、Task、线程、handler。
6. 强杀（`os._exit` / SIGKILL）不执行 `finally` 和 `atexit`。Checkpoint 必须在 Step 边界主动写。
7. `os.replace` 在同一文件系统内是一次 rename，目标要么是旧文件要么是新文件，不会出现半截。WAL + `synchronous=NORMAL`：进程被杀不丢已提交的事务（数据已进操作系统缓存），断电可能丢最后一次提交；`FULL` 每次提交都 fsync。
8. 单一事实来源。待执行集合可以从消息历史推出来，单独存一份就会和真实状态不一致。已完成的**结果**要存，因为那部分还没回填成消息。
9. 参数解析与校验 → 权限检查 → 执行前 Hook →（幂等登记）→ 执行 → 结果序列化 / 截断 → 执行后 Hook → 写回消息。校验先于权限：不合法的调用该让模型拿到「怎么改」的反馈，而不是「没权限」。
10. 改参数、注入幂等键、拒绝执行（如路径越界）。它在 handler 之前运行，Runtime 要等它返回才知道这次调用放不放行、用什么参数——所以是阻塞的决策点；观察者式钩子只记日志，不影响控制流。
11. 工具级包一次 handler 调用；Step 级包一个 Step 全程（attempt + 退避 + Hook）；Run 级包整个 Run 的墙钟时间（跨 resume 累计）。`tool_s ≤ step_s ≤ run_s` 且 `step_s ≥ tool_s × max_attempts + 退避总和`。内层超时只取消当前 Task，在内层接住就不影响外层；没接住就会穿到外层。
12. 未执行 / 执行成功但响应没回来 / 还在执行中。把后两种当失败重试，就会重复扣费、重复写入。
13. no jitter：`min(cap, base × 2^attempt)`；full jitter：`random(0, min(cap, base × 2^attempt))`。没有抖动时，同时失败的一批客户端会在同一时刻一起重试，把刚要恢复的服务再打倒。
14. 可重试：连接错误、429、5xx、natural 工具的超时。不可重试：校验失败、权限拒绝、预算耗尽、`none` 工具的未知结果。模型调用超时可能已被服务端处理并计费，重试就是再付一次，所以要记一笔并限制次数。
15. 由稳定标识派生：`run_id + tool_call_id`，重试 / 恢复复用同一个键。Re-plan 或重新调模型会生成新的 `tool_call_id`，它和原来的操作没有关系；需要跨调用去重的工具，要让模型显式传业务幂等键。
16. 三类只要 ledger 已是 `completed`，一律回放结果、不执行。natural：超时 / 异常直接重试，恢复时遇到 `intent` / `unknown` 直接重做。by_key：带同一个键重试，由工具或外部服务去重。none：不重试，停下来问人（或先用 `check` 探测）。
17. 解决了「不知道上次有没有开始做」：有 `intent` 行就说明上次走到了执行前。没解决「`intent` 写完到副作用发生之间被杀」——这段窗口本地无法区分，只能靠幂等分类兜底。
18. 不能。取消只是让等待结果的协程收到 `CancelledError`，线程照跑到结束。所以超时后立刻重试可能出现两个线程同时写同一个文件；需要能被真正停掉的用子进程。
19. `CancelledError` 继承自 `BaseException`。捕获到以后做完清理必须重新 `raise`，否则超时和取消都会失效；清理里不要 `await` 可能再次挂起的操作。
20. `gather`：一个失败立即把异常抛给等待者，其余继续跑；`TaskGroup`：一个失败就取消其余，最后抛 `ExceptionGroup`。「一个失败全部作废」用 TaskGroup；「互不影响、各自收结果」用 `gather(return_exceptions=True)`。
21. pause 在下一个安全点优雅停下，在途工具跑完，之后可 resume；cancel 立即请求取消，在途副作用标 `unknown`，到终态 CANCELLED。安全点 = Step 边界，或副作用工具执行之前。
22. token 增量是模型输出的传输形态；拼装后得到结构化的 assistant 消息（content + tool_calls），这才是进消息历史与 Checkpoint 的东西；事件流是 Runtime 对外的时间线，token 增量只是其中一类事件。`llm_delta` 量大、可由最终的 `llm_call` 完整还原，落盘只会撑爆 Trace。
23. 中断点所在的执行单元会被从头重跑。所以不要把「产生副作用」和「可能被打断的等待」放在同一个 Step 里；或者保证那个 Step 的副作用可幂等。
24. 上一条命没来得及告别（被强杀 / 崩溃）。标记为 INTERRUPTED，按恢复决策表处理在途副作用，然后 `resume()`。
25. 相乘。SDK 默认 `max_retries=2`，你的 `RetryPolicy(max_attempts=3)` 再叠上去，最坏是 3 × 3 = 9 次请求。所以客户端设 `max_retries=0`，重试只由 Runtime 统一管。

---

## 9. 常见坑

1. **Checkpoint 写在 `finally` 里**：强杀不执行 `finally`。必须在 Step 边界主动写。
2. **指望调换「Checkpoint」和「副作用」的顺序消灭窗口**：先写 Checkpoint 再执行，崩溃在中间会重做；先执行再写，崩溃在中间会「做了但不知道」。两种都有窗口，靠写前日志 + 幂等分类兜底。
3. **用 `pickle` 存快照**：改一个类定义，旧 Checkpoint 就解不开了。用 JSON / dataclass + `schema_version`。
4. **非原子写 JSON**（直接 `open(path, "w")`）：半截文件。临时文件 + `fsync` + `os.replace`。
5. **多个连接并发写 SQLite**：`database is locked`。单连接 + `asyncio.Lock` 串行化。
6. **`asyncio.to_thread` 的线程取消不了**：超时后线程还在跑，重试就是两个线程一起写。要能停掉的用子进程。
7. **捕获 `CancelledError` 后不重抛**：超时和取消全部失效。清理完必须 `raise`。
8. **`finally` 里 `await`**：被取消时清理本身也会被取消，没做完就退出了。
9. **`gather` 一个失败其余还在跑**：想「一个失败全部作废」要用 `TaskGroup`。
10. **并发工具结果按完成顺序回填**：与 `tool_calls` 顺序不一致，甚至只回填一部分 → API 400。全部完成后按发起顺序一次追加。
11. **流式 `tool_calls` 不按 `index` 拼接**：`arguments` 分片错位。按 `index` 累加，流结束后再解析。
12. **流式中途被杀，半截 assistant 消息进了历史**：恢复后消息非法。只在 Step 完成后提交消息。
13. **恢复时重新调模型而不是读 Checkpoint**：`tool_call_id` 全变了，ledger 里的记录对不上，幂等失效。
14. **SDK 自带重试与 Runtime 重试叠加**：默认 `max_retries=2`，和你的策略相乘。客户端设 `max_retries=0`。
15. **对所有异常一律重试、无退避无抖动**：重试风暴，还重复扣费。
16. **把超时当失败直接重试副作用工具**：重复写入 / 重复扣费。先分类，`none` 类停下问人。
17. **幂等键每次重新生成**：重试时键不同，去重等于没做。键必须由稳定标识派生。
18. **`pause` 当成立即生效**：工具跑一半被「暂停」，状态不一致。pause 只在安全点生效；要立即停用 cancel。
19. **事件队列无界**：消费者一慢内存就涨。用 `maxsize` 做背压。
20. **Windows**：`loop.add_signal_handler` 不可用，Ctrl+C 走 `KeyboardInterrupt`；目标文件被别的句柄占着时 `os.replace` 可能 `PermissionError`，读完立刻关文件。

---

## 10. 时间不够时的取舍顺序

1. **不能砍**：Day 1 数据模型、Day 3 Checkpoint、Day 4 写前日志与幂等、Day 6 的强杀恢复演示、F3 对照实验——这些是验收 A / B / C 的本体。
2. **可简化**：Checkpoint 只做 SQLite（不做 JSON）；只跑 ReAct 模式（Plan-and-Execute 接入选做）；pause 只在 Step 边界生效；流式只推 `tool_result` / `run_state_changed`，不推 token 增量；实验只做 F1 / F3 / F8。
3. **可延后**：`check` 探测函数、多订阅者事件总线、从 Checkpoint fork 新 Run、F2 / F4 / F5 / F7、对照阅读。
4. **绝不**：用框架代写 Checkpoint / 恢复；强杀演示用「正常退出」糊弄；对所有错误无脑重试；并发工具结果不按发起顺序回填；不留 Trace。

---

## 11. 与后续周的衔接

| 后续周 | 本周产出的复用点 |
| --- | --- |
| 第 3 周 Context Engineering | 快照里的 `messages` 换成 Context Builder 的产物；新增「压缩后的摘要 + 归档引用」字段；`ctx_version` 用来校验压缩前后的一致性 |
| 第 4 周 Harness Engineering | Pipeline 的权限阶段接人工审批（`ask` → PAUSED → 审批开启新 Turn）；执行前 Hook 做路径白名单与沙箱边界；`python_exec` 换成真沙箱 |
| 第 5 周 MCP 与 A2A | 工具搬到 MCP Server 后，工具级超时 / 重试 / 幂等键原样复用；远程 Server 上的 `none` 类工具更需要写前日志 |
| 第 6 周 Multi-Agent | Scheduler 的 `next_batch()` 从「并发工具」扩成「并发子 Agent」；每个子 Agent 一个 Run，事件流汇聚 |
| 第 8 周 Agent Training | §4.7 的 Event 清单即轨迹 Schema；Checkpoint 的 `steps` + `usage` 就是每步的动作与 Token 标签 |
| 第 9 周 Agent Evaluation | `stream(replay=True)` 就是 Trace 回放；`tasks/` + `check()` 继续当回归集；`unknown_outcome` / `run_timeout` 是新的失败类别 |
| 第 10 周 Agent Infra | `RUN_TRANSITIONS` + Checkpoint + ledger 升级为多 Worker：加租约与心跳，`INTERRUPTED` 的判定从「启动时扫描」变成「租约过期」；EventBus 换成消息队列 |
| 第 11 周 Production Agent | 三层超时与 `RetryPolicy` 进 Model / Tool Gateway；事件流接 OpenTelemetry；`usage` 字段直接出成本报表 |

---

## 12. 参考资料汇总

**必读**

- OpenAI Agents SDK – Running agents — https://openai.github.io/openai-agents-python/running_agents/
- OpenAI Agents SDK – Sessions — https://openai.github.io/openai-agents-python/sessions/
- OpenAI Agents SDK – Lifecycle — https://openai.github.io/openai-agents-python/ref/lifecycle/
- OpenAI Agents SDK – Streaming — https://openai.github.io/openai-agents-python/streaming/
- Claude Agent SDK – Hooks — https://code.claude.com/docs/en/agent-sdk/hooks
- 12-Factor Agents — https://github.com/humanlayer/12-factor-agents
- LangGraph – Checkpointers — https://docs.langchain.com/oss/python/langgraph/checkpointers
- SQLite – Write-Ahead Logging — https://www.sqlite.org/wal.html
- AWS Builders' Library – Making retries safe with idempotent APIs — https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/
- AWS Builders' Library – Timeouts, retries, and backoff with jitter — https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/
- AWS Architecture Blog – Exponential Backoff And Jitter — https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/
- Python – asyncio Tasks — https://docs.python.org/3/library/asyncio-task.html ｜ asyncio Queues — https://docs.python.org/3/library/asyncio-queue.html ｜ sqlite3 — https://docs.python.org/3/library/sqlite3.html
- Nathaniel J. Smith – Timeouts and cancellation for humans — https://vorpus.org/blog/timeouts-and-cancellation-for-humans/

**选读（按日）**

- Claude Agent SDK – Sessions — https://code.claude.com/docs/en/agent-sdk/sessions
- Anthropic – Writing Tools for Agents（第 1 周读过，复习）— https://www.anthropic.com/engineering/writing-tools-for-agents
- Anthropic – Effective harnesses for long-running agents — https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents
- Kiran Prakash – Long-horizon agents and durable execution — https://martinfowler.com/articles/durable-execution-agents.html
- SQLite – Atomic Commit — https://www.sqlite.org/atomiccommit.html
- Stripe – Idempotent requests — https://docs.stripe.com/api/idempotent_requests
- OpenAI Agents SDK – Human-in-the-loop（Day 7 对照）— https://openai.github.io/openai-agents-python/human_in_the_loop/
- LangGraph – Persistence 总览（checkpointer 与 store 的分工）— https://docs.langchain.com/oss/python/langgraph/persistence

**链接说明**（2026-12 核对）：Anthropic 工程博客的部分文章已迁到 `claude.com/blog`，旧地址会 308 跳转；LangGraph 文档已迁到 `docs.langchain.com`，旧域名 `langchain-ai.github.io` 对抓取工具只返回跳转页；Claude Agent SDK 文档在 `code.claude.com/docs`。12-Factor Agents 的编号以仓库当前 README 为准（Factor 02 是 Own your prompts，Factor 08 才是 Own your control flow）。martinfowler.com 在个别网络下会连接超时，打不开就按标题搜。

