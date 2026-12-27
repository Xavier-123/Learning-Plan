# 第 1 周 · Agent Loop 与任务规划 ｜ 自学课程清单

> 上游路线：[PLAN-Agent学习路线.md](../../PLAN-Agent学习路线.md) · 第一阶段「Agent 核心机制」第 1 周
>
> **一句话目标**：不借助任何 Agent 框架，从零写出 ReAct 与 Plan-and-Execute 两种模式的 Agent：用 FSM 管住状态转移、用 DAG 管住子任务依赖，并留下可完整回放的 Trace。
> **时间预算**：约 12h ＝ 工作日 5 × 1～1.5h（原理阅读 + 小练习，把零件造好）＋ 周末 2 × 2.5～3h（集中编码 + 对比实验）＋ 40min 复盘
> **铁律**：先裸写、后看框架。本周只允许依赖「模型 SDK（`openai` 或等价）＋ `jsonschema` ＋ `pytest`」，不引入 LangGraph / OpenAI Agents SDK / CrewAI 等任何 Agent 框架；框架只出现在周日最后的「对照阅读」（选做）里。

---

## 0. 环境准备（周日前完成，≤ 30 分钟）

- [ ] Python 3.11+，建虚拟环境（`uv venv` 或 `python -m venv .venv`）
- [ ] 依赖：`openai`（任何 OpenAI 兼容接口都能用这个 SDK）、`jsonschema`、`pytest`、`python-dotenv`
- [ ] 选一个**支持 Tool Calling 的对话模型**，API Key 放 `.env`，`.gitignore` 里排除 `.env` / `workspace/` / `traces/*.messages.json`
  - 智谱 GLM：OpenAI 兼容接口，`base_url="https://open.bigmodel.cn/api/paas/v4"`，模型名以平台当前模型列表为准（文档：https://docs.bigmodel.cn/cn/guide/develop/openai/introduction ）
  - 其他 OpenAI 兼容服务或本地 Ollama 同理；**模型名必须写进 Trace**，后面做对比时不能换模型
- [ ] Windows 提醒：文件读写一律 `encoding="utf-8"`；终端中文乱码时设 `PYTHONUTF8=1`
- [ ] 建好周目录：

```
PLAN/w1-agent-loop-planning/
├── README.md      ← 本清单
├── notes.md       ← 每周固定动作里的笔记（见 §7）
├── code/          ← agent/ 包 + tests/
├── traces/        ← Trace 留档（成功 1 条 + 失败 1 条）
└── workspace/     ← 工具读写的唯一沙箱目录（file_read / file_write 只允许访问这里）
```

---

## 1. 本周结束时要能做到（验收）

| # | 验收项 | 证据 |
| --- | --- | --- |
| A | 不借助框架，**合上笔记**现场写出最小 Agent Loop 主干代码，并讲清每一步消息列表发生了什么变化 | 现场默写 ≤ 15 分钟，能跑 |
| B | 能解释 ReAct 与 Plan-and-Execute 在什么任务上谁更占优，以及 Re-plan 应该在什么条件下触发 | 用自己 §5 实验的数据回答，不是背结论 |
| C | 演示一个包含**工具报错 + 重新规划**的任务：全程状态转移合法、Trace 能完整回放 | `traces/` 下 1 条失败后重规划成功的 Trace + `replay` 输出 |

自评等级沿用总路线的 ①～④（见 §7）。

---

## 2. 一周日程总览

| Day | 主题 | 时长 | 当日产出 | 对应总路线「实践」 |
| --- | --- | --- | --- | --- |
| 1（周一） | Agent Loop 的本质与消息协议 | 1～1.25h | 手工走通一次工具调用往返 + 两条故意做错的报错记录 | — |
| 2（周二） | ReAct 与最小 Agent Loop | 1.25h | `minimal_loop.py`（≤ 100 行，验收 A 的雏形） | ② 的前半 |
| 3（周三） | Tool Calling 工程化 | 1.25h | `ToolSpec / ToolResult / Registry` + 5 个本地工具 + 单测 | ①⑤ |
| 4（周四） | Plan-and-Execute 与 Reflection、Planning/Execution 解耦 | 1.25h | 计划契约（`Step / Plan`）+ 4 个角色的提示词草稿 | ② 的后半 |
| 5（周五） | 控制流建模：FSM + 任务依赖 DAG | 1.25h | 状态转移表 + FSM/DAG 的 pytest 测试（先测后写） | ③④ |
| 6（周六） | 集中编码 Ⅰ：FSM 驱动的 ReAct Agent + Trace | 2.5～3h | `agent/` 包骨架，ReAct 端到端跑通，`replay` 可回放 | ①③⑤ |
| 7（周日） | 集中编码 Ⅱ：Plan-and-Execute + DAG + Re-plan + 对比实验 + 复盘 | 3h + 40min | P-E Agent、实验表格、`notes.md`、git tag `w1-agent-loop` | ②④ |

工作日的原则：**读 60～70%，写 30～40%**。每天的小练习都是在给周末造零件，周末才能把时间花在集成与实验上。

---

## 3. 逐日清单

### Day 1（周一）· Agent Loop 的本质与消息协议　`1～1.25h`

**带着读的问题**：Agent 和「一次普通的 LLM 调用」差在哪？模型是怎么"伸手"去用工具的？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| Anthropic, [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) | "What are agents?"、Workflows vs. Agents 对比、附录里关于工具定义与迭代的部分 | 25min | 「augmented LLM」图（检索 / 工具 / 记忆）；为什么作者建议"从最简单的方案开始"；Agent 的代价（成本、延迟、需要在可信任务上验证） |
| Lilian Weng, [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) | 只读 Agent System Overview 里的 **Planning** 小节（任务分解、自我批评 / 反思） | 20min | Planning 的三种手段：子目标分解、反思 / 自我批评、记忆；其余章节本周可跳过 |
| Simon Willison, [Agents are models using tools in a loop](https://simonwillison.net/2025/May/22/tools-in-a-loop) | 全文 | 3min | 一句话定义，本周所有内容都是在这句话上长出来的 |
| 你所用模型的 Tool Calling 文档（OpenAI 兼容接口见 [Function calling](https://platform.openai.com/docs/guides/function-calling)；智谱见上 §0 链接） | 只看请求 / 响应格式 | 10min | `tools` 定义结构、响应里的 `tool_calls`（`id` / `function.name` / `function.arguments`）、`role="tool"` 消息的 `tool_call_id` |

**动手练习「看见协议」（≤ 40min）**

- [ ] 用 SDK 发一次带 1 个工具定义（如 `calculator`）的请求，**打印原始响应 JSON**，亲手找到 `tool_calls[0].id / function.name / function.arguments`，确认 `arguments` 是**字符串**而不是对象
- [ ] 手工拼第二条请求：原 messages ＋ 这条 assistant 消息 ＋ 一条 `role="tool"` 并带 `tool_call_id` 的结果消息 → 拿到最终回答
- [ ] 故意做错两次，把报错原文记进 `notes.md`：(a) 不带 assistant 消息直接追加 tool 消息；(b) 把 `tool_call_id` 改成乱写的值
- [ ] 在 notes 里画出一轮往返后消息列表的样子（role 序列 + 关键字段）

**自测**

1. 不用「自主」「智能」这类词，一句话说清 Agent 是什么。
2. Workflow 和 Agent 的区别是什么？（提示：谁决定执行路径）
3. `arguments` 为什么是字符串？解析失败该怎么办？

---

### Day 2（周二）· ReAct 与最小 Agent Loop　`1.25h`

**带着读的问题**：为什么"边想边做"比"只想"或"只做"更好？它的额外开销在哪？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| ReAct（Yao et al., 2022, [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)） | Abstract → **Figure 1** → Introduction → 2.1 轨迹格式 → 实验结果表粗读 | 40min | Figure 1 四条轨迹对比（CoT / Act / ReAct / ReAct→CoT）；Thought–Action–Observation 交替；什么任务上 ReAct 赢、什么任务上不如纯推理；推理轨迹出错会怎样连带动作出错 |
| Chip Huyen, [Agents](https://huyenchip.com/2025/01/07/agents.html) | **Planning** 与 **Tools** 两节 | 25min | 任务分解、计划选择、反思；工具选择 / 工具创建 / 工具风险 |
| （选做）[12-Factor Agents](https://github.com/humanlayer/12-factor-agents) | Factor 1～3 | 15min | 「自然语言 → 工具调用」「自己掌控 prompt」「自己掌控控制流」——正是本周裸写的理由 |

**动手练习：`minimal_loop.py`（≤ 45min，≤ 100 行）**

- [ ] 1～2 个工具（`calculator` ＋ 一个假的 `search`），`while` 循环：调模型 → 有 `tool_calls` 就执行并回填 → 没有就结束
- [ ] 加 `max_steps`（如 10）并在触达时抛错，而不是静默退出
- [ ] 每轮打印 `[step k] roles = system, user, assistant, tool, ...`，肉眼看消息列表怎么长
- [ ] 跑一个"算一下 … 再查一下 …"的小任务，确认端到端成功

**自测**

1. 画出循环六步图（消息拼装 → 模型推理 → 解析 Tool Call → 执行工具 → 回填 Observation → 终止判断），指出你的代码里每一步对应哪几行。
2. 现代工具调用 API 里，ReAct 的 "Thought" 体现在哪？（提示：assistant 的 `content`、推理模型的原生 thinking，或干脆没有——很多模型静默推理后直接输出 `tool_calls`）
3. 你的循环有几个终止条件？少一个会怎样？

---

### Day 3（周三）· Tool Calling 工程化　`1.25h`

**带着读的问题**：工具描述怎么写模型才用得对？工具报错时，什么信息回给模型才能让它自己纠正？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| 你所用模型文档里的「最佳实践」部分（如 [Function calling](https://platform.openai.com/docs/guides/function-calling) 的 Best practices） | 全读 | 15min | 命名、描述、枚举闭合集合、严格模式、并行调用 |
| Anthropic, [Writing Tools for Agents](https://www.anthropic.com/engineering/writing-tools-for-agents) | 全读，跳过工具搜索 / MCP 部分 | 25min | 工具命名与描述；**给模型返回有意义的上下文**；错误信息要是"可操作的指引"；工具返回体的大小 |
| [jsonschema 文档](https://python-jsonschema.readthedocs.io/) | Quickstart | 10min | `Draft202012Validator`、`validate(instance, schema)`、`ValidationError.message` |

**动手练习：`tools.py`（≤ 45min）**

- [ ] 定义 `ToolSpec`（name / description / parameters(JSON Schema) / handler）与 `ToolResult`（见 §4.2）
- [ ] `Registry`：装饰器注册、`get(name)`、`schemas()`（转成 SDK 要的格式）、`execute(tool_call) -> ToolResult`
- [ ] `execute` 必须做到：**先校验参数** → 执行 → 异常一律捕获转成 `ok=False` 的结果（绝不把异常抛回循环）→ 输出截断到上限并带 `…[truncated]` 标记
- [ ] 实现本周 5 个工具（见 §4.7），`python_exec` 用 `subprocess.run([sys.executable, "-c", code], timeout=5, capture_output=True)`，不传 `shell=True`
- [ ] 单测：错误参数 → `ok=False` 且 `error` 包含出错字段路径；未知工具名 → 不抛异常
- [ ] 跑一次"模型传错参数 → 收到校验错误 → 下一轮自己改对"的真实往返，记进 notes

**自测**

1. 工具描述写得含糊会发生什么？一条好的工具描述应该包含哪几样信息？
2. 为什么工具错误要转成 Observation 回给模型，而不是直接抛异常终止循环？
3. 一条"可操作"的错误消息长什么样？（例：`arguments['path']: file not found 'data/x.txt'; existing files: [a.txt, b.txt]`）

---

### Day 4（周四）· Plan-and-Execute 与 Reflection：Planning / Execution 解耦　`1.25h`

**带着读的问题**：把"规划"和"执行"拆开，省了什么、又新增了什么风险？反思和重新规划有什么区别？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| Plan-and-Solve（Wang et al., 2023, [arXiv:2305.04091](https://arxiv.org/abs/2305.04091)） | Abstract + 方法 | 15min | Zero-shot CoT 为什么会"漏步"；「先制定计划，再逐步执行」的提示如何缓解 |
| AdaPlanner（Sun et al., 2023, [arXiv:2305.16653](https://arxiv.org/abs/2305.16653)） | Abstract + 框架图 | 15min | 执行反馈如何反过来增 / 删 / 改计划步骤；闭环 vs 开环 |
| ReWOO（Xu et al., 2023, [arXiv:2305.18323](https://arxiv.org/abs/2305.18323)） | Abstract + 方法概览 | 15min | Planner / Worker / Solver 三段拆分；为什么把推理与观察解耦能省 Token |
| Reflexion（Shinn et al., 2023, [arXiv:2303.11366](https://arxiv.org/abs/2303.11366)） | Abstract + Figure 1 | 15min | 「语言化的自我反思」如何作为记忆带进下一轮尝试；它不改模型权重 |
| （选做）Self-Refine（[arXiv:2303.17651](https://arxiv.org/abs/2303.17651)）、LLM-Modulo（[arXiv:2402.01817](https://arxiv.org/abs/2402.01817)） | Abstract | 10min | 自我反馈迭代精炼；LLM 不擅长独立规划时，为什么要外挂校验器 |

**设计练习（纸面 / notes，≤ 30min）**

- [ ] 写下**计划契约**的数据结构：`Step`（id / description / depends_on / status / result / attempts）与 `Plan`（goal / steps / revision），见 §4.5
- [ ] 分别起草 4 个角色的提示词（各 5～10 行）：Planner（目标 → 计划 JSON）、Executor（单步 → 可用工具 → 结果）、Replanner（旧计划 + 失败原因 → 新计划）、Reflector（目标 + 结果 → 判定）
- [ ] 回答：Executor 执行某一步时**需要看到哪些信息**、**不需要**看到哪些？

**自测**

1. Planner 和 Executor 之间的"契约"是什么？为什么必须结构化？
2. Plan-and-Execute 相比 ReAct 省在哪、贵在哪？
3. Reflection 与 Re-plan 的区别是什么？前者的输出如何触发后者？

---

### Day 5（周五）· 控制流建模：FSM + 任务依赖 DAG　`1.25h`

**带着读的问题**：为什么要把"状态"显式建模，而不是散落成一堆 if/else？一个子任务失败了，下游该怎么办？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| StateFlow（Wu et al., 2024, [arXiv:2403.11322](https://arxiv.org/abs/2403.11322)） | Abstract + 方法部分（状态、转移、检查函数） | 20min | 把任务求解建模成状态机；每个状态有预定义动作与转移，LLM 在状态图里导航；转移前有检查 |
| Kahn 拓扑排序复习（任意教材，或 Wikipedia *Topological sorting*） | Kahn 算法 | 10min | 入度表、队列、剩余节点 ≠ 0 即有环 |

**设计练习（≤ 55min，先写测试再写实现）**

- [ ] 画状态图并**逐条过一遍** §4.4 的转移表：每条边"什么事件触发、守卫条件是什么"
- [ ] 写 `tests/test_fsm.py`：合法路径走通；每一条非法转移都抛 `IllegalTransition`（如 `INIT → DONE`、`EXECUTING → DONE`、`DONE → EXECUTING`）
- [ ] 写 `tests/test_dag.py`：就绪集判定；含环计划被拒绝；某步失败后其所有下游被标为 `blocked`
- [ ] 用最简实现让测试变绿（周六直接复用）

**自测**

1. 为什么 `EXECUTING → PLANNING` 必须允许，而 `EXECUTING → DONE` 必须禁止？
2. 拓扑序不唯一时，执行顺序怎么定？
3. "停滞（stalled）"怎么定义？为什么它是 Re-plan 的触发信号？

---

### Day 6（周六）· 集中编码 Ⅰ：FSM 驱动的 ReAct Agent + Trace　`2.5～3h`

- [ ] **骨架（15min）**：按 §4.1 建目录；`code/agent/{types,llm,tools,fsm,dag,trace,react}.py`、`code/agent/run.py`、`code/tests/`
- [ ] **types（20min）**：`Message / ToolCall / ToolResult`，含 `to_sdk()`（转 SDK 字典）与 `ToolResult.to_message()`。原则：**循环里只操作自己的类型，SDK 字典只在 `llm.py` 边缘出现**
- [ ] **llm（25min）**：`LLMClient.chat(messages, tools) -> Message`，返回 `usage`（prompt / completion tokens）、延迟、`finish_reason`；`arguments` 解析失败要容错（记 `parse_error`，作为 Observation 回喂）
- [ ] **trace（25min）**：`TraceRecorder` 写 JSONL，事件格式见 §4.8；每个事件带 `run_id / task_id / seq / ts / type / payload`；结束时把完整消息列表另存为 `traces/<run_id>.messages.json`
- [ ] **react（45min）**：把 Day 2 的循环搬到 FSM 上（`INIT → EXECUTING → REFLECTING → DONE/FAILED`），每次状态转移写进 Trace；预算：`max_steps`、`max_llm_calls`
- [ ] **replay（20min）**：`python -m agent.replay traces/<run_id>.jsonl` 打印人类可读的时间线（状态、LLM 调用、工具调用与结果、Token）
- [ ] **跑通 2～3 个任务**（用 §5.1 的 T1～T3），人工读一遍 Trace，确认每条 `tool_result` 都能配对到前一条 `llm_call` 里的 `tool_calls`
- [ ] **测试**：`pytest` 全绿；FSM 非法转移会抛错并被 Trace 记录

> 卡住了：先让 ReAct 在 FSM 上跑通，再去想 Plan-and-Execute；每写完一个模块就跑一次测试，不要攒到最后。

---

### Day 7（周日）· 集中编码 Ⅱ：Plan-and-Execute + DAG + Re-plan + 对比实验 + 复盘　`3h + 40min`

- [ ] **plan_exec（60～75min）**：
  - [ ] Planner：目标 → 计划 JSON（结构化输出：`response_format` 若不支持，就用「把 `submit_plan` 定义成工具并强制 `tool_choice`」的办法）；输出必须过 `validate_plan`（非空、依赖存在、无环）才能离开 `PLANNING`
  - [ ] Executor：按 `ready_steps` 取步（本周串行，按计划顺序），**只给**目标 + 本步 + 依赖步的结果 + 工具（不是整段历史）；每步内部复用 ReAct 小循环，设 `max_inner_steps`
  - [ ] 步内重试：失败把错误回喂，`max_step_retries=2`
  - [ ] Re-plan：按 §4.6 决策表至少实现 3 种触发（步失败耗尽重试 / DAG 停滞 / 前提错误），`max_replans=2`，每次进 `PLANNING` 计数 +1 并写 `replan` 事件
  - [ ] Reflector：`REFLECTING` 状态下一次反思调用，输出 `{verdict: pass | fix | replan | give_up, issues, suggested_fix}`，`max_reflect_rounds=1`
- [ ] **对比实验（45min）**：按 §5 跑任务矩阵，自动汇总成表
- [ ] **Trace 留档**：1 条成功 + 1 条「工具报错 → 重规划 → 成功」（T5 最合适），确认 `replay` 能完整回放
- [ ] **复盘（40min）**：写 `notes.md`、跑测试、`git commit` 并打 tag `w1-agent-loop`、按 §7 自评
- [ ] （选做，20min）**对照阅读**：[LangGraph Plan-and-Execute 教程](https://langchain-ai.github.io/langgraph/tutorials/plan-and-execute/plan-and-execute/)，对照自己的 Planner / Replanner 设计找差异，不必运行

---

## 4. 项目规格（周末集成的目标形态）

> 这里给的是**接口骨架与约束**，不是实现。实现是你的作业。

### 4.1 模块划分

```
code/
├── agent/
│   ├── types.py       # Message, ToolCall, ToolResult, Step, Plan
│   ├── llm.py         # LLMClient：SDK 适配 + usage / latency / 容错解析
│   ├── tools.py       # ToolSpec, Registry, 5 个工具
│   ├── fsm.py         # State, ALLOWED, FSM
│   ├── dag.py         # validate_plan, topological_order, ready_steps, mark_failed, is_stalled
│   ├── trace.py       # TraceRecorder（JSONL）
│   ├── react.py       # ReActAgent
│   ├── plan_exec.py   # PlanExecuteAgent（planner / executor / replanner / reflector）
│   ├── replay.py      # 读 JSONL 打印时间线
│   └── run.py         # CLI：python -m agent.run --mode react|plan --task T4 --run-id r_T4_react_1
├── tasks/             # 任务集 + 判定函数 + 初始文件
├── tests/
└── traces/
```

### 4.2 核心数据类型（`types.py`）

```python
@dataclass
class ToolSpec:
    name: str
    description: str              # 做什么、什么时候用、返回什么
    parameters: dict              # JSON Schema
    handler: Callable[[dict], Any]

@dataclass
class ToolCall:
    id: str            # 模型生成的调用 ID，回填结果时原样带回
    name: str
    arguments: dict    # 已解析；解析失败时为 {} 并带 parse_error

@dataclass
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] | None = None   # 仅 assistant
    tool_call_id: str | None = None            # 仅 tool
    name: str | None = None                    # 仅 tool

@dataclass
class ToolResult:
    tool_call_id: str
    name: str
    ok: bool
    output: str              # 已序列化、已截断
    error: str | None
    duration_ms: int
    def to_message(self) -> Message: ...
```

### 4.3 Agent Loop 主干（伪代码）

```python
def run(task: str, max_steps: int = 12) -> RunResult:
    fsm = FSM(State.INIT)
    fsm.transition(State.EXECUTING, reason="start/react")      # ReAct 模式跳过 PLANNING
    messages = [system_prompt(), user(task)]
    for step in range(max_steps):
        asst = llm.chat(messages, tools=registry.schemas())     # ① 消息拼装 → ② 模型推理
        messages.append(asst)                                   # 带 tool_calls 的 assistant 消息必须先进历史
        trace.log("llm_call", ...)
        if not asst.tool_calls:                                 # ⑥ 终止判断：模型给出最终回答
            break
        for tc in asst.tool_calls:                              # ③ 解析 Tool Call
            res = registry.execute(tc)                          # ④ 执行：校验 → 执行 → 捕获异常 → 截断
            messages.append(res.to_message())                   # ⑤ 回填 Observation
            trace.log("tool_result", ...)
    else:
        raise BudgetExceeded("max_steps reached")               # 另一个终止条件：预算
    fsm.transition(State.REFLECTING, reason="final_answer")
    ...
```

提示词要点（System，自己写）：角色与目标；可用工具及**何时**用哪个；工具报错先读错误信息再决定重试还是换方法；不要编造工具结果；什么算完成。

### 4.4 FSM：状态与转移表

```python
class State(StrEnum):
    INIT = "init"
    PLANNING = "planning"
    EXECUTING = "executing"
    REFLECTING = "reflecting"
    DONE = "done"
    FAILED = "failed"

ALLOWED: dict[State, frozenset[State]] = {
    State.INIT:       frozenset({State.PLANNING, State.EXECUTING}),
    State.PLANNING:   frozenset({State.EXECUTING, State.FAILED}),
    State.EXECUTING:  frozenset({State.REFLECTING, State.PLANNING, State.FAILED}),
    State.REFLECTING: frozenset({State.DONE, State.EXECUTING, State.PLANNING, State.FAILED}),
    State.DONE:       frozenset(),
    State.FAILED:     frozenset(),
}
```

| # | 从 | 触发事件 | 守卫条件 | 到 |
| --- | --- | --- | --- | --- |
| 1 | INIT | start | `mode = react` | EXECUTING |
| 2 | INIT | start | `mode = plan` | PLANNING |
| 3 | PLANNING | Planner 返回通过校验的计划 | 非空、依赖存在、无环 | EXECUTING |
| 4 | PLANNING | Planner 连续 N 次产出非法计划 | — | FAILED（`plan_invalid`） |
| 5 | EXECUTING | 全部步骤 done（ReAct：模型不再调用工具） | — | REFLECTING |
| 6 | EXECUTING | 某步重试耗尽 / DAG 停滞 / Executor 报告前提错误 | `replan_count < max_replans` | PLANNING（Re-plan） |
| 7 | EXECUTING | 同上 | `replan_count ≥ max_replans` | FAILED |
| 8 | EXECUTING | 触达 `max_steps` / `max_llm_calls` / 不可恢复异常 | — | FAILED（`budget` / `fatal`） |
| 9 | REFLECTING | 反思 verdict = pass | — | DONE |
| 10 | REFLECTING | verdict = fix（可局部修复） | `reflect_count < max_reflect_rounds` | EXECUTING |
| 11 | REFLECTING | verdict = replan（方向错了） | `replan_count < max_replans` | PLANNING |
| 12 | REFLECTING | verdict = replan / give_up 且预算耗尽 | — | FAILED（`unmet`） |

实现要求：`FSM.transition(to, reason)` 查表，非法即抛 `IllegalTransition`；每次转移写 `state_changed` 事件。`DONE` / `FAILED` 是终态。

### 4.5 DAG：计划契约、就绪判定与失败传播

```json
{
  "goal": "读三个文件里的数字，分别求和，把最大的和写入 max.txt",
  "steps": [
    {"id": "s1", "description": "读取 data/a.txt、data/b.txt、data/c.txt 中的数字", "depends_on": []},
    {"id": "s2", "description": "分别计算三个文件中数字之和", "depends_on": ["s1"]},
    {"id": "s3", "description": "取三个和的最大值，写入 max.txt", "depends_on": ["s2"]}
  ]
}
```

- `StepStatus`：`pending | running | done | failed | blocked | skipped`。**不要存 `ready`**——就绪是推导出来的（`pending` 且所有依赖 `done`），存了就会和真实状态不一致
- `validate_plan(plan) -> list[str]`：空描述、依赖指向不存在的步骤、**有环**（Kahn 排序后仍有剩余节点）→ 返回错误列表，不让计划离开 `PLANNING`
- `ready_steps(plan) -> list[Step]`：就绪集合，按计划原顺序返回
- `mark_failed(plan, step_id)`：该步 `failed`，其所有（传递闭包）下游标 `blocked`
- `is_stalled(plan) -> bool`：无就绪、无运行中、且仍有未完成步骤 → 停滞，是 Re-plan 的信号

### 4.6 重试 vs Re-plan 决策表

原则：**先便宜后昂贵，每层都有上限**。重试是"同一步再来一次"，Re-plan 是"计划本身改了"。

| 情况 | 例子 | 处理 |
| --- | --- | --- |
| 瞬时错误 | 模拟搜索超时、限流 | 同参数重试 ≤ 2 次（本周可无退避，第 2 周补） |
| 参数错误 | 数字参数传了字符串、文件不存在 | 校验错误作为 Observation 回喂，让模型自己重发（步内重试 ≤ 2 次） |
| 步骤逻辑失败 | 结果为空、断言不满足 | 重试 1 次仍失败 → 进入反思或 Re-plan |
| 前提错误 | 计划依赖的文件根本不存在、搜索确认无相关资料 | 直接 Re-plan（带上失败原因与已知事实） |
| 计划结构问题 | 有环、依赖不存在的步骤 | 留在 `PLANNING`，把校验错误回喂 Planner |
| 资源耗尽 | 步数 / Token 预算、Re-plan 次数用尽 | FAILED，保留 Trace |
| 结果质量缺陷 | 漏了一步、答案不符要求 | 可局部修复 → 回 EXECUTING；方向错 → Re-plan |

### 4.7 工具清单与行为约定

| 工具 | 参数 | 行为约定 / 错误情形 |
| --- | --- | --- |
| `calculator` | `expression: string` | 四则 / 幂 / 开方；非法表达式、除零 → `ok=False`，不抛异常 |
| `file_read` | `path`, `offset?`, `limit?` | 只允许 `workspace/` 内（解析路径后检查前缀）；不存在 / 越界 → error；长文件分页 |
| `file_write` | `path`, `content`, `mode: create\|overwrite\|append` | 同上路径约束；`create` 时文件已存在 → error |
| `python_exec` | `code` | `subprocess` + `timeout=5`；stdout 截断；**不是沙箱**，在 notes 里写明原因（第 4 周正式处理） |
| `mock_search` | `query`, `top_k?` | 本地小语料关键词匹配；无结果返回空列表（不是报错）；可配置"对指定 query 的前 N 次调用返回超时"，用来演练重试 |

### 4.8 Trace 事件格式（JSONL，一行一个事件）

```json
{"run_id":"r_T4_plan_1","task_id":"T4","seq":7,"ts":"2026-12-27T10:00:00.123+08:00","type":"tool_result",
 "payload":{"tool_call_id":"call_9","name":"file_read","ok":true,"output_preview":"12 7 30","duration_ms":3}}
```

| 事件 | payload 关键字段 |
| --- | --- |
| `run_started` | `mode, task, model, prompt_version, tool_versions, budget` |
| `state_changed` | `from, to, reason` |
| `llm_call` | `step_idx, phase ∈ {react, planner, executor, replanner, reflector}, prompt_tokens, completion_tokens, latency_ms, finish_reason, tool_calls[], content_preview` |
| `tool_result` | `tool_call_id, name, arguments, ok, output_preview, error, duration_ms` |
| `plan_created` | `revision, plan` |
| `step_status` | `step_id, status, attempts, result_preview` |
| `replan` | `reason, from_revision, to_revision` |
| `reflect` | `round, verdict, issues, suggested_fix` |
| `run_finished` | `status, total_llm_calls, total_tool_calls, prompt_tokens, completion_tokens, wall_ms` |

`seq` 单调递增；`ts` 用带毫秒的 ISO 8601。第 8 周的轨迹 Schema 和第 9 周的评测平台会直接复用这套字段，所以 `task_id` / `model` / `prompt_version` / `phase` 现在就要有。

---

## 5. 对比实验：ReAct vs Plan-and-Execute

### 5.1 任务集（`tasks/`，每个任务 = 提示词 + 初始文件 + 判定函数 `check(ws) -> bool`）

| ID | 任务 | 考察点 | 期望结果 |
| --- | --- | --- | --- |
| T1 | 计算 `(123 × 45 + 675) / 9` 并写入 `result.txt` | 最简单基线；两种模式都应成功 | `result.txt` 含 `690` |
| T2 | 统计 1～100 的质数个数，把个数的平方写入 `primes.txt` | 两三步依赖 | `primes.txt` 含 `625` |
| T3 | 搜索《Attention Is All You Need》与《Language Models are Few-Shot Learners》的资料，把发表年份之差写入 `year_gap.txt` | 先获取信息再计算（语料年份 2017 / 2020） | `year_gap.txt` 含 `3` |
| T4 | 读 `data/a.txt`（`12 7 30`）、`b.txt`（`5 5 5`）、`c.txt`（`100 1`）里的数字，分别求和，取最大值写入 `max.txt` | 天然 DAG | `max.txt` 含 `101` |
| T5 | 读取 `report.txt`（`10 20 30 40`）中所有数字求和，除以 `count.json` 里的数字，结果写入 `avg.txt`——**`count.json` 故意不存在** | 前提错误 → 必须 Re-plan 才能成功 | `avg.txt` 含 `25` |
| T6 | 搜索某资料并写入摘要——`mock_search` 对该 query 前 2 次返回超时 | 瞬时错误 → 应重试而非 Re-plan | 文件存在且 `replan` 事件数 = 0 |
| T7（选做） | 生成前 15 个斐波那契数写入 `fib.txt`，读回，计算偶数之和，追加到文件末尾 | 6～8 步长链 | `fib.txt` 末行含 `188`（偶数 2 + 8 + 34 + 144；从 0 或从 1 起算结果相同） |

### 5.2 运行矩阵与控制变量

- 最小矩阵：6 任务 × 3 次 × 2 模式 ＝ 36 次运行；预算紧 → 4 任务 × 2 次
- 选做第三臂：ReAct ＋ Reflection（开关打开）
- 固定：同一模型、`temperature=0`（或平台允许的最低值）、同一套工具与工具描述、同一基础 System Prompt、同样的 `max_llm_calls=20`
- 每次运行前**重置 `workspace/`**（复制 `tasks/<id>/initial/`），否则上一次的产物会污染下一次
- 先跑 1 次确认统计脚本正确，再批量跑

### 5.3 记录指标（全部从 Trace 自动汇总，不要手填）

| Task | Mode | Run | Success | LLM calls | Tool calls | Retries | Replans | Prompt tok | Completion tok | Wall(s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T4 | plan | 1 | ✓ | | | | | | | |

再按模式求均值、按 `phase` 拆 Token（P-E 的 Token 到底花在 planner / executor / replanner / reflector 哪一段）。

### 5.4 要用数据回答的问题（写进 `notes.md`）

1. ReAct 与 P-E 各自在哪些任务上占优？用步数、Token、成功率说明。
2. 简单任务（T1）上 P-E 多付出的开销是多少？
3. Re-plan 触发了几次、每次的原因是什么？把 Re-plan 关掉跑 T5 会怎样？
4. （选做）Reflection 带来的成功率变化值不值它多花的 Token？

---

## 6. Trace 留档与回放

- [ ] `traces/` 下保留：1 条成功（任意模式）+ 1 条**工具报错 → 重规划 → 成功**（T5 最合适），各含 `.jsonl` 与 `.messages.json`
- [ ] `python -m agent.replay traces/<run_id>.jsonl` 能打印完整时间线；回放时能看到每一次 `state_changed`，且没有非法转移
- [ ] 失败案例（预算耗尽 / 重规划后仍失败）也留 1 条——第 9 周做失败分类会用到

---

## 7. 周日复盘清单（每周固定动作）

- [ ] `notes.md` 用自己的话写清 3 件事：① 本周核心机制的一句话解释；② 踩过最大的一个坑；③ 一个没搞懂或想深挖的问题；再附 §5.4 的实验结论
- [ ] Trace 留档完成（§6）
- [ ] `pytest` 全绿
- [ ] `git commit` 并打 tag `w1-agent-loop`
- [ ] 对照验收逐条自评（20 分钟）：

| 验收项 | ① 只知道名词 | ② 能跑通代码 | ③ 能讲清原理与 tradeoff | ④ 能处理异常并给出实测数据 |
| --- | --- | --- | --- | --- |
| A 默写最小 Loop + 讲消息变化 | | | 目标：合上笔记 ≤ 15min 写完并跑通 | — |
| B ReAct vs P-E 谁占优 + Re-plan 条件 | | | 目标：讲清 | 目标：用 §5 数据回答 |
| C 工具报错 + 重规划演示 | | | 目标：状态转移合法、Trace 可回放 | 目标：T5/T6 数据 + 关闭 Re-plan 的对照 |

没到 ③ 的条目，第 2 周开头先补。

---

## 8. 自测题库（答案要点见文末 §8.1）

1. Agent ＝ ？（一句话，不用"自主 / 智能"）
2. Workflow 与 Agent 的区别？
3. `tool_calls[].function.arguments` 是什么类型？解析失败怎么办？
4. assistant 发起了 2 个 tool call，只回填了 1 个就再调模型，会发生什么？
5. ReAct 中 Thought 的作用是什么？在工具调用 API 里它去哪了？
6. ReAct 的额外开销是什么？
7. Agent Loop 有哪些必要的终止条件？
8. 工具描述应该写清哪几样信息？
9. 为什么工具错误要作为 Observation 而不是抛异常？
10. 工具输出过大怎么处理？截断后要给模型什么提示？
11. Planner 与 Executor 的契约是什么？为什么必须结构化？
12. Plan-and-Execute 相比 ReAct 省在哪、贵在哪？
13. Reflection 与 Re-plan 的区别？
14. 为什么状态转移要表驱动、非法转移直接抛错？
15. 为什么 `EXECUTING → PLANNING` 合法而 `EXECUTING → DONE` 非法？
16. 拓扑序不唯一时怎么决定执行顺序？
17. 失败节点如何阻断下游？"停滞"怎么定义？
18. Re-plan 应该在什么条件下触发？什么时候**不**该 Re-plan？
19. 为什么不能拿单次运行下结论？
20. 你的 Trace 里，第 8 周做轨迹训练、第 9 周做评测时分别会用到哪些字段？

### 8.1 答案要点

1. 在循环里使用工具的模型；环境反馈决定下一步。
2. Workflow：代码预先编排 LLM 调用路径；Agent：LLM 自己决定过程与工具使用。
3. JSON **字符串**；`json.loads` 失败要容错——把"参数不是合法 JSON"作为 Observation 回喂，让模型重发，并记 `parse_error`。
4. API 通常直接 400（tool 消息必须与 `tool_call_id` 一一配对）；即使不报错，模型也会缺一条观察。
5. 让模型跟踪进度、处理异常、调整计划；现在可能在 `content`、推理模型的原生 thinking 里，或被模型内部消化掉，只留下 `tool_calls`。
6. 每步一次完整模型调用，上下文随步数线性增长 → 延迟与费用随步数增长；推理跑偏会连带后续动作。
7. 至少：模型不再调用工具（给出最终回答）、显式结束工具（可选）、`max_steps` / `max_llm_calls` / Token 预算、不可恢复异常。
8. 做什么、**什么时候**用、每个参数的含义与格式、返回什么。
9. 抛异常会让一次可自纠的错误终止整个任务；错误信息作为观察让模型下一轮自己改。
10. 截断到上限并落盘，上下文里只留摘要 + 文件路径（第 3 周主题）；截断处要有明确标记。
11. 结构化的 `Plan / Step`（含 `depends_on / status / result`）；Executor 可能是独立调用只看得到契约，Replanner 与 Trace 都要机器可读。
12. 省在：规划一次、执行不必每步带着全量历史重推，可按依赖并行；贵在：多一次 Planner 调用，且计划基于不完整信息，需要 Re-plan 兜底。
13. Reflection 评估结果好不好（可导致修复 / Re-plan / 结束）；Re-plan 改的是计划结构。
14. 单一事实来源；非法路径早崩而不是静默污染状态；转移本身成为可回放的 Trace 事件。
15. 前者是 Re-plan 的合法回路；后者绕过了反思与校验。
16. 任何合法拓扑序都对；本周按计划原顺序执行就绪步（并行留给第 2 / 6 周）。
17. `mark_failed` 把下游传递标为 `blocked`；停滞 ＝ 无就绪、无运行中、仍有未完成步骤。
18. 触发：步失败耗尽重试、DAG 停滞、前提错误、计划结构非法、反思判定方向错。不该：瞬时错误、可自纠的参数错误、预算耗尽（直接 FAILED）。
19. 模型输出有随机性（即使 `temperature=0` 也未必完全确定）；要固定变量、多次运行取均值。
20. 第 8 周：`task_id / model / prompt_version / phase / llm_call / tool_result / run_finished`（轨迹序列、Token、结果标签）；第 9 周：同样的 Trace 加 `state_changed`（失败分类、回归对比）。

---

## 9. 常见坑

1. **丢了带 `tool_calls` 的 assistant 消息**：执行完工具直接追加 tool 消息 → API 400。先 append assistant 消息，再 append tool 消息。
2. **`tool_call_id` 不配对 / 并行调用只回填一部分**：API 400 或模型混乱。N 个 tool call 必须对应 N 个 tool 消息。
3. **`arguments` 解析失败**：截断（`finish_reason=length`）或畸形 JSON。容错解析 + 回喂错误。
4. **模型编造不存在的工具名**：注册表查不到 → 作为 Observation 反馈，不要崩。
5. **没有 `max_steps` / 预算**：死循环烧钱。
6. **终止只靠"模型不再调用工具"**：模型可能没做任何动作就宣布完成。加 Reflection / 结果校验，或显式 `finish` 工具。
7. **工具异常直接抛出循环**：必须捕获并转成 error observation。
8. **工具输出太大挤爆上下文**：本周先截断；落盘 + 指针第 3 周做。
9. **FSM 转移散落 if/else**：必须集中表驱动。
10. **Planner 产出含环或引用不存在的依赖**：校验失败要留在 `PLANNING` 带错误重试，不能进 `EXECUTING`。
11. **Re-plan 无上限**：必须计数并设预算，否则无限重规划。
12. **对写操作盲目重试**：本周只对只读工具自动重试；幂等性第 2 周深入。
13. **对比实验不固定变量**：换了模型 / 温度 / 工具描述，或只跑 1 次；`workspace/` 没重置。
14. **Token 口径不清**：区分 prompt / completion，按 `phase` 拆，别把 System Prompt 重复计费算成"推理成本"。
15. **Windows 编码**：文件读写没写 `encoding="utf-8"`，或子进程输出解码失败。
16. **把 `python_exec` 的受限执行当沙箱**：它不是。记下来，第 4 周替换。

---

## 10. 时间不够时的取舍顺序

1. **不能砍**：Day 2 最小 Loop、Day 3 消息/工具抽象、Day 5 FSM、Day 6 Trace、T5 的重规划演示——这些是验收 A / C 的本体。
2. **可简化**：DAG 只做串行执行；Re-plan 只实现 2 种触发；Reflection 只做 1 轮终检；实验缩到 4 任务 × 2 次。
3. **可延后**：T7、第三臂实验、并行工具调用、框架对照阅读、§3 里的选做论文。
4. **绝不**：用框架代写；只跑一次就下结论；不留 Trace；状态转移不经过 FSM。

---

## 11. 与后续周的衔接

| 后续周 | 本周产出的复用点 |
| --- | --- |
| 第 2 周 Agent Runtime | FSM 扩成 Run / Turn / Step / Event 生命周期；`TraceRecorder` 进化为 Checkpoint；`Registry.execute` 拆出校验 / Hook / 超时 / 重试 / 幂等 |
| 第 3 周 Context Engineering | Day 6 的"消息拼装"抽成 Context Builder；工具输出截断升级为落盘 + 指针 |
| 第 6 周 Multi-Agent | `ready_steps` 从串行变并行 fan-out |
| 第 8 周 Agent Training | §4.8 的 Trace 事件即轨迹 Schema 的雏形 |
| 第 9 周 Agent Evaluation | `tasks/` + `check()` 直接成为第一批回归集；失败案例 Trace 用于失败分类 |

---

## 12. 参考资料汇总

**必读**

- Anthropic, Building Effective Agents — https://www.anthropic.com/engineering/building-effective-agents
- Yao et al., ReAct: Synergizing Reasoning and Acting in Language Models — https://arxiv.org/abs/2210.03629
- Anthropic, Writing Tools for Agents — https://www.anthropic.com/engineering/writing-tools-for-agents
- Chip Huyen, Agents — https://huyenchip.com/2025/01/07/agents.html
- 你所用模型的 Tool Calling 文档（智谱 OpenAI 兼容：https://docs.bigmodel.cn/cn/guide/develop/openai/introduction ；OpenAI：https://platform.openai.com/docs/guides/function-calling ）
- jsonschema — https://python-jsonschema.readthedocs.io/

**选读（按日）**

- Lilian Weng, LLM Powered Autonomous Agents — https://lilianweng.github.io/posts/2023-06-23-agent/
- Simon Willison, Agents are models using tools in a loop — https://simonwillison.net/2025/May/22/tools-in-a-loop
- 12-Factor Agents — https://github.com/humanlayer/12-factor-agents
- Plan-and-Solve — https://arxiv.org/abs/2305.04091 ｜ AdaPlanner — https://arxiv.org/abs/2305.16653 ｜ ReWOO — https://arxiv.org/abs/2305.18323
- Reflexion — https://arxiv.org/abs/2303.11366 ｜ Self-Refine — https://arxiv.org/abs/2303.17651 ｜ LLM-Modulo — https://arxiv.org/abs/2402.01817
- StateFlow — https://arxiv.org/abs/2403.11322
- LangGraph Plan-and-Execute 教程（仅周日对照）— https://langchain-ai.github.io/langgraph/tutorials/plan-and-execute/plan-and-execute/
