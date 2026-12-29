# Agent 学习路线

目标是高级大模型 Agent 算法工程师，不只把自己定位为 Agent 应用开发工程师，也不应该只会使用 PPO、GRPO 训练模型。

真正有竞争力的能力组合是：

**Agent 架构设计 + Agent 后训练 + 强化学习 + Environment 构建 + Trajectory 数据体系 + Agent 评测。**



# **Agent 算法工程师的能力要求**

不是所有能力都需要达到同样深度。

| 能力         | 初级             | 中级           | 高级/专家                    |
| ------------ | ---------------- | -------------- | ---------------------------- |
| Agent 架构   | 会使用           | 能设计         | 能创新架构                   |
| Tool Use     | 会调用           | 能优化         | 能训练工具使用策略           |
| Agent 后训练 | 会跑 SFT         | 能做 DPO/RL    | 能设计完整训练体系           |
| 强化学习     | 理解 PPO/GRPO    | 能独立训练     | 能解决复杂 Credit Assignment |
| Environment  | 会使用           | 能搭建         | 能设计大规模交互环境         |
| Memory       | 会用 RAG         | 能设计机制     | 能研究记忆学习算法           |
| Agent 评测   | 会使用 Benchmark | 能构建评测体系 | 能建立训练评测闭环           |
| 工程架构     | 会开发           | 能独立交付     | 能设计大规模 Agent 系统      |



## 路线总览

| 阶段 | 周次 | 阶段目标 |
| --- | --- | --- |
| 第一阶段：Agent 核心机制 | W1～W3 | 理解 Agent 的运行原理，能够不依赖 Agent 框架，从零开发一个 Agent Runtime |
| 第二阶段：Agent 工程体系 | W4～W6 | 掌握目前企业级 Agent 系统最重要的工程能力 |
| 第三阶段：Agent 智能提升 | W7～W9 | 从开发 Agent 系统，进阶到研究如何提升 Agent 的智能水平（整套路线中最值得投入研究精力的阶段） |
| 第四阶段：企业级 Agent 系统 | W10～W12 | 从算法和工程开发者，提升到能够设计和交付完整 Agent 平台的水平 |

---

# 第一阶段：Agent 核心机制（W1～W3）

> 目标：理解 Agent 的运行原理，能够不依赖 Agent 框架，从零开发一个 Agent Runtime。

## W1：Agent Loop & Planning

**核心问题**：Agent 是如何自主完成任务的？

| 编号 | 学习内容 | 代码实践 |
| --- | --- | --- |
| 1.1 | LLM 与 Agent 的区别 | 实现普通 Chatbot |
| 1.2 | ReAct 原理 | 实现 Thought-Action-Observation |
| 1.3 | Function Calling | 实现工具调用 |
| 1.4 | Agent Loop | 实现自主循环 |
| 1.5 | Planning | 实现任务分解 |
| 1.6 | Reflection | 实现自我反思与重试 |

**重点掌握**

- ReAct、Plan-and-Execute、Reflection。
- Function Calling 与 Tool Calling。
- Task Decomposition。
- 状态机与有限状态自动机。
- 最大执行步数、超时、退出条件。
- 工具执行结果反馈与错误恢复。

**代码实践**：自己实现一个不依赖 LangChain、LangGraph 的 Agent。

```python
while not state.finished:
    action = llm.generate(
        messages=state.messages,
        tools=tools
    )

    if action.is_tool_call:
        result = execute_tool(action)
        state.messages.append(result)
    else:
        state.final_answer = action.content
        state.finished = True
```

**验收标准**：能够独立实现一个支持多轮推理、工具调用、任务分解和异常重试的 Agent。

---

## W2：Agent Runtime

**核心问题**：如何构建一个真正可运行的 Agent 执行引擎？

| 编号 | 学习内容 | 代码实践 |
| --- | --- | --- |
| 2.1 | Runtime Architecture | 设计 Runtime 架构 |
| 2.2 | Execution Engine | 实现执行引擎 |
| 2.3 | State Management | 实现状态管理 |
| 2.4 | Event System | 实现事件机制 |
| 2.5 | Async Execution | 实现异步执行 |
| 2.6 | Checkpoint & Recovery | 实现断点恢复 |

**重点掌握**

- Agent 生命周期管理。
- 同步与异步执行。
- Event-driven Architecture。
- State Machine。
- Checkpoint / Resume。
- Task Queue。
- 并发控制。
- 超时与取消机制。
- Human-in-the-loop。

**代码实践**：实现一个支持以下能力的 Agent Runtime。

```text
AgentRuntime
    ├── TaskManager
    ├── ExecutionEngine
    ├── StateManager
    ├── EventManager
    ├── ToolManager
    ├── CheckpointManager
    └── ErrorHandler
```

**验收标准**：Agent 进程异常退出后，能够从 Checkpoint 恢复执行。

---

## W3：Context Engineering & Memory

**核心问题**：Agent 如何管理长期任务中的上下文和记忆？

| 编号 | 学习内容 | 代码实践 |
| --- | --- | --- |
| 3.1 | Context Engineering | 实现上下文构建 |
| 3.2 | Context Window | 实现 Token 预算管理 |
| 3.3 | Context Compression | 实现历史压缩 |
| 3.4 | Short-term Memory | 实现短期记忆 |
| 3.5 | Long-term Memory | 实现长期记忆 |
| 3.6 | Memory Retrieval | 实现记忆检索 |

**重点掌握**

- Context Window 管理。
- Sliding Window。
- Summarization。
- Semantic Memory。
- Episodic Memory。
- Procedural Memory。
- Memory Retrieval。
- Memory Consolidation。
- 记忆冲突、过期和遗忘机制。

**代码实践**：实现一个带长期记忆的 Agent，支持跨会话保存用户偏好、任务历史和经验。

**验收标准**：能够实现跨会话记忆检索、上下文压缩和记忆更新。

---

# 第二阶段：Agent 工程体系（W4～W6）

> 目标：掌握目前企业级 Agent 系统最重要的工程能力。

## W4：Harness Engineering（重点学习）

**核心问题**：如何让 Agent 稳定、可靠、高效地完成复杂任务？

| 编号 | 学习内容 | 代码实践 |
| --- | --- | --- |
| 4.1 | Harness Architecture | 设计 Harness |
| 4.2 | Context Management | 实现动态上下文管理 |
| 4.3 | Tool Routing | 实现工具路由 |
| 4.4 | Retry & Recovery | 实现失败恢复 |
| 4.5 | Guardrails | 实现执行约束 |
| 4.6 | Trace & Observability | 实现全链路追踪 |

**重点掌握**

- Agent Harness 架构。
- Tool Schema Validation。
- Context Compaction。
- Retry / Backoff。
- Idempotency。
- Tool Permission。
- Sandboxing。
- Execution Budget。
- Trace / Span。
- Failure Recovery。
- Output Verification。

**代码实践**：构建一个独立的 Agent Harness，在同一个基础模型上对比不同 Harness 配置的任务成功率、成本和延迟。

**验收标准**：能够通过修改 Harness 提升 Agent 任务成功率，并用实验数据证明改进有效。

---

## W5：Tool Use & MCP

**核心问题**：Agent 如何连接外部工具、服务和系统？

| 编号 | 学习内容 | 代码实践 |
| --- | --- | --- |
| 5.1 | Tool Calling | 实现工具调用框架 |
| 5.2 | Tool Registry | 实现工具注册中心 |
| 5.3 | MCP Architecture | 实现 MCP Server |
| 5.4 | MCP Client | 实现 MCP Client |
| 5.5 | Tool Discovery | 实现动态工具发现 |
| 5.6 | Tool Security | 实现权限与安全控制 |

**重点掌握**

- MCP Client / Server。
- Tools / Resources / Prompts。
- JSON Schema。
- Tool Discovery。
- Tool Routing。
- Tool Authentication。
- Tool Authorization。
- Tool Sandboxing。
- Tool Error Handling。
- 工具调用幂等性。

**代码实践**：构建一个 MCP 工具服务，向 Agent 提供：

- SQL 查询。
- 文件读取。
- 网络搜索。
- Python 执行。
- 企业知识库检索。

**验收标准**：Agent 能够动态发现 MCP 工具、调用工具并处理工具异常。

---

## W6：Multi-Agent & A2A

**核心问题**：多个 Agent 如何分工协作？

| 编号 | 学习内容 | 代码实践 |
| --- | --- | --- |
| 6.1 | Multi-Agent Architecture | 实现多 Agent 架构 |
| 6.2 | Supervisor Pattern | 实现主管模式 |
| 6.3 | Hierarchical Agent | 实现层级 Agent |
| 6.4 | Agent Communication | 实现 Agent 通信 |
| 6.5 | A2A Protocol | 实现 A2A 通信 |
| 6.6 | Multi-Agent Scheduling | 实现任务调度 |

**重点掌握**

- Supervisor / Worker。
- Planner / Executor。
- Router / Specialist。
- Agent Handoff。
- Agent Collaboration。
- Agent Communication。
- A2A Protocol。
- 并发执行。
- 任务依赖管理。
- 多 Agent 冲突解决。

**代码实践**：实现一个金融研究 Multi-Agent 系统。

```text
Supervisor
    ├── Research Agent
    ├── Financial Analyst Agent
    ├── Risk Control Agent
    ├── Data Analyst Agent
    └── Report Agent
```

**验收标准**：支持任务分配、并行执行、结果汇总、失败重试和任务状态跟踪。

---

# 第三阶段：Agent 智能提升（W7～W9）

> 这是整套路线中最值得投入研究精力的阶段。
>
> 目标：从开发 Agent 系统，进阶到研究如何提升 Agent 的智能水平。

## W7：Agentic RAG

**核心问题**：如何让 Agent 自主检索、判断、验证和使用知识？

| 编号 | 学习内容 | 代码实践 |
| --- | --- | --- |
| 7.1 | Agentic RAG Architecture | 实现 Agentic RAG |
| 7.2 | Query Planning | 实现查询规划 |
| 7.3 | Adaptive Retrieval | 实现自适应检索 |
| 7.4 | Hybrid Retrieval | 实现混合召回 |
| 7.5 | Reranking | 实现重排序 |
| 7.6 | Evidence Verification | 实现证据验证 |

**重点掌握**

- Naive RAG 与 Agentic RAG。
- Query Rewrite。
- Query Decomposition。
- Multi-hop Retrieval。
- Adaptive Retrieval。
- Hybrid Search。
- Graph RAG。
- Self-RAG。
- Corrective RAG。
- Evidence Grounding。
- Citation Verification。

**代码实践**：构建一个金融 Agentic RAG。

```text
User Query
    ↓
Query Planner
    ↓
Retrieval Agent
    ├── Vector Search
    ├── BM25
    ├── SQL
    └── Knowledge Graph
    ↓
Reranker
    ↓
Evidence Verification
    ↓
Answer Generation
    ↓
Answer Validator
```

**验收标准**：能够自主判断是否需要检索、选择检索策略、多轮检索并验证答案证据。

---

## W8：Agent Post-Training（重点学习）

**核心问题**：如何通过训练让模型具备更强的 Agent 能力？

| 编号 | 学习内容 | 代码实践 |
| --- | --- | --- |
| 8.1 | Agent Trajectory | 构建 Agent 轨迹数据 |
| 8.2 | Agent SFT | 实现工具调用 SFT |
| 8.3 | Agent DPO | 实现偏好对齐 |
| 8.4 | Agent RL | 实现多轮 Agent RL |
| 8.5 | Reward Modeling | 实现奖励模型 |
| 8.6 | Agent Distillation | 实现 Agent 蒸馏 |

**重点掌握**

1. **Agent 数据构建**
   - Tool Calling Dataset。
   - Multi-turn Trajectory。
   - Successful / Failed Trajectory。
   - Trajectory Filtering。
   - Trajectory Synthesis。
   - Best-of-N Sampling。
   - 数据难度分层。
2. **Agent SFT**
   - Function Calling SFT。
   - Multi-turn SFT。
   - ReAct Trajectory SFT。
   - Tool-use SFT。
   - Long-horizon SFT。
3. **Agent Preference Optimization**
   - Agent-DPO。
   - Step-level Preference。
   - Trajectory-level Preference。
   - Process Preference。
   - Outcome Preference。
4. **Agent Reinforcement Learning**
   - PPO。
   - GRPO。
   - Multi-turn GRPO。
   - Agentic RL。
   - Tool-use RL。
   - Environment-based RL。
   - RLVR。
   - Credit Assignment。
5. **Agent 蒸馏**
   - Trajectory Distillation。
   - Policy Distillation。
   - Teacher-Student Agent。
   - Multi-Agent to Single-Agent Distillation。

**代码实践**：基于你已经使用过的 OpenRLHF，进一步构建金融 Agent 后训练系统。

```text
Task Generator
    ↓
Agent Rollout
    ↓
Tool Execution
    ↓
Trajectory Collection
    ↓
Trajectory Verification
    ↓
Reward Calculation
    ↓
GRPO Training
    ↓
Policy Evaluation
    ↓
New Agent Policy
```

**建议重点阅读和实践**

- OpenRLHF：已有基础，重点深入源码。
- verl：学习分布式 Agent RL。
- TRL：学习训练算法实现。
- AgenticQwen：关注行为树、轨迹生成和训练数据构建。

**验收标准**：完成一个支持多轮工具调用的 Agent SFT + GRPO 训练实验，并证明训练前后任务成功率存在可复现的变化。

---

## W9：Agent Evaluation & Optimization（重点学习）

**核心问题**：如何科学判断 Agent 是否真的变强？

| 编号 | 学习内容 | 代码实践 |
| --- | --- | --- |
| 9.1 | Agent Benchmark | 搭建评测基准 |
| 9.2 | Task Success Rate | 实现任务成功率评估 |
| 9.3 | Trajectory Evaluation | 实现轨迹评估 |
| 9.4 | LLM-as-a-Judge | 实现模型评审 |
| 9.5 | Reward / Verifier | 实现判分器 |
| 9.6 | Error Analysis | 实现失败归因 |

**重点掌握**

- Task Success Rate。
- Pass@K。
- Tool Call Accuracy。
- Trajectory Quality。
- Process Reward。
- Outcome Reward。
- LLM-as-a-Judge。
- Rule-based Verifier。
- Code-based Verifier。
- Reward Hacking。
- Benchmark Contamination。
- Statistical Significance。
- Cost per Successful Task。

**建议研究以下评测体系**

| 评测项目 | 主要考察能力 |
| --- | --- |
| SWE-bench | 软件工程任务 |
| WebArena | 浏览器操作 |
| GAIA | 通用工具使用 |
| τ-bench | 多轮工具交互 |
| Terminal-Bench | 终端执行 |
| OSWorld | 操作系统交互 |

**代码实践**：构建一个自己的 Agent Evaluation Platform。

```text
Evaluation Platform
    ├── Task Dataset
    ├── Environment
    ├── Agent Runner
    ├── Trajectory Logger
    ├── Rule Verifier
    ├── LLM Judge
    ├── Reward Calculator
    └── Evaluation Dashboard
```

**验收标准**：能够对不同 Agent、不同模型、不同 Harness 进行公平对比，并输出成功率、成本、延迟、工具错误率和失败归因报告。

---

# 第四阶段：企业级 Agent 系统（W10～W12）

> 目标：从算法和工程开发者，提升到能够设计和交付完整 Agent 平台的水平。

## W10：Agent Infra

**核心问题**：如何支撑大规模 Agent 并发运行？

| 编号 | 学习内容 | 代码实践 |
| --- | --- | --- |
| 10.1 | Agent Serving | 实现 Agent 服务 |
| 10.2 | Agent Scheduler | 实现任务调度 |
| 10.3 | Distributed Execution | 实现分布式执行 |
| 10.4 | Agent State Storage | 实现状态存储 |
| 10.5 | Agent Observability | 实现监控追踪 |
| 10.6 | Agent Resource Management | 实现资源管理 |

**重点掌握**

- Agent Serving。
- Agent Scheduler。
- Async Task Queue。
- Distributed Execution。
- Redis / PostgreSQL。
- Kafka / NATS。
- Docker Sandbox。
- Kubernetes。
- vLLM / SGLang。
- KV Cache。
- LLM Gateway。
- Rate Limiting。
- Token Budget。
- Agent Observability。

**代码实践**：构建一个支持多个 Agent 并发运行的平台。

```text
                API Gateway
                     |
              Agent Scheduler
                     |
          +----------+----------+
          |          |          |
       Agent A    Agent B    Agent C
          |          |          |
          +----------+----------+
                     |
              Tool Execution
                     |
              Distributed Queue
                     |
                LLM Gateway
                     |
                vLLM/SGLang
```

**验收标准**：支持并发任务执行、任务隔离、状态持久化、失败恢复和执行监控。

---

## W11：Production Agent

**核心问题**：如何让 Agent 真正进入企业生产环境？

| 编号 | 学习内容 | 代码实践 |
| --- | --- | --- |
| 11.1 | Agent Deployment | 实现生产部署 |
| 11.2 | Agent Security | 实现安全控制 |
| 11.3 | Agent Reliability | 实现可靠性机制 |
| 11.4 | Human-in-the-loop | 实现人工审批 |
| 11.5 | Cost Optimization | 实现成本优化 |
| 11.6 | Agent Governance | 实现治理机制 |

**重点掌握**

- Agent Authentication。
- RBAC / ABAC。
- Prompt Injection Defense。
- Tool Permission。
- Sandboxed Execution。
- Human Approval。
- Audit Logging。
- Retry / Fallback。
- Circuit Breaker。
- Idempotency。
- SLA / SLO。
- Token Cost Optimization。

**代码实践**：将 W10 的平台部署到 Kubernetes，构建一套企业级 Agent 服务。

**验收标准**：支持权限控制、审计、人工审批、异常恢复和运行监控。

---

## W12：Self-Evolving Agent 综合项目（最终毕业项目）

**核心问题**：如何构建一个能够通过评测和反馈持续优化自身的 Agent？

这是整套学习计划的最终目标。

**重点掌握**

- Self-Evolving Agent。
- Experience Replay。
- Failure-driven Learning。
- Automatic Trajectory Generation。
- Automatic Evaluation。
- Agent Self-Reflection。
- Policy Optimization。
- Harness Optimization。
- Curriculum Learning。
- Closed-loop Optimization。

**代码实践**：构建一套金融领域自进化 Agent 系统。

```text
              Task Generator
                    |
                    v
                Agent Runtime
                    |
          +---------+---------+
          |                   |
      Tool Calling        Memory
          |                   |
          +---------+---------+
                    |
              Trajectory
                    |
              Evaluation
                    |
              Error Analysis
                    |
             Data Generation
                    |
              SFT / GRPO
                    |
             Policy Update
                    |
              New Agent
                    |
               Regression
                    |
              Next Iteration
```

**最终验收标准**

1. 能够自动生成金融领域任务。
2. 能够自动运行 Agent 并记录完整轨迹。
3. 能够识别失败任务和失败原因。
4. 能够自动生成训练数据。
5. 能够通过 SFT / GRPO 优化 Agent。
6. 能够自动评估新旧 Agent。
7. 能够防止优化后出现能力退化。
8. 能够统计任务成功率、执行成本和泛化能力。

---

# 必须完成的四个核心项目

不要把 12 周学习变成单纯看资料、看源码。建议最终沉淀四个可以写进简历、用于技术面试的项目。

## 项目一：自研 Agent Runtime & Harness（W1～W4）

- **技术栈**：Python、AsyncIO、Pydantic、LangGraph（对照学习）、Redis。
- **核心价值**：证明你理解 Agent 底层执行机制，而不只是会使用框架。

## 项目二：企业级 Multi-Agent 平台（W5～W7）

- **技术栈**：MCP、A2A、LangGraph、FastAPI、Docker、PostgreSQL。
- **核心价值**：证明你具备复杂 Agent 系统设计和工程交付能力。

## 项目三：Agent 自进化训练与评测系统（W8～W9）

- **技术栈**：OpenRLHF、verl、Qwen、GRPO、Agent-DPO、Reward Model。
- **核心价值**：证明你具备 Agent 算法研究和后训练能力。

## 项目四：分布式 Agent Infra 平台（W10～W12）

- **技术栈**：Kubernetes、Redis、Kafka、vLLM、SGLang、OpenTelemetry。
- **核心价值**：证明你具备 Agent 平台架构设计和生产落地能力。
