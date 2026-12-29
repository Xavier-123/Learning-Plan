# 第二周：Agent Runtime（Agent 运行时系统）详细学习计划

> 上游路线：[PLAN-Agent学习路线.md](../../PLAN-Agent学习路线.md) · 第一阶段「Agent 核心机制」W2 · 前置：[第 1 周清单](../w1-agent-loop-planning/README.md)
>
> **W2 · Agent 核心机制** ｜ **代码驱动** ｜ **建议 7 天**

本周的核心目标是：从能够编写 Agent Loop，进阶到能够独立设计和实现一个具备任务管理、状态管理、事件驱动、异步执行、断点恢复能力的 Agent Runtime。

第一周重点解决的是 Agent 如何思考和执行任务；第二周重点解决的是 Agent 如何被管理、调度、执行、暂停、恢复和监控。

建议本周采用 Python + AsyncIO + Pydantic + SQLite 实现，不要一开始引入 LangGraph、Redis、Kafka 等复杂框架。

学习结束后，你应该能够：

1. 设计并实现 Agent Runtime 的分层架构。
2. 实现任务执行引擎与任务调度。
3. 实现基于状态机的 State Manager 与状态持久化。
4. 实现事件驱动的 Event Bus。
5. 熟练使用 AsyncIO 实现异步并发执行。
6. 实现 Checkpoint 与断点恢复机制。
7. 整合所有模块，完成一个可运行、可恢复、可测试的 Agent Runtime。

---

## 一、本周学习目标

### 1.1 需要掌握的核心能力

| 模块 | 必须掌握的知识 | 最终实现 |
| --- | --- | --- |
| Runtime Architecture | Runtime 分层架构、模块职责 | Runtime 主框架 |
| Execution Engine | 执行器、任务调度、执行生命周期 | Agent 执行引擎 |
| State Management | 状态机、状态持久化、状态转换 | State Manager |
| Event System | 事件驱动、事件订阅、事件分发 | Event Manager |
| Async Execution | 协程、并发、异步任务、取消 | 异步执行引擎 |
| Checkpoint & Recovery | Checkpoint、断点恢复、故障恢复 | Checkpoint Manager |

### 1.2 本周技术栈

| 技术 | 学习重点 | 使用目的 |
| --- | --- | --- |
| Python | OOP、类型注解、异常处理 | 基础开发 |
| asyncio | Task、Queue、Lock、Event | 异步执行 |
| Pydantic | BaseModel、Enum、数据校验 | 状态定义 |
| SQLite | SQL、事务、数据持久化 | Checkpoint |
| pytest | 单元测试、异步测试 | 功能验收 |
| logging | 日志、异常记录 | Runtime 监控 |

> 本周不需要深入学习分布式系统，先把单机 Runtime 的执行机制彻底理解。

---

## 二、Day 1：Runtime Architecture

> 核心问题：一个完整的 Agent Runtime 应该由哪些模块组成？

### 2.1 学习 Agent Runtime 的架构

首先理解 Agent Runtime 和 Agent Loop 的区别。

- Agent Loop：控制 LLM 推理、工具调用和结果反馈的循环。
- Agent Runtime：负责管理 Agent 的整个执行生命周期，包括任务、状态、事件、调度、持久化和异常恢复。

一个完整的 Agent Runtime 可以设计为：

```text
                  AgentRuntime
                       |
          +------------+------------+
          |            |            |
      TaskManager  StateManager  EventManager
          |            |            |
          +------------+------------+
                       |
                ExecutionEngine
                       |
          +------------+------------+
          |            |            |
      AgentLoop    ToolManager  ErrorHandler
          |            |            |
          +------------+------------+
                       |
                CheckpointManager
                       |
                    SQLite
```

理解各模块之间的依赖关系：

| 模块 | 职责 |
| --- | --- |
| AgentRuntime | Runtime 入口，协调各个模块 |
| TaskManager | 创建、查询、取消任务 |
| StateManager | 管理任务运行状态 |
| ExecutionEngine | 调度和执行 Agent |
| AgentLoop | 实际执行推理和工具调用 |
| ToolManager | 管理工具注册和调用 |
| EventManager | 发布和订阅运行事件 |
| CheckpointManager | 保存和恢复执行现场 |
| ErrorHandler | 处理异常、重试和失败 |

### 2.2 学习模块化设计

重点学习：

1. Python 类与对象。
2. 依赖注入（Dependency Injection）。
3. 接口抽象与职责分离。
4. 模块之间的调用关系。
5. 业务逻辑与基础设施解耦。

建议学习 Python 的以下知识：

```python
from abc import ABC, abstractmethod
from typing import Protocol


class Executor(Protocol):

    async def execute(self, task):
        ...


class AgentRuntime:

    def __init__(
        self,
        executor: Executor,
        state_manager,
        event_manager
    ):
        self.executor = executor
        self.state_manager = state_manager
        self.event_manager = event_manager
```

> 重点理解：为什么 Runtime 不应该直接依赖某一个具体 Agent 实现？
>
> 因为后续可能需要接入：
>
> - ReAct Agent。
> - Planning Agent。
> - Multi-Agent。
> - Coding Agent。
> - Research Agent。
>
> Runtime 应该提供统一的执行接口，而不是将某一种 Agent 的逻辑写死。

### 2.3 代码实践：搭建 Runtime 项目骨架

建立项目：

```text
agent_runtime/
│
├── runtime/
│   ├── __init__.py
│   ├── runtime.py
│   ├── task_manager.py
│   ├── execution_engine.py
│   ├── state_manager.py
│   ├── event_manager.py
│   ├── checkpoint_manager.py
│   └── error_handler.py
│
├── agent/
│   ├── base_agent.py
│   └── react_agent.py
│
├── models/
│   ├── task.py
│   ├── state.py
│   └── event.py
│
├── storage/
│   └── sqlite_store.py
│
├── tests/
│
└── main.py
```

定义统一 Agent 接口：

```python
# agent/base_agent.py

from abc import ABC, abstractmethod


class BaseAgent(ABC):

    @abstractmethod
    async def run(self, task, state):
        pass
```

实现一个简单 Agent：

```python
# agent/react_agent.py

from agent.base_agent import BaseAgent


class ReactAgent(BaseAgent):

    async def run(self, task, state):

        print(f"Executing task: {task.id}")

        return {
            "status": "success",
            "result": "Agent execution completed"
        }
```

实现 Runtime：

```python
# runtime/runtime.py

class AgentRuntime:

    def __init__(self, agent):
        self.agent = agent

    async def run(self, task, state):

        result = await self.agent.run(task, state)

        return result
```

### 2.4 验收标准

- [ ] 能够画出完整的 Agent Runtime 架构图。
- [ ] 能够解释每个模块的职责。
- [ ] 能够实现 Runtime 与 Agent 的解耦。
- [ ] 能够通过统一接口接入不同 Agent。

---

## 三、Day 2：Execution Engine

> 核心问题：Runtime 如何控制 Agent 的执行过程？
>
> Execution Engine 是 Runtime 的核心模块。它负责管理 Agent 的执行过程，包括：任务启动、任务调度、执行步骤管理、执行结果返回、异常处理、任务终止。

### 3.1 学习任务生命周期

首先定义任务生命周期：

```text
              CREATED
                 |
                 v
              PENDING
                 |
                 v
              RUNNING
                 |
        +--------+--------+
        |        |        |
        v        v        v
    COMPLETED  FAILED  CANCELLED
```

还需要考虑：

- PAUSED：任务暂停。
- WAITING：等待外部输入或工具返回。
- RETRYING：正在重试。

> 注意：实际 Runtime 应当通过合法状态转换约束这些状态，而不是允许任意修改。

### 3.2 学习任务模型设计

使用 Pydantic 定义 Task。

```python
# models/task.py

from pydantic import BaseModel
from typing import Any
from enum import Enum
from datetime import datetime
import uuid


class TaskStatus(str, Enum):

    CREATED = "created"
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    WAITING = "waiting"
    RETRYING = "retrying"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Task(BaseModel):

    id: str = str(uuid.uuid4())

    input: str

    status: TaskStatus = TaskStatus.CREATED

    result: Any = None

    error: str | None = None

    created_at: datetime = datetime.now()
```

> 注意：生产实现中时间和 UUID 应使用 `default_factory`，避免所有对象共享同一个默认值。

改进：

```python
from pydantic import BaseModel, Field
from datetime import datetime, timezone
import uuid


class Task(BaseModel):

    id: str = Field(
        default_factory=lambda: str(uuid.uuid4())
    )

    input: str

    status: TaskStatus = TaskStatus.CREATED

    result: dict | None = None

    error: str | None = None

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
```

### 3.3 学习 Execution Engine

先实现最简单的执行器：

```python
# runtime/execution_engine.py

class ExecutionEngine:

    def __init__(self, agent, state_manager):

        self.agent = agent
        self.state_manager = state_manager

    async def execute(self, task):

        await self.state_manager.update(
            task.id,
            TaskStatus.RUNNING
        )

        try:

            result = await self.agent.run(
                task,
                {}
            )

            await self.state_manager.update(
                task.id,
                TaskStatus.COMPLETED
            )

            return result

        except Exception as e:

            await self.state_manager.update(
                task.id,
                TaskStatus.FAILED
            )

            raise e
```

这里需要重点理解：

1. 为什么执行器不能直接承担所有状态管理逻辑？
2. 为什么执行过程需要异常捕获？
3. 为什么任务执行状态需要统一管理？
4. 如何避免同一个任务被重复执行？

### 3.4 学习任务调度

进一步实现 Task Queue：

```python
import asyncio


class TaskScheduler:

    def __init__(self):

        self.queue = asyncio.Queue()

    async def submit(self, task):

        await self.queue.put(task)

    async def get_task(self):

        return await self.queue.get()
```

学习：

- FIFO Queue。
- Producer-Consumer。
- Worker。
- 并发任务调度。
- Backpressure。
- Queue Full。
- Task Priority。

进一步实现 Worker：

```python
class Worker:

    def __init__(self, scheduler, engine):

        self.scheduler = scheduler
        self.engine = engine

    async def run(self):

        while True:

            task = await self.scheduler.get_task()

            try:

                await self.engine.execute(task)

            finally:

                self.scheduler.queue.task_done()
```

> 思考：如果有 100 个任务进入队列，但只允许 5 个任务同时执行，应该如何实现？
>
> 提示：使用多个 Worker 或 `asyncio.Semaphore`。

### 3.5 代码实践：实现任务执行引擎

最终实现以下能力：

```text
Task Submission
      |
      v
Task Queue
      |
      v
Task Scheduler
      |
      v
Execution Engine
      |
      v
Agent Execution
      |
      v
Result / Error
      |
      v
Task Status Update
```

### 3.6 验收标准

- [ ] 支持任务提交和排队。
- [ ] 支持多个 Worker。
- [ ] 支持任务状态更新。
- [ ] 支持任务异常捕获。
- [ ] 支持限制最大并发数量。
- [ ] 支持任务取消。

---

## 四、Day 3：State Management

> 核心问题：Agent 执行过程中的状态应该如何管理？
>
> 这是 Agent Runtime 非常重要的模块。Agent 并不是一次性执行的函数，而是一个持续运行的状态化系统。

例如：

```text
用户要求：
分析某上市公司的财务状况，并生成研究报告。

Agent 可能执行：
Step 1：理解任务
Step 2：查询公司信息
Step 3：获取财务数据
Step 4：计算财务指标
Step 5：检索行业信息
Step 6：生成研究报告
```

每一步执行之后，都需要更新 Agent State。

### 4.1 学习 State 的组成

一个 Agent State 通常包括：

| 字段 | 作用 |
| --- | --- |
| task_id | 当前任务 ID |
| status | 任务状态 |
| messages | 对话历史 |
| current_step | 当前执行步骤 |
| tool_calls | 工具调用记录 |
| observations | 工具执行结果 |
| plan | 当前任务计划 |
| result | 最终结果 |
| error | 错误信息 |
| metadata | 执行元数据 |

定义 State：

```python
# models/state.py

from pydantic import BaseModel, Field
from typing import Any


class AgentState(BaseModel):

    task_id: str

    status: TaskStatus

    messages: list[dict] = Field(
        default_factory=list
    )

    current_step: int = 0

    plan: list[str] = Field(
        default_factory=list
    )

    observations: list[dict] = Field(
        default_factory=list
    )

    result: Any = None

    metadata: dict = Field(
        default_factory=dict
    )
```

### 4.2 学习 State Machine

不能简单地允许所有状态之间任意转换。

例如：

```text
CREATED → RUNNING
RUNNING → COMPLETED
RUNNING → FAILED
RUNNING → PAUSED
PAUSED → RUNNING
```

但是：

```text
COMPLETED → RUNNING
```

通常是不合法的。

实现状态转换表：

```python
TRANSITIONS = {

    TaskStatus.CREATED: {
        TaskStatus.PENDING,
        TaskStatus.CANCELLED
    },

    TaskStatus.PENDING: {
        TaskStatus.RUNNING,
        TaskStatus.CANCELLED
    },

    TaskStatus.RUNNING: {
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.PAUSED,
        TaskStatus.WAITING,
        TaskStatus.RETRYING,
        TaskStatus.CANCELLED
    },

    TaskStatus.PAUSED: {
        TaskStatus.RUNNING,
        TaskStatus.CANCELLED
    },

    TaskStatus.WAITING: {
        TaskStatus.RUNNING,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED
    },

    TaskStatus.RETRYING: {
        TaskStatus.RUNNING,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED
    }
}
```

实现状态管理器：

```python
class StateManager:

    def __init__(self):

        self.states = {}

    async def create(self, task_id, state):

        self.states[task_id] = state

    async def get(self, task_id):

        return self.states[task_id]

    async def transition(self, task_id, new_status):

        state = self.states[task_id]

        allowed = TRANSITIONS.get(state.status, set())

        if new_status not in allowed:

            raise ValueError(
                f"Invalid transition: "
                f"{state.status} -> {new_status}"
            )

        state.status = new_status

        return state
```

### 4.3 学习 State Persistence

内存状态存在一个问题：

如果 Python 进程崩溃，所有状态都会丢失。

因此需要学习状态持久化。

重点掌握：

- JSON 序列化。
- 数据库持久化。
- SQLite。
- 数据库事务。
- 状态版本管理。
- 状态恢复。

实现一个简单的 SQLite State Store：

```python
import sqlite3
import json


class SQLiteStateStore:

    def __init__(self, db_path="agent.db"):

        self.conn = sqlite3.connect(db_path)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS agent_states (
                task_id TEXT PRIMARY KEY,
                state_json TEXT
            )
        """)

        self.conn.commit()

    def save(self, task_id, state):

        state_json = state.model_dump_json()

        self.conn.execute(
            """
            INSERT OR REPLACE INTO agent_states
            VALUES (?, ?)
            """,
            (task_id, state_json)
        )

        self.conn.commit()

    def load(self, task_id):

        cursor = self.conn.execute(
            """
            SELECT state_json
            FROM agent_states
            WHERE task_id = ?
            """,
            (task_id,)
        )

        row = cursor.fetchone()

        if row is None:
            return None

        return AgentState.model_validate_json(row[0])
```

进一步研究：

- 乐观锁。
- 状态版本号。
- 原子更新。
- 并发写入冲突。
- 数据库事务。

### 4.4 代码实践：构建 State Manager

要求：

1. 支持创建 State。
2. 支持读取 State。
3. 支持更新 State。
4. 支持合法状态转换。
5. 支持 State 持久化。
6. 支持进程重启后的状态读取。

### 4.5 验收标准

能够实现一个独立的 State Manager，并且能够解释：

- [ ] Task 和 State 有什么区别？
- [ ] 为什么不能只使用 Python Dictionary？
- [ ] 为什么需要状态机？
- [ ] 如何保证状态更新的一致性？
- [ ] 如何避免并发状态更新冲突？

---

## 五、Day 4：Event System

> 核心问题：Agent Runtime 如何实现模块之间的解耦和事件驱动？
>
> 如果 Runtime 中每个模块都直接调用其他模块，会出现严重的耦合问题。

例如：

```text
ExecutionEngine
    |
    +-- StateManager
    |
    +-- CheckpointManager
    |
    +-- EventManager
    |
    +-- ErrorHandler
```

随着功能增加，ExecutionEngine 会变得越来越复杂。

一种解决方案就是 Event-driven Architecture。

### 5.1 学习事件驱动架构

理解以下概念：

| 概念 | 含义 |
| --- | --- |
| Event | 事件 |
| Event Producer | 事件生产者 |
| Event Consumer | 事件消费者 |
| Event Bus | 事件总线 |
| Event Handler | 事件处理器 |
| Pub/Sub | 发布订阅模式 |
| Event Routing | 事件路由 |

Agent Runtime 可以产生以下事件：

```text
TASK_CREATED
TASK_STARTED
AGENT_THINKING
TOOL_CALL_STARTED
TOOL_CALL_COMPLETED
CHECKPOINT_CREATED
TASK_PAUSED
TASK_RESUMED
TASK_COMPLETED
TASK_FAILED
```

### 5.2 学习事件模型

定义 Event：

```python
# models/event.py

from pydantic import BaseModel, Field
from datetime import datetime, timezone
from typing import Any
import uuid


class AgentEvent(BaseModel):

    event_id: str = Field(
        default_factory=lambda: str(uuid.uuid4())
    )

    task_id: str

    event_type: str

    payload: dict[str, Any] = Field(
        default_factory=dict
    )

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
```

### 5.3 实现 Event Bus

首先实现一个简单的事件总线：

```python
# runtime/event_manager.py

from collections import defaultdict


class EventManager:

    def __init__(self):

        self.handlers = defaultdict(list)

    def subscribe(self, event_type, handler):

        self.handlers[event_type].append(handler)

    async def publish(self, event):

        handlers = self.handlers[event.event_type]

        for handler in handlers:

            await handler(event)
```

注册事件：

```python
async def on_task_started(event):

    print("Task started:", event.task_id)


async def on_task_completed(event):

    print("Task completed:", event.task_id)


event_manager = EventManager()

event_manager.subscribe(
    "TASK_STARTED",
    on_task_started
)

event_manager.subscribe(
    "TASK_COMPLETED",
    on_task_completed
)
```

发布事件：

```python
event = AgentEvent(
    task_id="task_001",
    event_type="TASK_STARTED"
)

await event_manager.publish(event)
```

### 5.4 进一步学习异步事件处理

当前 Event Bus 存在一个问题：

如果某个 Handler 执行失败，可能影响后续 Handler。

进一步学习：

- asyncio.gather。
- 异常隔离。
- 事件队列。
- 事件顺序。
- 事件持久化。
- 重复事件处理。
- Event Replay。

> 特别需要理解：Event 和 State 不是同一个概念。
>
> State 代表当前状态，Event 代表发生过的事情。
>
> ```text
> Event:
> TOOL_CALL_STARTED
>
> Event:
> TOOL_CALL_COMPLETED
>
> Event:
> TASK_COMPLETED
>
> Current State:
> COMPLETED
> ```
>
> 事件可以用于日志、审计、调试和状态重建，但不能简单认为只保存事件就自动具备完整的状态恢复能力。

### 5.5 代码实践：实现 Runtime Event Bus

要求：

1. 支持事件注册。
2. 支持事件发布。
3. 支持多个订阅者。
4. 支持异步 Handler。
5. 支持 Handler 异常隔离。
6. 支持记录完整事件日志。

### 5.6 验收标准

能够实现一个独立的 Event Bus，并且通过事件监听实现：

- [ ] 任务状态监控。
- [ ] Agent 执行日志。
- [ ] 工具调用日志。
- [ ] Checkpoint 触发。
- [ ] 任务执行统计。

---

## 六、Day 5：Async Execution

> 核心问题：如何让 Agent Runtime 同时执行多个任务，而不是串行等待？
>
> Agent 系统中存在大量 I/O 密集型操作：
>
> - 等待 LLM API 返回。
> - 等待工具执行。
> - 等待数据库查询。
> - 等待网络请求。
> - 等待 MCP Server 返回结果。
>
> 如果所有操作都是同步执行，资源利用率会很低。因此必须掌握 Python AsyncIO。

### 6.1 学习 Python AsyncIO 基础

必须掌握以下知识：

| 知识点 | 核心内容 | 重要程度 |
| --- | --- | --- |
| async / await | 异步函数 | 必须 |
| Coroutine | 协程对象 | 必须 |
| asyncio.run | 事件循环入口 | 必须 |
| asyncio.create_task | 创建异步任务 | 必须 |
| asyncio.gather | 并发执行 | 必须 |
| asyncio.wait | 等待任务 | 必须 |
| asyncio.Queue | 异步队列 | 必须 |
| asyncio.Semaphore | 并发限制 | 必须 |
| asyncio.Lock | 异步锁 | 必须 |
| asyncio.Event | 事件同步 | 必须 |
| asyncio.wait_for | 超时控制 | 必须 |
| asyncio.CancelledError | 取消处理 | 必须 |

建议先理解三个概念：

**Coroutine**：协程是可以暂停和恢复执行的函数。

```python
async def task():

    print("Start")

    await asyncio.sleep(1)

    print("End")
```

**Event Loop**：事件循环负责调度协程，管理异步 I/O 和任务切换。

**Task**：Task 是对协程的调度封装，使协程能够被事件循环并发执行。

### 6.2 实验一：同步与异步执行对比

同步：

```python
import time


def task(name):

    time.sleep(2)

    print(name)


start = time.time()

task("A")
task("B")
task("C")

print(time.time() - start)
```

异步：

```python
import asyncio
import time


async def task(name):

    await asyncio.sleep(2)

    print(name)


async def main():

    start = time.time()

    await asyncio.gather(
        task("A"),
        task("B"),
        task("C")
    )

    print(time.time() - start)


asyncio.run(main())
```

观察：

- 同步执行耗时约 6 秒。
- 异步并发执行耗时约 2 秒。

> 注意：这里模拟的是 I/O 等待，不代表 CPU 密集型计算也能通过 asyncio 实现并行加速。

### 6.3 实验二：限制并发数量

假设有 100 个 Agent Task，但最多只允许 5 个并发执行。

```python
import asyncio


semaphore = asyncio.Semaphore(5)


async def execute_task(task_id):

    async with semaphore:

        print("Start:", task_id)

        await asyncio.sleep(2)

        print("Finish:", task_id)


async def main():

    tasks = [

        execute_task(i)

        for i in range(100)

    ]

    await asyncio.gather(*tasks)


asyncio.run(main())
```

重点理解：

- Semaphore 如何控制并发？
- 为什么不能无限创建任务？
- 如何避免资源耗尽？
- 如何根据模型 API 限流动态调整并发？

### 6.4 实验三：超时控制

Agent 调用工具时，可能出现工具长时间没有返回的情况。

```python
async def tool_call():

    await asyncio.sleep(10)

    return "Success"


async def main():

    try:

        result = await asyncio.wait_for(
            tool_call(),
            timeout=3
        )

        print(result)

    except asyncio.TimeoutError:

        print("Tool timeout")
```

需要掌握：

- Task Timeout。
- Tool Timeout。
- Execution Timeout。
- Deadline Propagation。
- Cancellation。

### 6.5 实验四：任务取消

```python
async def long_task():

    try:

        while True:

            print("Running...")

            await asyncio.sleep(1)

    except asyncio.CancelledError:

        print("Task cancelled")

        raise


async def main():

    task = asyncio.create_task(long_task())

    await asyncio.sleep(3)

    task.cancel()

    try:

        await task

    except asyncio.CancelledError:

        print("Cancelled successfully")


asyncio.run(main())
```

> 特别注意：CancelledError 不应该被普通异常处理逻辑吞掉。

### 6.6 实验五：并行 Agent 执行

实现一个金融研究场景：

```text
              Supervisor
                   |
          +--------+--------+
          |        |        |
       Agent A  Agent B  Agent C
          |        |        |
       财务分析  行业分析  风险分析
          |        |        |
          +--------+--------+
                   |
                汇总报告
```

代码：

```python
async def financial_analysis():

    await asyncio.sleep(2)

    return "Financial Analysis"


async def industry_analysis():

    await asyncio.sleep(3)

    return "Industry Analysis"


async def risk_analysis():

    await asyncio.sleep(2)

    return "Risk Analysis"


async def main():

    results = await asyncio.gather(
        financial_analysis(),
        industry_analysis(),
        risk_analysis()
    )

    print(results)


asyncio.run(main())
```

进一步扩展：

- 部分 Agent 失败如何处理？
- 如何设置不同任务的超时时间？
- 如何取消剩余任务？
- 如何实现任务依赖？
- 如何控制并发 Agent 数量？

### 6.7 验收标准

- [ ] 能够熟练使用 asyncio。
- [ ] 能够实现异步任务调度。
- [ ] 能够控制并发数量。
- [ ] 能够实现超时和取消。
- [ ] 能够实现多个 Agent 并行执行。
- [ ] 能够处理异步执行中的异常。

---

## 七、Day 6：Checkpoint & Recovery

> 核心问题：Agent 执行到一半进程崩溃，如何恢复之前的任务？
>
> 这是 Agent Runtime 与普通 Chatbot 的重要区别之一。

考虑以下任务：

```text
用户：分析某上市公司并生成财务报告

Step 1：获取公司基本信息       SUCCESS
Step 2：获取资产负债表         SUCCESS
Step 3：计算财务指标           SUCCESS
Step 4：查询行业数据           RUNNING
Step 5：生成分析报告           PENDING
```

假设执行到 Step 4 时，Python 进程突然崩溃。

如果没有 Checkpoint：

```text
进程重启
   |
   v
之前执行状态全部丢失
   |
   v
重新执行整个任务
```

如果有 Checkpoint：

```text
进程重启
   |
   v
读取最近一次 Checkpoint
   |
   v
恢复 Agent State
   |
   v
定位未完成步骤
   |
   v
继续执行任务
```

### 7.1 学习 Checkpoint 机制

必须理解以下概念：

| 概念 | 含义 |
| --- | --- |
| Checkpoint | 某一时刻的执行状态快照 |
| Snapshot | 当前状态快照 |
| Recovery | 故障恢复 |
| Resume | 恢复执行 |
| Replay | 重新执行事件或步骤 |
| Idempotency | 幂等性 |
| Recovery Point | 恢复点 |
| Recovery Strategy | 恢复策略 |

重点区分：

- State：当前任务状态。
- Checkpoint：某个时间点保存的状态快照。
- Event Log：任务执行过程中发生的事件记录。

### 7.2 实现 Checkpoint Manager

首先定义 Checkpoint：

```python
# runtime/checkpoint_manager.py

from pydantic import BaseModel
from datetime import datetime, timezone
from uuid import uuid4


class Checkpoint(BaseModel):

    checkpoint_id: str = str(uuid4())

    task_id: str

    state: dict

    created_at: datetime = datetime.now(timezone.utc)
```

> 注意：实际代码中同样应对 ID 和时间字段使用 `default_factory`。

实现存储：

```python
import sqlite3


class CheckpointManager:

    def __init__(self, db_path="agent.db"):

        self.conn = sqlite3.connect(db_path)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                task_id TEXT,
                state_json TEXT,
                created_at TEXT
            )
        """)

        self.conn.commit()

    def save(self, checkpoint):

        self.conn.execute(
            """
            INSERT INTO checkpoints
            VALUES (?, ?, ?, ?)
            """,
            (
                checkpoint.checkpoint_id,
                checkpoint.task_id,
                checkpoint.model_dump_json(),
                checkpoint.created_at.isoformat()
            )
        )

        self.conn.commit()

    def load_latest(self, task_id):

        cursor = self.conn.execute(
            """
            SELECT state_json
            FROM checkpoints
            WHERE task_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (task_id,)
        )

        row = cursor.fetchone()

        if row is None:
            return None

        return Checkpoint.model_validate_json(row[0])
```

### 7.3 实现自动 Checkpoint

在 Agent 每执行完一个重要步骤之后保存状态。

```python
async def execute_step(
    state,
    step,
    checkpoint_manager
):

    result = await step.execute()

    state.observations.append(result)

    state.current_step += 1

    checkpoint = Checkpoint(
        task_id=state.task_id,
        state=state.model_dump()
    )

    checkpoint_manager.save(checkpoint)

    return state
```

思考：

1. 是否每一个 Token 都需要保存 Checkpoint？
2. 是否每次工具调用都需要保存？
3. 什么情况下应该保存？
4. Checkpoint 保存失败怎么办？
5. 如何避免 Checkpoint 数据过大？

建议初期采用：

- 每个关键步骤完成后保存。
- 每次工具执行成功后保存。
- 任务暂停时保存。
- 任务完成时保存。
- 发生可恢复异常时保存。

### 7.4 实现任务恢复

```python
async def resume_task(
    task_id,
    checkpoint_manager,
    agent
):

    checkpoint = checkpoint_manager.load_latest(
        task_id
    )

    if checkpoint is None:

        raise ValueError("Checkpoint not found")

    state = AgentState.model_validate(
        checkpoint.state
    )

    while state.current_step < len(state.plan):

        step = state.plan[state.current_step]

        await execute_step(
            state,
            step,
            checkpoint_manager
        )

    return state
```

这里需要进一步处理：

- 已经执行成功的步骤不能重复执行。
- 未完成步骤需要重新执行。
- 正在执行的工具调用可能存在副作用。
- 外部工具可能已经执行成功，但结果尚未写入 Checkpoint。

这就引出一个非常重要的概念：Exactly-once Execution 并不容易保证。

实际系统通常通过：

- 幂等键（Idempotency Key）。
- 执行记录。
- 状态事务。
- 工具调用结果持久化。
- 重试策略。

尽量实现业务层面的有效一次执行。

### 7.5 代码实践：模拟进程崩溃和恢复

编写一个任务：

```python
async def run_agent(state, checkpoint_manager):

    steps = [

        "获取公司信息",

        "获取财务数据",

        "计算财务指标",

        "查询行业数据",

        "生成财务报告"

    ]

    while state.current_step < len(steps):

        current = steps[state.current_step]

        print("Executing:", current)

        await asyncio.sleep(1)

        state.observations.append({
            "step": current,
            "status": "success"
        })

        state.current_step += 1

        checkpoint_manager.save(
            Checkpoint(
                task_id=state.task_id,
                state=state.model_dump()
            )
        )

        if state.current_step == 3:

            raise RuntimeError("Simulated crash")
```

实验过程：

```text
第一次运行
获取公司信息        SUCCESS
获取财务数据        SUCCESS
计算财务指标        SUCCESS

程序崩溃

第二次运行
加载 Checkpoint

获取公司信息        SKIPPED
获取财务数据        SKIPPED
计算财务指标        SKIPPED

查询行业数据        SUCCESS
生成财务报告        SUCCESS
```

### 7.6 验收标准

- [ ] 能够保存 Agent State。
- [ ] 能够保存 Checkpoint。
- [ ] 能够读取最近一次 Checkpoint。
- [ ] 能够模拟进程崩溃。
- [ ] 能够恢复未完成任务。
- [ ] 能够避免已完成步骤被重复执行。
- [ ] 能够处理 Checkpoint 与外部工具执行之间的一致性问题。

---

## 八、Day 7：综合项目——自研 Agent Runtime

> 本周最后一天，将前面六个模块组合起来，完成一个真正可运行的 Agent Runtime。

### 8.1 项目目标

实现一个支持以下能力的 Agent Runtime：

1. 多任务提交。
2. 异步任务调度。
3. 多 Agent 并发执行。
4. 任务状态管理。
5. 事件驱动。
6. Checkpoint 持久化。
7. 异常处理。
8. 任务取消。
9. 进程重启恢复。

### 8.2 最终架构

```text
                   Client
                     |
                     v
                AgentRuntime
                     |
          +----------+----------+
          |          |          |
      TaskManager  StateManager EventManager
          |          |          |
          +----------+----------+
                     |
                TaskScheduler
                     |
              ExecutionEngine
                     |
          +----------+----------+
          |          |          |
       Agent A    Agent B    Agent C
          |          |          |
          +----------+----------+
                     |
                ToolManager
                     |
               CheckpointManager
                     |
                  SQLite
```

### 8.3 最终项目目录

```text
agent_runtime/
│
├── runtime/
│   ├── runtime.py
│   ├── task_manager.py
│   ├── execution_engine.py
│   ├── task_scheduler.py
│   ├── state_manager.py
│   ├── event_manager.py
│   ├── checkpoint_manager.py
│   └── error_handler.py
│
├── agent/
│   ├── base_agent.py
│   ├── react_agent.py
│   └── research_agent.py
│
├── models/
│   ├── task.py
│   ├── state.py
│   ├── event.py
│   └── checkpoint.py
│
├── storage/
│   └── sqlite_store.py
│
├── tests/
│   ├── test_runtime.py
│   ├── test_scheduler.py
│   ├── test_state.py
│   ├── test_events.py
│   └── test_recovery.py
│
├── config.py
│
└── main.py
```

### 8.4 综合项目测试场景

| 测试编号 | 测试场景 | 预期结果 |
| --- | --- | --- |
| T1 | 提交一个 Agent 任务 | 正常执行 |
| T2 | 同时提交 10 个任务 | 异步调度 |
| T3 | 限制最大并发为 3 | 同时最多 3 个任务运行 |
| T4 | Agent 执行异常 | 任务标记 FAILED |
| T5 | 工具执行超时 | 触发超时处理 |
| T6 | 手动取消任务 | 任务标记 CANCELLED |
| T7 | 非法状态转换 | 拒绝转换 |
| T8 | Python 进程崩溃 | 可以恢复 |
| T9 | 已完成步骤重复恢复 | 不重复执行 |
| T10 | 多个事件订阅者 | 正常收到事件 |

---

## 九、本周 7 天逐日学习安排

建议每天投入 3～4 小时。

| 天数 | 学习主题 | 时间分配 | 当日交付物 |
| --- | --- | --- | --- |
| Day 1 | Runtime Architecture | 理论 1h + 编码 2h | Runtime 项目骨架 |
| Day 2 | Execution Engine | 理论 0.5h + 编码 2.5h | 执行引擎 |
| Day 3 | State Management | 理论 1h + 编码 2h | State Manager |
| Day 4 | Event System | 理论 0.5h + 编码 2.5h | Event Bus |
| Day 5 | Async Execution | 理论 1h + 编码 2h | 异步调度器 |
| Day 6 | Checkpoint & Recovery | 理论 1h + 编码 2h | 断点恢复机制 |
| Day 7 | 综合项目 | 编码 3h + 测试 1h | 完整 Agent Runtime |

### Day 1：Runtime Architecture

- 理解 Agent Loop 和 Runtime 的区别。
- 理解 Runtime 的模块划分。
- 学习 Python Protocol、ABC。
- 实现 BaseAgent。
- 实现 AgentRuntime。
- 创建项目目录。

验收：Runtime 能够接入不同 Agent 实现。

### Day 2：Execution Engine

- 学习 Task 生命周期。
- 学习 Task 数据模型。
- 实现 ExecutionEngine。
- 实现 Task Queue。
- 实现 Worker。
- 实现任务异常处理。

验收：能够提交多个任务并由 Worker 执行。

### Day 3：State Management

- 学习 Pydantic。
- 学习状态机。
- 实现 AgentState。
- 实现合法状态转换。
- 学习 SQLite。
- 实现状态持久化。

验收：能够保存和读取 Agent 执行状态。

### Day 4：Event System

- 学习 Event-driven Architecture。
- 学习 Pub/Sub。
- 实现 AgentEvent。
- 实现 EventBus。
- 实现异步事件订阅。
- 实现异常隔离。

验收：能够通过事件监听 Agent 的完整生命周期。

### Day 5：Async Execution

- 学习 Coroutine 和 Event Loop。
- 学习 asyncio.Task。
- 学习 gather 和 Queue。
- 学习 Semaphore 和 Lock。
- 实现并发执行。
- 实现超时和取消。

验收：同时执行 10 个 Agent 任务，最大并发数控制为 3。

### Day 6：Checkpoint & Recovery

- 理解 Checkpoint。
- 学习序列化。
- 实现 CheckpointManager。
- 实现自动保存。
- 模拟 Python 进程崩溃。
- 实现任务恢复。
- 测试幂等性。

验收：进程重启后可以从最近一次 Checkpoint 恢复。

### Day 7：综合项目

- 整合所有模块。
- 实现统一 Runtime 入口。
- 实现任务提交。
- 实现多任务调度。
- 实现状态持久化。
- 实现事件监控。
- 实现 Checkpoint 恢复。
- 编写 pytest 测试。

验收：完成一个可运行、可恢复、可测试的 Agent Runtime。

---

## 十、源码阅读：建议重点研究的开源项目

> 本周不建议大量阅读论文，重点是通过成熟框架的源码理解 Runtime 的设计思想。

### 10.1 LangGraph

[LangGraph](https://github.com/langchain-ai/langgraph)

重点学习状态管理、图执行、持久化和恢复机制。

建议阅读：

| 源码模块 | 重点理解 |
| --- | --- |
| libs/langgraph/langgraph/graph/state.py | StateGraph |
| libs/langgraph/langgraph/pregel/main.py | Pregel 执行机制 |
| libs/langgraph/langgraph/pregel/_loop.py | 执行循环 |
| libs/langgraph/langgraph/checkpoint/ | Checkpoint |
| libs/langgraph/langgraph/store/ | 长期状态存储 |

重点研究三个问题：

1. LangGraph 如何管理 Graph State？
2. 如何通过 Pregel 实现图执行？
3. 如何通过 Checkpointer 实现中断恢复？

### 10.2 Temporal

[Temporal](https://github.com/temporalio/temporal)

重点学习持久化执行、任务恢复和故障容错。

重点理解：

- Durable Execution。
- Workflow。
- Activity。
- Event History。
- Retry Policy。
- Workflow Recovery。

> Temporal 不只是 Agent 框架，而是持久化工作流执行系统。它的设计思想对企业级 Agent Runtime 非常有价值。

### 10.3 AutoGen

[Microsoft AutoGen](https://github.com/microsoft/autogen)

重点学习 Agent 生命周期、消息传递和异步执行。

重点理解：

- Agent Runtime。
- Message Passing。
- Agent Lifecycle。
- Async Execution。
- Multi-Agent Scheduling。

> 源码阅读优先级：LangGraph ＞ Temporal ＞ AutoGen。建议每个项目只研究本周涉及的机制，不要试图完整读完整个代码仓库。

---

## 十一、本周必须掌握的面试知识

以下问题是第二周的核心考核内容。

| 编号 | 面试问题 | 要达到的水平 |
| --- | --- | --- |
| 1 | Agent Loop 和 Agent Runtime 有什么区别？ | 能结合架构解释 |
| 2 | Agent Runtime 应该包含哪些模块？ | 能独立设计 |
| 3 | 如何设计 Agent Task 生命周期？ | 能画状态机 |
| 4 | Task 和 State 有什么区别？ | 能解释数据模型 |
| 5 | 为什么需要 Event-driven Architecture？ | 能解释解耦原理 |
| 6 | Event 和 State 有什么区别？ | 能结合执行流程解释 |
| 7 | asyncio 的底层执行机制是什么？ | 理解事件循环 |
| 8 | Coroutine、Task 和 Future 有什么区别？ | 能解释调度关系 |
| 9 | asyncio.gather 和 create_task 有什么区别？ | 能结合代码解释 |
| 10 | 如何限制 Agent 并发数量？ | 能实现 Semaphore |
| 11 | Agent 执行超时如何处理？ | 能实现超时和取消 |
| 12 | Agent 运行过程中如何保存状态？ | 能设计持久化机制 |
| 13 | Checkpoint 和 Event Log 有什么区别？ | 能解释恢复机制 |
| 14 | 如何实现 Agent 进程崩溃恢复？ | 能实现完整流程 |
| 15 | 如何避免恢复后重复调用工具？ | 能解释幂等性 |

其中最值得深入研究的是：

1. asyncio 事件循环与任务调度机制
2. Agent State 的持久化和状态一致性
3. Checkpoint、Replay 和 Recovery
4. Agent 工具调用的幂等性

> 这四部分是从简单 Agent 开发走向 Agent Runtime 工程设计的关键。
