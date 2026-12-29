# 第一周：Agent Loop & Planning 详细学习计划

> 上游路线：[PLAN-Agent学习路线.md](../../PLAN-Agent学习路线.md) · 第一阶段「Agent 核心机制」W1 · 后置：[第 2 周清单](../w2-agent-runtime/README.md)
>
> **W1 · Agent 核心机制** ｜ **代码驱动** ｜ **建议 7 天**

本周目标：从零实现一个具备自主推理、工具调用、任务规划、反思纠错能力的 Agent。

本周不使用 LangChain、LangGraph 等 Agent 框架，直接基于 Python + LLM API 实现 Agent Loop，理解 Agent 的底层运行机制。

学习结束后，你应该能够：

1. 理解 Chatbot、Workflow 和 Agent 的本质区别。
2. 掌握 ReAct 的 Thought-Action-Observation 执行机制。
3. 掌握 Function Calling 的底层交互协议。
4. 独立实现一个支持多轮工具调用的 Agent Loop。
5. 实现 Plan-and-Execute 任务规划架构。
6. 实现 Reflection、自我纠错和失败重试。
7. 能够分析 Agent 的执行轨迹，定位规划、工具调用和执行过程中的问题。

---

## 一、本周学习任务总览

| 天数 | 学习主题 | 核心代码实践 | 最终产出 |
| --- | --- | --- | --- |
| Day 1 | LLM 与 Agent 的区别 | Chatbot → Tool Agent | 基础对话系统 |
| Day 2 | ReAct 原理 | Thought-Action-Observation | ReAct Agent |
| Day 3 | Function Calling | Tool Registry + Dispatcher | 工具调用系统 |
| Day 4 | Agent Loop | 自主执行循环 + 状态机 | Agent Runtime V0 |
| Day 5 | Planning | Task Decomposition + Planner | 任务规划 Agent |
| Day 6 | Reflection | Self-Correction + Retry | 自我反思 Agent |
| Day 7 | 综合实战 | 整合所有模块 | 完整 Agent V1 |

建议每天学习 3～4 小时：

- 理论学习：30～45 分钟。
- 源码实现：1.5～2 小时。
- 实验与调试：45～60 分钟。
- 总结与验收：15～30 分钟。

---

## 二、Day 1：LLM 与 Agent 的区别

### 1.1 理解 LLM、Chatbot、Workflow、Agent

首先需要理解四种系统的区别。

**① LLM**

LLM 本质上是一个根据上下文预测下一个 Token 的模型。

$$P(x_{t+1} \mid x_1, x_2, \ldots, x_t)$$

例如：

```python
response = llm.generate(
    "什么是强化学习？"
)
```

模型接收输入，生成文本。

它本身不具备独立执行外部操作的能力。

**② Chatbot**

Chatbot 在 LLM 基础上增加了多轮对话管理。

```python
messages = [
    {"role": "system", "content": "你是一个AI助手"}
]

while True:
    user_input = input("User: ")

    messages.append({
        "role": "user",
        "content": user_input
    })

    response = llm.generate(messages)

    messages.append({
        "role": "assistant",
        "content": response
    })

    print(response)
```

重点理解：

- Message History。
- System Prompt。
- User Message。
- Assistant Message。
- Context Window。
- Multi-turn Conversation。

**③ Workflow**

Workflow 是预定义的任务执行流程。

例如：

```text
用户输入
   ↓
查询数据库
   ↓
调用计算模块
   ↓
生成报告
   ↓
返回结果
```

流程由开发人员提前确定。

**④ Agent**

Agent 的核心是让 LLM 根据当前状态自主决定下一步行动。

```text
用户输入
   ↓
LLM 分析任务
   ↓
选择行动
   ↓
执行工具
   ↓
观察执行结果
   ↓
LLM 再次决策
   ↓
继续行动 / 返回结果
```

核心区别：

| 维度 | Chatbot | Workflow | Agent |
| --- | --- | --- | --- |
| 是否调用 LLM | 是 | 可选 | 是 |
| 是否使用工具 | 可选 | 是 | 是 |
| 是否自主决策 | 弱 | 否 | 是 |
| 是否动态调整步骤 | 弱 | 通常否 | 是 |
| 是否根据结果继续行动 | 有限 | 预定义 | 是 |

> 重点：Agent 不等于 Function Calling。Agent 的核心是基于环境反馈进行多轮决策。

### 1.2 实现第一个 Chatbot

技术栈：

- Python 3.11+
- OpenAI SDK 兼容接口
- Pydantic
- dotenv

建议使用统一的 LLM 调用封装，后续方便切换 Qwen、DeepSeek 等模型。

安装：

```bash
pip install openai pydantic python-dotenv
```

项目目录：

```text
agent-learning/
    ├── .env
    ├── config.py
    ├── llm.py
    ├── chatbot.py
    └── main.py
```

`.env`：

```env
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://your-api-endpoint/v1
LLM_MODEL=your-model
```

`llm.py`：

```python
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL")
)

MODEL = os.getenv("LLM_MODEL")


def chat(messages, **kwargs):
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        **kwargs
    )

    return response
```

`chatbot.py`：

```python
from llm import chat


class ChatBot:

    def __init__(self):
        self.messages = [
            {
                "role": "system",
                "content": "你是一个专业的大模型技术助手。"
            }
        ]

    def run(self, user_input):

        self.messages.append({
            "role": "user",
            "content": user_input
        })

        response = chat(self.messages)

        answer = response.choices[0].message.content

        self.messages.append({
            "role": "assistant",
            "content": answer
        })

        return answer
```

`main.py`：

```python
from chatbot import ChatBot

bot = ChatBot()

while True:
    query = input("User: ")

    if query == "exit":
        break

    print("Assistant:", bot.run(query))
```

### 1.3 进阶实验：Chatbot 与 Agent 的区别

设计三个任务：

1. 计算 2025 年金融行业的收入增长率。
2. 查询某企业的财务数据，再计算同比增长率。
3. 查询企业财报，计算增长率，并根据结果判断经营趋势。

观察：

- 哪些任务只需要模型生成文本？
- 哪些任务需要外部工具？
- 哪些任务需要根据工具返回结果继续决策？

**Day 1 验收标准**

- [ ] 能够独立实现多轮 Chatbot。
- [ ] 理解 Message、Role、Context 的关系。
- [ ] 能够解释 Chatbot、Workflow、Agent 的区别。
- [ ] 能够说明为什么 Agent 需要执行循环。

---

## 三、Day 2：ReAct 原理

### 核心知识点

ReAct 是 Agent 中非常重要的基础范式。

ReAct = Reasoning + Acting。

核心思想：模型通过推理决定行动，通过行动获取环境反馈，再根据反馈进行下一轮推理。

### 2.1 学习 ReAct 的执行机制

理解以下三个核心概念。

**Thought**：模型根据当前上下文分析下一步应该做什么。

例如：

```text
用户：
查询腾讯 2025 年营收同比增长率。

Thought：
我需要先获取腾讯 2025 年和 2024 年的营业收入，
然后计算同比增长率。
```

**Action**：模型选择执行一个动作。

```json
{
    "tool": "get_revenue",
    "arguments": {
        "company": "腾讯",
        "year": 2025
    }
}
```

**Observation**：工具执行后，将结果返回给模型。

```text
Observation：
腾讯 2025 年营收为 6600 亿元。
```

接下来模型继续推理：

```text
Thought：
已经获得 2025 年营收，
还需要获得 2024 年营收。
```

如此反复，直到任务完成。

### 2.2 掌握 ReAct 完整流程

```text
User Query

查询企业营收增长率

Thought

分析任务，选择下一步行动

Action

调用财务数据工具

Observation

获取工具执行结果

再次进入 Thought

根据 Observation 决定下一步

重复执行，直到完成任务或触发退出条件。
```

需要重点理解：

1. 为什么 Thought 需要依赖 Observation？
2. 为什么不能一次性生成全部 Action？
3. 工具执行失败后，模型应该如何调整策略？
4. 多轮推理过程中如何维护上下文？

### 2.3 代码实践：手动实现 ReAct Agent

建立目录：

```text
agent-learning/
    ├── llm.py
    ├── tools.py
    ├── react_agent.py
    └── main.py
```

先实现两个简单工具。

`tools.py`：

```python
def calculator(expression: str):
    """
    简单计算器
    """
    return eval(expression)


def get_company_revenue(company: str, year: int):
    """
    模拟企业营收查询
    """
    data = {
        ("腾讯", 2024): 6600,
        ("腾讯", 2025): 7200
    }

    return data.get((company, year))
```

> 注意：这里的 `eval` 只适合本地教学演示。后续应该替换成安全的数学表达式解析器。

`react_agent.py`：

```python
from llm import chat
from tools import calculator, get_company_revenue


class ReActAgent:

    def __init__(self):
        self.messages = [
            {
                "role": "system",
                "content": """
你是一个ReAct Agent。

你需要按照以下流程执行：

1. 分析用户任务。
2. 决定是否需要调用工具。
3. 如果需要工具，按照指定格式输出ACTION。
4. 根据工具执行结果继续推理。
5. 完成任务后输出FINAL。

工具：

calculator(expression)
get_company_revenue(company, year)

ACTION格式：
ACTION: tool_name
ARGS: {"key": "value"}

最终答案格式：
FINAL: answer

不要在工具参数中使用未定义的变量。
"""
            }
        ]

    def execute_tool(self, tool_name, args):

        if tool_name == "calculator":
            return calculator(**args)

        elif tool_name == "get_company_revenue":
            return get_company_revenue(**args)

        return "Unknown tool"

    def run(self, query):

        self.messages.append({
            "role": "user",
            "content": query
        })

        for step in range(10):

            response = chat(self.messages)

            answer = response.choices[0].message.content

            print(f"\nStep {step + 1}")
            print(answer)

            self.messages.append({
                "role": "assistant",
                "content": answer
            })

            if answer.startswith("FINAL:"):
                return answer

            # 此处需要解析 ACTION 和 ARGS，
            # 并执行工具、添加 Observation。
            # Day 2 的核心练习就是完成这个部分。

        return "达到最大执行步数"
```

你需要自己完成：

- ACTION 解析。
- ARGS JSON 解析。
- 工具分发。
- Observation 注入。
- FINAL 识别。
- 异常处理。

建议使用 Pydantic 定义 Action 数据结构，而不是长期依赖字符串解析。

例如：

```python
from pydantic import BaseModel
from typing import Any


class AgentAction(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
```

### 2.4 进阶实验：观察 Agent 的推理轨迹

测试：

```text
查询腾讯2025年营收，并计算同比增长率。
```

预期执行轨迹：

```text
Step 1:
Thought: 获取2025年营收
Action: get_company_revenue(腾讯, 2025)

Observation: 7200

Step 2:
Thought: 获取2024年营收
Action: get_company_revenue(腾讯, 2024)

Observation: 6600

Step 3:
Thought: 计算同比增长率
Action: calculator((7200-6600)/6600*100)

Observation: 9.09

Step 4:
Final:
腾讯2025年营收同比增长约9.09%。
```

> 注意：这是预期行为示例，不应要求模型每次都生成完全相同的轨迹。

**Day 2 验收标准**

- [ ] 理解 Thought、Action、Observation。
- [ ] 能够独立实现 ReAct Agent。
- [ ] 能够支持连续调用多个工具。
- [ ] 能够把工具结果重新注入模型上下文。
- [ ] 能够记录完整的 Agent Trajectory。

---

## 四、Day 3：Function Calling

> 必须掌握：这是从 ReAct 原理进入实际 Agent 开发的关键环节。

### 3.1 理解 Function Calling

Function Calling 是模型与外部工具之间的一种结构化交互机制。

注意：Function Calling 并不是模型直接执行 Python 函数，而是模型输出结构化的工具调用请求，由外部 Runtime 执行。

典型流程：

```text
User
 ↓
LLM
 ↓
Tool Call
 ↓
Agent Runtime
 ↓
Execute Python Function
 ↓
Tool Result
 ↓
LLM
 ↓
Final Answer
```

需要掌握的核心概念：

- Tools Schema。
- Function Name。
- Function Description。
- Parameters。
- JSON Schema。
- Tool Call ID。
- Tool Result。
- Tool Choice。
- Parallel Tool Calling。

### 3.2 学习 OpenAI Tool Calling 协议

工具定义：

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_company_revenue",
            "description": "查询企业指定年份的营业收入",
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {
                        "type": "string",
                        "description": "企业名称"
                    },
                    "year": {
                        "type": "integer",
                        "description": "年份"
                    }
                },
                "required": ["company", "year"],
                "additionalProperties": False
            }
        }
    }
]
```

重点理解：为什么需要 JSON Schema？

因为模型需要知道：

- 有哪些工具可以使用。
- 每个工具的用途。
- 每个工具需要什么参数。
- 参数类型是什么。
- 哪些参数是必填项。

### 3.3 实现 Tool Registry

不要把所有工具写死在 Agent 的 if-else 中，应该实现一个工具注册中心。

`tool_registry.py`：

```python
class ToolRegistry:

    def __init__(self):
        self.tools = {}

    def register(self, name, func, schema):
        self.tools[name] = {
            "function": func,
            "schema": schema
        }

    def execute(self, name, arguments):

        if name not in self.tools:
            raise ValueError(f"Unknown tool: {name}")

        tool = self.tools[name]

        return tool["function"](**arguments)

    def get_schemas(self):
        return [
            tool["schema"]
            for tool in self.tools.values()
        ]
```

注册工具：

```python
registry = ToolRegistry()

registry.register(
    name="calculator",
    func=calculator,
    schema=calculator_schema
)

registry.register(
    name="get_company_revenue",
    func=get_company_revenue,
    schema=revenue_schema
)
```

### 3.4 实现 Function Calling

以下示例使用 OpenAI SDK 兼容的 Chat Completions 工具调用接口。

```python
from llm import client, MODEL
from tool_registry import registry


def run_function_calling(query):

    messages = [
        {
            "role": "system",
            "content": "你是一个金融分析Agent。"
        },
        {
            "role": "user",
            "content": query
        }
    ]

    for _ in range(10):

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=registry.get_schemas(),
            tool_choice="auto"
        )

        message = response.choices[0].message

        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            return message.content

        for tool_call in message.tool_calls:

            name = tool_call.function.name

            import json
            arguments = json.loads(
                tool_call.function.arguments
            )

            result = registry.execute(name, arguments)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(
                    {"result": result},
                    ensure_ascii=False
                )
            })

    return "超过最大调用次数"
```

重点理解：

```python
messages.append({
    "role": "tool",
    "tool_call_id": tool_call.id,
    "content": result
})
```

这里为什么需要 `tool_call_id`？

因为模型可能在一次响应中发出多个工具调用，需要通过 ID 将工具结果与对应的调用请求关联起来。

### 3.5 进阶：Parallel Tool Calling

例如用户要求：

```text
查询腾讯和阿里巴巴2025年的营收，并比较两家企业。
```

模型可能一次返回：

```text
Tool Call 1:
get_company_revenue(腾讯, 2025)

Tool Call 2:
get_company_revenue(阿里巴巴, 2025)
```

这两个工具调用互相独立，可以并发执行。

学习：

```python
import asyncio


async def execute_tool_async(tool_call):

    return await asyncio.to_thread(
        registry.execute,
        tool_call.function.name,
        json.loads(tool_call.function.arguments)
    )


async def execute_parallel(tool_calls):

    results = await asyncio.gather(
        *[
            execute_tool_async(call)
            for call in tool_calls
        ],
        return_exceptions=True
    )

    return results
```

进一步思考：

- 哪些工具可以并发执行？
- 哪些工具存在依赖关系？
- 如何控制并发数量？
- 一个工具失败是否应该影响其他工具？

**Day 3 验收标准**

- [ ] 能够定义符合 JSON Schema 的工具。
- [ ] 能够实现 Tool Registry。
- [ ] 能够完成完整的 Function Calling 流程。
- [ ] 能够正确处理 Tool Call ID。
- [ ] 能够实现并行工具调用。
- [ ] 理解模型决策和工具执行之间的职责边界。

---

## 五、Day 4：Agent Loop

> 本周最重要的代码实践。Day 2 解决了 ReAct 的原理，Day 3 解决了工具调用，Day 4 将两者整合，构建真正的 Agent Loop。

### 4.1 理解 Agent Loop

Agent Loop 本质上是一个循环决策与执行系统。

可以抽象成：

$$S_{t+1} = F(S_t, A_t, O_t)$$

其中：

- $S_t$：当前 Agent 状态。
- $A_t$：LLM 决定的行动。
- $O_t$：工具返回的观察结果。
- $F$：状态更新函数。

整体流程：

```text
             User Task
                 |
                 v
            Agent State
                 |
                 v
             LLM Policy
                 |
                 v
            Action Decision
                 |
          +------+------+
          |             |
       Tool Call      Final
          |             |
          v             v
     Tool Execution   Finished
          |
          v
      Observation
          |
          v
      Update State
          |
          +------> LLM Policy
```

### 4.2 理解 Agent 状态管理

不要只使用一个 messages 数组管理所有状态，建议定义 AgentState：

```python
from pydantic import BaseModel, Field
from typing import Any


class AgentState(BaseModel):

    task_id: str

    messages: list[dict[str, Any]] = Field(
        default_factory=list
    )

    step: int = 0

    max_steps: int = 10

    finished: bool = False

    final_answer: str | None = None

    tool_call_count: int = 0

    error_count: int = 0
```

为什么需要独立的 AgentState？

因为 Agent 不仅需要保存对话历史，还需要管理：

- 执行步数。
- 任务状态。
- 工具调用次数。
- 错误次数。
- 最终答案。
- 当前执行阶段。

这也是后续 W2 Agent Runtime 的基础。

### 4.3 实现 Agent Loop

`agent.py`：

```python
class Agent:

    def __init__(self, llm, registry):
        self.llm = llm
        self.registry = registry

    def run(self, state):

        while not state.finished:

            if state.step >= state.max_steps:
                state.final_answer = "超过最大执行步数"
                break

            state.step += 1

            # 1. 调用模型
            response = self.llm(
                messages=state.messages,
                tools=self.registry.get_schemas()
            )

            message = response.choices[0].message

            # 2. 保存模型响应
            state.messages.append(
                message.model_dump(exclude_none=True)
            )

            # 3. 判断是否调用工具
            if message.tool_calls:

                for call in message.tool_calls:

                    try:
                        result = self.registry.execute(
                            call.function.name,
                            json.loads(
                                call.function.arguments
                            )
                        )

                        state.tool_call_count += 1

                    except Exception as e:
                        result = {
                            "error": str(e)
                        }

                        state.error_count += 1

                    # 4. 注入 Observation
                    state.messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(
                            result,
                            ensure_ascii=False
                        )
                    })

            else:

                # 5. 结束任务
                state.final_answer = message.content
                state.finished = True

        return state
```

这是一个最小版本，实际实现还需要增加工具参数校验、超时、取消、调用次数限制和异常分类。

### 4.4 学习状态机

高级 Agent 工程师需要理解有限状态机（FSM）。

定义状态：

```text
IDLE
  |
  v
THINKING
  |
  v
ACTING
  |
  v
OBSERVING
  |
  +----> THINKING
  |
  v
FINISHED
```

异常情况下：

```text
ACTING -> ERROR -> RETRY / FAILED
```

可以使用 Python Enum：

```python
from enum import Enum


class AgentStatus(Enum):

    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    FINISHED = "finished"
    FAILED = "failed"
```

进一步实现状态转移检查：

```python
TRANSITIONS = {
    AgentStatus.IDLE: {
        AgentStatus.THINKING
    },
    AgentStatus.THINKING: {
        AgentStatus.ACTING,
        AgentStatus.FINISHED
    },
    AgentStatus.ACTING: {
        AgentStatus.OBSERVING,
        AgentStatus.FAILED
    },
    AgentStatus.OBSERVING: {
        AgentStatus.THINKING,
        AgentStatus.FAILED
    }
}
```

> 这里需要注意：状态机是执行控制层，LLM 是决策层。不能让模型随意修改 Runtime 的内部状态。

### 4.5 必须实现的执行约束

| 机制 | 作用 | 实现方式 |
| --- | --- | --- |
| Max Steps | 限制最大推理轮数 | step counter |
| Timeout | 限制执行时间 | asyncio.wait_for |
| Max Tool Calls | 限制工具调用次数 | tool counter |
| Retry | 工具失败重试 | retry decorator |
| Exit Condition | 任务结束条件 | finished flag |
| Error Handling | 统一处理异常 | try/except |
| Cancellation | 主动取消任务 | asyncio.Task |

**Day 4 验收标准**

- [ ] 独立实现 Agent Loop。
- [ ] 实现 AgentState。
- [ ] 实现状态机。
- [ ] 支持多轮工具调用。
- [ ] 支持最大执行步数。
- [ ] 支持异常处理和失败退出。
- [ ] 能够记录每一轮执行状态。

---

## 六、Day 5：Planning

> 高级 Agent 核心能力。Planning 是 Agent 从简单工具调用走向复杂任务执行的重要能力。

### 5.1 学习 Task Decomposition

Task Decomposition = 将复杂任务拆解为多个可执行子任务。

例如：

```text
用户任务：
分析腾讯2025年财报，并判断企业经营情况。

Agent 应该将其拆解为：
Task 1：获取腾讯2025年财报
Task 2：提取营业收入
Task 3：提取净利润
Task 4：计算营收同比增长率
Task 5：计算净利润同比增长率
Task 6：分析经营情况
Task 7：生成分析报告
```

重点掌握：

- Task Decomposition。
- Subtask Generation。
- Task Dependency。
- Execution Order。
- Dynamic Planning。
- Plan Revision。

### 5.2 学习三种 Planning 架构

**① ReAct**

模型每次根据当前状态决定下一步行动。

```text
Think → Act → Observe → Think
```

优点：灵活。

缺点：复杂任务容易陷入局部决策，缺乏全局规划。

**② Plan-and-Execute**

先制定完整计划，再逐步执行。

```text
User Task
    |
    v
  Planner
    |
    v
  Task Plan
    |
    v
  Executor
    |
    v
  Result
```

优点：

- 有全局规划。
- 执行过程容易跟踪。
- 便于分析失败原因。

缺点：

- 初始计划可能不准确。
- 执行过程中环境变化时需要重新规划。

**③ LLM Compiler / DAG Planning**

复杂任务可以进一步抽象为任务依赖图。

例如：

```text
             Root Task
                 |
          +------+------+
          |             |
        Task A        Task B
          |             |
          v             v
        Task C        Task D
          |             |
          +------+------+
                 |
                 v
              Task E
```

A 和 B 可以并行，C 和 D 依赖各自的前置任务，E 等待两条分支完成。

重点学习：

- DAG。
- Dependency Graph。
- Topological Sorting。
- Parallel Execution。
- Critical Path。

> 本周先掌握顺序任务规划，DAG 并行调度作为进阶内容。

### 5.3 实现 Planner

定义任务结构：

```python
from pydantic import BaseModel
from typing import Literal


class SubTask(BaseModel):

    task_id: int

    description: str

    status: Literal[
        "pending",
        "running",
        "completed",
        "failed"
    ] = "pending"

    dependencies: list[int] = []
```

Planner：

```python
def create_plan(llm, task):

    prompt = f"""
请将下面任务拆解为可以独立执行的子任务。

要求：
1. 子任务具有明确目标。
2. 每个任务尽可能原子化。
3. 标明任务之间的依赖关系。
4. 不要生成重复任务。

任务：
{task}

请返回符合JSON Schema的任务列表。
"""

    result = llm.generate_structured(
        prompt=prompt,
        schema=list[SubTask]
    )

    return result
```

> 这里的 `generate_structured` 是需要自行封装的接口，具体可使用模型支持的 Structured Outputs 或 Pydantic 解析实现。

### 5.4 实现 Executor

```python
class PlanExecutor:

    def __init__(self, agent):
        self.agent = agent

    def execute(self, tasks):

        results = {}

        for task in tasks:

            # 检查依赖
            for dep in task.dependencies:
                if dep not in results:
                    raise ValueError(
                        f"Dependency {dep} not completed"
                    )

            task.status = "running"

            result = self.agent.run(
                task.description
            )

            results[task.task_id] = result

            task.status = "completed"

        return results
```

> 这是顺序执行的教学版。生产版本还需要检查依赖任务是否真正成功，并支持失败传播、重试和计划调整。

### 5.5 实现 Dynamic Planning

真正的 Agent 不能完全依赖初始计划。

例如：

```text
原始计划：
Task 1：查询企业营收
Task 2：计算增长率
Task 3：生成报告

执行 Task 1 失败。

Agent 应该：
1. 分析失败原因。
2. 判断是否存在替代数据源。
3. 修改执行计划。
4. 重新执行。
```

建议增加一个：

```python
def revise_plan(current_plan, execution_result):
    """
    根据执行结果重新生成任务计划
    """
    ...
```

重点研究：

- Replanning。
- Plan Refinement。
- Failure-driven Planning。
- Adaptive Planning。

**Day 5 验收标准**

- [ ] 理解 ReAct 和 Plan-and-Execute 的区别。
- [ ] 能够实现 Planner。
- [ ] 能够实现 Task Decomposition。
- [ ] 能够管理子任务状态。
- [ ] 能够处理任务依赖。
- [ ] 能够根据执行失败重新规划。

---

## 七、Day 6：Reflection

> 重点掌握。Reflection 的核心思想是：让 Agent 对自己的执行结果进行检查，识别错误，并根据反馈调整下一步行动。

注意区分 Reflection 和普通的多轮推理。

普通推理是：

```text
分析 → 行动 → 观察 → 再分析
```

Reflection 则强调：

```text
执行 → 评价 → 识别错误 → 修改策略 → 重新执行
```

### 6.1 学习 Reflection 的三种机制

**① Self-Reflection**

模型对自己的结果进行评价。

例如：

```text
原始答案：
腾讯2025年营收同比增长9.09%。

Reflection：
计算结果是否正确？
使用的营收数据是否可靠？
是否存在计算错误？
是否遗漏了关键条件？
```

**② Self-Correction**

根据评价结果修改答案或行动。

```text
发现错误：
2024年营收数据错误。

Correction：
重新查询2024年财务数据。
```

**③ Retry**

当工具调用失败时，根据错误信息重新执行。

例如：

```text
第一次：
get_revenue("腾讯", "2025")

错误：
year 参数必须是 integer。

第二次：
get_revenue("腾讯", 2025)

执行成功。
```

需要理解：

- Retry 和 Reflection 的区别。
- Error Classification。
- Retry Policy。
- Exponential Backoff。
- Max Retry。
- Self-Correction。
- Verification。

### 6.2 实现 Reflection 模块

```python
class Reflection:

    def __init__(self, llm):
        self.llm = llm

    def evaluate(self, task, answer):

        prompt = f"""
请检查下面任务的执行结果。

任务：
{task}

执行结果：
{answer}

请分析：
1. 是否完成任务？
2. 是否存在事实错误？
3. 是否存在逻辑错误？
4. 是否存在计算错误？
5. 是否需要重新执行？

返回JSON：
{{
    "passed": true,
    "errors": [],
    "suggestions": []
}}
"""

        return self.llm.generate_structured(prompt)
```

### 6.3 实现 Self-Correction Loop

```python
class ReflectiveAgent:

    def __init__(self, agent, reflection):
        self.agent = agent
        self.reflection = reflection

    def run(self, task, max_attempts=3):

        current_task = task

        for attempt in range(max_attempts):

            # 执行任务
            result = self.agent.run(current_task)

            # 评价结果
            evaluation = self.reflection.evaluate(
                task,
                result
            )

            if evaluation["passed"]:
                return result

            # 修改任务要求
            current_task = f"""
原始任务：
{task}

上次执行结果：
{result}

发现的问题：
{evaluation['errors']}

修改建议：
{evaluation['suggestions']}

请重新完成任务。
"""

        return result
```

> 上述代码是最小示例。注意，不能简单地把 LLM 自评为 `passed=true` 当成任务正确的证据。对于金融计算、数据库查询、代码执行等任务，应该尽可能引入独立的 Rule-based Verifier。

### 6.4 进阶：Reflection 与 Verifier 结合

建议采用以下架构：

```text
          Agent Execution
                 |
                 v
            Final Result
                 |
                 v
             Verifier
                 |
          +------+------+
          |             |
        Pass          Fail
          |             |
          v             v
       Finished      Reflection
                        |
                        v
                   Error Analysis
                        |
                        v
                   Self-Correction
                        |
                        v
                   Agent Retry
```

Verifier 负责判断结果是否满足客观条件，Reflection 负责分析问题和提出修改方案。

**Day 6 验收标准**

- [ ] 理解 Reflection 和 Retry 的区别。
- [ ] 实现 Reflection 模块。
- [ ] 实现 Self-Correction Loop。
- [ ] 实现最大重试次数。
- [ ] 能够区分工具错误、规划错误、执行错误。
- [ ] 能够使用独立 Verifier 验证任务结果。

---

## 八、Day 7：综合实战——金融分析 Agent

> 本周毕业项目。前六天的代码全部整合，完成一个金融分析 Agent。

### 8.1 项目目标

用户输入：

```text
分析腾讯2025年的经营情况，
查询营收和净利润，
计算同比增长率，
最后生成一份简短的财务分析报告。
```

Agent 自主完成：

1. 理解用户任务。
2. 制定任务计划。
3. 查询企业财务数据。
4. 计算同比增长率。
5. 验证计算结果。
6. 分析数据。
7. 生成报告。

### 8.2 项目架构

```text
                  User Query
                      |
                      v
                 Agent Planner
                      |
                      v
                  Task Plan
                      |
                      v
                 Agent Runtime
                      |
              +-------+-------+
              |               |
              v               v
          Tool Registry    Agent State
              |
      +-------+-------+
      |       |       |
      v       v       v
    SQL    Search  Calculator
      |       |       |
      +-------+-------+
              |
              v
         Observation
              |
              v
          Agent Loop
              |
              v
          Reflection
              |
              v
           Verifier
              |
       +------+------+
       |             |
     Pass          Fail
       |             |
       v             v
    Final       Replanning
       |
       v
    Report
```

### 8.3 推荐项目目录

```text
financial-agent/
│
├── main.py
│
├── config.py
│
├── llm/
│   ├── client.py
│   └── structured_output.py
│
├── agent/
│   ├── agent.py
│   ├── state.py
│   ├── loop.py
│   ├── planner.py
│   ├── executor.py
│   └── reflection.py
│
├── tools/
│   ├── registry.py
│   ├── calculator.py
│   ├── financial_data.py
│   └── schemas.py
│
├── evaluation/
│   ├── verifier.py
│   └── trajectory.py
│
└── tests/
    ├── test_agent.py
    ├── test_tools.py
    └── test_planner.py
```

### 8.4 本周必须实现的核心功能

| 功能 | 实现要求 | 优先级 |
| --- | --- | --- |
| Chatbot | 多轮对话 | P0 |
| ReAct | Thought-Action-Observation | P0 |
| Function Calling | 结构化工具调用 | P0 |
| Tool Registry | 动态注册和调用工具 | P0 |
| Agent Loop | 自主多轮执行 | P0 |
| Agent State | 状态维护 | P0 |
| Max Steps | 最大执行步数 | P0 |
| Planner | 任务分解 | P0 |
| Reflection | 自我反思 | P0 |
| Retry | 错误重试 | P0 |
| Verifier | 结果验证 | P1 |
| Parallel Tool Calling | 并发工具调用 | P1 |
| DAG Planning | 任务依赖图 | P2 |
