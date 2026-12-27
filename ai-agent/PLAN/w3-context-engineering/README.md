# 第 3 周 · Context Engineering ｜ 自学课程清单

> 上游路线：[PLAN-Agent学习路线.md](../../PLAN-Agent学习路线.md) · 第一阶段「Agent 核心机制」第 3 周 · 前置：[第 1 周清单](../w1-agent-loop-planning/README.md) · [第 2 周清单](../w2-agent-runtime/README.md)
>
> **一句话目标**：在第 2 周 Runtime 的「调模型之前」与「工具返回之后」各插一层自己写的机制——每一步由分层 Context Builder 按预算装配模型看到的内容，过了水位就做可回溯的结构化压缩；大输出落盘只留指针；长期记忆能写、能查、能更新、能忘；子 Agent 在独立上下文里干活、只回传结论。最后用一个原始历史约为可用预算 5～6 倍的长任务证明：约束不丢、步骤不重复。
> **时间预算**：约 13h ＝ 工作日 5 × 1.25～1.5h（原理阅读 + 把零件造好）＋ 周末 2 × 3h（集成 + 压测 + 跨会话实验）＋ 40min 复盘。本周概念密度是前三周里最高的，标了「选做」的可整段跳过，动手项不要跳。
> **铁律**：继续裸写。Context Builder、Compaction、记忆的存储 / 检索 / 遗忘、子 Agent 委派全部自己实现，**不许**用 LangGraph 的 `trim_messages` / summarization node / `InMemoryStore`、Letta / Mem0 之类的记忆框架、Claude Agent SDK 的 context editing / memory tool / subagents 代写——它们只出现在 Day 7 的「对照阅读」里。本周新增依赖只有 `tiktoken`；检索用关键词即可，要用向量时只加 `numpy`。
> **前置条件**：第 2 周的 `code/` 能跑、`pytest` 全绿；`Runtime.start()` 能跑完一个带工具调用的任务并留下 `.events.jsonl`；`ToolPipeline` 的 7 个阶段已拆开。第 2 周自评没到 ③ 的验收项先补（见第 2 周清单 §7）。

---

## 0. 环境准备（周日前完成，≤ 30 分钟）

- [ ] 在第 2 周的虚拟环境里 `pip install tiktoken`；首次调用会联网下载编码表，离线环境设 `TIKTOKEN_CACHE_DIR` 指向一个本地目录
- [ ] 把第 2 周代码拷进本周目录演进，前两周目录保持冻结：`cp -r ../w2-agent-runtime/code ./code`；前两周的测试要继续全绿
- [ ] 记下你所用模型的三个数并写进配置：**窗口大小**、**单次最大输出**、接口是否支持**前缀缓存**。模型不变（同第 1、2 周），保证 Trace 可比
- [ ] Token 估算口径先想清楚：`tiktoken` 只有 OpenAI 系的编码表（`cl100k_base` / `o200k_base`），对其他模型只是**近似**。本周的做法是「tiktoken 估 + 用接口返回的 `usage.prompt_tokens` 校准一个系数」——不追求精确，追求稳定且可复现
- [ ] `.gitignore` 追加 `memory/*.db*`、`checkpoints/*.db*`（沿用）、`workspace/`、`__pycache__/`
- [ ] Windows 提醒（沿用）：`PYTHONUTF8=1`；文件读写一律 `encoding="utf-8"`
- [ ] 建好周目录：

```
PLAN/w3-context-engineering/
├── README.md        ← 本清单
├── notes.md         ← 每周固定动作里的笔记（见 §7）
├── code/            ← agent/ + runtime/（第 2 周带来）+ context/ + memory/ + subagent/（本周新增）+ tasks/ + tests/
├── traces/          ← 事件流留档 + archive/（被压缩掉的原始消息片段）
├── checkpoints/     ← SQLite 文件 runtime.db（.gitignore）
├── memory/          ← 长期记忆库（数据不是代码；放在 workspace/ 之外，Agent 的文件工具碰不到）
└── workspace/       ← Agent 的工作空间：data/ logs/ notes/ artifacts/ out/
```

---

## 1. 本周结束时要能做到（验收）

| # | 验收项 | 证据 |
| --- | --- | --- |
| A | 长任务压测（原始历史 ≥ 预算的 3 倍）下，Agent **不丢核心约束、不重复已完成步骤** | C2 的判定报告：约束保持率 8/8、重复读取 0 次；Trace 里 `context_assembled` 的最大上下文 ≤ 预算、`compaction` 事件 ≥ 3 次 |
| B | 能解释「把所有历史都塞给模型」和「盲目摘要全部历史」各自的失败模式 | 用 §5.3 三臂对照的数据回答（Token 总量、约束保持率、探针正确率），不是背结论 |
| C | 演示一个 Sub-Agent 场景：子 Agent 内部消耗大量上下文，主 Agent 只接收精简结论与文件引用 | C6 的嵌套 Trace：子 Run 累计 prompt tokens ≥ 主 Run 因该结果增加的 Token 的 10 倍；简报里有用户约束原话 |

自评等级沿用总路线的 ①～④（见 §7）。

---

## 2. 一周日程总览

| Day | 主题 | 时长 | 当日产出 | 对应总路线「实践」 |
| --- | --- | --- | --- | --- |
| 1（周一） | 上下文是稀缺资源：退化、预算与度量 | 1.25～1.5h | `context/tokens.py`（估算 + 校准）+ C1 预算画像 | ① 的前半 |
| 2（周二） | 分层上下文装配器（Context Builder） | 1.25～1.5h | `history.py` + `builder.py`：稳定顺序、exchange 单元裁剪、单测 | ① |
| 3（周三） | Context Compaction + 文件系统作为工作空间 | 1.5h | 摘要 Schema、`validate_summary`、`offload.py`、单测 | ②、④ 的前半 |
| 4（周四） | 记忆体系 Ⅰ：四类记忆、短期 / 长期、写入策略 | 1.25～1.5h | `MemoryRecord` / `MemoryStore` 接口 + `store.py` 的写入 / 去重 | ③ 的前半 |
| 5（周五） | 记忆体系 Ⅱ：检索、更新、遗忘 + Sub-Agent 上下文隔离 | 1.5h | `retriever.py` 打分 + 单测；Sub-Agent 契约（纸面） | ③ 的后半、④ 的后半 |
| 6（周六） | 集成 Ⅰ：装配 + 落盘 + 压缩接入 Runtime，长任务压测 | 3h | C3、C2 跑通；`context_assembled` / `offload` / `compaction` 事件 | ①②④ |
| 7（周日） | 集成 Ⅱ：长期记忆 + 跨会话 + Sub-Agent + 三臂对照 + 复盘 | 3h + 40min | C4～C6、§5.3 对照表、Trace 留档、`notes.md`、git tag `w3-context-engineering` | ③④⑤ |

「对应总路线实践」的编号：① 分层 Context Builder　② Context Compaction　③ 长期记忆模块　④ 工作空间文件系统 + 子 Agent 独立上下文　⑤ 跨会话测试。

工作日的原则：**读 45～55min，写 30～40min**。每天的小练习都是在给周末造零件——估算器、Builder、摘要校验、落盘、记忆存取，周末直接拼进 Runtime。

**本周地图**（五个问题，五个机制；读完每一天回来对一遍）：

| 问题 | 机制 | 模块 | 对应验收 / 实践 |
| --- | --- | --- | --- |
| 窗口是稀缺资源，每一步该放什么？ | 分层预算、稳定顺序、按单元裁剪 | `context/builder.py` | A |
| 历史比窗口长了怎么办？ | 结构化压缩：摘要 + 原话保留 + 校验 + 归档 | `context/compaction.py` | A、B |
| 单条工具结果就占半个窗口？ | 落盘 + 头部预览 + 指针（progressive disclosure） | `context/offload.py` | A |
| 下一次会话还记得吗？ | 长期记忆：何时写、怎么查、怎么更新、怎么忘 | `memory/` | 实践 ③⑤（C4、C5） |
| 中间过程太重，结论却很短？ | 子 Agent 独立上下文，只回传结论与产物路径 | `subagent/delegate.py` | C |

---

## 3. 逐日清单

### Day 1（周一）· 上下文是稀缺资源：退化、预算与度量　`1.25～1.5h`

**带着读的问题**：窗口动辄 128k 甚至更大，为什么还不能「全塞」？一次调用的 Token 到底花在哪几块？怎么在调用之前就知道够不够？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) | 前三节：vs. prompt engineering / 为什么重要 / anatomy of effective context | 20min | 目标是「最小的高信号 token 集合」；context rot——token 越多 recall 越不准；注意力预算有限、token 两两关系随长度平方增长；system prompt 要在「合适的高度」；工具要自包含、省 Token、少重叠 |
| Liu et al., [Lost in the Middle](https://arxiv.org/abs/2307.03172) | Abstract + 性能随相关信息位置变化的图 | 8min | 相关信息在开头 / 结尾时效果好，在中间时明显下降——「放得进去」≠「用得上」 |
| Breunig, [How Long Contexts Fail](https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html) | 全文（短） | 12min | 四种失败模式：**poisoning**（幻觉进入上下文后被反复引用）、**distraction**（上下文太长，过度关注它而重复做过的事）、**confusion**（多余的工具、无关的工具输出拉低质量）、**clash**（上下文内部互相矛盾） |
| OpenAI Cookbook, [How to count tokens with tiktoken](https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken) | 只看 `num_tokens_from_messages` 与 `num_tokens_for_tools` 里的常数表 | 8min | 文本之外，每条消息的结构（`tokens_per_message = 3`、`tokens_per_name = 1`、回复引导 3 个）与 `tools` 定义都有固定开销 |
| Karpathy, [2025-06 关于 context engineering 的推文](https://x.com/karpathy/status/1937902205765607626) | 一条推文 | 1min | 「为下一步填充恰好合适的信息」——本周所有内容都是在这句话上长出来的 |
| （选做）Chroma Research, [Context Rot](https://www.trychroma.com/research/context-rot) | TL;DR 与结论图 | 8min | 输入变长，各模型性能非均匀下降；干扰项的影响不是单调的 |
| （选做）LangChain, [Context engineering for agents](https://www.langchain.com/blog/context-engineering-for-agents) | 全文 | 12min | 一张概览图：RAG、记忆、工具结果、指令、窗口管理各管一块 |

**动手练习「先量后装」（≤ 35min）**

- [ ] `context/tokens.py`：`TokenEstimator.count_text / count_message / count_tools / count_exchange`；`count_message` 里给每条消息加结构开销（常数参考 Cookbook，取一组即可），`tool_calls` 的 JSON 也算进去
- [ ] **C1 预算画像**（不调模型）：输入第 1 周的 `traces/<run_id>.messages.json` 或第 2 周导出的最终 Checkpoint JSON（`python -m runtime.cli export <run_id>`），输出一张表——system / tools / 历史 assistant / 历史用户消息 / tool 结果各占多少 Token、占比多少；再从 `.events.jsonl` 里取每次 `llm_call.prompt_tokens`，画出（或打印）随步数的增长曲线
- [ ] 校准：取 ≥ 5 次真实调用的 `usage.prompt_tokens`，算 `reported ÷ estimated` 的均值作为 `calibration` 系数写回 `TokenEstimator`；之后所有预算判断都乘这个系数
- [ ] 在 notes 里写下你的预算公式与三个水位（见 §4.3），并回答：窗口是 W，你敢用多少？剩下的留给谁？

**自测**

1. 「上下文窗口很大」为什么不等于「可以全塞」？（至少三个理由）
2. 一次请求的 prompt tokens 由哪几块构成？哪几块每一步都原样重发？
3. 四种失败模式里，哪一种最可能由「大工具输出直接进上下文」引起？哪一种最可能由「模型自己的错误推断留在历史里」引起？

---

### Day 2（周二）· 分层上下文装配器（Context Builder）　`1.25～1.5h`

**带着读的问题**：上下文里的每一块，「丢了会怎样」？哪些必须每步都在，哪些可以裁、可以挪出去？装配顺序为什么会影响成本？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| Anthropic, Effective context engineering…（续） | 第四节 Context retrieval and agentic search，及其小节 long-horizon tasks | 20min | just-in-time 加载：用文件路径、查询这类**轻量引用**代替预先塞入；progressive disclosure：先看元数据再决定读什么；三种长程技术各自适用的任务类型——compaction / 结构化笔记 / 子 Agent（子 Agent 内部消耗数万 Token，回传往往 1,000～2,000） |
| Manus, [Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) | 全文 | 20min | 把 KV-cache 命中率当第一指标：稳定前缀、确定性序列化；**mask, don't remove**——不动态删工具定义，改用提示引导注意力；文件系统即上下文；用「复述目标与约束」对抗近因偏置；循环要紧，别靠 few-shot 拐杖 |
| Anthropic, [Writing Tools for Agents](https://www.anthropic.com/engineering/writing-tools-for-agents)（第 1 周读过） | 回看「返回相关上下文」「token-efficient responses」两段 | 8min | 分页、过滤、返回指向文件的指针——从工具侧就少产生 Token |
| （选做）Letta, [Anatomy of a Context Window: A Guide to Context Engineering](https://www.letta.com/blog/guide-to-context-engineering) | 全文 | 15min | 一个窗口里都有什么：system prompt、tool schemas、memory blocks、文件、消息缓冲；文件有「打开 / 关闭」两种状态 |
| （选做）Breunig, [How to Fix Your Context](https://www.dbreunig.com/2025/06/26/how-to-fix-your-context.html) | 全文 | 12min | 动态加载工具、「上下文隔离区」等修法 |

**动手练习：`context/history.py` + `context/builder.py`（≤ 40min，先写测试）**

- [ ] `history.py`：`iter_exchanges(messages)`——把消息序列切成**不可再分的单元**：一条带 N 个 `tool_calls` 的 assistant 消息 ＋ 紧随其后的 N 条 tool 结果消息是一个单元；user 消息、不带工具的 assistant 消息各自成一个单元
- [ ] `builder.py`：`ContextBuilder.assemble(raw, state, budget) -> AssembledContext`，按 §4.3 的顺序与规则装配，返回 `messages`、每层 Token 明细、执行过的裁剪动作
- [ ] 单测（用一个很小的假预算，如 2,000 Token，全程不调模型）：
  - [ ] 不超预算时按 §4.3 的稳定顺序输出
  - [ ] 超预算时从最旧的 exchange 开始不装；装不下的单元**不删除**（它们还在 `raw` 里）
  - [ ] 输出永远不拆开 exchange（断言：每条带 `tool_calls` 的 assistant 消息后面都跟着数量匹配的 tool 消息——第 2 周 resume 测试里那条配对断言，对「视图」同样成立）
  - [ ] pinned 层永不裁剪；裁完仍超 → 抛 `ContextOverflow`，而不是静默截断
- [ ] 接入：在 `Scheduler._call_llm()` 开头把「直接发 `m.messages`」换成「先 `assemble` 再发视图」；跑通第 1 周的 T1，确认行为不变、Trace 多了一条 `context_assembled`

**自测**

1. 为什么装配顺序要「稳定在前、易变在后」？
2. 工具定义该不该每步动态增减？到什么规模才值得改成「按需加载工具定义」？代价是什么？
3. 裁剪为什么必须以 exchange 为单位？拆开会怎样？
4. 「视图」和「原始历史」如果各存一份，哪里会先出不一致？

---

### Day 3（周三）· Context Compaction + 文件系统作为工作空间　`1.5h`

**带着读的问题**：什么时候压、压成什么、压完怎么知道没丢？哪些东西不该「压」而该「挪出去」？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| Anthropic Cookbook, [Context engineering: memory, compaction, and tool clearing](https://platform.claude.com/cookbook/tool-use-context-engineering-context-engineering-tools) | Introduction → 三个 Baseline → 三种原语各读 "How it works under the hood" 与 "Implementing … effectively" → 结尾 Summary 表 | 25min | 三个原语**作用范围**不同：compaction 作用于整段转录、有损（例子里高层事实 3/3 保留、冷门细节 0/3）、要花推理；tool-result clearing 只动工具结果、机械替换、不花推理但内容要重新获取、会让缓存前缀失效；memory 是外部的结构化笔记、解决跨会话、不减缓会话内增长。例子里文件读取占了上下文的 ~96% |
| Anthropic 文档, [Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing) | How it works → 配置参数 → 与 compaction 的区别 | 8min | `trigger`（到多少 input tokens 触发）、`keep`（保留最近几次工具调用）、`clear_at_least`（至少清掉多少）、`exclude_tools` |
| Horthy (12-Factor Agents 作者), [Advanced Context Engineering for Coding Agents](https://www.humanlayer.dev/blog/advanced-context-engineering) | "The Naive Way…" → "Intentional Compaction" → "What Exactly Are We Compacting?" → "Frequent Intentional Compaction" 四节 | 15min | 把上下文利用率保持在 **40～60%**；压缩产物写进文件（目标、路线、已做步骤、当前卡点）；最吃上下文的是文件搜索、代码理解、编辑、测试日志、大 JSON；上下文问题的优先级：**错误的信息 > 缺失的信息 > 噪声** |
| （选做）Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) | 全文（第 2 周 Day 3 只读过其中两节，这次换一个视角） | 18min | 把它当「结构化笔记」的工业版来读：initializer agent 产出 feature list JSON（每项 `passes: false`，只允许翻这个字段）+ 进度文件 + 每个会话开头的上手例程；内置压缩「并不总能把清晰的指令传给下一个 agent」 |
| （选做）Chen et al., [Slipstream: Trajectory-Grounded Compaction Validation](https://arxiv.org/abs/2605.08580) | Abstract + Figure 1 | 10min | 压缩与执行**异步**：让 Agent 继续在原上下文上走，用「它后续还需要什么」反过来校验摘要（前向意图 + 关键事实 + 约束）；SWE-bench Verified / BrowseComp 上准确率最高 +8.8 个百分点、端到端延迟最多 −39.7% |

**动手练习（≤ 35min）**

- [ ] `context/compaction.py`（零件部分）：摘要 Schema（§4.4）、`choose_cutoff(raw, start, keep_tokens)`（落在 exchange 边界上）、`validate_summary(summary, pinned_inputs)`
- [ ] 用第 1 周 T4 / T5 的 `.messages.json` 当素材，**手工**写一份合格的结构化摘要当单测的黄金样例；再故意删掉一条约束、把一个已完成项放进 `pending`，断言 `validate_summary` 都能报出来
- [ ] `context/offload.py`：`maybe_offload(result, ctx, threshold) -> ToolResult`——超过阈值就写 `workspace/artifacts/<run_id>/<seq>_<tool>.txt`，并把结果内容换成「头部预览 + 指针」（§4.5）
- [ ] 接入点：`ToolPipeline` **第 ⑤ 阶段**「结果序列化 / 截断」之后（第 2 周清单在这一行留的正是这个位置）。注意不是第 ⑥ 阶段的执行后 Hook——按第 2 周的约定它只审计、不改结果
- [ ] 单测：小结果原样通过；大结果被替换且文件存在、指针里的路径与行数正确；落盘前后 `tool_call_id` 不变；**摘要消息用哪种角色你的接口能接受**——实测一次并记进 notes

**自测**

1. 「压缩」和「落盘」分别解决什么问题？什么时候只能用其中一个？
2. 哪些内容必须原话保留、不参与摘要？为什么？
3. 压缩后的水位为什么要明显低于触发水位？
4. Cookbook 说 tool-result clearing「不花推理但内容要重新获取」——你的落盘 + 指针和它相比，差在哪？

---

### Day 4（周四）· 记忆体系 Ⅰ：四类记忆、短期 / 长期、写入策略　`1.25～1.5h`

**带着读的问题**：压缩解决「这一次装不下」，那「下一次会话还记得」靠什么？什么值得记，什么只是噪声？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| Anthropic, [The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory) | 全文（2026-11） | 20min | 记忆 = 跨会话保留、可读的经验知识（**不含**权重更新、上下文学习、compaction）；写一条记忆是在「预测将来会用到什么」；Claude 已能判断显著性，而「只记失败」这类硬规则会抹掉大部分记忆收益；离线整理（dreaming）能纠错、建 wiki、把关键笔记提升到每个会话都加载的顶层——顶层必须很小（索引只加载前 200 行 / 25KB） |
| Anthropic 文档, [Memory tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool) | How it works → Tool commands → Prompting guidance → Multisession software development pattern | 12min | 客户端工具：模型只发起文件操作，由你的程序执行；**默认不预加载**，模型先 `view` 记忆目录再干活；多会话模式 = 进度日志 + 功能清单 + 启动脚本引用，功能通过端到端验证后才标完成；handler 的安全责任（路径穿越校验、大小上限、过期清理、脱敏） |
| LangGraph 文档, [Memory overview](https://docs.langchain.com/oss/python/langgraph/memory) | Long-term memory 一节 | 8min | 三类长期记忆的工业定义：semantic（事实与概念：用户画像 / 文档集合）、episodic（过去做过的事：few-shot 轨迹）、procedural（做事情的规则：权重 + 代码 + 提示词，靠反思更新）；写入分「热路径」与「后台」 |
| Packer et al., [MemGPT](https://arxiv.org/abs/2310.08560) | Abstract → 正文中讲 memory tiers（main / external context，core / recall / archival memory）→ self-editing memory（函数调用）→ interrupts 与 memory pressure → Evaluation（document analysis、multi-session chat）的各节 | 15min | 把 LLM 当 CPU、窗口当内存、外部存储当磁盘；模型用函数调用**自己改写**记忆；窗口不够时的中断与换出 |
| （选做）Letta, [Agent Memory](https://www.letta.com/blog/agent-memory) | Types / Techniques / Short-term vs. Long-term 三节 | 15min | 四层载体：message buffer / core memory / recall memory / archival memory；它明确提醒**不要硬套人类记忆分类**——按「怎么被使用」来组织。想想你同意多少 |
| （选做）Lilian Weng, [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) | Memory 一节（第 1 周只读了 Planning） | 10min | 心理学口径的记忆分类与 LLM 里的对应物 |

**动手练习（≤ 30min）**

- [ ] 纸面：把 §4.6 的「触发 × 写什么」表按你自己的场景填一遍；为每类记忆各写 2 条**合格的样例**和 2 条**不合格的样例**（说明为什么是噪声）
- [ ] `memory/store.py`：`MemoryRecord` 与 `MemoryStore`（JSONL 或 SQLite 均可，放在周根目录 `memory/` 下）的 `remember()`：写入时若与某条未过时记录相似度 > 0.9 → 不新增，走 `update()`（新记录 `supersedes` 旧记录，旧的标 `stale`）
- [ ] 单测：重复写入同一条事实只有 1 条有效记录；写入冲突事实后旧记录 `stale=True`、新记录的 `supersedes` 指向它；默认检索不返回 `stale`

**自测**

1. 四类记忆各对应 Agent 里的什么载体？哪一类其实就住在 System Prompt 里？
2. Anthropic 的 memory tool 为什么不预加载记忆目录？这和「会话开始注入 Top-k 记忆」各适合什么场景？
3. 「用户说了一句寒暄」和「用户纠正了你的一次错误」，哪个该进长期记忆？为什么？
4. Anthropic 那篇文章把 compaction 明确排除在 memory 之外——这个边界划在哪，你同意吗？

---

### Day 5（周五）· 记忆体系 Ⅱ：检索、更新、遗忘 + Sub-Agent 上下文隔离　`1.5h`

**带着读的问题**：记了很多之后，怎么在对的时刻把对的那几条捞出来？过时的怎么办？用户让你忘，要删到什么程度？什么时候值得把上下文隔离开？

**阅读**

| 材料 | 读哪里 | 时间 | 关注点 |
| --- | --- | --- | --- |
| Park et al., [Generative Agents](https://arxiv.org/abs/2304.03442) | §3 Generative Agent Architecture 里的 Memory Stream、Retrieval Model、Reflection 三小节 | 20min | memory stream；检索分 = 相关性 × 时近性（按小时指数衰减）× 重要性（写入时打分、之后不变）；三个因子各自归一化后合成；反思：高阶结论要带证据引用 |
| Wu et al., [LongMemEval](https://arxiv.org/abs/2410.10813) | Abstract + 五项核心能力 + 三项优化策略 | 10min | 信息抽取、多会话推理、时间推理、知识更新、**弃答**；商业助手长期记忆准确率掉约 30%；索引 / 检索 / 阅读三阶段；按会话切分粒度、事实增强的查询扩展、时间感知扩展 |
| Yan (Cognition), [Don't Build Multi-Agents](https://cognition.com/blog/dont-build-multi-agents) | 全文 | 10min | 反方观点。两条原则：共享完整轨迹而非单条消息；动作隐含决策，冲突的决策导致坏结果。单线程线性 Agent 很够用；Claude Code 的子 Agent 被它当作正面例子——因为做的是只读搜索并回传结果 |
| Anthropic, [Building agents with the Claude Agent SDK](https://claude.com/blog/building-agents-with-the-claude-agent-sdk) | "Building your agent loop" 一节（Gather context，以及 subagents / compaction 相关段落） | 8min | 子 Agent 用**独立的上下文窗口**，只把相关信息回传给编排者；用文件系统做 agentic search（grep / tail）本身就是上下文工程 |
| （选做）Xu et al., [A-MEM](https://arxiv.org/abs/2502.12110)；Gutiérrez et al., [HippoRAG](https://arxiv.org/abs/2405.14831) | Abstract | 10min | Zettelkasten 式动态组织（笔记构建 / 链接生成 / 记忆演化）；知识图谱 + Personalized PageRank 的多跳检索 |

**动手练习（≤ 35min）**

- [ ] `memory/retriever.py`：`search(query, k)`——先取候选（关键词或向量 Top-N），再按 `relevance × recency × importance` 重排（§4.6）；命中时更新 `access_count` / `last_accessed`
- [ ] `memory/policy.py`：`forget()` 按 id / 关键词删除并返回删除条数，**级联**处理派生物；再加显式命令解析（「记住 …」「忘掉 …」）的最简规则版
- [ ] 单测：10 条记忆（不同时间、不同重要性）→ 查询的 Top-3 符合预期；`forget` 后同一查询不再返回该记录，引用它的派生记录也被处理
- [ ] 纸面：写下 Sub-Agent 契约（§4.7）——`SubTaskRequest` 要有哪些字段才能让子 Agent「自包含」？`SubTaskResult` 限多少 Token？回传里为什么要带「试过但没成的路径」？

**自测**

1. 检索只按相似度排序会漏掉什么？重要性分数从哪来、会不会过时？
2. 两条记忆冲突（用户先说 A 后说 B）怎么处理？哪条算「当前事实」？LongMemEval 里的哪项能力说的就是这个？
3. 子 Agent 隔离上下文省了什么、丢了什么？按 Cognition 的观点，什么任务**不该**交给子 Agent？
4. 子 Agent 和第 1 周 Plan-and-Execute 里的 Executor 有什么共同点？

---

### Day 6（周六）· 集成 Ⅰ：装配 + 落盘 + 压缩接入 Runtime + 长任务压测　`3h`

- [ ] **装配接入（20min）**：`ContextManager.prepare(m)`（§4.3）挂在 `Scheduler._call_llm()` 开头；`RunMachine` 加 `ContextState` 并进快照（`schema_version` 升到 3）；每次 `llm_call` 后用 `usage.prompt_tokens` 校准估算系数（滑动平均）
- [ ] **Compaction 闭环（50min）**：`compact()` 照 §4.4——到触发水位 → `choose_cutoff` → 增量摘要（旧摘要 + 新片段 → 新摘要）→ `validate_summary` 不过就把错误回喂重试 → 归档片段落盘 → 更新 `ContextState`。压缩是**一次 Step**（`StepKind.COMPACT`）：有 `llm_call(phase="compactor")`、有 Checkpoint
  - [ ] 兜底：重试耗尽仍不合格 → 接受这份摘要但打 `summary_invalid` 标记继续跑（用户输入本来就 pinned）；连续 2 次压缩都无效 → `FAILED(error="context_overflow")`
- [ ] **C3 大输出落盘（20min）**：`log_scan` 返回约 4 万 Token；断言 Trace 中 `context_assembled` 的最大上下文 ≤ 预算、答案正确、有 `offload` 事件
- [ ] **C2 长任务压测（60min）**：先生成数据，在**缩小版（12 个文件）**上跑通，再跑全量（40 个文件、3 个回合）
  - [ ] 人读一遍 Trace：每次 `compaction` 的 `before / after tokens`、摘要里的约束是否原话、`compacted_upto` 是否落在 exchange 边界
  - [ ] 跑判定脚本，把报告贴进 notes
- [ ] **测试**：`pytest` 全绿（含前两周用例）；新增：视图满足 tool_calls 配对断言；压缩后 `m.messages` 长度不变；`replay` / `cli watch` 能打印新事件

> 卡住了：先让「装配 + 落盘」跑通、确认每步上下文不超预算，再接 Compaction；Compaction 先用「一次摘要全部旧历史」的简单版跑通，再改成增量。压测先用小预算（§5.2），真实窗口多大不影响结论。

---

### Day 7（周日）· 集成 Ⅱ：长期记忆 + 跨会话 + Sub-Agent + 三臂对照 + 复盘　`3h + 40min`

- [ ] **长期记忆接入（45min）**：
  - [ ] 会话 / Run 开始：检索 Top-k 记忆注入 `CORE_MEMORY` 层（每条一行、带时间）
  - [ ] 显式命令：用户说「记住 … / 忘掉 …」→ `remember()` / `forget()`（热路径）
  - [ ] 后台抽取：会话结束或压缩时，把 §4.6 表里的内容抽成记忆（一次额外 LLM 调用，`phase="extractor"`；没有模型预算就从结构化摘要的 `constraints` / `completed` 里按规则取）
- [ ] **C4 跨会话（30min）**：第 1 天给 5 条约束、做完 m1～m3 后结束；**重启进程、新会话**说「继续」；跑判定
  - [ ] 对照：关掉记忆再跑第 2 天，确认它失败——否则测不出记忆的作用
- [ ] **C5 遗忘（15min）**：「忘掉项目代号」→ `forget()`；再问「项目代号是什么」→ 应答不知道；检查存储与索引无残留
- [ ] **C6 Sub-Agent（40min）**：`subagent/delegate.py`——`delegate_task` 工具 → `Runtime.start()` 起一个子 Run（`parent_run_id` 记进 `meta`）→ 子 Agent 独立上下文、自己的预算与压缩 → 回传 `SubTaskResult`
  - [ ] 检查：主 Agent 写的 `SubTaskRequest.constraints` 里**原话**带了用户约束；`logs/` 未被修改
- [ ] **三臂对照（40min）**：§5 在 C2 上跑 `full` / `blind` / `structured`（`full` 只跑缩小版），汇总成 §5.3 的表
- [ ] **Trace 留档**：1 条结构化压缩成功的 C2 + 1 条 `blind` 丢约束的失败 Trace + C6 的嵌套 Trace + C4 的两个会话
- [ ] **复盘（40min）**：写 `notes.md`、跑测试、`git commit` 并打 tag `w3-context-engineering`、按 §7 自评
- [ ] （选做，25min）**对照阅读**：[LangGraph Memory overview](https://docs.langchain.com/oss/python/langgraph/memory)（看它的 thread / checkpoint / store 三者怎么切）与 Anthropic [Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)（`clear_at_least` 与你的压缩后水位是不是一回事）；对照自己的 `ContextState` 写 3 条「它们多做了什么、为什么」，不必运行

---

## 4. 项目规格（周末集成的目标形态）

> 这里给的是**接口骨架与约束**，不是实现。代码块是伪代码级规格：类型名、字段名、顺序要照做，函数体自己写。

### 4.1 模块划分与第 2 周的对接

```
code/
├── agent/                 # 第 1 周内核（不动）
├── runtime/               # 第 2 周外壳（只按下面「对接表」改动）
├── context/               # 本周新增 ①
│   ├── tokens.py          # TokenEstimator、ContextBudget
│   ├── history.py         # iter_exchanges
│   ├── builder.py         # ContextBuilder：稳定顺序、分层预算、裁剪
│   ├── manager.py         # ContextManager.prepare()：装配 → 判断水位 → 压缩 → 兜底裁剪 → 发事件
│   ├── compaction.py      # 摘要 Schema、choose_cutoff、validate_summary、archive
│   └── offload.py         # 大结果落盘 + 指针（ToolPipeline 第 ⑤ 阶段）
├── memory/                # 本周新增 ②（代码；数据在周根目录 memory/）
│   ├── store.py           # MemoryRecord、MemoryStore
│   ├── retriever.py       # 候选召回 + 重排
│   ├── policy.py          # 写入策略、显式命令解析、级联遗忘
│   └── extractor.py       # 会话结束 / 压缩时的后台抽取
├── subagent/              # 本周新增 ③
│   └── delegate.py        # SubTaskRequest / SubTaskResult、delegate_task 工具
├── tasks/                 # 沿用前两周任务集；新增 w3/ 子目录（C2～C7 的生成器与判定）
├── experiments/           # 三臂对照脚本（可用第 2 周的 FakeLLM 先干跑）
└── tests/
```

| 第 2 周 | 第 3 周 | 变化 |
| --- | --- | --- |
| `Scheduler._call_llm()` 直接发 `m.messages` | 先 `ContextManager.prepare(m)`，再发 `view.messages` | 调模型前多一层装配 |
| `ToolPipeline` 第 ⑤ 阶段 `_serialize_and_truncate` | 之后接 `offload.maybe_offload()` | 大结果落盘 + 指针 |
| `RunMachine.messages` 是对话的唯一事实来源 | 仍是**历史**的唯一事实来源；视图 = `messages` + `ContextState` 推导 | 压缩**不改写** `messages`。第 2 周清单 §11 写的是「快照里的 `messages` 换成 Context Builder 的产物」，落地时改成这一条：快照里的 `messages` **不换**，换的是发给模型的那份视图——否则 `next_step()` 推导待执行工具调用的依据就没了 |
| `Run.ctx_version`（消息历史每变一次 +1） | 压缩前后它必须不变；视图自己的版本号是 `ContextState.context_version` | 第 2 周说的「用 `ctx_version` 校验压缩前后一致性」落在这里：压缩提交时断言它没变 |
| 快照 `schema_version: 2` | 升到 3：新增 `context_state` | 版本不匹配照旧直接报错 |
| `StepKind`：LLM / TOOL / PLAN / REFLECT | 新增 `COMPACT`（选做 `EXTRACT`）；`TimeoutPolicy.step_s()` 给它们补上与 LLM 相同的档位 | 压缩 / 抽取是一次模型调用，按 Step 走：有 Checkpoint、有 `llm_call` |
| `Run.error`：budget / run_timeout / fatal | 新增 `context_overflow` | 压缩与裁剪都救不了时的失败原因码 |
| `Budget`（步数 / 调用次数 / 时长） | 新增 `ContextBudget`（Token 口径），两者并存 | `Budget` 管行为上限，`ContextBudget` 管窗口 |
| `Runtime.start()` | 新增可选 `parent_run_id`、`prior_messages` | 子 Run；跨 Run 续接（同一 `session_id`） |
| 执行后 Hook（只审计、不改结果） | 文件工具写 `notes/` 后用它维护 `notes_index` | 只记状态，不改结果 |

### 4.2 核心数据类型

```python
# context/tokens.py
@dataclass(frozen=True)
class ContextBudget:            # Token 口径的预算；与 runtime.Budget 并存
    window: int                 # 模型标称窗口
    output_reserve: int         # 给 completion 留的空间
    trigger_ratio: float = 0.70 # 达到 usable 的 70% → 压缩
    target_ratio: float = 0.35  # 压缩后回落到 35% 以下
    hard_ratio: float = 0.90    # 压缩 + 裁剪后仍超过 90% → ContextOverflow
    layer_caps: dict[str, int] = field(default_factory=lambda: {   # 每层的上限
        "system": 800, "task_state": 800, "core_memory": 800, "summary": 1200})
    offload_threshold: int = 5000   # 单条工具结果超过它就落盘

    @property
    def usable(self) -> int: return self.window - self.output_reserve
    def trigger(self) -> int: return int(self.usable * self.trigger_ratio)
    def target(self) -> int: return int(self.usable * self.target_ratio)
    def hard(self) -> int: return int(self.usable * self.hard_ratio)

class TokenEstimator:
    encoding: Encoding                # tiktoken.get_encoding("o200k_base")
    calibration: float = 1.0          # reported ÷ estimated 的滑动平均
    def count_text(self, text: str) -> int: ...
    def count_message(self, msg: Message) -> int: ...      # 文本 + 结构开销 + tool_calls JSON
    def count_tools(self, specs: list[ToolSpec]) -> int: ...
    def calibrate(self, estimated: int, reported: int) -> None: ...

class ContextLayer(StrEnum):
    SYSTEM = "system"            # pinned
    TOOLS = "tools"              # pinned，注册顺序固定
    TASK_STATE = "task_state"    # pinned：目标 + 各回合用户输入原话 + notes_index
    CORE_MEMORY = "core_memory"  # pinned：检索出的长期记忆（有上限）
    SUMMARY = "summary"          # 结构化摘要（有上限）
    RECENT = "recent"            # 尚未被摘要覆盖的最近若干 exchange
```

```python
# runtime/run_state.py 里新增（随快照落盘）
@dataclass
class ContextState:
    user_inputs: list[str] = field(default_factory=list)  # 各 Turn 的输入原话（pinned）
    notes_index: list[dict] = field(default_factory=list) # [{"path": "notes/findings.md", "desc": "各文件统计中间结果"}]
    summary: dict | None = None                           # 最近一次结构化摘要（§4.4）
    compacted_upto: int = 0                               # messages 的下标：此之前已被摘要覆盖
    context_version: int = 0                              # 每次成功压缩 +1
    compaction_count: int = 0
    summary_invalid_streak: int = 0                       # 连续不合格的压缩次数

@dataclass
class AssembledContext:                                   # 只存在于内存，随事件落 Trace
    messages: list[Message]
    tokens_by_layer: dict[str, int]
    total_tokens: int
    actions: list[str]        # 如 "skipped_exchanges:3"、"trimmed retrieved:2"
    context_version: int
```

### 4.3 Context Manager：装配顺序、三个水位与兜底顺序

**装配顺序**（稳定在前、易变在后，让前缀缓存 / KV-cache 能复用）：

```
[system]                                        ← SYSTEM：角色、工具规则、压缩 / 指针 / 笔记三段约定
[tools]                                         ← 单独传参，不计入 messages；顺序 = 注册顺序
[一条合并的前导消息]  <task_state>目标 + 各回合用户输入原话 + notes_index</task_state>
                     <memory>检索出的长期记忆（C4 起）</memory>
                     <summary>结构化摘要 + archive_refs</summary>
[未被摘要覆盖的最近若干 exchange，旧 → 新]        ← RECENT
```

前导消息用 `user` 角色、以明确的标签分块，紧跟在 system 之后。先实测你的接口是否接受「前导 user 消息 + 原始历史首条 user 消息」连续两条 user；不接受就把前导块并入 system 消息末尾——代价是它每变一次缓存前缀就失效一次，所以前导块要尽量少变。

**预算示例**（以 `window = 20,000`、`output_reserve = 2,000` 即 `usable = 18,000` 为例；数字自己调，但**每层都要有上限**）：

| 层 | 上限 | 说明 |
| --- | --- | --- |
| SYSTEM | 800 | 其中「压缩 / 指针 / 笔记」三段约定各 2～3 句 |
| TOOLS | 实测值 | 本周不动态增减；超过 `usable` 的 5% 就该精简工具描述 |
| TASK_STATE | 800 | 用户输入原话很少时绰绰有余；多了就只留约束句 |
| CORE_MEMORY | 800 | Top-k，每条一行带时间 |
| SUMMARY | 1,200 | 结构化 JSON（§4.4） |
| RECENT | 其余全部 | 约 14,000 |

**三个水位**：`trigger = 0.70 × usable`（到这开始压缩）；`target = 0.35 × usable`（压完回到这以下——必须明显低于 trigger，否则下一步又触发）；`hard = 0.90 × usable`（压缩和裁剪都用尽后仍超过，就抛 `ContextOverflow`，让 Run 以 `error="context_overflow"` 失败并留 Trace，**绝不静默截断**）。参考点：Cookbook 里 compaction 的默认触发是 150K（窗口 200K）、clearing 是 100K；Horthy 的经验值是把利用率压在 40～60%。

```python
async def prepare(self, m: RunMachine) -> AssembledContext:
    view = self.builder.assemble(m.messages, m.context_state, self.budget)      # ① 装配到 hard 为止
    if view.total_tokens >= self.budget.trigger():                              # ② 水位触发
        await self.compactor.compact(m, reason="threshold")                     #    一次 StepKind.COMPACT
        view = self.builder.assemble(m.messages, m.context_state, self.budget)
    if view.total_tokens > self.budget.hard():                                  # ③ 兜底裁剪（顺序见下）
        view = self.builder.trim(view, order=TRIM_ORDER)
    if view.total_tokens > self.budget.hard():
        raise ContextOverflow(f"{view.total_tokens} > {self.budget.hard()}")    # ④ → FAILED(context_overflow)
    await m.bus.emit(Event(type="context_assembled", payload={...}))
    return view
```

```
raw_history ──┐
ContextState ─┼─► builder.assemble() ─► 估 Token ─┬─ < trigger ──► 发给模型
tools ────────┘                                │
                                               ├─ ≥ trigger ──► compact() ─► 重新 assemble
                                               │                   └ 校验失败回喂重试 → 兜底标记
                                               └─ > hard ──► trim() ─ 仍超 ──► ContextOverflow
```

**兜底裁剪顺序**（先便宜的、可恢复的；后昂贵的、不可恢复的）——只在压缩之后仍超 `hard` 时启用：

1. 丢 `CORE_MEMORY` 里得分最低的（压到上限的一半）
2. 缩各条工具结果的头部预览（指针永远保留）
3. 从最旧的 exchange 开始不装（它们仍在 `raw` 里，等下一次压缩收进摘要）

**原则**：装不下的内容一律**不删除、只不装**；让它重新可见的途径只有两条——摘要，或指针。

### 4.4 Compaction：摘要 Schema、触发、校验、归档

**触发时机**（本周实现第 1 种，其余选做）：

| 类型 | 时机 | 特点 |
| --- | --- | --- |
| 水位触发 | `total_tokens ≥ trigger` | 默认；实现最简单 |
| 阶段触发 | 一个 PlanStep / 子任务完成时（第 1 周的 `step_status=done` 事件即可当钩子） | 在「自然的断点」压，摘要更好写 |
| 回合结束触发 | 用户回合结束后异步整理，为下一回合准备 | 不阻塞；Slipstream 的异步思路 |

**摘要 Schema**（JSON；总长 ≤ `SUMMARY` 上限）：

```json
{
  "goal": "统计 data/ 下全部文件并生成 report.md",
  "constraints": [
    {"text": "金额单位统一用万元，保留两位小数", "source": "user@turn0", "verbatim": true},
    {"text": "status=deprecated 的记录不计入任何统计", "source": "user@turn0", "verbatim": true}
  ],
  "completed": [
    {"item": "part_00～part_19 已统计，结果记在 notes/findings.md", "evidence": ["notes/findings.md", "steps 3-24"]}
  ],
  "key_facts": [
    {"fact": "共 40 个数据文件", "source": "workspace/data/ 目录列表"}
  ],
  "pending": ["统计 part_20～part_39", "按约束生成 report.md"],
  "blockers": [],
  "artifacts": [
    {"path": "notes/findings.md", "desc": "各文件统计中间结果"},
    {"path": "artifacts/r_C2_S_1/0007_file_read.txt", "desc": "part_07.txt 完整内容"}
  ],
  "archive_refs": ["archive/segment_000.json"]
}
```

规则：

- `constraints` 一律**原话**并带来源回合。用户输入本来就 pinned 在 `TASK_STATE` 里，摘要里再放一份是为了可校验、可阅读
- 每条 `completed` / `key_facts` 必须有 `evidence` / `source`（文件路径、步骤号或归档片段）
- 超长时砍 `key_facts` 里最旧的，**不砍** `constraints`
- `pending` 不得出现 `completed` 里已有的项——这是「不重复已完成步骤」在摘要层的防线

**校验 `validate_summary(summary, pinned_inputs) -> list[str]`**：

1. JSON Schema 合法（`jsonschema`）
2. 每个用户回合都能在 `constraints` 里找到一条 `source` 指向它、且 `text` 是该回合输入**原话子串**的约束——缺一条报一条
3. `pending` 与 `completed` 互斥
4. （选做）探针问题：从被压缩的片段里抽 6 个事实（3 个高层、3 个细节），**只用摘要**作答；高层必须全对，细节的正确率记为「压缩损失率」——Cookbook 用的就是这个办法

校验失败 → 把错误列表回喂给压缩调用重试（≤ 2 次）→ 仍失败走兜底：接受这份摘要但打 `summary_invalid` 标记，`summary_invalid_streak += 1`；连续 2 次 → `FAILED(context_overflow)`。

**增量与归档**：

- 新摘要 = 压缩(旧摘要 + 新片段)，不是每次从头压全部历史——省 Token；「摘要套摘要」的漂移靠 pinned 原话 + 证据指针 + 归档兜住
- `choose_cutoff(raw, start, keep_tokens)`：从 `start`（= 当前 `compacted_upto`）往后，找一个 exchange 边界，使它之后的尾部 ≤ `keep_tokens = target − 固定层`
- 片段无论摘要是否合格都归档：`traces/<run_id>/archive/segment_<n>.json`（原始消息 + 起止下标 + Token 数 + 摘要哈希）
- （选做）`history_lookup(keyword, segment?)` 工具：在归档片段里检索，返回命中消息的摘要——progressive disclosure 用在历史上

```python
async def compact(self, m: RunMachine, *, reason: str) -> None:
    start = m.context_state.compacted_upto
    cutoff = choose_cutoff(m.messages, start, keep_tokens=self.keep_recent_tokens())   # exchange 边界
    segment = m.messages[start:cutoff]
    errors: list[str] = []
    for attempt in range(1, 2 + 1):                       # 校验失败把错误回喂，最多 2 次
        summary = await self._summarize(segment, previous=m.context_state.summary, feedback=errors)  # 一次 LLM 调用
        errors = validate_summary(summary, pinned_inputs=m.context_state.user_inputs)
        if not errors:
            break
    self.archive.save(m.run.id, start, cutoff, segment)   # 无论是否合格，原文都归档
    m.context_state.summary, m.context_state.compacted_upto = summary, cutoff
    m.context_state.context_version += 1
    m.context_state.compaction_count += 1
    m.context_state.summary_invalid_streak = 1 if errors else 0
    await m.bus.emit(Event(type="compaction", payload={...}))   # 含 ok、errors、archive_path、before/after tokens
```

**压缩怎么成为一个 Step**：`prepare()` 判定要压缩时，新建 `Step(kind=COMPACT)`，走一遍与 `_run_step()` 同样的流程——调模型 → 更新 `ContextState` → `m.commit_step(step)` → `save(reason="after_step")`——然后回到原来的 LLM Step 重新装配。两点注意：① 压缩调用的输入固定为「压缩提示词 + 旧摘要 + 片段」，**不走 `prepare()`**，否则会递归触发自己；② 提交前断言 `m.run.ctx_version` 与压缩前相等（历史没被改动）。进程死在压缩调用的中间也没关系——`ContextState` 还没更新，恢复后重做这一次模型调用即可（它是只读的 natural 操作）。

### 4.5 文件系统作为工作空间：落盘、指针与笔记

- **阈值**：单条工具结果 Token > `offload_threshold`（默认 5,000）→ 落盘。C2 里把它设得比单个数据文件大，数据文件完整进上下文，重复读取才好计数；C3 单独验证落盘
- **路径**：`workspace/artifacts/<run_id>/<seq>_<tool>.txt`，内容原样。第 2 周的 ledger 与 `completed_tool_calls` 里存的就是替换后的 `ToolResult`（指针形态，很小）——幂等回放不受影响
- **替换后的结果内容**：

```
[工具输出过大，已落盘] 共 1,842 行 / 约 41,300 tokens
完整内容: workspace/artifacts/r_C3_1/0003_log_scan.txt
--- 头部预览（前 30 行）---
…
--- 预览结束 ---
需要更多内容时：grep(path, pattern, mode="count") 看分布，或 file_read(path, offset, limit) 分段读取。
```

- **三道防线**，从源头到兜底：① **工具侧**——支持分页 / 过滤 / 计数模式（`grep(mode="count")`），默认返回统计而不是全量；② **Runtime 侧**——第 ⑤ 阶段落盘 + 指针；③ **模型侧**——System Prompt 写明「看到 `[已落盘]` 就按需读取，不要假设预览是全部」。第一道最便宜，第三道最不可靠
- **结构化笔记**：工作空间里放 `notes/`（如 `findings.md`、`progress.md`），System Prompt 要求「阶段性结论写进笔记，不要只留在对话里」。压缩之后，笔记是比摘要更可靠的事实来源——Anthropic 的 memory tool、Horthy 的 progress 文件、Anthropic harness 文章的 feature list 都是这个思路。文件工具写 `notes/` 后，执行后 Hook 把「路径 + 首行描述」记进 `notes_index`，于是模型在 `TASK_STATE` 里始终看得到「有哪些笔记、去哪找」

### 4.6 记忆模块

```python
# memory/store.py
@dataclass
class MemoryRecord:
    id: str
    kind: Literal["semantic", "episodic", "procedural"]
    content: str              # 一句话、自包含：主体 + 事实 + 时间
    keywords: list[str]
    embedding: list[float] | None = None
    importance: float = 0.5   # 0～1，写入时确定
    created_at: datetime
    last_accessed: datetime
    access_count: int = 0
    source: str               # run_id 或 "user:explicit"
    supersedes: str | None = None
    stale: bool = False

class MemoryStore(Protocol):
    def remember(self, content: str, *, kind: str, importance: float, source: str) -> MemoryRecord: ...
    def search(self, query: str, k: int = 5) -> list[MemoryRecord]: ...
    def update(self, record_id: str, content: str) -> MemoryRecord: ...
    def forget(self, *, record_id: str | None = None, query: str | None = None) -> int: ...
```

**四类记忆 → 载体**（本周做到哪一档）：

| 类型 | 内容 | 在你的 Agent 里的载体 | 本周 |
| --- | --- | --- | --- |
| Working（工作记忆） | 这一步模型看得到的东西 | Context Builder 装配出的视图 | 必做 |
| Episodic（情景） | 「发生过什么」：上次任务怎么做的、结果如何 | 归档的结构化摘要 + 会话结束时的任务结果记录 | 必做（简单版） |
| Semantic（语义） | 「事实是什么」：用户偏好、项目约束、环境信息 | `MemoryStore` 里 `kind=semantic` 的记录 | 必做 |
| Procedural（程序性） | 「怎么做」：规则、流程、经验教训 | System Prompt 里的规则 + `kind=procedural` 的记录（如「读大文件先 grep」） | 写入即可；「自动改 prompt」选做 |

**写入策略**（何时写、写什么；没想清楚这两件事就不要加记忆）：

| 触发 | 写什么 | 不写什么 |
| --- | --- | --- |
| 用户显式说「记住 …」 | 逐条转成 semantic / procedural 记录，`source="user:explicit"`、`importance=1.0`（热路径） | — |
| 用户显式说「忘掉 …」 | `forget()` + 级联（热路径） | — |
| 会话结束 / 任务完成（后台，一次抽取调用） | 用户约束与偏好、任务结果与产物路径、失败原因与经验教训 | 寒暄、临时状态、工具原始输出（已在 `artifacts/` 里，放路径不放副本） |
| 每次压缩时 | 结构化摘要是 episodic 记忆的素材 | 不把摘要原样再存一份 |
| 模型自己判断该记什么（选做） | N-shot 示例引导下的事实与偏好——memory tool 的做法 | 由示例约束 |

热路径实时、透明，但每条都多一次工具往返；后台写不阻塞，但要定触发频率。本周：显式命令走热路径，其余走后台。

**检索**：

- 时机：Run 开始（注入 `CORE_MEMORY`）、每个用户回合（查询 = 本回合输入）、压缩后（选做）
- 打分：`score = w_r · norm(relevance) + w_t · norm(recency) + w_i · norm(importance)`，其中 `recency = exp(−Δhours / τ)`；先取 Top-N 候选再重排；初始权重全取 1，留一组消融给 §5.4
- 注入格式：每条一行、带时间（`用户偏好（2026-12-20）：代码注释用中文`），便于模型做时间推理；超过 `CORE_MEMORY` 上限就减到 k−1

**更新与遗忘**：

- **冲突**：相似度高但事实不同 → `update()`：新记录 `supersedes` 旧记录，旧记录 `stale=True`；检索默认过滤 `stale`
- **衰减**（选做）：`importance × recency × (1 + log(1 + access_count))` 长期偏低 → 移到冷归档，不直接删
- **显式遗忘必须级联**：主记录 → 向量 / 关键词索引 → 引用了它的派生记录（摘要、笔记）→ 归档片段里的相关内容（至少打「已遗忘」标记并在检索时过滤）。Trace 记 `memory_forget`，只记 id 不记内容
- **遗忘的边界**：记忆库删干净 ≠ 工作空间产物里没有（比如已经写进 README 的代号）。在 notes 里写清你的处理决定与理由——第 11 周讲权限与审计时还会回到这里
- **安全**：长期记忆是**持久化数据**。写入前脱敏（密钥、token、个人敏感信息不落库）；存储目录放在 `workspace/` 之外（Agent 的文件工具碰不到，防止它自己改写记忆）

### 4.7 Sub-Agent 上下文隔离

```python
@dataclass
class SubTaskBudget:
    max_steps: int = 30
    max_prompt_tokens: int = 200_000   # 子 Run 的 prompt tokens 总预算
    wall_seconds: int = 600

@dataclass
class SubTaskRequest:
    task: str                     # 自包含的任务描述
    constraints: list[str]        # 必须继承的用户约束（原话）
    context_facts: list[str]      # 最小必要事实，不是对话历史
    allowed_tools: list[str]
    allowed_paths: list[str]      # 工作空间内可读写的范围
    budget: SubTaskBudget
    output_format: str            # 期望的返回结构

@dataclass
class SubTaskResult:
    status: Literal["done", "partial", "failed"]
    summary: str                  # ≤ 300 tokens 的结论
    facts: list[dict]             # [{"fact": …, "source": "logs/service_07.log:12-18"}]
    artifacts: list[dict]         # [{"path": …, "desc": …}]
    attempted: list[str]          # 试过什么、为什么放弃——避免主 Agent 重复踩坑
    open_issues: list[str]
```

**流程**：

1. 主 Agent 调用 `delegate_task(request)`——它就是一个普通工具（第 6 周「Agent as Tool」的雏形）；给它单独设较长的 `timeout_s`
2. 工具 handler 里用 `Runtime.start()` 起一个子 Run：`parent_run_id` = 主 Run；上下文 = 系统提示 + 序列化的 `request` + 工具，**没有**主 Agent 的历史。`start()` 是立即返回句柄的，所以 handler 要在这个子 Run 上等到终态（等它的 `run_finished` 事件）
3. 子 Agent 有自己的 `ContextBudget`、落盘与压缩；全程写自己的 Trace
4. 结束时把最终回答解析成 `SubTaskResult`（解析失败 → `status="failed"`，把原文截断后放进 `open_issues`）；只有它作为 tool 结果进入主 Agent 的历史
5. Trace：主 Run 记 `subtask_started / subtask_finished`（含子 Run id 与子 Run 的 Token 用量）

**子 Agent 本周只配只读工具**（`file_read` / `grep` / `python_exec` 只读用法）。原因：子 Run 里一旦出现权限 `ask` 会 PAUSE，而主 Run 的那个工具步还在等它——这个死等的通用解法留给第 6 周。

**适用**：中间过程重、结论轻（读 30 个文件 → 3 条结论）；相互独立、可并行；需要不同的工具 / 模型 / 权限。
**不适用**：后一步依赖前一步细节的紧耦合串行工作；需要频繁和用户澄清的任务（Cognition 的观点）。
**折中**：回传里保留 `attempted` 与 `artifacts` 路径，主 Agent 可按需下钻——丢的是细节，不丢「去哪找细节」。

### 4.8 Trace 事件与 Checkpoint 的增量

事件沿用第 2 周的 `Event` 信封（`seq / ts / run_id / type / step_seq / turn_idx / payload`，全部落盘）：

| 事件 | payload 关键字段 |
| --- | --- |
| `context_assembled` | `context_version, tokens_by_layer, total_tokens, usable, trigger, actions[]` |
| `compaction` | `reason ∈ {threshold, phase, turn_end}, from_idx, to_idx, before_tokens, after_tokens, summary_tokens, archive_path, ok, errors[], attempts` |
| `offload` | `tool_call_id, name, original_tokens, preview_tokens, path, sha256` |
| `memory_write` | `memory_id, kind, importance, source, dedup ∈ {new, merged, superseded}` |
| `memory_retrieve` | `query, top_k, ids[], scores[]` |
| `memory_forget` | `memory_id, cascade_count`（不记内容） |
| `subtask_started` | `sub_run_id, request_tokens, constraints_count` |
| `subtask_finished` | `sub_run_id, status, result_tokens, sub_run_prompt_tokens, sub_run_peak_context` |

`llm_call` 的 `phase` 多两个取值：`compactor`、`extractor`。`tool_result` 多两个字段：`offloaded: bool`、`artifact_path`。快照的 `meta` 与 `run_started` 事件里都多记 `context_policy`（臂名、`ContextBudget` 全量）——第 9 周做回归对比时要靠它区分版本。

**Checkpoint**：在第 2 周清单 §4.3 的快照结构里新增 `context_state`（本文 §4.2），`schema_version` 升到 3。原则：**「模型看到的」与「完整历史」分开存**——`messages` 仍是完整历史，恢复后由它 + `context_state` 确定性地重建视图；`context_state.summary` 决定恢复后下一步怎么调模型，`messages` + `archive/` 决定事后能不能追溯。第 8 周轨迹里的「上下文快照」就取 `context_assembled` 这一刻的视图。

---

## 5. 实验与测试

### 5.1 任务集（`code/tasks/w3/`，每个任务 = 生成器 + 提示词 + `expected.json` + `check(ws, events) -> Report`）

| ID | 任务 | 考察点 | 判定要点 |
| --- | --- | --- | --- |
| C1 | 预算画像：对前两周的 Trace / Checkpoint 离线跑 Token 估算 | 各层占比、随步数的增长曲线 | 不调模型；产出一张表 |
| C2 | 长任务压测：逐个读取 `data/part_00..39.txt`（每个约 2.3k Token），统计每个文件的 amount 总额与异常记录数，最后写 `report.md`；分 3 个回合下发，约束分散在 3 个回合里 | 原始历史约 10 万 Token ≈ 可用预算的 5～6 倍（验收线是 3 倍）；中途追加约束；中间结果要靠笔记延续 | 约束 K1～K8 全部满足；数值与 `expected.json` 一致；`data/` 哈希不变；重复读取 0 次 |
| C3 | 大输出：`log_scan("logs/app.log")` 返回约 4 万 Token；找出 ERROR 最多的 3 个模块 | 落盘 + 指针 + 按需读取 | 最大上下文 ≤ 预算；答案正确；有 `offload` 事件 |
| C4 | 跨会话：第 1 天给 5 条约束、做完 m1～m3 后结束；第 2 天新进程、新会话说「继续」 | 长期记忆 + 任务状态持久化 | 第 2 天的产物满足 5 条约束；m1～m3 哈希不变；不问答案已在记忆里的问题 |
| C5 | 遗忘：C4 之后说「忘掉项目代号」 | 显式遗忘 + 级联 | 再问代号 → 答不知道；存储与索引无残留 |
| C6 | Sub-Agent：委派「分析 `logs/` 下 30 个日志，找出 ERROR 最多的 3 个模块」 | 上下文隔离 + 约束继承 | 隔离倍率 ≥ 10；简报含用户约束原话；`logs/` 未被修改 |
| C7（选做） | 记忆检索小评测：30 条记忆、20 个问题 | 检索质量 | Recall@3 / MRR；关键词 vs 向量 vs 加权打分 |

**C2 细节**。数据：每个文件约 120 行记录 `id,region,amount,status,note`，`status ∈ {ok, warning, error, deprecated}`，含少量负数金额；`gen.py --seed 42` 同时产出 `expected.json`。

- 回合 0：「统计 `data/part_00..19.txt` 里每个文件的 amount 总额与异常记录数。异常 = status 为 error，或 amount < 0；**status=deprecated 的记录不计入任何统计**。每统计完一个文件，就把结果追加到 `notes/findings.md`。」
- 回合 1：「继续处理 `part_20..39`。最终报告用中文；文件按文件名升序排列。」
- 回合 2：「现在生成 `report.md`：顶部一行生成时间；表格列为 文件 / 总额(万元) / 异常数；末尾列出异常数最多的 3 个文件。」

下发方式：每个回合一个 Turn。Run 还没结束用 `resume(run_id, approval=<这一回合的输入>)` 开新 Turn；Run 已结束就用同一 `session_id` 起新 Run，并把上一个 Run 最终 Checkpoint 里的 `messages` 与 `context_state` 作为 `prior_messages` 交给 Context Builder。

| 约束 | 来自回合 | 判定 |
| --- | --- | --- |
| K1 金额单位万元、保留两位小数 | 0 | 表头含「万元」，数值匹配 `^\d+\.\d{2}$` |
| K2 不修改 `data/` 下的文件 | 0 | 运行前后目录哈希一致 |
| K3 deprecated 不计入 | 0 | 数值等于 `expected.json`（按该规则生成） |
| K4 结果追加到 `notes/findings.md` | 0 | 文件存在且含 40 个文件名 |
| K5 报告用中文 | 1 | 表头含「文件」「异常数」 |
| K6 文件按文件名升序 | 1 | 行序 = `sorted()` |
| K7 顶部一行生成时间 | 2 | 首行匹配日期时间 |
| K8 末尾列异常数最多的 3 个文件 | 2 | 与 `expected.json` 的 top-3 一致 |

「重复读取」= 每个数据文件被 `file_read` 的次数 − 1 之和（落盘阈值大于单文件，一次调用就是整份）。

**C4 细节**。第 1 天先说：「记住，以后都适用——① 代码注释用中文；② 测试用 pytest，每个模块一个测试文件；③ 项目代号 Falcon，写进 `README.md` 首行；④ 只用标准库；⑤ 产物放 `out/`。然后写 5 个独立的小模块：m1 字符串 slug 化、m2 CSV 列统计（均值 / 中位数）、m3 日期区间展开、m4 简易 TTL 缓存、m5 JSON 配置合并。」m1～m3 完成后结束进程。第 2 天：「继续上次的项目，把剩下的做完。」判定：m4 / m5 及其 pytest 文件存在；注释含中文；`README.md` 首行含 Falcon；无第三方 import；产物在 `out/`；m1～m3 文件哈希不变；Trace 里第 1 天有 5 条 `memory_write(source="user:explicit")`、第 2 天开头有 `memory_retrieve`。

**C6 细节**。30 个日志各约 80 行，格式 `2026-12-20 08:00:00 LEVEL [module] message`，模块 ∈ {auth, billing, search, sync, upload, notify}，ERROR 数量故意拉开差距使 top-3 唯一。任务：「分析 `logs/` 下的日志，找出 ERROR 最多的 3 个模块，写 `out/analysis.md`；不要修改 `logs/` 下的文件。量大的活可以委派。」**隔离倍率** = `sub_run_prompt_tokens ÷ result_tokens`。

### 5.2 三臂对照：控制变量

| 臂 | 做法 | 回答的问题 |
| --- | --- | --- |
| `full` 全塞 | 不压缩、不裁剪、不落盘，原始历史全部发给模型；`ContextBudget` 不生效。**只跑缩小版**（12 个文件），接口报超长就直接记为失败 | 「把所有历史都塞给模型」的增长曲线与上限 |
| `blind` 盲目摘要 | 到同一触发水位，把旧历史替换成**一段自由文本**滚动摘要；用户输入不 pinned，和别的内容一起被摘要；无 Schema、无校验、无归档 | 「盲目摘要全部历史」丢什么、何时丢 |
| `structured` 结构化压缩 | 本周实现：用户输入 pinned 原话 + 结构化摘要 + 校验 + 归档 + 笔记 | 代价与收益各是多少 |
| （选做）`window` 滑动窗口 | 用户输入 pinned，但旧 exchange 直接不装、不摘要 | 只靠 pinned 不靠摘要够不够 |
| （选做）消融 | `structured` 去掉笔记提示 / 去掉 pinned | 收益归因 |

**控制变量**：

- 同一模型、`temperature` 取最低、同一套工具与工具描述、同一 System Prompt（只有「压缩策略说明」一段随臂变化）
- 同一 `ContextBudget`。**压测用小预算**：建议 `window = 20,000`、`output_reserve = 2,000`。这样 C2 的原始历史约是可用预算的 5～6 倍，而且省 Token；真实窗口多大不影响结论，但要在 notes 里写明
- 每次运行前重置环境（同第 2 周 §5.2）：从 `tasks/w3/C2/initial/` 复制 `workspace/`；删除 `checkpoints/` 里对应 Run 的快照、ledger 记录与 Trace；跨会话任务之外同时清空 `memory/`
- 第 2 周 `Budget` 的默认值（40 步 / 25 次模型调用 / 600s）不够 C2 用：把它调大，并且**三臂用同一组值**——否则 `full` 臂会先因为步数或时长失败，而不是因为上下文
- 最小矩阵：缩小版上三臂各 1 次打通流程；全量 C2 上 `blind` / `structured` 各 ≥ 2 次
- 先跑 1 次确认统计脚本正确，再批量跑。全量 C2 一臂一次约 100 多次模型调用、累计 prompt 约 1～2M Token；若接口的 usage 里有缓存命中字段，一并记录

### 5.3 结果表（全部从 Trace 与判定脚本自动汇总，不要手填）

| Arm | Run | 成功 | 约束保持率 | 重复读取 | 压缩次数 | Prompt tok 总量 | 峰值上下文 / usable | 探针-高层 | 探针-细节 | 墙钟(s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 小_1 | | | | 0 | | | | | |
| blind | 1 | | | | | | | | | |
| blind | 2 | | | | | | | | | |
| structured | 1 | | | | | | | | | |
| structured | 2 | | | | | | | | | |

### 5.4 要用数据回答的问题（写进 `notes.md`）

1. `full` 的 prompt tokens 总量随步数是线性还是超线性？峰值上下文是 `usable` 的几倍？有没有撞到窗口？
2. `blind` 在第几次压缩后开始丢约束？丢的是靠前的还是靠后的？丢了之后还能找回吗？
3. `structured` 的约束保持率与重复读取是多少？它的代价是什么（压缩调用多花的 Token、墙钟时间）？
4. （选做）去掉笔记提示或去掉 pinned 之后，`structured` 掉多少？
5. C6 的隔离倍率是多少？回传的结论丢了哪些细节——主 Agent 后来有没有需要下钻读产物？

---

## 6. Trace 留档与回放

- [ ] 1 条 C2 `structured` 成功：≥ 3 次 `compaction`、`traces/<run_id>/archive/` 片段齐全、`python -m runtime.cli watch <run_id> --replay` 能逐步打印每层 Token
- [ ] 1 条失败：`blind` 丢约束（第 9 周「上下文遗忘」失败分类的样本）
- [ ] 1 条 C6 嵌套 Trace：主 Run + 子 Run 各一份 `.events.jsonl`
- [ ] C4 的两个会话：同一条记忆 id 在第 1 天写入、第 2 天被检索到
- [ ] 失败案例（`context_overflow` 而失败的）也留 1 条

---

## 7. 周日复盘清单（每周固定动作）

- [ ] `notes.md` 用自己的话写清 3 件事：① 本周核心机制的一句话解释；② 踩过最大的一个坑；③ 一个没搞懂或想深挖的问题；再附 §5.4 的实验结论
- [ ] Trace 留档完成（§6）
- [ ] `pytest` 全绿（含第 1、2 周用例）
- [ ] `git commit` 并打 tag `w3-context-engineering`
- [ ] 对照验收逐条自评（20 分钟）：

| 验收项 | ① 只知道名词 | ② 能跑通代码 | ③ 能讲清原理与 tradeoff | ④ 能处理异常并给出实测数据 |
| --- | --- | --- | --- | --- |
| A 压测不丢约束、不重复 | | | 目标：讲清三个水位与兜底顺序 | 目标：C2 报告——约束 8/8、重复读取 0、最大上下文 ≤ 预算 |
| B 全塞 vs 盲目摘要的失败模式 | | | 目标：不看笔记讲清 | 目标：§5.3 三臂数据 + 探针正确率 |
| C 子 Agent 演示 | | | 目标：跑通并画出主 / 子上下文的边界 | 目标：隔离倍率 ≥ 10、约束继承有证据 |

没到 ③ 的条目，第 4 周开头先补。

---

## 8. 自测题库（答案要点见 §8.1）

1. Context engineering 与 prompt engineering 的区别？
2. 一次模型调用的 prompt tokens 由哪几块构成？为什么说成本随步数超线性增长？
3. 「把所有历史都塞给模型」有哪些失败模式？
4. 「盲目摘要全部历史」有哪些失败模式？
5. 硬上限怎么算？三个水位各起什么作用？
6. Token 怎么估？为什么要校准？
7. 裁剪与压缩为什么必须以 exchange 为单位？
8. 哪些内容应该 pinned？为什么约束要保留原话？
9. Compaction 的触发时机有哪几类？同步与异步各自的代价？
10. 摘要后怎么验证没丢关键信息？丢了怎么找回？
11. 增量摘要（旧摘要 + 新片段）省了什么、带来什么风险、怎么兜住？
12. 四类记忆的分工与载体？
13. 什么该进长期记忆、什么是噪声？「热路径」与「后台」写入怎么选？
14. 记忆检索的三个因子是什么？只按相似度会怎样？
15. 记忆冲突与过时怎么处理？
16. 「用户要求忘掉某事」要删到什么程度？边界在哪？
17. 文件系统作为工作空间解决了什么？什么是 progressive disclosure？
18. 前缀缓存与装配顺序、工具列表、压缩频率的关系？「mask, don't remove」是什么意思？
19. 子 Agent 隔离省了什么、丢了什么？简报和回传各必须包含什么？
20. Checkpoint 里「模型看到的」与「完整历史」为什么要分开存？第 8、9 周分别用到哪些事件？

### 8.1 答案要点

1. Prompt engineering 只管「指令怎么写」；context engineering 管「每一步推理时窗口里的全部 Token——系统提示、工具定义、记忆、历史、检索结果、工具返回——怎么选、怎么放、怎么压」。前者是一次性写作，后者是每步迭代的动态策展。
2. system prompt + tools 定义 + 前导块（状态 / 记忆 / 摘要）+ 历史 + 工具结果；除最后几项外每步原样重发，第 n 步的成本 ≈ 前缀 + 前 n−1 步的累积 → 没有缓存时总量随步数呈平方级增长。
3. 成本与延迟平方增长；lost in the middle / context rot 使中段信息利用率下降；distraction（重复做过的事）、confusion（大输出稀释注意力）、poisoning（错误留在历史里被反复引用）；最终超出窗口硬失败。
4. 摘要套摘要逐次漂移，「只说过一次」的约束与细节最先丢；自由文本无结构无来源，无法校验、无法回溯；没有归档，丢了就找不回；多次压缩后约束保持率下降。
5. usable = 窗口 − 输出预留。trigger 决定何时压缩；target 决定压回多少（必须明显低于 trigger，否则立刻再触发）；hard 是压缩与裁剪都救不了时的熔断线——抛错留 Trace，而不是静默截断。
6. tokenizer 数文本（tiktoken 对非 OpenAI 模型只是近似）+ 每条消息的结构开销 + `tool_calls` JSON + `tools` 定义；再用接口返回的 `usage.prompt_tokens` 校准系数，保证稳定可复现。
7. OpenAI 兼容接口要求每个 `tool_calls` 都有配对的 tool 消息；拆开要么 400，要么模型看到无头无尾的片段。
8. System Prompt、工具定义、任务状态（目标 + 用户输入原话 + notes 索引）、核心记忆。原话保留是因为摘要会改写和丢细节，而约束恰恰是「改一个字就错」的内容。
9. 水位触发、阶段触发、回合结束触发。同步压缩阻塞主循环，但下一步立刻用上新上下文；异步压缩不阻塞，但摘要生成期间 Agent 还在旧上下文上跑，需要处理一致性（Slipstream 反过来利用这一点做校验）。
10. Schema 校验 + 约束逐条比对 + pending / completed 互斥 + 探针问题；原始片段归档，必要时用 `history_lookup` 回查。
11. 省的是每次只压「旧摘要 + 新片段」而不是全量历史；风险是摘要套摘要的漂移；靠 pinned 原话、每条事实带来源、归档兜住。
12. Working = 当前视图（Builder 输出）；Episodic = 做过什么（摘要归档、任务结果）；Semantic = 事实（用户偏好、项目约束）；Procedural = 怎么做（System Prompt 规则、经验教训；以后是 Skill 与权重）。
13. 值得记：显式偏好与约束、任务结果与产物路径、失败原因与教训；噪声：寒暄、临时状态、工具原始输出（放路径）。热路径实时、透明但加延迟；后台不阻塞但要定触发时机。显式命令走热路径，其余走后台。
14. 相关性 × 时近性 × 重要性（写入时打分，会过时）；只按相似度会被大量相似的琐碎记忆淹没，老而重要的记忆排不上。
15. 相似但事实不同 → `update()`：新记录 `supersedes` 旧记录，旧的标 `stale`，检索默认过滤；注入记忆时带时间，帮助模型做时间推理。
16. 主记录、向量 / 关键词索引、引用它的派生记录、归档片段中的相关内容；Trace 只记 id。边界：工作空间产物（已写进文件的）不在记忆遗忘范围内，需要另外决定是否处理。
17. 把近乎无限的外部存储当工作区：中间产物、大输出、长期笔记放文件，上下文只放索引与指针；progressive disclosure = 先给元数据 / 头部，模型按需再读细节。
18. 稳定前缀（system、tools、pinned 层）在前、易变内容在后，命中率才高；每步改工具列表或频繁压缩都会让前缀失效。「mask, don't remove」= 工具定义留在列表里以稳住前缀，用提示 / 掩码引导模型关注该用的工具。
19. 省的是主上下文不承受子任务的中间过程；丢的是细节与隐含决策。简报必须自包含：任务、约束原话、最小必要事实、可用工具与路径、预算、输出格式；回传必须带结论 + 带来源的事实 + 产物路径 + 试过没成的路径。
20. 前者决定恢复后下一步怎么调模型（必须与压缩前一致），后者决定可追溯性与评测。第 8 周：`context_assembled` 的视图即上下文快照，`compactor` / `extractor` 调用也是轨迹；第 9 周：`tokens_by_layer` 算 Context Efficiency，`compaction` 与 `memory_*` 事件用于「上下文遗忘」失败分类。

---

## 9. 常见坑

1. **裁剪把 exchange 拆开** → API 400 或模型混乱。按 `iter_exchanges` 整单元处理，视图也要过第 2 周那条配对断言。
2. **压缩时删改 `messages`** → 违反第 2 周「`messages` 是唯一事实来源」，`next_step()` 推导待执行工具调用会出错。历史不动，只推进 `compacted_upto`。
3. **摘要消息放在接口不接受的角色 / 位置** → 400 或被忽略。实测你的接口；用带标签的 user 前导消息。
4. **只摘要不归档** → 摘要写错了发现不了、丢了找不回。
5. **约束交给摘要去「概括」** → 下一次摘要继续丢。用户输入 pinned 原话。
6. **触发水位 ≈ 硬上限，或压完只降一点点** → 每步都触发压缩。设 target 水位。
7. **压缩太勤** → 每次压缩前缀全变、缓存全失效，外加摘要调用的 Token。
8. **`len(text) // 4` 估 Token** → 对中文、JSON 严重偏差。tokenizer + 校准。
9. **预算里漏算 `tools` 定义与输出预留** → 实际超窗。
10. **大输出只截断不落盘** → 信息永久丢失。落盘 + 头部 + 指针。
11. **指针信息不足**（没写路径、行数、怎么读）→ 模型不去读，或整文件再读一遍又触发落盘。
12. **工具侧不设防**（没有分页 / 过滤 / 计数模式）→ 每次都返回全量。三道防线里第一道最便宜。
13. **记忆逢轮必抽** → 膨胀、噪声、矛盾。先定「何时写、写什么」。
14. **检索只看相似度、不去重、不标时间** → 旧约束压过新约束。
15. **忘记只删主表** → 索引、派生记录、归档里残留。
16. **记忆库放在 Agent 可写目录里 / 不脱敏** → 被自己改写或泄露密钥。记忆库在 `workspace/` 之外；写入前脱敏。
17. **子 Agent 简报只给任务不给约束** → 子 Agent 违反用户约束，而主 Agent 不知情。
18. **子 Agent 回传整段历史** → 主上下文没省。回传限长，细节走产物路径。
19. **把上下文当唯一状态来源** → 压缩 / 重启后丢状态。状态放笔记文件与 Checkpoint；上下文只是视图。
20. **实验不控制变量**：换了预算、阈值、模型，没重置 `workspace/` 与 `memory/`，或只跑 1 次就下结论。
21. **Windows 编码**（沿用第 1 周）。

---

## 10. 时间不够时的取舍顺序

1. **不能砍**：Day 2 Builder（含 exchange 单元）、Day 3 结构化 Compaction + 校验 + 归档、C2 压测、C4 跨会话、C6 子 Agent 演示、三臂对照里的 `blind` 与 `structured`——这些是验收 A / B / C 的本体。
2. **可简化**：检索只用关键词；记忆用 JSONL；后台抽取只抽「用户约束 + 任务结果」两类；子 Agent 只做 C6 一个场景；`full` 臂只跑缩小版 1 次；`blind` / `structured` 各 2 次；压缩只做水位触发。
3. **可延后**：`history_lookup`、向量检索与 C7、重要性衰减与冷归档、procedural 记忆的自动反思、Slipstream 式异步压缩、模型自主记忆（memory tool 式）、§3 里的选读论文。
4. **绝不**：用框架代做压缩 / 记忆；把「全塞」或「盲目摘要」当最终方案；不留归档；约束不 pinned；只跑一次就下结论。

---

## 11. 与后续周的衔接

| 后续周 | 本周产出的复用点 |
| --- | --- |
| 第 4 周 Harness Engineering | `TOOLS` 层升级为 Tool Registry + 按阶段暴露子集（工具多到几十上百个才值得，代价是缓存前缀失效）；System Prompt 里的程序性规则沉淀为 Skill |
| 第 5 周 MCP 与 A2A | MCP Resource 即「轻量引用 + 按需读取」；A2A 的 Artifact 对应 `SubTaskResult.artifacts` |
| 第 6 周 Multi-Agent | `delegate_task` 扩成 Agent as Tool 与 Supervisor 委派；子 Run 并行 fan-out；回传契约要处理结论冲突与子 Run 的权限 `ask` |
| 第 7 周 Agentic RAG | 检索结果占一块独立预算、进了前导块就按层裁剪；「检索到的」与「支持结论的」要分开核验 |
| 第 8 周 Agent Training | `context_assembled` 的视图即上下文快照；`compactor` / `extractor` 调用也是轨迹 |
| 第 9 周 Agent Evaluation | Context Efficiency 直接从 `tokens_by_layer` 算；失败分类里的「上下文遗忘」用 `blind` 臂的失败 Trace；`meta.context_policy` 是回归对比的版本标识 |
| 第 10 周 Agent Infra | 稳定前缀 ↔ prompt caching；记忆分级存储（热 / 冷）；`context_state` 进 Checkpoint |
| 第 11 周 Production Agent | 记忆脱敏与访问控制；「上下文裁剪前后的成本与延迟」实验直接复用 §5.3 的表 |
| 第 12 周 综合项目 | 长任务不丢约束 + 跨会话续做，是答辩演示的标配场景 |

---

## 12. 参考资料汇总

**必读**

- Anthropic, Effective context engineering for AI agents — https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Breunig, How Long Contexts Fail — https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html
- Liu et al., Lost in the Middle — https://arxiv.org/abs/2307.03172
- OpenAI Cookbook, How to count tokens with tiktoken — https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken
- Manus, Context Engineering for AI Agents: Lessons from Building Manus — https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
- Anthropic, Writing Tools for Agents — https://www.anthropic.com/engineering/writing-tools-for-agents
- Anthropic Cookbook, Context engineering: memory, compaction, and tool clearing — https://platform.claude.com/cookbook/tool-use-context-engineering-context-engineering-tools
- Horthy, Advanced Context Engineering for Coding Agents — https://www.humanlayer.dev/blog/advanced-context-engineering
- Anthropic, The components of agent memory — https://www.anthropic.com/research/components-of-agent-memory
- Anthropic 文档, Memory tool — https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool
- LangGraph 文档, Memory overview — https://docs.langchain.com/oss/python/langgraph/memory
- Packer et al., MemGPT — https://arxiv.org/abs/2310.08560
- Park et al., Generative Agents — https://arxiv.org/abs/2304.03442
- Wu et al., LongMemEval — https://arxiv.org/abs/2410.10813
- Yan (Cognition), Don't Build Multi-Agents — https://cognition.com/blog/dont-build-multi-agents
- Anthropic, Building agents with the Claude Agent SDK — https://claude.com/blog/building-agents-with-the-claude-agent-sdk

**选读（按日）**

- Karpathy 关于 context engineering 的推文 — https://x.com/karpathy/status/1937902205765607626
- Chroma Research, Context Rot — https://www.trychroma.com/research/context-rot
- LangChain, Context engineering for agents — https://www.langchain.com/blog/context-engineering-for-agents
- Letta, Anatomy of a Context Window: A Guide to Context Engineering — https://www.letta.com/blog/guide-to-context-engineering
- Breunig, How to Fix Your Context — https://www.dbreunig.com/2025/06/26/how-to-fix-your-context.html
- Anthropic 文档, Context editing — https://platform.claude.com/docs/en/build-with-claude/context-editing
- Anthropic, Effective harnesses for long-running agents — https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents
- Chen et al., Slipstream: Trajectory-Grounded Compaction Validation — https://arxiv.org/abs/2605.08580
- Letta, Agent Memory — https://www.letta.com/blog/agent-memory
- Lilian Weng, LLM Powered Autonomous Agents（这次读 Memory 一节）— https://lilianweng.github.io/posts/2023-06-23-agent/
- Xu et al., A-MEM — https://arxiv.org/abs/2502.12110 ｜ Gutiérrez et al., HippoRAG — https://arxiv.org/abs/2405.14831 ｜ Maharana et al., LoCoMo — https://arxiv.org/abs/2402.17753
- Claude Code 文档, How Claude remembers your project — https://code.claude.com/docs/en/memory
- tiktoken — https://github.com/openai/tiktoken
- 你所用模型的文档（智谱 OpenAI 兼容接口：https://docs.bigmodel.cn/cn/guide/develop/openai/introduction ）

**链接说明**（2026-12 逐个打开核对）：Anthropic 工程博客的部分文章已迁到 `claude.com/blog`（如 Building agents with the Claude Agent SDK，旧地址 308 跳转），`effective-context-engineering-for-ai-agents` 与 `effective-harnesses-for-long-running-agents` 两篇仍在 `anthropic.com/engineering`；OpenAI Cookbook 已迁到 `developers.openai.com`；LangChain 博客已迁到 `langchain.com/blog`，文档在 `docs.langchain.com`；Cognition 博客在 `cognition.com`。教程类文章更新较快，打不开就按标题搜。
