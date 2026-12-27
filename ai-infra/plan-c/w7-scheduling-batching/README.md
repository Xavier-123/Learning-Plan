# 第 7 周 · 调度与批处理 · 详细自学清单

> 上游文档：`../../PLAN-C-底座与算子学习路线.md`（「第 7 周 · 调度与批处理」一节，第 235-250 行）
> 上周：`../w6-attention-kv-cache/README.md`（KV 块怎么分配、注意力为什么注册成自定义算子 —— 本周的调度器就站在「分配块」那一层之上）
> 节奏：约 13 小时，Day 0 + 7 天。工作日 1-1.5h，周末各 2.5-3h。
> 本周目标：
> 1. 讲清静态批处理浪费在哪、迭代级调度怎么把浪费消掉
> 2. 给一个 workload，说清 TTFT / TPOT / 吞吐三者怎么互相拉扯，并把「token 数」换成「毫秒」
> 3. 顺着 vLLM V1 源码走完一步调度，画出请求的状态机
> 4. 用自己跑出来的数据解释 chunk size 的取舍（计划的验收项）
> 5. 讲清约束解码怎么保证 100% 合法的 JSON
>
> **本文件是清单，不是实验记录。** 这次没有运行任何脚本，文中没有新测出来的数字。三种标注：
> **〔已核对〕** 2026-12-27 打开本地文件确认过的路径、行号、内容 ｜ **〔历史〕** 第 5 / 6 周 README 里已经测过的数字，本周拿来对照 ｜ **〔预期〕** 假设，以你实际跑出来的为准 —— 不一样就改这一行。
> 每条前面的 `[ ]` 做完打勾；带 ★ 的是计划验收的落点。行号只对本地 vLLM 快照（main @ `9ad071aadc`，2026-12-22）有效，换版本后按函数名重新 grep。

**一句话地图**：调度 = 每一步前向之前决定「谁进这一批、每个请求这一步算多少 token」。约束有三样（并发名额、每步 token 预算、KV 显存），目标是在 TTFT / TPOT / 吞吐之间取一个配比。本周所有内容都挂在这句话上。

---

## 开工前必须先看清的六件事

### 1. 你现有的脚本测不了 TTFT，chunk 开小时长请求还跑不完〔已核对，读代码〕

`attn_opt_and_chunked_prefill.py` 的 `simulate_serving()`（第 267-405 行）：

- 只记 TPOT：`RequestState.decode_latencies_ms`（118 行）和最大毛刺（401 行）。没有任何「首 token」的记录点
- 只跑两个配置：`chunk_size=None` 和 `512`（420-422 行）
- 循环只盯 Req 0 / 1（316 行 `for r in reqs[:2]`）：两个老请求各再出 16 个 token 就结束，共 16 步（第 0-15 步）。长请求 Req 2 在第 3 步到达，要 `ceil(4096 / chunk)` 步才做完 prefill：

| chunk | 512 | 320 | 256 | 128 | 64 |
| --- | --- | --- | --- | --- | --- |
| 块数 | 8 | 13 | 16 | 32 | 64 |
| prefill 在第几步做完 | 10 | 15 | 18 | 34 | 66 |
| 现有循环里跑得完吗 | 能 | 刚好 | **不能** | **不能** | **不能** |

所以扫参之前要先改两处：补 TTFT 记录点、把终止条件改成三个请求都跑完。D4 给了逐行改法。

第 5 周跑出来的历史数字〔历史〕（对照用，不是本周新测的）：

| 配置 | TPOT 平均 | 最大毛刺 | 总步数 |
| --- | --- | --- | --- |
| NoChunk_Blocking | 46.52 ms | 413.18 ms | 17 |
| Chunked_512 | 44.52 ms | 85.39 ms | 16 |

（另一次运行是 40.25 / 344.37 与 29.50 / 92.50，见 `../w5-nsight/README.md`。）

### 2. 本地 vLLM 的 `schedule()` 有 1260 行，八成本周不用读〔已核对〕

`vllm/v1/core/sched/scheduler.py` 共 4612 行，`schedule()` 占 815-2075 行。D3 给了 18 条带行号的阅读顺序，真正要读的约 250 行。读到这些关键词直接跳：encoder / multimodal、connector / KV transfer、DP prefill / hold、Mamba、spec / draft、LoRA、streaming / session、pause state。

### 3. 状态的名字和计划里写的不一样〔已核对〕

计划写的是 pending → running → finished。本地 V1 的枚举（`vllm/v1/request.py:434-450`）是 `WAITING` / `RUNNING` / `PREEMPTED`，加六个 `FINISHED_*`（`STOPPED` / `LENGTH_CAPPED` / `ABORTED` / `IGNORED` / `ERROR` / `REPETITION`），另有三个「卡住的等待」：`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` / `WAITING_FOR_REMOTE_KVS` / `WAITING_FOR_STREAMING_REQ`。画图按 V1 的名字画。

### 4. 本地没有 SGLang 源码〔已核对〕

`E:/LLM/7-Study/Generative-AI-Studies/Inference/sglang/` 是空目录。约束解码改读：书 §10.4.2 + 本地 vLLM 的 xgrammar 后端（机制相同）+ SGLang 在线文档（见 D6）。

### 5. 书里有现成的第 8 章；六处说法要和代码 / 数据对账〔已核对〕

计划这一节没列素材。书《第 8 章 调度与批处理》就是本周的主教材，另有第 9 / 10 / 19 章的几节。书上有几处和本地代码对不上，读的时候心里有数：

| 书里 | 本地代码 | 怎么处理 |
| --- | --- | --- |
| §8.2.3 / §9.3.1 讲 V0 的三个队列 `waiting` / `running` / `swapped` | V1 没有 `swapped`：`waiting` + `running` + 两个附属队列（`scheduler.py:265-276`）；抢占只重算（`:2112` 把 `num_computed_tokens` 清零） | 按书理解 V0 的思路，按代码记 V1 的实现 |
| §9.7.1 的 `swap_space` 参数 | 在本地快照的 scheduler / config / arg_utils 里搜不到 | 跳过 |
| §8.3.2「分成 k 块，TTFT 大约变为原来的 k 倍」 | 是近似：prefill 的计算总量基本不变，多出来的是 k 倍的每步固定开销 + 每步的 decode 伴跑 | D4 用你的数据检验它在哪个 chunk 区间成立 |
| §8.3.2 的 `t_prefill©` | 排版错误，应为 `t_prefill(C)` | 知道就行 |
| §8.2.3 伪代码第 135-136 行 `else: break` | 对应 `scheduler.py:1560-1567`（chunked prefill 关闭时的分支）；开着时走 `:1569` | 读伪代码时把这一行和真实代码对上 |
| §8.3.3 / §9.4.3 / §9.7.1 对默认 `max_num_batched_tokens` 的三种说法（2048 / 2048-8192 / 8192） | `SchedulerConfig.DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048`（`vllm/config/scheduler.py:41`）；按用途选默认值的表在 `vllm/engine/arg_utils.py:3113-3206` | 别背数字，记「默认随用途变，量级 2048-8192」 |

### 6. 第 5 / 6 周 README 里的工作目录已经失效〔已核对〕

那两份 README 让你 `cd E:/LLM/7-Study/Generative-AI-Studies/Inference/ai-infra`，这个路径现在不存在。`plan-c/` 在 `E:/LLM/7-Study/Learning-Plan/ai-infra/plan-c/`，本周命令都按新路径写。

---

## 路径与素材

| 东西 | 位置 | 本周怎么用 |
| --- | --- | --- |
| 本周目录 | `E:/LLM/7-Study/Learning-Plan/ai-infra/plan-c/w7-scheduling-batching/` | 代码、笔记都放这里 |
| 书 | `E:/LLM/7-Study/Generative-AI-Studies/Inference/llm-inference-book-main/《大模型推理优化：原理、系统与实践》/` | 第 8 章全周；第 9 / 10 / 19 章各取几节 |
| 两篇笔记 | 同上目录的 `vllm中的 chunk prefill.md`、`chunk prefill 和 PD分离的对比.md` | D4 的直觉版讲解 |
| 现有脚本 | `E:/LLM/7-Study/Generative-AI-Studies/Inference/attn_opt_and_chunked_prefill.py` | **复制一份到本周目录再改**，原文件别动（第 5 周 README 在引用它的行号） |
| vLLM 源码 | `E:/LLM/7-Study/Learning-Plan/ai-infra/vllm-Guide/vllm/` | D3 / D6 只读不跑 |
| 知识库 | `E:/LLM/7-Study/Generative-AI-Studies/大模型体系化知识库/4. 推理优化篇.md` | 305-345 行三小段，D1 花 5 分钟扫一遍 |
| Python | `E:/LenovoSoftstore/Install/miniconda3/envs/swift/python.exe`（下文记作 `$PY`） | 控制台是 GBK，带 `-X utf8` |

---

## 每天的时间分配

| 天 | 时长 | 内容 | 类型 |
| --- | --- | --- | --- |
| Day 0 | 30min | 核对路径、复制脚本、跑一次未改动的副本当基线 | 跑 |
| D1 | 1.5h | 静态批处理的浪费 → 迭代级调度；TTFT / TPOT / 吞吐的定义 | 读 + 手算 |
| D2 | 1h | 一步要多久：token 数 → 毫秒的成本模型；纸面时间线 | 算 |
| D3 | 2.5h | ★ vLLM 调度器主循环 + 请求状态机 | 读源码 |
| D4 | 2.5h | ★ Chunked prefill：理论 + 给脚本补 TTFT + 扫 chunk size | 读 + 改 + 跑 |
| D5 | 2.5h | ★ 最小调度模拟器 | 写 |
| D6 | 1.5h | FCFS / 优先级 / 抢占；约束解码 | 读 |
| D7 | 1h | 状态机图、对比表、笔记、回顾 | 写 |

合计 ≈ 13 h。D3 放不进一个工作日就拆成两天（第 1-9 条一天，10-18 条一天）。压到 10 h 看「时间不够怎么砍」。

---

## Day 0 · 路径核对 + 基线（30 分钟）

- [ ] 核对上表 7 个路径都在：

```bash
ls "E:/LLM/7-Study/Generative-AI-Studies/Inference/llm-inference-book-main/《大模型推理优化：原理、系统与实践》/" | grep "第8章"
ls "E:/LLM/7-Study/Generative-AI-Studies/Inference/attn_opt_and_chunked_prefill.py"
ls "E:/LLM/7-Study/Learning-Plan/ai-infra/vllm-Guide/vllm/vllm/v1/core/sched/scheduler.py"
ls "E:/LLM/7-Study/Generative-AI-Studies/大模型体系化知识库/4. 推理优化篇.md"
```

- [ ] 复制脚本，**不改一个字**，先跑一次当基线：

```bash
PY="E:/LenovoSoftstore/Install/miniconda3/envs/swift/python.exe"
cd E:/LLM/7-Study/Learning-Plan/ai-infra
cp "E:/LLM/7-Study/Generative-AI-Studies/Inference/attn_opt_and_chunked_prefill.py" plan-c/w7-scheduling-batching/d4_chunk_sweep.py
"$PY" -X utf8 plan-c/w7-scheduling-batching/d4_chunk_sweep.py
```

- [ ] 把最后两行 `TPOT -> 平均 / 最大毛刺 / 总 Step 数` 和「开工前」第 1 条的历史数字并排写进 `notes.md`。量级对得上（平均几十毫秒、毛刺 85-413 ms）就继续；差好几倍先别往下做，按下面两条查
- [ ] 计时前看卡是不是空的（第 6 周被残留进程坑过）：

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

- [ ] `notes.md` 第一行写下：本周实际能拿出多少小时。决定砍哪些之前先有这个数

**Day 0 验收**：基线两行数字进了 `notes.md`。

---

## D1 · 静态批处理的浪费 → 迭代级调度；三个指标（1.5h）

### 要搞懂

**静态批处理把「一批」当成不可分割的调度单元**，由此产生四类浪费（书 §8.1）：

| 浪费 | 怎么产生 | 后果 |
| --- | --- | --- |
| 木桶效应 | 整批一起开始、一起结束，先做完的请求占着位置空转 | 利用率 = Σ 生成长度 ÷ (最长长度 × 批大小)；书图 8-1 的 20 / 80 / 150 / 50 → 50% |
| 凑批等待 | 先到的请求要等后面的到齐 | 排队时间直接进 TTFT |
| 新请求插不进来 | 批次跑到一半有空位也进不去 | TTFT 多等「上一个批次什么时候结束」 |
| 预留显存 | 按最大长度预留 KV | 同时能跑的请求变少（第 6 周的 PagedAttention 解决的是这一条） |

**连续批处理 = 迭代级调度**（书 §8.2.1，出自 Orca）：调度粒度从「一批的生命周期」细化到「一次前向」。每步前决定谁继续、谁加入；每步后谁结束谁立刻离开、释放显存。它消除的是上表第 1、3 两类（书图 8-2 后一段）：**空转计算**和**新请求等整批结束**。第 2 类（排队）在高负载下依然存在；第 4 类是 PagedAttention 的事。

**吞吐量的对比式**（书 §8.2.1）：静态 `B · L̄ / (L_max · t_step)`，连续 `B_max / t_step`。差距由 `L_max / L̄` 决定 —— 生成长度越偏斜，差距越大。

**三个指标**（书 §19.1.2）：

| 指标 | 定义 | 包含什么 | 由什么决定 |
| --- | --- | --- | --- |
| TTFT | 请求到达 → 第一个 token | 排队 + prefill | 队列长度、prompt 长度、**chunk 大小** |
| ITL / TPOT | 相邻两个输出 token 的间隔 | 一步的时间 | batch 大小、有没有 prefill 混进来 |
| 吞吐 | 输出 token/s 或 请求/s | —— | GPU 每步在做多少有效计算 |

- `E2E = TTFT + ITL × (输出长度 − 1)`
- 延迟分布右偏，**报 P50 / P99，不只报均值**
- 泊松到达下 λ 接近服务能力 μ 时排队时间雪崩（Little 定律）；延迟-吞吐曲线是「L 形翻转」

**vLLM 自己怎么算**〔已核对〕：TTFT = 第一个 token 时刻 − `arrival_time`（`vllm/v1/metrics/stats.py:554-555`）；TPOT = `decode_time / (生成 token 数 − 1)`（`:644-648`）—— 不含第一个 token，排队时间不算在 TPOT 里。
→ **说 TPOT 之前先问「谁的 TPOT」**：只有正在 decode 的请求才谈 TPOT。长请求自己的 prefill 时间是它的 TTFT，不是它的 TPOT。

### 读这些

- [ ] 书 §8.1（第 13-41 行）：四类问题 + 图 8-1
- [ ] 书 §8.2.1-8.2.2（第 49-94 行）：图 8-2 两条时间线逐格看一遍
- [ ] 书 §19.1.2（第 43-72 行）：指标定义、百分位、到达模型、延迟-吞吐曲线
- [ ] 知识库 `4. 推理优化篇.md` 第 305-345 行：三小段，5 分钟
- [ ] `vllm/v1/metrics/stats.py:540-556, 626-668`：指出 TTFT 是哪两个时间戳相减、TPOT 的分母为什么减 1

### 手算这些（纸笔，不开电脑也行）

- [ ] 书图 8-1：验证 `(20+80+150+50) / (150×4) = 50%`
- [ ] 把生成长度改成 20 / 80 / 150 / **500**，再算一遍（答案 37.5%）—— 长尾越重越差
- [ ] 同样四个请求、改成连续批处理、始终有新请求补位：利用率的上限是多少？为什么实际达不到？（上限 100%，实际受到达率限制）
- [ ] 用自己的话写 3 行：为什么「批次不可分割」是根因
- [ ] 写下 TTFT / TPOT / 吞吐的两两冲突，三句话（提示：chunk 大小是三者之间的那个旋钮）

### 产出与验收

- [ ] `notes.md`「指标定义」一节（一张三行表 + 一句「谁的 TPOT」）
- 验收：不看书画出图 8-2；说出 TTFT 含哪两段、TPOT 为什么不含第一个 token；一句话说出连续批处理消除了哪两类浪费

---

## D2 · 一步要多久：成本模型 + 纸面时间线（1h）

### 要搞懂

调度器的每个决定最后都变成「这一步喂多少 token」。要判断一个调度好不好，得能把 token 数换成毫秒。第 3-4 周的 roofline 直接拿来用：

```
一步的时间 ≈ t_fixed + max(计算时间, 访存时间)

decode 步（B 个请求各 1 个 token）：
    访存 ≈ 权重 W（整批只读一遍）+ Σ 各请求的 KV      ← 几乎总是访存受限
    时间 ≈ (W + ΣKV) / 带宽
prefill 块（c 个 token）：
    FLOPs ≈ 2 × 参数量 × c（线性层）+ 注意力的 2·c·L·d 那部分
    c 大时计算受限，时间 ≈ FLOPs / 峰值算力
混合步 ≈ t_fixed + prefill 部分 + decode 部分（书 §8.3.2 的简化估计）
```

三个推论，本周反复用：

1. **batch 能提吞吐但不怎么伤 TPOT**：权重只读一遍，B 个请求分摊
2. **prefill 比 decode 一步重几十倍**：所以一个长 prefill 混进来就是一个尖峰
3. **`t_fixed` 是 chunk 大小的下限**：chunk 太小 → 每步时间被固定开销吃掉 → 吞吐塌，TTFT 也没救

你的常量〔历史，第 4-6 周实测，复用不重测〕：HBM 带宽 315 GB/s（纯读 342-368）；BF16 GEMM 峰值 30-31 TFLOPS；eager 一次算子调用 ≈ 21-24 µs；CUDA Graph 里相邻 kernel 间隔 ≈ 1.2 µs。

**顺手算一下你那张脚本**〔已核对参数，手算〕：`MiniLlamaBlock`（hidden 2048）每层参数 = 2048×6144 + 2048² + 2048×8192×2 ≈ 5033 万，8 层 ≈ 4.03 亿，BF16 权重 ≈ 0.81 GB → decode 一步的 roofline 下限 ≈ 0.81 GB ÷ 315 GB/s ≈ **2.6 ms**。而第 5 周的数字反推出纯 decode 步 ≈ 46.52 − 413.18/16 ≈ **20.7 ms**（假设 16 个样本里只有被阻塞的那一个是尖峰）。差出来的七成多是 CPU 发射开销（8 层 × 十几个 eager 算子 + 逐请求的 SDPA 循环），不是 GPU 在算。**记住这个数：脚本里的 `t_fixed` ≈ 20 ms，真实引擎（CUDA Graph）大约 1-2 ms，所以这张脚本上量到的「拐点」不能直接搬到真实引擎。**

### 算这些

- [ ] 选第 4 周 `estimator.py` 里已有的那个模型，取它的权重字节数 W。算 decode 一步的下限 `(W + KV) / 315 GB/s`，B = 1 / 16 / 64 各算一遍（KV 随 B 线性涨，W 不变）
- [ ] 算 4096 个 token 的 prefill 在峰值算力下的下限；除以 decode 一步的时间，得到「一次 4096 的 prefill ≈ 多少个 decode 步」
- [ ] 算一个 512-token 的块在线性层上的 FLOPs ÷ 30 TFLOPS（用脚本的小模型：2 × 4.03e8 × 512 ÷ 3e13 ≈ **13.7 ms**，这是 D4 对账用的数）
- [ ] **纸面时间线**（D5 模拟器的手算版）。五个请求，输出长度 A=20、B=80、C=150 一开始就在；D=50 在第 5 步到达，E=50 在第 8 步到达；并发上限 3；每步等长。分别画出静态批处理（整批跑完才放新请求）和连续批处理（谁完成谁腾位）两条时间线，数出：总步数、槽位利用率（有效 token ÷ 步数 ÷ 3）、D 和 E 的 TTFT。
  手算参考（先自己算，再对）：静态 200 步、利用率 350/550 = 63.6%、D 的 TTFT 146 步、E 143 步；连续 150 步、350/450 = 77.8%、D 16 步、E 73 步。连续批处理剩下的 22% 浪费是「没请求可调度」—— 那是到达率的事，不是调度器的事
- [ ] `notes.md`「成本模型」一节：写下 `t_step` 公式和你代进去的每个数

### 验收

- 给一个模型 + batch 大小，30 秒内说出 decode 一步的下限量级
- 说出为什么调度器能用一个 token 预算同时管 prefill 和 decode（线性层上两者都是「token 数 × 权重」的计算）

---

## D3 · vLLM 调度器主循环 + 请求状态机（2.5h，★）

### 要搞懂

- 引擎每步三件事〔已核对〕，`vllm/v1/engine/core.py:700-730` 的 `step()`：`scheduler.schedule()`（710 行）→ `model_executor.execute_model()`（713 行，取语法掩码在 714 行）→ `scheduler.update_from_output()`（724 行）
- **调度器眼里没有 prefill 阶段和 decode 阶段**。`schedule()` 开头的 NOTE（`scheduler.py:817-826`）：每个请求只有 `num_computed_tokens`，调度就是每步给请求分 token，让「已算」追上「该算」。chunked prefill、prefix caching、投机解码都被同一个模型覆盖
- 两个预算：`token_budget`（841 行，默认 = `max_num_batched_tokens`）和 `input_budget`（844 行）。顺序：**先 running（888 行），后 waiting（1195 行）**；这一步发生过抢占就不接新请求（1197 行）
- 请求以两种身份进 `SchedulerOutput`：新请求 `scheduled_new_reqs` 带全量信息，已在跑的 `scheduled_cached_reqs` 只带增量（`vllm/v1/core/sched/output.py:284-292`）

### 读这些（本地 `vllm-Guide/vllm/`，按顺序；「跳过」里的内容一行都别读）

| # | 位置 | 读什么（行号在 `vllm/v1/core/sched/scheduler.py`，除非另注） | 带着这个问题 |
| --- | --- | --- | --- |
| 1 | `vllm/v1/engine/core.py:700-730` | 整段 30 行：三次调用各在哪 | 调度、执行、回写各是哪一行？ |
| 2 | `vllm/v1/request.py:434-450` | `RequestStatus` 的全部取值 | 哪些是「等」、哪些是「在跑」、哪些是「结束」？ |
| 3 | `vllm/config/scheduler.py:41, 48, 55, 62, 105, 172, 207` | 默认值：预算 2048、`max_num_seqs`、`long_prefill_token_threshold = 0`、`enable_chunked_prefill = True`、`policy = "fcfs"` | chunked prefill 在 V1 里默认开还是关？ |
| 4 | `:815-845` | NOTE + 三个列表（828-830）+ 两个预算（841、844） | 一句话：这个调度器在追什么？ |
| 5 | `:888-1003` | 920-929（这一步要算多少 token，被三个上限截断）、982-1002（为什么 `continue` 不是 `break`）。跳过 895-918、940-977 | 一个 running 请求这一步的 token 数怎么来？ |
| 6 | `:1004-1035, 1088-1097` | `allocate_slots` 返回 `None` → 挑受害者：FCFS 抢 `running[-1]`（1031），优先级策略抢 `(priority, arrival_time)` 最大的（1025-1029）。跳过 1036-1087 | 为什么抢最后到的？ |
| 7 | `:1118-1124` | 四行：进 `scheduled_running_reqs`，扣两个预算 | 预算是怎么被扣光的？ |
| 8 | `:1195-1254` | 1196-1197（有抢占就不接新请求）、1226-1252（循环什么时候停）。跳过 1198-1225 | 为什么发生了抢占就不接新请求？ |
| 9 | `:1289-1290` | 只看一句：`num_computed_tokens == 0` 时才查前缀缓存 | 前缀命中怎么减少这一步要算的 token？（接第 6 周 D6） |
| 10 | `:1518-1569` ★ | 1518（本请求可用的预算）、1529（还差多少 token）、1555-1556（长 prefill 阈值）、1558-1567（chunked prefill 关闭 → `break`）、**1569（开启 → 切一块）**。跳过 1530-1554、1570-1615 | **chunked prefill 就是 1569 这一行。** 关掉之后同一个请求会怎样？ |
| 11 | `:1794-1827` | 1794（出队）、1796（进 `running` 列表）、1811-1815（只允许 `WAITING` / `PREEMPTED` 到这里）、1826（→ `RUNNING`） | 状态在哪一行变成 RUNNING？被抢占过的请求从哪回来？ |
| 12 | `:1895-1908, 1988-2003` | 四条 `assert` + `SchedulerOutput(...)` 的字段 | 「running 里的请求数 ≥ 这一步实际调度的请求数」为什么成立？ |
| 13 | `:2149-2175` `_update_after_schedule` | 2162（调度完立刻推进 `num_computed_tokens`）、2167-2169（`is_prefill_chunk` 的定义） | 为什么不等 GPU 算完再推进？（下一步才能接着切下一块） |
| 14 | `:2917-2922` → `:3414-3439` | 出了新 token → `_update_request_with_output` → `check_stop`（3427） | 结束判定在哪？ |
| 15 | `vllm/v1/core/sched/utils.py:98-119` | EOS → `FINISHED_STOPPED`（105-107）；stop token → 同上（109-112）；`max_tokens` / 模型上限 → `FINISHED_LENGTH_CAPPED`（114-119） | 三种正常结束各对应哪个状态？ |
| 16 | `:2089-2147` `_preempt_request` | 2107（释放块）、2111（→ `PREEMPTED`）、**2112（`num_computed_tokens = 0`）**、2146（塞回 `waiting` 队头） | 被抢占的请求丢了什么、留了什么？重算要算多长？ |
| 17 | `:3583-3621, :3643, :3713` | `add_request`：3604（进 `waiting`）、3605（进 `self.requests`）、3617（记 QUEUED）；`finish_requests` → `_free_request`（3713，第一行就 `assert request.is_finished()`） | 请求的入口和出口 |
| 18 | `vllm/v1/core/sched/request_queue.py:76-131, 132-200` | FCFS 就是一个 `deque`；优先级策略是一个堆 | 两种策略的数据结构差在哪？ |

### 读法：五条（读完合上代码，自己复述一遍）

1. **没有阶段，只有「还差多少 token 没算」**（817-826）
2. **先保在跑的，再接新的**（888、1195）；一发生抢占，这一步不接新请求（1197）
3. **预算是这一步唯一的硬约束**：在 1122-1124 和 1823-1825 被扣减。chunk 就是「预算减掉 decode 之后剩下的部分」（1518、1569）。想单独限制长 prefill 每步吃多少而不动总预算 → `long_prefill_token_threshold`（925-926、1555-1556）
4. **running ≠ 在 decode**：被切块的请求只在第一次被调度时进一次 `running` 列表（1796），后面每一块都走 running 循环（920-929），不再回到 waiting 循环。「还在 prefill」的标志是 `is_prefill_chunk`（2167-2169），不是它在哪个列表
5. **抢占 = 丢 KV + 回队头重算**（2111-2146），不是换出。代价是 prompt + 已生成 token 整段重算一遍；书 §8.5.2：前缀缓存能抵消一部分

### 自测（写下来的才算会）

- [ ] 一步调度里 running 和 waiting 谁先？为什么？
- [ ] 一个 4096 的 prompt 在预算 512 下，进 `running` 列表几次？后面 7 块从哪个循环调度？（1 次；running 循环）
- [ ] 关掉 chunked prefill 后，一个 4096 的 prompt 在 2048 预算下会怎样？按 1558-1567 行推一下（这一步谁也不接，它留在 waiting —— 所以关掉它时预算得装得下最长的 prompt）
- [ ] 被抢占的请求丢了什么、留了什么、回来时怎么被重新发送？（1809-1816 的注释：和新生的一样全量重发）
- [ ] 请求什么时候真正从系统里消失？（不是状态变成 `FINISHED_*` 的那一刻，是 `finish_requests` → `_free_request`）

### 配套阅读

- 书 §8.2.3（第 96-141 行，伪代码和真实代码的差异见「开工前」第 5 条）、§9.3.1（第 63-76 行）

---

## D4 · Chunked prefill：理论 + 改造脚本 + 扫 chunk size（2.5h，★ 本周主项目）

### 要搞懂

**问题**：一个长 prompt 的 prefill 一步独占 GPU，同批正在 decode 的请求这一步要等它算完才出下一个 token → ITL 出尖峰（书 §8.3、图 8-3）。

**做法**：每步只切一块，和 decode 的 token 拼成一个 batch。线性层 / LayerNorm 这类逐 token 的计算完全混成一个大 GEMM；attention 逻辑上各算各的、物理上一次 launch（笔记 `vllm中的 chunk prefill.md` 第六章）。

**收益与代价**（书表 8-1 + 两条书里没展开的）：

| | 内容 |
| --- | --- |
| 收益 | 同批 decode 请求的 ITL 有了上界，不再出现「一步几百毫秒」 |
| 代价 1 | 长请求自己的 TTFT 变长（要走 k 步） |
| 代价 2 | 每步固定开销付 k 次而不是 1 次 |
| 代价 3 | attention 的计算量一点没少：每一块都要看到前面所有块的 KV（第 6 周 D5 的分块 decode 就是这个计算） |

**vLLM V1 里 chunked prefill 不是「特性」，是 token 预算的自然结果**（书 §8.3.3；`scheduler.py:1569`）。真实 vLLM 没有「chunk 大小」这个参数，扫 chunk = 扫 `--max-num-batched-tokens`。

**取舍的精确版**。计划验收句是「chunk size 调大 TTFT 变好但 TPOT 变差」。拆开说：

| chunk 变大 | chunk 变小 |
| --- | --- |
| 长请求 TTFT 短（步数少、固定开销付得少） | 长请求 TTFT 长 |
| 同批 decode 请求的 ITL **尖峰**高 | ITL 平稳 |
| 每步更饱满，吞吐高 | 固定开销占比大，吞吐降 |

→ 那句里的「TPOT」指的是**同批 decode 请求**的间隔，而且该看**最大值 / P99**，不是平均值（平均值里混着大量正常步）。

### 读这些

- [ ] 书 §8.3.1-8.3.3（第 149-200 行）
- [ ] 书 §9.4.3（第 151-166 行）
- [ ] 笔记 `vllm中的 chunk prefill.md`：第二章 Token Budget 机制（第 31-47 行）、第三章 调度伪代码 + 完整示例（第 49-96 行）、第六章 哪些混合哪些分开（第 149-295 行）、第七章 调优权衡（第 297-309 行）
- [ ] 笔记 `chunk prefill 和 PD分离的对比.md`：第二节（第 18-44 行）看 chunked prefill 的局限性，第四节（第 78-94 行）对比表；其余略读
- [ ] 第 6 周 D6 已读过、今天回头看一眼：被切开的 prompt 怎么跨块看到前面的 KV（KV 落进块池 → block table → 下一块的 attention 顺着表读）

### 改脚本（`d4_chunk_sweep.py`；①-⑤ 是让脚本能量出 TTFT 的五处改动，⑥ 是扫参本身。全是改法草稿，未运行）

**① 加两个字段**（`RequestState`，第 111-119 行）：

```python
    arrival_t: float = -1.0        # 累计时钟上的到达时刻 (ms)
    first_token_t: float = -1.0    # prefill 做完 (第一个 token 产出) 的时刻 (ms)
```

**② 加累计时钟**（`simulate_serving` 开头 `step = 0` 旁边；每步算完 `step_ms` 之后，第 373 行下面）：

```python
    clock_ms: float = 0.0
    # ...循环内，step_ms 算出来之后：
    clock_ms += step_ms
```

**③ Req 2 到达时记时刻**（第 318-320 行，在 `reqs.append` 之前）—— 此时 `clock_ms` 还没加这一步，正好是「上一步结束」：

```python
            new_req = RequestState(req_id=2, prompt_len=long_prompt_len, kv_len=0, prefill_done=False)
            new_req.arrival_t = clock_ms
            reqs.append(new_req)
```

**④ prefill 完成时记时刻**（Step 4.7，第 391-394 行）：

```python
            if r.kv_len >= r.prompt_len:
                if not r.prefill_done:
                    r.first_token_t = clock_ms        # 这一步已经加进时钟
                r.prefill_done = True
```

`TTFT(Req 2) = first_token_t − arrival_t`。

**⑤ 改终止条件，让完成的请求退出 batch**（第 316、338-339、343-349 行）。不改的话 chunk ≤ 256 时 Req 2 跑不完（「开工前」第 1 条）；只改成 `reqs` 而不让完成的退出，Req 0 / 1 会多出几个样本，各配置的样本数不一样：

```python
    def finished(r: RequestState) -> bool:
        return r.kv_len >= r.prompt_len + decode_steps_total

    while any(not finished(r) for r in reqs):          # 原来是 reqs[:2]
        ...
            else:                                        # 策略 A：全员 decode
                active_reqs = [r for r in reqs if not finished(r)]
                token_splits = [1] * len(active_reqs)
        ...
            for r in reqs:                               # 策略 B
                if finished(r):
                    continue                             # 完成的请求退出 batch
                active_reqs.append(r)
```

- [ ] 改完先跑 `None` 和 `512` 两个配置，总步数应该是 **20** 和 **27**（算出来的：Req 2 在第 3 步到达，k 块 prefill + 16 步 decode，共 `k + 19` 步；None 走的也是 k = 1）。不是这两个数，说明 ⑤ 改错了，回去查

Let me double check: None → 20; 512 → k=8 → 27 ✓.

```markdown
- [ ] 改完之后 Req 0 / 1 的 TPOT 样本应该仍是每人 16 个

**⑥ 记录 + 汇总 + 扫参**（第 398-405、408-422 行）：

- [ ] 每一步往一个列表里 append 一行：`(step, total_tokens, 本步 chunk 的 token 数, step_ms, 是否混合步)`。混合步 = 这一步里有还没做完 prefill 的请求
- [ ] `simulate_serving` 返回一个 dict（不再只 `print`）：`ttft_ms`、每步日志、`step` 数、总时长（= 结束时的 `clock_ms`）
- [ ] `run_chunked_prefill_demo` 改成循环：`for c in [None, 4096, 2048, 1024, 512, 256, 128, 64]`；每个配置**重复 3 次取中位数**（第 6 周：相邻两次运行能差 2 倍）；打印一张表并存 `chunk_sweep.csv`
- [ ] 可选：`fused_flash_attention`（第 56 行起）里的 SDPA 后端改成只开 cuDNN（第 6 周「开工前」第 3 条：现在实际走的是 mem-efficient，decode 慢 1.7-2.6 倍）。注意这会让第 5 周的历史数字不可比 —— 要么不改，要么改了之后基线重跑
- [ ] 可选：给每步的 `nvtx.range` 名字带上 `mixed` / `pure`，用 nsys 抓一次（第 5 周 D2 的命令，记得 `--cuda-graph-trace=node` 不需要、`--sample=none --cpuctxsw=none` 要加），在时间线上看混合步和纯 decode 步的长短差

### 跑这个（改完之后）

```bash
PY="E:/LenovoSoftstore/Install/miniconda3/envs/swift/python.exe"
cd E:/LLM/7-Study/Learning-Plan/ai-infra
"$PY" -X utf8 plan-c/w7-scheduling-batching/d4_chunk_sweep.py
```

### 出这张表（计划的动手项：出一张对比表）

前四列是算出来的，拿来当自检；后面跑出来填：

| chunk | 块数 k | 混合步数 | 总步数（应为） | TTFT(Req 2) ms | Req 0/1 混合期 step_ms 均值 / 最大 | Req 0/1 纯 decode 期 step_ms 均值 | 总时长 ms | 输出 token/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| None | 1 | 1（就是 Req 0/1 全停的那一步） | 20 | | | | | |
| 4096 | 1 | 1 | 20 | | | | | |
| 2048 | 2 | 2 | 21 | | | | | |
| 1024 | 4 | 4 | 23 | | | | | |
| 512 | 8 | 8 | 27 | | | | | |
| 256 | 16 | 16 | 35 | | | | | |
| 128 | 32 | 32 | 51 | | | | | |
| 64 | 64 | 64 | 83 | | | | | |

说明：这张脚本里每个 decode 请求每步出 1 个 token，所以「一步的 `step_ms`」就是它的 TPOT。None 那一行 Req 0 / 1 的最大值 = 第 4 步的 `step_ms` + 第 3 步的阻塞（原有逻辑，378-382 行），和第 5 周的 413 ms 同一口径。

### 预期〔假设，以实测为准；不一样就改这里〕

1. **TTFT(Req 2) 随 chunk 变小而变长。** chunk 很小时 ≈ `k × 每步地板`（约 20 ms）；chunk 很大时趋近「不切块那一步」的耗时。书上「k 倍」的说法只在前一端成立
2. **最大 TPOT 随 chunk 变大而变大**，None 时最差（第 5 周：413 vs 512 时的 85）。**平均 TPOT 不一定单调** —— 里面混着正常步
3. **纯 decode 期的 step_ms 各配置应当基本一样**（同样的请求、同样的长度）。这是对照组；差得多说明噪声大或机器状态变了，别急着下结论
4. **总时长在 chunk 很小时变长**，再大一点就平了 —— 中间有个「再大也没收益」的拐点
5. 同一配置内，混合步的 `step_ms` 随 Req 2 的 KV 变长而逐步上升（attention 那部分随 L 涨；第 5 周 512 配置的均值 44 → 最大 85 就是这个形状）

### 对账（D2 的成本模型 vs 实测）

- [ ] 「混合步 step_ms − 纯 decode 步 step_ms」和 D2 手算的线性层下限 13.7 ms 比，差多少？差出来的部分想三个候选原因：GEMM 在 M≈514 时到不了峰值；attention 随 KV 增长；逐请求的 Python 循环。哪个占主导，可选的 nsys 那一步能回答
- [ ] 把纯 decode 步的实测和 roofline 下限 2.6 ms 比，再说一遍差在哪

### 读法

- **TPOT 的「平均」和「最大」分开看**：chunk 换来换去的是尾延迟
- **这张脚本地板 ≈ 20 ms，是 CPU 开销**（D2）。拐点的位置是「chunk 小到哪一步时间开始被地板主导」，它取决于 `t_fixed`，所以不能直接搬到真实引擎
- **chunked prefill 缓解的是干扰，不是消除**：混合步里 decode 还是要等这一块算完，只是上界可控。要彻底消除得上 PD 分离（D6）

### 验收（计划验收项）

- [ ] 用表里的数字填空：「chunk 从 ___ 调到 ___，Req 2 的 TTFT 从 ___ ms 变到 ___ ms；同批 decode 请求的最大 TPOT 从 ___ ms 变到 ___ ms」
- [ ] 回答：为什么 chunk 大 TTFT 好？为什么 TPOT 差？什么时候两头都差？
- [ ] 一句话说出你这张卡上的拐点，并说明它为什么不能直接推广到真实引擎
- [ ] 书上说「分 k 块 TTFT 约 k 倍」，你的数据支持吗？在哪个区间？

---

## D5 · 最小调度模拟器（2.5h，★）

计划原文：「写一个最小调度模拟器（纯 Python 即可）：给定请求长度分布，比较 static batching 和 continuous batching 的 GPU 利用率」。D2 的纸面时间线是它的手算版，今天把那张纸变成程序。**不碰 GPU**，纯 CPU，几十毫秒跑完。

### 规格（写之前先定下来）

| 项 | 内容 |
| --- | --- |
| 输入 | 到达：泊松过程 λ（请求/秒），或「一次性全部到达」（离线）。每个请求：`prompt_len`、`output_len`（固定 / 均匀 / 长尾三种分布，固定随机种子）。并发上限 `B` |
| 步时函数 | `step_time(n_prefill, n_decode, max_kv) = t_fixed + n_prefill × c_prefill + n_decode × (c_w + max_kv × c_kv)`，系数来自 D2；`t_fixed` 先取 D4 实测的纯 decode 步时间 |
| 静态批处理 | 攒够 B 个才开一批（离线模式不用等）；整批 prompt 一步 prefill，计算量按 `B × max(prompt_len)`（补齐到最长）；之后每步全员 decode，**做完的请求照样占位**；全部结束才释放 |
| 连续批处理 | 每步：每个在跑的请求 1 个 decode token → 有空槽就从队首取新请求 prefill（v0：整个 prompt 一步；v1：受 token 预算限制，可切块）→ 出满 `output_len` 的立刻腾位。步时 = `t_fixed` + prefill 部分 + decode 部分 |
| 输出 | 每个策略 × 每组参数：**槽位利用率**（有效 decode token ÷ 步数 ÷ B）、**墙钟效率**（有产出的时间 ÷ 总时间，静态批处理攒批时 GPU 是闲的）、请求/s、输出 token/s、TTFT 均值 / P99、TPOT 均值 / P99、总步数；外加一张 ASCII 时间线（前 40 步，一行一个请求，长得像书图 8-2） |

**「GPU 利用率」必须先定义**，计划里没说用的是哪个：静态批处理的浪费来自「占着槽位不产出」，所以主指标用槽位利用率；墙钟效率是补充。

### 骨架（伪代码，未运行；先自己写，卡住了再看）

```python
def continuous_step():
    decode = list(running)                               # 每个在跑的请求出 1 个 token
    budget = TOKEN_BUDGET - len(decode)
    prefill = []
    while waiting and len(running) < B and budget > 0:   # 有空槽 + 有预算 → 接新请求
        r = waiting.pop(0)
        n = min(r.prompt_len, budget)                    # v1: 切块；v0 这里直接 n = r.prompt_len
        prefill.append((r, n)); budget -= n
    t = step_time(sum(n for _, n in prefill), len(decode), max_kv(running))
    # 回写：prefill 做完的进 running；running 各 +1 token；出满 output_len 的移出 running

def static_step():
    if batch is None and (len(waiting) >= B or offline): # 攒批
        batch = waiting[:B]; waiting = waiting[B:]
        t = step_time(len(batch) * max(r.prompt_len for r in batch), 0, 0)   # 补齐到最长
    else:
        t = step_time(0, len(batch), max_kv(batch))      # 做完的照样计费
    # 回写：batch 里没做完的各 +1 token；全做完才 batch = None
```

### 写完先过四关（不过关别信它的数字）

- [ ] **守恒**：两种策略处理的总 token 数都等于 `Σ(prompt_len + output_len)`，写成 `assert`
- [ ] **退化为单个请求**：两种策略的 TTFT、总时长应相同
- [ ] **长度全相同 + 一次性到达**：两种策略的槽位利用率应相同（没有长尾就没有木桶效应）。不同 → 静态策略的「占位」算错了
- [ ] **D2 的手算例子**：20 / 80 / 150 + 两个 50、B = 3 → 静态 200 步、63.6%；连续 150 步、77.8%；D 的 TTFT 146 步 vs 16 步

### 实验（每个都是改一个参数、跑、看表）

- [ ] 基线：离线、固定长度 → 两种策略差多少？
- [ ] 扫 `output_len` 的偏斜程度（固定 → 均匀 → 长尾）：差距怎么变？（预期：越偏斜差越大，书 §8.2.1 的 `L_max / L̄`）
- [ ] 扫 λ：TTFT P99 和 TPOT P99 对吞吐作图（打印也行）→ 延迟-吞吐曲线（书 §19.1.2）。预期连续批处理能撑到更高的 λ 才雪崩
- [ ] 给连续批处理加上 token 预算（v1 的切块）：扫预算，看 TTFT 和 TPOT 的取舍 → 和 D4 实测的趋势对不对得上
- [ ] 敏感度：`t_fixed` 从 20 ms（你的脚本）换成 1 ms（CUDA Graph 引擎），上面哪条结论变了？
- [ ] 可选：加 KV 容量上限 + 抢占（被抢的请求回队头、从头算），看抢占把利用率打下去多少

### 验收

- [ ] 一句话 + 两个数字：「在 ___ 分布、λ = ___ 下，连续批处理比静态批处理的槽位利用率高 ___%，TTFT P99 低 ___ 倍」
- [ ] 说清模拟器比真实系统简化了什么：没有显存限制（除非做了可选那条）、没有前缀缓存、没有采样随机性、步时是线性模型、没有调度器本身的 CPU 开销
- [ ] 结果写进 `simulator_results.md`：对比表 + ASCII 时间线

### 配套阅读

- 书 §19.1.1（第 13-42 行）的控制变量清单 —— 模拟器同样要固定种子、固定分布
- 书 §8.2.1 的吞吐量公式 —— 连续批处理的稳态吞吐应接近 `B / t_step`，拿模拟器的数对一下
- 选读：Orca（OSDI'22）的 iteration-level scheduling 一节；Sarathi-Serve（OSDI'24）的 token budget 实验

---

## D6 · 调度策略 + 约束解码（1.5h）

### A · 准入、抢占、调度器的 CPU 开销（45 分钟）

**要搞懂**

- 准入策略（书 §8.5.1）：FCFS（公平、简单，vLLM / SGLang 默认）、SJF（平均等待最短，但生成长度未知、长请求会饿死）、优先级（多级队列 + 老化）
- 抢占（书 §8.5.2）：显存不够时抢谁 —— LIFO / 最低优先级；被抢的怎么办 —— V0 有 swap（换到 CPU）和 recompute 两种，**V1 只做 recompute**；前缀缓存能抵消一部分重算
- 调度器自身也是开销（书 §8.5.3、§10.3.2）：每步 10-50 ms 的迭代之间，CPU 上的调度、元数据准备若藏不住就是 GPU 空转。SGLang 的零开销调度器 = CPU 调度与 GPU 计算**重叠**（「领先一步」，用 future token 占位），`--disable-overlap` 可关掉做对照。vLLM 里对应的东西：`step_with_batch_queue` 和 `async_scheduling`
- PD 分离只读到「为什么」（书 §8.4.1-8.4.2）：prefill 要算力、decode 要带宽，同一张卡上混着跑必然互相干扰；chunked prefill 是把干扰**控制在上界内**，PD 分离是把两者**放到不同机器上**。代价是 KV 要跨机传（§8.4.3 起只看小标题）

**读这些**

- [ ] 书 §8.5.1-8.5.3（第 347-391 行）
- [ ] 书 §8.4.1-8.4.2（第 208-269 行）；§8.4.3-8.4.6 只看小标题
- [ ] 书 §10.3.2（第 112-123 行）
- [ ] `vllm/v1/core/sched/request_queue.py:14-20`（`SchedulingPolicy` 枚举）、`:76-131`（FCFS）、`:132-200`（优先级）〔已核对〕
- [ ] `vllm/v1/engine/core.py:762-790` `step_with_batch_queue` 的 docstring；`vllm/config/scheduler.py:306` `async_scheduling` 〔已核对位置，内容我没展开读〕

### B · 约束解码 / structured output（45 分钟）

**要搞懂**

- **为什么 Agent 要 100% 合法**：输出是给程序直接消费的（function call 的参数、工具路由）。一次非法 → 解析失败 → 整条链路重试。自由采样在概率上可能合法，工程上不可接受
- **三种做法，成本递减**：① 生成后校验 + 重试（最贵，浪费整次生成）→ ② 约束解码：每步把不合法 token 的 logits 设成 −inf（零重试，每步多一次掩码）→ ③ 确定性段直接跳过（jump-forward）
- **机制链四步**：约束（JSON Schema / 正则 / EBNF）→ 编译成自动机 → 每步按「已生成的前缀」算出合法 token 集合，写成词表位掩码（每 token 1 bit；15 万词表 ≈ 4748 个 int32 ≈ 19 KB / 请求 / 步）→ 采样前套到 logits 上；采样结果回灌自动机，推进状态
- **难在哪**：① token ≠ 字符，一个 token 可能横跨合法 / 非法的边界，掩码要在 token 级判定（XGrammar / Outlines 解决的核心问题）；② 掩码在 CPU 上生成，可能拖慢 GPU → 语法**异步编译**、上下文无关的前缀掩码**预计算**（XGrammar）；③ 和投机解码 / 回滚的配合；④ 质量：约束改变了分布，可能把模型逼进低概率分支 —— 语法对但内容差
- **SGLang 的做法**（书 §10.4.2）：压缩有限状态机 —— 把只有一条出边的连续转移压成一条，进入这条边时一次前向直接吐出多个 token（jump-forward），对 JSON 这种模板 / 分隔符多的格式特别有效；v0.4 起集成 XGrammar（下推自动机，支持上下文无关文法、掩码预计算、批量）

**读这些**

- [ ] 书 §10.4.2（第 166-179 行）
- [ ] 书 §9.4.5（第 194-236 行）—— vLLM 侧的 Guided Decoding
- [ ] SGLang 在线文档 Structured Outputs：<https://docs.sglang.ai/advanced_features/structured_outputs.html>（地址来自搜索结果，页面我没能打开核对；后端名称、启动参数以文档为准）
- [ ] **vLLM 本地，同一个机制的实物**〔已核对〕（路径前缀 `vllm/v1/`）：

| 顺序 | 位置 | 读什么 |
| --- | --- | --- |
| 1 | `vllm/config/structured_outputs.py:10-17` | 后端四选一：`auto` / `xgrammar` / `guidance` / `outlines` |
| 2 | `structured_output/__init__.py:163` `grammar_init` | 请求进来时异步编译语法 |
| 3 | 同文件 `:353` `grammar_bitmask` | 每步为批内每个结构化请求填一行掩码 |
| 4 | `structured_output/backend_xgrammar.py:125` `compile_grammar`、`:305` `fill_bitmask`、`:256` `accept_tokens`、`:300` `rollback` | 四个动作 = 机制链的四步 |
| 5 | `core/sched/scheduler.py:2665` `get_grammar_bitmask`；`vllm/v1/engine/core.py:714` | 掩码在 schedule 之后、sample 之前取 |
| 6 | `vllm/v1/worker/gpu/model_runner.py:1867` → `vllm/v1/worker/gpu/structured_outputs.py:20` `apply_grammar_bitmask` | 掩码真正套到 logits 上（Triton kernel，59 行注释写着改编自 XGrammar 的 `apply_token_bitmask_inplace`） |
| 7 | `core/sched/scheduler.py:2957-2968` | 采样出的 token 被语法拒绝 → `FINISHED_ERROR`（理论上不该发生） |
| 8 | `vllm/v1/request.py:438` + `core/sched/scheduler.py:4293-4305` | 语法没编译完的请求在 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` 里等，编译完回 `WAITING` |

- [ ] 选做（15 分钟，纸面）：给小语法 `("true" | "false")` 写 token 级的自动机 —— 第一步哪些 token 合法？如果某个 token 是 `"tr"`，之后哪些合法？体会「token ≠ 字符」
- [ ] 选做（实操时再做，需要联网下模型权重）：用 `swift` 环境的 transformers 加载一个小模型，同一个 prompt 自由采样 / 加约束采样各 100 次，数合法率。没装 xgrammar 也能手写：只对候选 token 的 logits 做 mask

### 验收

- [ ] 用四步说出约束解码的机制链，每步对应本地源码里的一个函数名
- [ ] 解释「生成后校验 + 重试」为什么在 Agent 里不可接受；约束解码为什么能做到 100%
- [ ] 说出 jump-forward 省的是什么，为什么在 JSON 里特别有效
- [ ] 说出约束解码的两个代价
- [ ] V1 为什么敢只做 recompute？

---

## D7 · 画图、对比表、笔记、回顾（1h）

- [ ] **画请求状态机**（计划的动手项）→ `scheduler_state_machine.md`。按 V1 的名字画，每条边标行号。版式：

```
              add_request (scheduler.py:3583)
                     │ _enqueue_waiting_request (3604)
                     ▼
     ┌──────────► WAITING (request.py:437) ◄──────────────────┐
     │                 │                                        │
     │ 语法没编译完 → WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR      │ _preempt_request (2089)
     │ (request.py:438; 编译完回来: 4293-4305)                   │ → PREEMPTED (442)
     │                 │ schedule(): 出队 (1794)、进 running (1796) │ num_computed_tokens = 0 (2112)
     │                 ▼                                        │ 塞回 waiting 队头 (2146)
RUNNING (441; 置位在 1826) ──── 显存不够，被选为受害者 (1025-1031) ┘
     │
     │ update_from_output → _update_request_with_output (3414) → check_stop (utils.py:98)
     ├─ EOS / stop token            → FINISHED_STOPPED        (utils.py:105-112)
     ├─ max_tokens / 模型长度上限   → FINISHED_LENGTH_CAPPED  (utils.py:114-119)
     ├─ 客户端取消                  → FINISHED_ABORTED        (finish_requests, 3643)
     ├─ 语法拒绝了采样结果          → FINISHED_ERROR          (2957-2968)
     └─ 重复检测                    → FINISHED_REPETITION     (utils.py:129-138)
                     │
                     ▼
        finish_requests (3643) → _free_request (3713)：释放 KV 块，从 self.requests 删除
```

- [ ] 把 D4 的表整理成 `chunk_sweep.md`：一张表 + 三条读法 + 验收填空的答案
- [ ] `simulator_results.md` 收尾
- [ ] `notes.md`：下面 12 个问题
- [ ] 对照计划的验收项自测：「为什么 chunk size 调大 TTFT 变好但 TPOT 变差」，用自己跑的数据支撑
- [ ] **转向信号**（计划「关于转 A 还是 B」：觉得 KV Cache 和调度有意思、读 vLLM 源码不痛苦 → 转 A 推理线）。D3 读得顺不顺就是这块的试金石。写两行进 `notes.md`，不做决定（计划说走完 9 周再定）。那一段的周编号看起来也是旧的（「第 5-6 周」里的调度按标题是第 7 周，「第 7 周的并行通信」按标题是第 8 周）

**12 个问题**（写下来的才算会）：

1. 静态批处理有哪四类浪费？连续批处理消除了哪两类？
2. 书图 8-1 的利用率怎么算？生成长度改成 20 / 80 / 150 / 500 是多少？
3. TTFT 含哪两段？TPOT 为什么不含第一个 token？为什么报 P99 而不只报均值？
4. decode 一步的下限怎么算？为什么 batch 越大吞吐越高、TPOT 却不怎么变？
5. vLLM 每步先处理 running 还是 waiting？为什么？发生抢占的这一步为什么不接新请求？
6. `schedule()` 里为什么没有 prefill / decode 阶段的变量？chunked prefill 在哪一行？
7. 一个被切块的请求，第一块和后面的块分别从哪个循环调度？
8. 被抢占的请求丢了什么、留了什么？回来走哪条路？V1 为什么不做 swap？
9. 画出请求状态机，每条边标行号
10. chunk 大 / 小各影响什么？你数据里的拐点在哪？为什么不能直接搬到真实引擎？书上「k 倍」的说法你的数据支持吗？
11. 模拟器里连续批处理比静态批处理好多少？靠什么机制？什么负载下差距消失？
12. 约束解码的四步机制链？Agent 为什么要 100% 合法？jump-forward 省的是什么？

**周日 20 分钟回顾**（计划的每周固定动作）：这周哪条从「没听过」变成了「能讲清原理」。

---

## 本周配套阅读清单

路径相对书的目录；行号是章节文件里的行号〔已核对〕。

| 优先级 | 材料 | 读哪部分 | 理由 |
| --- | --- | --- | --- |
| 必读 | 书《第 8 章》 | §8.1、§8.2.1-8.2.3、§8.3.1-8.3.3、§8.5.1-8.5.3 | 本周主教材，五天里的四天都挂在它上面 |
| 必读 | 书《第 19 章》 | §19.1.1-19.1.2 | 指标定义、百分位、到达模型、延迟-吞吐曲线 |
| 必读 | 笔记 `vllm中的 chunk prefill.md` | 第二、三、六、七章 | 比书细：token budget、伪代码、哪些计算混在一起 |
| 必读 | vLLM 源码（D3 的 18 条） | 见 D3 表 | 计划的动手项「读 scheduler 主循环」 |
| 选读 | 书《第 9 章》 | §9.3.1、§9.4.3、§9.4.5、§9.7.1（只看 `max_num_batched_tokens` / `max_num_seqs` 两条） | vLLM 视角的同一套东西 |
| 选读 | 书《第 10 章》 | §10.3.2、§10.4.2；§10.8（Mini-SGLang） | SGLang 的调度器与约束解码 |
| 选读 | 笔记 `chunk prefill 和 PD分离的对比.md` | 第二、四节 | chunked prefill 的局限 → 为什么要 PD 分离 |
| 选读 | 书《第 8 章》 | §8.4.1-8.4.2、§8.6 | PD 分离的动机；多实例路由（第 18 章再展开） |
| 扫一眼 | 知识库 `4. 推理优化篇.md` | 第 305-345 行 | 三小段，和书对照 |
| 选读 | 论文 | Orca（OSDI'22，迭代级调度）；PagedAttention / vLLM（SOSP'23）；Sarathi-Serve（OSDI'24，token budget）；SGLang（NeurIPS'24，压缩 FSM）；XGrammar；Willard & Louf 2023《Efficient Guided Generation for LLMs》 | 只在书讲不透时去翻 |

---

## 本周不做的事

- **不跑真实的 vLLM / SGLang 服务**。PLAN-C 环境基线：vLLM 官方不支持 Windows；WSL 里能不能起没验证过。扫参在自己的 PyTorch 脚本和模拟器上做。如果你手动在 WSL 里能起 vLLM，可选做：`vllm serve … --max-num-batched-tokens N` 换几个 N，用 `vllm bench serve` 打同一组请求 —— 指标字段在 `vllm/benchmarks/serve.py:423-432`（`mean_ttft_ms` / `median_tpot_ms` / `median_itl_ms`）和 `:1703`（`p99_itl_ms`）〔已核对〕
- **不读 `schedule()` 里 connector / encoder / Mamba / spec decode / LoRA 的分支**（D3 表里的「跳过」）
- **不实现 KV 管理、不写 CUDA / Triton kernel**（第 6 周 / 专项 C、D）
- **不做 PD 分离的 KV 传输细节**（§8.4.3-8.4.6）、**不做多实例路由**（§8.6）
- **不装 xgrammar / outlines**（约束解码只读源码；选做那条除外）
- **不追求模拟器「像真」**：它是纸面推演的自动化，不是 simulator benchmark；能回答「谁好、好多少、为什么」就够了

---

## 时间不够怎么砍

计划「优先级提醒」原话有「第 7 周可以只做手算不写代码」。这句话的编号有歧义：那段提醒里「第 3 周（手算）」「第 4 周（归因）」按章节标题对应的是第 4、5 周（PLAN-C 里有多处这种编号漂移，第 5 周 README 已指出），照这个错位推，「第 7 周」对应现在的第 8 周并行与通信。两种读法对本周的含义一样：**代码可以砍，读和算不能砍**。

砍单顺序：

1. 砍 D5 的后三个实验（切块、敏感度、抢占）—— 保留两种策略的基线对比 + 偏斜实验（计划验收只需要这个）
2. 砍 D4 的两个可选项（cuDNN 后端、nsys）—— TTFT 补点和扫参表保留
3. 砍 D6-B 的 vLLM 源码 8 条 —— 只读书 §10.4.2，记住机制链
4. 砍 D5 整个模拟器 —— 用 D2 的纸面时间线代替（这就是「只做手算不写代码」）
5. 砍 D6-A 的 PD 分离 + 零开销调度器 —— 第 8 周讲并行时回头补

**绝对保留**：D1 的指标定义；D3 的第 1-4、10-11、13、16 条；D4 的五处改动 + 扫参表 + 验收填空；D7 的状态机图。

**只有 6 小时**：D1 → D3（只读上面那 9 条）→ D4（改五处、扫 None / 512 / 128 / 64 四个）→ D7 画状态机。

---

## 交付物（提交到 git）

```
plan-c/w7-scheduling-batching/
├── README.md                    本文件
├── d4_chunk_sweep.py            ★ attn_opt_and_chunked_prefill.py 的副本：补 TTFT、扫 chunk size
├── chunk_sweep.csv              扫参原始数据（D4）
├── chunk_sweep.md               ★ 对比表 + 读法 + 验收填空（D4 / D7）
├── d5_simulator.py              ★ 最小调度模拟器
├── simulator_results.md         利用率 / TTFT / TPOT 对比 + ASCII 时间线（D5）
├── scheduler_state_machine.md   ★ 请求状态机（D7，计划的动手项）
└── notes.md                     ★ 12 个问题 + 你的答案 + 周日回顾
```

带 ★ 的四个文件是本周真正的产出。脚本只是载体 —— **能讲清「为什么这样调度、代价是什么、证据是哪个数」才是目的**。

---

## 学完这一周，你应该能回答的面试题

**批处理与调度**

1. 静态批处理在 LLM 上为什么不行？四类浪费各举一个例子
2. 什么是迭代级调度 / 连续批处理？它消除了哪些浪费？吞吐提升大概和什么成正比？
3. TTFT、TPOT、ITL、E2E 延迟怎么定义、各包含什么？为什么必须报 P99？
4. 给一个模型和 batch 大小，估算 decode 一步的时间下限。batch 变大，TPOT 怎么变？
5. chunked prefill 解决什么问题？代价是什么？chunk 大小怎么选？
6. 「chunk 调大 TTFT 变好但 TPOT 变差」—— 这里的 TPOT 指谁的？看均值还是尾延迟？什么时候两头都差？
7. vLLM V1 里 chunk size 是哪个参数？为什么说 chunked prefill 是 token 预算的自然结果？
8. chunked prefill 和 PD 分离分别在什么层面解决 prefill / decode 的干扰？各自的代价？

**vLLM 实现**

9. 一步调度里 running 和 waiting 谁先？为什么发生抢占就不接新请求？
10. 一个被切块的请求，第一块和后面的块分别怎么被调度？
11. 抢占时抢谁？被抢的请求丢了什么？V1 为什么只做 recompute？前缀缓存起了什么作用？
12. 画出 vLLM V1 的请求状态机，说出三种正常结束各对应哪个状态
13. 调度器的 CPU 开销为什么会成为瓶颈？SGLang 的零开销调度器怎么解决？

**约束解码**

14. Agent 场景为什么要求 100% 合法的 JSON？有哪三种做法，成本怎么排？
15. 讲清约束解码的机制链。为什么「token ≠ 字符」是难点？
16. jump-forward 省的是什么？约束解码有什么质量风险？

**方法论**

17. 你写的调度模拟器比真实系统简化了什么？哪些结论因此不能外推？
18. 你的脚本里每步约 20 ms 的地板是什么造成的？它让你在 chunk 扫参里得出什么「不能直接推广」的结论？

---

## 附录 A · 本地 vLLM 行号速查（main @ `9ad071aadc`）

〔已核对〕路径前缀 `vllm-Guide/vllm/`；`S` = `vllm/v1/core/sched/scheduler.py`。

| 想找什么 | 位置 |
| --- | --- |
| 引擎一步：调度 → 执行 → 回写 | `vllm/v1/engine/core.py:700-730`（710 / 713 / 724） |
| 带批次队列的变体（重叠调度） | `vllm/v1/engine/core.py:762` `step_with_batch_queue` |
| 调度算法总注 | `S:817-826` |
| 两个预算 | `S:841`（`token_budget`）、`S:844`（`input_budget`）、`S:162-165`（默认值来源） |
| running 循环 / waiting 循环 | `S:888` / `S:1195` |
| 切块的三个上限 | `S:920-929`（running）、`S:1518, 1529, 1555-1556, 1569`（waiting） |
| chunked prefill 关闭的分支 | `S:1558-1567` |
| 抢占：选受害者 / 执行 | `S:1025-1031` / `S:2089-2147` |
| WAITING → RUNNING | `S:1794-1826` |
| 调度后推进 `num_computed_tokens`、`is_prefill_chunk` | `S:2149-2175` |
| `SchedulerOutput` 字段 | `vllm/v1/core/sched/output.py:278-325` |
| 结束判定 `check_stop` | `vllm/v1/core/sched/utils.py:98-140`；调用点 `S:3427` |
| 请求入口 / 出口 | `S:3583` `add_request` / `S:3643` `finish_requests` → `S:3713` `_free_request` |
| 状态枚举 | `vllm/v1/request.py:434-450` |
| 队列：FCFS / 优先级 | `vllm/v1/core/sched/request_queue.py:76` / `:132` |
| 调度器默认参数 | `vllm/config/scheduler.py:41, 48, 55, 62, 105, 172, 207, 306` |
| TTFT / TPOT 的计算 | `vllm/v1/metrics/stats.py:554-555` / `:633-648` |
| benchmark 的指标字段 | `vllm/benchmarks/serve.py:423-432, 1703` |
| 约束解码：配置 / 管理器 / xgrammar 后端 | `vllm/config/structured_outputs.py:10-17` / `vllm/v1/structured_output/__init__.py:163, 353, 486` / `vllm/v1/structured_output/backend_xgrammar.py:125, 256, 300, 305` |
| 约束解码：取掩码 / 套到 logits | `S:2665` + `vllm/v1/engine/core.py:714` / `vllm/v1/worker/gpu/model_runner.py:1867` → `vllm/v1/worker/gpu/structured_outputs.py:20` |
| 约束解码：等语法编译 / 语法拒绝 | `S:4293-4305` / `S:2957-2968` |

---

## 附录 B · 这份清单没做的事（读「预期」之前先看）

- 没运行任何脚本。D4 的「预期」五条、D5 的「预期」两条，都是从代码和第 4-6 周的数字推出来的假设
- 行号只对 `9ad071aadc` 有效。vLLM 的 scheduler 改动很频繁，换版本后用函数名 grep 重新定位
- 书上的伪代码、本地代码、我的解读三者之间的差异（「开工前」第 5 条）是我读代码后的理解，不是官方说法
- `arg_utils.py:3113-3206` 的默认值表没展开读；`core.py:762` 的 docstring 没读
- SGLang 文档地址来自搜索结果，页面内容没核对；论文只给了标题和会议，没核对章节号
- D4 的五处改动、D5 的骨架都是草稿，没有一行被执行过。改完先过 D4 里那两个自检（总步数 20 / 27、每人 16 个样本），再过 D5 的四关
