# 第 1 周 · PyTorch 到源码级 · 详细自学清单

> 上游文档：`../PLAN-C-8weeks.md`
> 节奏：10-12 小时，分 7 天。工作日 1h/天，周末 4-5h/天。
> 本周目标：把「一个 tensor 从创建到释放经历了什么」「一次 GPU 任务为什么会被错误计时」这两件事彻底讲清。
> 本周不碰 vLLM，不碰 CUDA 编程，只把 PyTorch 这个黑盒撬开一条缝。

---

## 环境准备（第 0 天，30 分钟）

开工前先确认三件事，否则后面的实验会莫名失败。

### 1. 确认用哪个环境

**用 `swift` 环境**（torch 2.13.0+cu132，CUDA 可用）：

```bash
conda run -n swift python -c "import torch;print(torch.__version__, torch.cuda.get_device_name(0))"
```

预期输出：`2.13.0+cu132 NVIDIA GeForce RTX 5060 ...`

不要用那个叫 `triton` 的环境 —— 里面是 CPU 版 torch（`2.13.0+cpu`），所有 CUDA 实验都会失败。`llm` 环境（2.11.0+cu128）也能用，但本周统一用 `swift`，避免版本差异干扰。

### 2. 建目录

```bash
cd E:/LLM/7-Study/Generative-AI-Studies/Inference/ai-infra
mkdir -p plan-c/w1-pytorch
cd plan-c/w1-pytorch
git init   # 本周开始就提交，代码再烂也提交
```

### 3. 已知坑：`torch.compile` 在你的环境里会失败

我实测过了，在这台机器上直接调 `torch.compile` 会报：

```
InductorError InvalidCxxCompiler: Compiler: cl is not found.
```

原因：Inductor 后端要调 MSVC 的 `cl.exe`，但 `cl` 不在 PATH 里 —— VS 装了不等于 `cl` 可用，必须先激活 MSVC 环境。

**绕开方式**：在「x64 Native Tools Command Prompt for VS」里跑 Python（菜单搜 `x64 Native Tools`），或者：

```bash
cmd /k "E:\LenovoSoftstore\Install\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
```

激活后再 `conda run -n swift python xxx.py`。

**本周 D6 的 `torch.compile` 实验依赖这一步**。如果搞不定环境，D6 就只做 `torch._dynamo.explain`（这个不需要 cl，我验证过能跑），把 compile 那部分推迟到第 2 周。

---

## 每天的时间分配

| 天 | 时长 | 内容 | 类型 |
| --- | --- | --- | --- |
| D1 | 1.5h | 张量、device、dtype、显存四件套 | 读 + 跑 |
| D2 | 1.5h | Autograd 机制：计算图怎么建、怎么回传 | 读 + 跑 |
| D3 | 1.5h | 显存生命周期：allocated vs reserved | 读 + 跑 |
| D4 | 2h | CUDA stream 与异步执行 | 读 + 跑 |
| D5 | 1.5h | **正确计时**（本周最重要） | 跑 + 写笔记 |
| D6 | 2h | Dispatcher 与 torch.compile 的图断裂 | 读 + 跑 |
| D7 | 2h | torch.profiler 第一次实战 + 周回顾 | 跑 + 写笔记 |

---

## D1 · 张量、device、dtype、显存四件套（1.5h）

### 要搞懂

- `tensor.shape / stride / storage`：逻辑形状和物理布局是分开的，`view` 改 shape 不搬数据，`contiguous()` 才会搬
- `device` 迁移：`x.to('cuda')` 和 `x.cuda()` 等价，都是**复制**不是移动；跨 device 的隐式转换不存在，混用会报错
- `dtype` 与字节数：FP32=4、BF16/FP16=2、FP8=1、INT8=1、INT4=0.5 —— 这是第 3 周手算显存的基础
- 为什么 `BF16` 比 `FP16` 更适合训练（指数位 8 位 vs 5 位，动态范围大，不容易溢出）

### 跑这个

新建 `d1_tensor_basics.py`：

```python
import torch

# 1. shape / stride / storage 的关系
x = torch.arange(12).reshape(3, 4)
print("shape:", x.shape, "stride:", x.stride())
y = x.transpose(0, 1)
print("transpose 后 stride:", y.stride(), "is_contiguous:", y.is_contiguous())
print("view 失败演示:", end=" ")
try:
    y.view(-1)
except RuntimeError as e:
    print(type(e).__name__, str(e)[:60])
print("contiguous 后 OK:", y.contiguous().view(-1).shape)

# 2. dtype 与字节数
for dt in [torch.float32, torch.bfloat16, torch.float16, torch.int8]:
    t = torch.zeros(1024, 1024, dtype=dt)
    print(f"{str(dt):18s} {t.numel() * t.element_size() / 1e6:8.2f} MB")

# 3. device 迁移是复制
a = torch.randn(1000)
b = a.to("cuda")
print("a.device:", a.device, "b.device:", b.device)
print("共享存储?", a.data_ptr() == b.data_ptr())

# 4. 显存三件套
print("allocated:", torch.cuda.memory_allocated() / 1e6, "MB")
print("reserved :", torch.cuda.memory_reserved() / 1e6, "MB")
print("max_alloc:", torch.cuda.max_memory_allocated() / 1e6, "MB")
```

### 验收

能解释：为什么 `transpose` 之后 `view` 会失败、`transpose` 到底改了什么、`contiguous()` 的代价是什么。

### 配套阅读

- `llm-inference-book-main/《大模型推理优化：原理、系统与实践》/第2章 Transformer 推理的计算与存储分析.md` §2.1（Transformer 架构回顾，64 行）
- 同文件 §2.4.1（模型参数的显存公式，26 行）—— 先混个眼熟，第 3 周细啃

---

## D2 · Autograd 机制（1.5h）

### 要搞懂

- 叶子张量（leaf）与非叶子：`requires_grad=True` 的输入是 leaf，中间结果是 non-leaf
- `grad_fn` 是什么：`y = x*2` 的 `y.grad_fn` 是 `MulBackward0`，它持有指向输入的边
- 反向传播沿计算图回传：每一步把梯度传给它的输入节点，累加（不是覆盖）到 `.grad`
- `retain_graph=True` 什么时候必须开：同一个前向图要 backward 两次
- `torch.no_grad()` / `inference_mode()` 的区别：前者关掉图构建，后者更进一步（版本计数也关掉）
- **推理时为什么必须关 autograd**：图构建本身占显存、占 CPU 时间，推理只需要前向

### 跑这个

新建 `d2_autograd.py`：

```python
import torch

x = torch.randn(4, requires_grad=True)
print("x.is_leaf:", x.is_leaf)

y = x * 2
print("y.is_leaf:", y.is_leaf, "y.grad_fn:", y.grad_fn)

z = y.sum()
print("z.grad_fn:", z.grad_fn)
print("z.grad_fn.next_functions:", z.grad_fn.next_functions)

z.backward()
print("x.grad:", x.grad)

# 梯度是累加不是覆盖 —— 这是最常见的 bug 来源
z2 = (x * 3).sum()
z2.backward()
print("第二次 backward 后 x.grad（累加了）:", x.grad)

# retain_graph 的作用
w = torch.randn(4, requires_grad=True)
out = (w * 2).sum()
out.backward(retain_graph=True)
print("retain_graph 后可再来一次")
out.backward()   # 不 retain 就会报错

# 推理为什么要 no_grad
def f(t):
    return (t * 2).sum()

a = torch.randn(10000, 10000, device="cuda", requires_grad=True)
torch.cuda.reset_peak_memory_stats()
r = f(a)
print("带图峰值显存:", torch.cuda.max_memory_allocated() / 1e6, "MB")

torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    r = f(a)
print("no_grad 峰值显存:", torch.cuda.max_memory_allocated() / 1e6, "MB")
```

### 验收

能画出 `x → y → z` 的计算图，标出每条边传的是哪个梯度；能解释为什么推理框架里到处是 `torch.inference_mode()`。

### 配套阅读

- 书籍第 1 章 §1.2（自回归生成的计算本质）、§1.3（推理两阶段）—— 建立"推理为什么和训练不一样"的直觉

---

## D3 · 显存生命周期（1.5h）

### 要搞懂

- `memory_allocated()` = PyTorch **真正在用**的字节数
- `memory_reserved()` = PyTorch 向驱动**申请到手**的字节数（含缓存池）
- 两者差值是**缓存池**：删除 tensor 后 allocated 立刻降，reserved 不降 —— 因为 PyTorch 留着这块显存等下次复用，避免反复向驱动申请
- `torch.cuda.empty_cache()` 做什么：把缓存池还给驱动。它**不会**让程序更快，只是让别的进程能用上这块显存
- 显存碎片：为什么连续申请不同大小的小块会导致 OOM，即使总量够用（这正是第 5 周 PagedAttention 要解决的问题）

### 跑这个

新建 `d3_memory_lifecycle.py`：

```python
import torch

def show(tag):
    print(f"{tag:28s} alloc={torch.cuda.memory_allocated()/1e6:8.1f}MB "
          f"reserved={torch.cuda.memory_reserved()/1e6:8.1f}MB")

show("初始")
a = torch.zeros(1024, 1024, 32, device="cuda")   # 128 MB
show("分配 128MB")
b = torch.zeros(1024, 1024, 32, device="cuda")
show("再分配 128MB")
del a
show("del a（allocated 立刻降）")
del b
show("del b（reserved 不降）")
torch.cuda.empty_cache()
show("empty_cache 后")

# 碎片演示：总量够但形状不匹配
torch.cuda.empty_cache()
blocks = [torch.zeros(1024, 1024, 8, device="cuda") for _ in range(8)]  # 8 x 32MB
show("8 块 32MB")
del blocks[::2]        # 释放间隔的 4 块
show("释放间隔 4 块（出现空洞）")
try:
    big = torch.zeros(1024, 1024, 32, device="cuda")   # 要 128MB 连续
    show("申请 128MB 连续成功")
except RuntimeError as e:
    print("OOM:", str(e)[:100])
```

### 验收

能解释：为什么 `del` 之后 `nvidia-smi` 里显存没降（这是新手最常见的困惑）；能解释 `empty_cache()` 在什么场景下有用、什么场景下有害。

### 配套阅读

- 书籍第 2 章 §2.4.3（激活值的峰值显存估算）
- 书籍第 5 章（KV Cache：推理系统的核心资源）—— 只看开头，先知道 KV Cache 是显存大头

---

## D4 · CUDA stream 与异步执行（2h）

### 要搞懂

- CUDA 是**异步**的：`a @ b` 这行代码返回时，GPU 可能还没开始算，CPU 已经往下走了
- 默认流（default stream）：所有操作默认排进同一个队列，天然有序
- 独立流（`torch.cuda.Stream`）：不同流里的操作可以并发，主要用于**计算与通信重叠**（第 7 周的重点）
- `torch.cuda.synchronize()`：CPU 阻塞直到 GPU 所有流干完
- stream 之间的依赖：`record_stream` / `wait_stream` 怎么用（知道有这回事就行）
- 事件（`torch.cuda.Event`）：GPU 侧的时间戳，用来跨流同步和计时

### 跑这个

新建 `d4_streams.py`：

```python
import torch, time

a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")

# 默认流：两个 matmul 串行
torch.cuda.synchronize()
t0 = time.time()
for _ in range(10):
    c = a @ b
torch.cuda.synchronize()
print(f"默认流串行 10 次: {(time.time()-t0)*1e3:.1f} ms")

# 两个独立流：能否并发取决于显存带宽是否打满
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
torch.cuda.synchronize()
t0 = time.time()
with torch.cuda.stream(s1):
    for _ in range(10):
        c1 = a @ b
with torch.cuda.stream(s2):
    for _ in range(10):
        c2 = a @ b
torch.cuda.synchronize()
print(f"双流 10+10 次: {(time.time()-t0)*1e3:.1f} ms")

# 跨流依赖：s2 必须等 s1 的结果
with torch.cuda.stream(s1):
    r = a @ b
    ev = torch.cuda.Event()
    ev.record(s1)
with torch.cuda.stream(s2):
    s2.wait_event(ev)     # s2 等 s1 完成
    out = r * 2
torch.cuda.synchronize()
print("跨流依赖 OK:", out.shape)
```

### 关键观察

双流**不一定更快**。matmul 已经把 Tensor Core 打满时，两个流只是抢同一批资源，总时间不变。双流真正有收益的场景是：计算和**访存/通信**重叠（比如一边算 GEMM 一边做 NCCL AllReduce）。

**把这条观察写进笔记** —— 第 7 周学通信重叠时你会再遇到它。

### 验收

能解释：为什么"开两个流就能并行加速"是错的；能说出 `synchronize()`、`wait_event()`、`record()` 各自解决什么问题。

### 配套阅读

- 书籍第 3 章 §3.2（GPU 内存层次：HBM / L2 / Shared Memory / Register）—— 理解为什么带宽会先被打满

---

## D5 · 正确计时（1.5h，本周最重要）

### 要搞懂

- GPU 异步 → `time.time()` 包住一段 GPU 代码，量到的是**发射 kernel 的 CPU 时间**，不是执行时间
- 正确做法：`torch.cuda.synchronize()` + `time.time()`，或者用 `torch.cuda.Event`
- **预热（warmup）**：第一次调用包含 cuBLAS 句柄初始化、kernel 自动调优、显存池建立，必须丢掉
- 多次取中位数，不要取平均（偶发抖动会污染均值）

### 跑这个（我已在你的机器上验证过）

新建 `d5_timing.py`：

```python
import torch, time

a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")

# 错误：未同步
torch.cuda.synchronize()
t0 = time.time(); c = a @ b; t1 = time.time()
print(f"time.time 未同步   : {(t1-t0)*1e3:8.3f} ms")

# 正确：前后同步
torch.cuda.synchronize()
t0 = time.time(); c = a @ b; torch.cuda.synchronize(); t1 = time.time()
print(f"time.time 同步后   : {(t1-t0)*1e3:8.3f} ms")

# 正确：CUDA event
s, e = torch.cuda.Event(True), torch.cuda.Event(True)
s.record(); c = a @ b; e.record(); torch.cuda.synchronize()
print(f"cuda event        : {s.elapsed_time(e):8.3f} ms")

# 预热效应
for _ in range(5):
    c = a @ b
torch.cuda.synchronize()
s.record(); c = a @ b; e.record(); torch.cuda.synchronize()
print(f"预热后 event       : {s.elapsed_time(e):8.3f} ms")

# 多次取中位数
def bench(fn, n=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts)//2]

print(f"中位数 bench       : {bench(lambda: a @ b):8.3f} ms")
```

**在我这台的实测结果**：未同步 129.3ms，同步后 16.1ms，event 15.2ms，预热后 15.5ms。差 8 倍。你自己跑一遍，数字应该接近。

### 写下来

在 `notes.md` 里记：

1. 上面四个数字，以及你从中学到什么
2. 一句话规则：**任何 GPU 计时，不同步就是错的**
3. 你现在能想到的、你之前写过的代码里有没有踩过这个坑

### 验收

能独立写出一个 `bench()` 函数，包含预热、同步、中位数三个要素，并解释每个要素缺了会怎样。

---

## D6 · Dispatcher 与 torch.compile 的图断裂（2h）

### 要搞懂

- `torch.add` 不是函数，是**分发器**：根据 device / dtype / 是否需要梯度，路由到不同后端实现
- `torch.overrides` / `__torch_function__` / `__torch_dispatch__`：三层拦截点，vLLM 和各种自定义算子库就靠这些挂东西
- `torch._dynamo`：Python 字节码级的图捕获器，把代码变成 FX 图
- **图断裂（graph break）**：遇到无法追踪的控制流（依赖 tensor 值的 `if`）、Python 副作用、非可追踪调用时，Dynamo 把图切开，分段编译
- `torch.compile` 后端：Inductor（生成 Triton/C++ kernel）、AOTAutograd
- 为什么图断裂在推理引擎里是性能问题：每个断点意味着一段 Python 回退和额外的 kernel launch

### 跑这个

新建 `d6_dynamo.py`：

```python
import torch

# 1. Dispatcher 概念：同一个 API，不同后端
print(torch.overrides.get_default_backend if hasattr(torch.overrides,'get_default_backend') else '')

# 2. explain：看图断裂
def f_clean(x):
    y = x * 2
    return torch.relu(y) + 1

def f_break(x):
    y = x * 2
    if x.sum() > 0:      # 依赖 tensor 值 -> 断裂
        y = y + 1
    return y

for fn, name in [(f_clean, "无控制流"), (f_break, "有 tensor 分支")]:
    r = torch._dynamo.explain(fn)(torch.randn(8))
    print(f"{name}: graph_count={r.graph_count}, break_reasons={[str(b.reason) for b in r.break_reasons]}")

# 3. 常见断裂源
def f_side_effect(x):
    print("side effect")      # Python 副作用 -> 断裂
    return x * 2

r = torch._dynamo.explain(f_side_effect)(torch.randn(8))
print("副作用: graph_count=", r.graph_count, [str(b.reason) for b in r.break_reasons])

# 4. 编译前后对比（需要 cl 在 PATH，否则会报 InvalidCxxCompiler）
try:
    g = torch.compile(f_clean)
    x = torch.randn(1024, 1024, device="cuda")
    for _ in range(3):
        g(x)
    print("compile 成功")
except Exception as ex:
    print("compile 失败（预期，若 cl 未激活）:", type(ex).__name__, str(ex)[:80])
```

**我实测的结果**：`f_break` 的 `graph_count=2`，断裂原因是 `generic_jump TensorVariable()`；副作用函数也会断。`explain` 本身不需要 cl，能正常跑。`torch.compile` 那段如果你没激活 MSVC 环境，会像我一样看到 `InvalidCxxCompiler: Compiler: cl is not found`。

### 验收

能解释：为什么 `if x.sum() > 0` 会导致图断裂、断裂在推理引擎里意味着什么代价；能说出 `__torch_function__` 和 `__torch_dispatch__` 的区别（不用深挖，知道有这两层就够）。

### 配套阅读

- 书籍第 17 章（编译优化与图优化）—— 先只读开头知道编译优化在解决什么问题
- 书籍第 9 章 §9.x 里 vLLM 的模型注册与自定义算子部分，配合你的 `vllm-demo/Level 6`

---

## D7 · torch.profiler 实战 + 周回顾（2h）

### 要搞懂

- `torch.profiler.profile` 的 `activities`（CPU / CUDA）、`record_shapes`、`profile_memory`、`with_stack` 各开什么
- `schedule` 的 warmup / active / repeat 三个阶段
- 导出 chrome trace，在 `chrome://tracing` 或 Perfetto 里看
- 从时间线里读出三样东西：**kernel launch gap**（CPU 发射间隔）、**stream 上的连续性**、**空闲段在哪**
- `key_averages()` 表里的 `self_cuda_time_total` vs `cuda_time_total` 区别

### 跑这个

新建 `d7_profiler.py`：

```python
import torch
from torch.profiler import profile, record_function, ProfilerActivity, schedule

a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")

def workload():
    with record_function("prefill"):
        c = a @ b
        c = torch.relu(c)
    with record_function("decode"):
        for _ in range(5):
            c = c @ b
    return c

for _ in range(3):
    workload()
torch.cuda.synchronize()

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=schedule(wait=1, warmup=1, active=2, repeat=1),
    record_shapes=True,
    profile_memory=True,
    with_stack=False,
) as prof:
    for _ in range(4):
        workload()
        prof.step()

print(prof.key_averages().table(
    sort_by="self_cuda_time_total", row_limit=15,
    max_name_column_width=50))
prof.export_chrome_trace("w1_trace.json")
print("trace 已导出: w1_trace.json")
```

导出后用 Perfetto（`https://ui.perfetto.dev`）或 `chrome://tracing` 打开 `w1_trace.json`，找 `prefill` / `decode` 两个自定义区间，看它们下面挂了哪些 kernel、有没有空白段。

### 周回顾（写在 `notes.md`）

回答这五个问题，答不上来的就是下周要补的：

1. 一个 tensor 从 `torch.randn` 到 `del` 到显存归还，经历了哪几步？为什么 `del` 后 `nvidia-smi` 不降？
2. `y = x * 2` 的计算图长什么样？`backward()` 沿图做了什么？
3. 为什么 GPU 计时不同步就是错的？`cuda.Event` 解决了什么？
4. 为什么开两个 stream 不一定更快？
5. 什么是图断裂？为什么推理引擎在意它？

### 验收

- `notes.md` 里五个问题都有你自己的答案（不是抄我的）
- `d5_timing.py` 能在你机器上跑出和我接近的数字（未同步 / 同步后差 5-10 倍）
- `w1_trace.json` 能在 Perfetto 里打开，你能在时间线上指出 prefill 和 decode 两段

---

## 本周配套阅读清单（按顺序）

所有路径相对 `E:/LLM/7-Study/Generative-AI-Studies/Inference/llm-inference-book-main/《大模型推理优化：原理、系统与实践》/`：

| 优先级 | 文件 | 读哪部分 | 理由 |
| --- | --- | --- | --- |
| 必读 | `第1章 大模型推理概论.md` | §1.2、§1.3、§1.4 | 建立 Prefill/Decode 两阶段与 TTFT/TPOT 指标的框架 |
| 必读 | `第2章 Transformer 推理的计算与存储分析.md` | §2.1、§2.4.1 | 张量与显存的基础口径 |
| 必读 | `第3章 GPU 硬件体系与推理性能建模.md` | §3.1、§3.2 | SM/Warp/HBM 层次，解释 D4 的带宽观察 |
| 选读 | `第17章 编译优化与图优化.md` | 开头 | 配合 D6 理解图断裂的意义 |
| 选读 | `第5章 KV Cache：推理系统的核心资源.md` | 开头 | 提前知道 KV Cache 是显存大头 |
| 选读 | `pytorch隐藏了通信接口.md` | 全文 | 补充 Dispatcher 视角 |

---

## 本周不做的事

明确划出边界，避免第一周就摊太开：

- **不写 CUDA kernel** —— 那是第 2 周
- **不读 vLLM 源码** —— 那是第 5-6 周
- **不碰量化、并行、通信** —— 那些在后面
- **不追求 `torch.compile` 一定跑通** —— 跑不通就记录下来，第 2 周装了 MSVC 环境再说

---

## 交付物（提交到 git）

```
plan-c/w1-pytorch/
├── d1_tensor_basics.py
├── d2_autograd.py
├── d3_memory_lifecycle.py
├── d4_streams.py
├── d5_timing.py
├── d6_dynamo.py
├── d7_profiler.py
├── w1_trace.json          (profiler 输出)
└── notes.md               (五个回顾问题 + D5 的实测数字)
```

`notes.md` 是本周真正的产出。代码只是载体 —— 能讲清楚才是目的。

---

## 学完这一周，你应该能回答的面试题

- 为什么 `time.time()` 量 GPU 任务是不准的？怎么正确测？
- `del tensor` 之后显存没释放，是内存泄漏吗？
- `torch.compile` 遇到什么情况会图断裂？断裂有什么代价？
- 开两个 CUDA stream 一定更快吗？为什么？
- 推理时为什么要 `torch.inference_mode()`？
