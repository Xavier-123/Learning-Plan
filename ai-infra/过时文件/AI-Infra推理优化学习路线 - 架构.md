# AI-Infra 推理优化学习路线

AI Infra 推理优化（Inference Optimization）岗位，核心要求是：能够从模型、算子、GPU硬件、推理框架、分布式调度等多个层面定位性能瓶颈，并通过软硬件协同优化提升推理吞吐量、降低延迟和显存占用。

结合目前的基础，建议采用「**理论学习 → 源码阅读 → 动手实验 → 性能验收**」的方式，而不是单纯看课程。

整体分为五个阶段：

1. CUDA 编程基础
2. GPU 算子优化
3. 性能分析与建模
4. 推理引擎源码
5. 分布式推理优化

其中前三个阶段是重点，建议投入约 **80%** 的学习精力。

---

## 一、第一阶段：CUDA 编程基础

> 最高优先级 · 建议 2～3 周

**学习目标**：理解 GPU 的执行机制，能够独立编写基础 CUDA Kernel。

### **1.1 C++ 基础**

不需要一开始学习完整 C++，重点掌握 CUDA 开发需要的部分。

| 知识点     | 具体学习内容                   | 要求 |
| ---------- | ------------------------------ | ---- |
| 基础语法   | 变量、指针、引用、函数         | 必须 |
| 内存管理   | new、delete、栈、堆            | 必须 |
| 数组与指针 | 指针运算、数组传参             | 必须 |
| 结构体     | struct、class                  | 必须 |
| 模板       | template、模板函数             | 必须 |
| 并发基础   | 线程、互斥锁、原子操作         | 了解 |
| 编译链接   | 头文件、源文件、静态库、动态库 | 必须 |
| 构建工具   | CMake、nvcc                    | 必须 |

建议实验：

- 编写 C++ Vector Add。
- 使用指针实现矩阵操作。
- 编写简单的模板函数。
- 使用 CMake 编译一个 CUDA 项目。

### **1.2 GPU 硬件架构**

这是 CUDA 最核心的基础。

[Towards Microarchitectural Design of Nvidia GPUs — [Part 1\] | by Dung Le | Distributed Knowledge | Medium](https://images.openai.com/static-rsc-4/fSwaNGO4RRtTjftCBlP4EkDWxbQlvHoZN2azbU9fyj0UAyV-jox1BEGeBR0W_KQpkduN_OohjyE2r5tL9gNmMLHfP62l9mSUnAgrC2XybFO-MhUF8qfvfSlIectVW7eNyzh9WF0y44yc82CHBkHVCaJaUvnSrWX73AI5I9AXohI?purpose=inline)

[medium.com](https://medium.com/distributed-knowledge/towards-microarchitectural-design-of-nvidia-gpus-part-1-abe2fd5d9e52?utm_source=chatgpt.com)

| 知识点   | 具体学习内容                     |
| -------- | -------------------------------- |
| GPU 架构 | GPU、SM、GPC、TPC                |
| 计算单元 | CUDA Core、Tensor Core           |
| 线程模型 | Thread、Warp、Block、Grid        |
| 调度机制 | Warp Scheduler、Latency Hiding   |
| 寄存器   | Register File、Register Pressure |
| 共享内存 | Shared Memory、Bank Conflict     |
| 全局内存 | Global Memory、HBM               |
| 缓存     | L1 Cache、L2 Cache               |
| 执行机制 | SIMT、SIMD、Occupancy            |

重点理解以下关系：

- 一个 Block 由多个 Thread 组成。
- 一个 Warp 通常包含 32 个线程（NVIDIA GPU）。
- 一个 SM 可以同时驻留多个 Warp 和 Block。
- GPU 通过切换 Warp 隐藏内存访问延迟。

### **1.3 CUDA 编程模型**

[CUDA Hierarchy: Grid-Block-Thread Structure Explained | Pranali Desai posted on the topic | LinkedIn](https://images.openai.com/static-rsc-4/JObkiIRi8OMI7v9afL1WTZz8HYV7g9psh_Z5U5UA124eeqko4_m_pU-csMyHg1jNzDXA5Gziqqok7uZQ2YEWCD9NRUo561uh4qhksbMrLY_wMhsnWlJxxQHZWJEVULMr8nKwFnKAcjUDhhet9Zh2iJmBWIw0jdKqxTWtJYEV36w?purpose=inline)

[linkedin.com](https://www.linkedin.com/posts/pranali-desai_cuda-gpu-parallelcomputing-activity-7416285312303153152-ZE7H?utm_source=chatgpt.com)

必须掌握：

- `__global__`
- `__device__`
- `__host__`
- `threadIdx`
- `blockIdx`
- `blockDim`
- `gridDim`
- `__syncthreads()`
- `atomicAdd()`

重点理解：

1. Host 和 Device 的执行区别。
2. Kernel 如何启动。
3. Thread 如何映射数据。
4. Block 之间为什么不能直接使用普通同步。
5. Atomic Operation 的作用。

### **1.4 GPU 内存体系**

[How a GPU Actually Works (I Wrote Kernels to Prove It) — chaoticengineer.dev](https://images.openai.com/static-rsc-4/w0TBAJUTQCNCp-O0a2ezi2l1FDbZWhPqGBFEj3DjXda1uZn3vcwGVdlPBS0HPMdkYJpceHh8te8HPze68JXqz-YPIp6-Dgo5wVujaAU-hxzSkozNKWCETBW41Q7gdjQTVLN4DlwC7ox38ZKsGUYsrCwakuHVLca0eJhRgISuopE?purpose=inline)

[chaoticengineer.dev](https://chaoticengineer.dev/blog/gpu-blog/?utm_source=chatgpt.com)

重点掌握：

| 内存            | 特点           | 典型用途       |
| --------------- | -------------- | -------------- |
| Register        | 延迟低、容量小 | 线程局部变量   |
| Shared Memory   | Block 内共享   | 数据复用       |
| L1 Cache        | 片上缓存       | 局部数据缓存   |
| L2 Cache        | GPU 共享缓存   | 跨 SM 数据复用 |
| Global Memory   | 容量大、延迟高 | 模型权重、激活 |
| Constant Memory | 只读缓存       | 常量参数       |

重点学习：

- Memory Coalescing
- Bank Conflict
- Register Spill
- Cache Hit / Miss
- Memory Bandwidth
- Memory Latency

### **1.5 CUDA 高级编程**

基础掌握之后，继续学习：

- CUDA Stream
- CUDA Event
- Asynchronous Memory Copy
- Pinned Memory
- Unified Memory
- CUDA Graph
- Cooperative Groups
- Warp Shuffle
- Shared Memory Bank Conflict 优化

其中 CUDA Stream、CUDA Event、CUDA Graph 建议重点掌握。

### **1.6 第一阶段动手实验**

| 实验   | 实现内容              | 验收标准               |
| ------ | --------------------- | ---------------------- |
| 实验 1 | Vector Add            | 正确运行 CUDA Kernel   |
| 实验 2 | Matrix Transpose      | 实现合并访存           |
| 实验 3 | Reduction             | 实现并行求和           |
| 实验 4 | Softmax               | 实现稳定 Softmax       |
| 实验 5 | Matrix Multiplication | 理解 Tiling            |
| 实验 6 | CUDA Graph            | 比较捕获前后的执行开销 |

**阶段验收：** 能够独立编写 CUDA Kernel，理解 GPU 内存体系、线程调度和基本性能优化原理。

---

## 二、第二阶段：GPU 算子优化

> 最高优先级 · 建议 2～3 周

**学习目标**：掌握大模型推理核心算子的实现和性能优化方法。

### 2.1 GPU 算子基础

先理解这些概念：

- FLOPs / FLOPS
- Arithmetic Intensity
- Memory Bandwidth
- Compute Bound
- Memory Bound
- Kernel Launch Overhead
- Tiling / Blocking
- Operator Fusion
- Tensor Core
- Mixed Precision

**重点掌握 Roofline Model**，理解计算能力和显存带宽对算子性能的约束。

### 2.2 GEMM / MatMul 优化

**学习清单**：

- 矩阵乘法数学原理
- Naive GEMM
- Tiled GEMM
- Shared Memory 优化
- Register Blocking
- Memory Coalescing
- Tensor Core
- Warp-level Matrix Multiply
- FP16 / BF16 / FP8
- CUTLASS 基础

**动手实验**：

1. 实现 Naive GEMM。
2. 使用 Shared Memory 实现 Tiled GEMM。
3. 调整 Tile Size。
4. 对比不同数据精度。
5. 使用 Nsight Compute 分析性能。

### 2.3 Softmax 优化

**学习清单**：

- Softmax 数学公式
- 数值稳定性
- Max Reduction
- Sum Reduction
- Warp Reduction
- Block Reduction
- Online Softmax
- Memory Access Optimization
- Softmax Fusion

**实验**：分别实现 CPU、PyTorch、CUDA、Triton 版本 Softmax，比较执行耗时。

### 2.4 RMSNorm / LayerNorm 优化

**学习清单**：

- LayerNorm 数学原理
- RMSNorm 数学原理
- Mean / Variance 计算
- Reduction
- Warp Shuffle
- 向量化访存
- Kernel Fusion
- FP16 / BF16 精度问题

**实验**：实现 RMSNorm，并尝试融合残差加法。

### 2.5 Attention 优化

这是大模型推理优化的核心。

**学习清单**：

- Self-Attention
- MHA / MQA / GQA
- Q、K、V 矩阵计算
- Scaled Dot Product Attention
- Causal Mask
- FlashAttention
- FlashAttention-2
- FlashAttention-3
- Online Softmax
- Tiling
- KV Cache
- PagedAttention

**实验**：

1. 实现简化版 Attention。
2. 实现 Tiled Attention。
3. 对比 PyTorch SDPA 和 FlashAttention。
4. 分析不同序列长度下的性能。
5. 分析 Prefill 与 Decode 阶段的差异。

### 2.6 MoE 算子优化

**学习清单**：

- Router
- TopK
- Token Dispatch
- Expert Grouping
- Expert GEMM
- AllToAll
- Expert Load Balancing
- Grouped GEMM

**重点理解**：MoE 中小批量、不规则矩阵计算带来的 GPU 利用率问题。

### 2.7 Triton 编程

Triton 建议作为重点学习工具。

| 模块 | 内容 |
| --- | --- |
| 基础语法 | @triton.jit、tl.arange |
| 数据加载 | tl.load、mask |
| 数据写入 | tl.store |
| 计算操作 | tl.dot、tl.sum、tl.max |
| 内存控制 | Block、Tile、Stride |
| 并行配置 | num_warps、num_stages |
| 性能优化 | Layout、Pipeline、Memory Coalescing |
| 调试分析 | Triton Profiler、Nsight |

**重点实验**：

- Triton Vector Add
- Triton Softmax
- Triton RMSNorm
- Triton GEMM
- Triton Attention

### 2.8 第二阶段推荐实验项目

最终至少完成以下四个项目：

| 项目 | 技术要求 |
| --- | --- |
| 高性能 GEMM | Tiling + Tensor Core |
| 高性能 Softmax | Warp / Block Reduction |
| RMSNorm 融合 | Kernel Fusion |
| Attention | Tiled Attention / FlashAttention 原理 |

**阶段验收**：能够使用 Triton 编写核心算子，理解 CUDA 算子优化过程，并能分析优化前后的性能变化。

---

## 三、第三阶段：性能分析与建模

> 最高优先级 · 建议 1～2 周

**学习目标**：能够通过 Profiling 定位 GPU 推理瓶颈，并提出有数据支撑的优化方案。

这一阶段对高级 AI Infra 工程师尤其重要，因为实际工作中，很多性能问题并不是算子本身的问题，而是**调度、访存、同步或通信**造成的。

### 3.1 GPU 性能基础理论

**必须掌握**：

| 知识点 | 具体内容 |
| --- | --- |
| FLOPs | 模型计算量估算 |
| FLOPS | 实际计算吞吐能力 |
| Memory Bandwidth | 显存带宽 |
| Arithmetic Intensity | 算术强度 |
| Compute Bound | 计算受限 |
| Memory Bound | 访存受限 |
| Latency Bound | 延迟受限 |
| Occupancy | SM 资源利用情况 |
| Roofline Model | 性能上限建模 |
| Amdahl's Law | 系统整体加速比分析 |

**重点学习 Roofline Model**。

需要能够回答：

1. 如何判断一个 Kernel 是计算密集型还是访存密集型？
2. 为什么增加 GPU 算力不一定提高 Decode 吞吐？
3. 如何估算一个算子的理论性能上限？
4. 为什么 GPU Utilization 高，不代表实际性能好？
5. 如何判断一个 Kernel 是否受限于访存延迟而非带宽？

### 3.2 Nsight Systems

这是必须熟练掌握的工具。

**学习清单**：

- Nsight Systems 基础使用
- CUDA API 时间分析
- CUDA Kernel 时间分析
- CPU / GPU 时间线分析
- CUDA Stream 分析
- GPU Context 分析
- Kernel Launch Overhead
- CPU-GPU Synchronization
- CUDA Memory Copy
- NCCL 通信时间分析
- GPU 计算与通信重叠分析

**重点掌握**：

- `nsys profile`
- `nsys stats`
- NVTX Range 标记
- CUDA API Trace
- GPU Kernel Timeline

**验收实验**：

使用 Nsight Systems 分析一次 vLLM 推理过程，找到：

- CPU 调度耗时。
- Kernel Launch 开销。
- GPU Kernel 执行耗时。
- H2D / D2H 数据传输。
- GPU 空闲时间。
- NCCL 通信等待。

### 3.3 Nsight Compute

它与 Nsight Systems 的区别：

- **Nsight Systems**：看整个系统的执行时间线。
- **Nsight Compute**：深入分析单个 CUDA Kernel。

**学习清单**：

| 模块 | 具体内容 |
| --- | --- |
| Kernel 分析 | Kernel Duration |
| SM 分析 | SM Throughput |
| 显存分析 | DRAM Throughput |
| 缓存分析 | L1 / L2 Cache Hit |
| 线程分析 | Warp Execution |
| 寄存器 | Register Usage |
| 并行度 | Occupancy |
| 计算分析 | Tensor Core Utilization |
| 访存分析 | Memory Workload Analysis |
| 瓶颈定位 | Roofline Analysis |

常用命令：

```bash
# 收集 Kernel 性能数据
ncu --set full ./app

# 分析指定 Kernel
ncu --kernel-name regex:softmax ./app

# 输出 CSV
ncu --csv ./app
```

重点是理解指标含义，不是记住所有指标名称。

### 3.4 PyTorch Profiler

**学习清单**：

- CPU Activity
- CUDA Activity
- Operator Time
- Self CPU Time
- CPU Total Time
- Self CUDA Time
- CUDA Total Time
- Memory Profiling
- Stack Trace
- Tensor Shape
- Chrome Trace 导出

**重点理解**：

- Self CPU Time 和 CPU Total Time 的区别。
- 算子耗时和 CUDA Kernel 耗时的区别。
- Python 调度开销与 GPU 执行开销的区别。
- 如何分析算子调用次数过多的问题。

### 3.5 大模型推理性能分析

这是本阶段最重要的实战内容。

| 指标 | 学习内容 |
| --- | --- |
| TTFT | 首 Token 延迟 |
| TPOT | 每 Token 平均生成耗时 |
| ITL | Token 间隔 |
| Throughput | 输出 Token 吞吐量 |
| Request Throughput | 请求吞吐量 |
| Queue Time | 请求排队时间 |
| GPU Utilization | GPU 利用率 |
| KV Cache Usage | KV Cache 占用率 |
| Goodput | 满足延迟 SLO 的有效吞吐 |

**重点分析**：

**Prefill 阶段**

- 大矩阵乘法性能。
- Attention 计算性能。
- 长上下文带来的显存压力。
- Chunked Prefill 对性能的影响。

**Decode 阶段**

- GEMV / GEMM 性能。
- KV Cache 读取开销。
- 显存带宽瓶颈。
- Continuous Batching 效率。
- 小 Batch 带来的 GPU 利用率问题。

### 3.6 第三阶段实战项目

**项目：Qwen 大模型推理性能诊断与优化**

技术栈：vLLM + Nsight Systems + Nsight Compute + PyTorch Profiler

1. 部署一个 Qwen 模型。
2. 使用固定输入长度和输出长度进行 Benchmark。
3. 收集 TTFT、TPOT、Throughput。
4. 使用 Nsight Systems 分析整体执行链路。
5. 找到耗时最高的 Kernel。
6. 使用 Nsight Compute 分析该 Kernel。
7. 判断瓶颈类型。
8. 提出优化方案并重新测试。
9. 输出优化前后性能对比报告。

**阶段验收**：不仅能使用 Profiling 工具，还能根据数据解释性能瓶颈，并提出有针对性的优化方案。

---

## 四、第四阶段：推理引擎源码

> 重要优先级 · 建议 2～3 周

**学习目标**：掌握推理框架的核心架构，能够阅读和修改推理引擎的关键模块。

建议以 **vLLM** 为主，**SGLang** 为辅。

### 4.1 vLLM 整体架构

**学习清单**：

- API Server
- AsyncLLM
- Engine Core
- Scheduler
- Model Runner
- Worker
- Executor
- KV Cache Manager
- Attention Backend
- Sampling

**重点研究一次请求的完整生命周期**：

```text
用户请求
   ↓
API Server
   ↓
LLM Engine
   ↓
Scheduler
   ↓
KV Cache 分配
   ↓
Model Runner
   ↓
GPU Kernel 执行
   ↓
Sampler
   ↓
Token 返回
```

源码阅读时，需要结合实际使用的 vLLM 版本。不同版本的 Engine Core、调度和执行模块可能有较大变化。

### 4.2 Scheduler 调度机制

**学习清单**：

- Request Scheduling
- FCFS Scheduling
- Priority Scheduling
- Continuous Batching
- Prefill Scheduling
- Decode Scheduling
- Chunked Prefill
- Preemption
- Request Swapping
- Scheduler Policy

**重点理解**：

1. 新请求如何进入调度队列？
2. Prefill 和 Decode 如何进行调度？
3. GPU 资源不足时如何处理请求？
4. 如何控制长请求对短请求的影响？
5. 如何平衡 TTFT 和 TPOT？

### 4.3 PagedAttention 和 KV Cache

**学习清单**：

- KV Cache 数据结构
- Block Manager
- Block Table
- Logical Block
- Physical Block
- Block Allocation
- Block Reuse
- Prefix Caching
- KV Cache Fragmentation
- KV Cache Eviction
- KV Cache Offloading

**重点理解**：

- 为什么传统连续 KV Cache 容易产生显存碎片？
- PagedAttention 如何进行非连续存储？
- Prefix Cache 如何实现 KV 复用？
- KV Cache 如何影响最大并发请求数？
- KV Cache 不足时如何进行资源回收？

### 4.4 推理加速技术

逐一掌握：

| 技术 | 具体学习内容 |
| --- | --- |
| Continuous Batching | 动态批次管理 |
| Chunked Prefill | 分块处理长输入 |
| Prefix Caching | 前缀复用 |
| CUDA Graph | 减少 CPU Launch 开销 |
| Speculative Decoding | Draft + Verify |
| MTP | Multi-Token Prediction |
| FlashAttention | Attention IO 优化 |
| Quantization | 权重和激活量化 |
| Disaggregated Prefill/Decode | 计算阶段分离 |

### 4.5 SGLang 核心架构

**重点掌握**：

- RadixAttention
- Radix Tree
- Prefix Cache
- Request Scheduler
- Tokenizer Manager
- Detokenizer
- Runtime
- FlashInfer
- Speculative Decoding
- Disaggregated Serving

尤其需要理解 **RadixAttention 与 vLLM PagedAttention 的设计差异**。它们解决的问题有交集，但并不是完全相同层次的技术。

### 4.6 第四阶段动手实验

建议完成：

1. 修改 vLLM 调度策略或调度参数。
2. 分析 KV Cache 分配和释放流程。
3. 测试不同 Batch Size 下的吞吐表现。
4. 测试 Prefix Caching 前后的性能。
5. 测试 Chunked Prefill 对长短请求混合场景的影响。
6. 测试 Speculative Decoding 的加速效果。

**阶段验收**：能够画出 vLLM 的核心架构图，解释请求生命周期，定位关键源码模块，并完成至少一项推理引擎参数或代码级优化。

---

## 五、第五阶段：分布式推理优化

> 重要优先级 · 建议 2～3 周

**学习目标**：理解多 GPU、多节点推理架构，能够分析计算、显存和通信之间的关系。

### 5.1 分布式并行策略

| 并行方式 | 学习内容 | 重点 |
| --- | --- | --- |
| TP | Tensor Parallel | 必须 |
| PP | Pipeline Parallel | 必须 |
| DP | Data Parallel | 必须 |
| EP | Expert Parallel | 必须 |
| CP | Context Parallel | 了解进阶 |

**重点掌握**：

- Column Parallel Linear
- Row Parallel Linear
- Attention Head Sharding
- Pipeline Bubble
- Expert Sharding
- Load Balancing
- Sequence Sharding

### 5.2 集合通信

**必须掌握**：

| 通信操作 | 核心作用 |
| --- | --- |
| AllReduce | 规约后广播 |
| AllGather | 收集各节点数据 |
| ReduceScatter | 规约后分片 |
| AllToAll | 数据分发与交换 |
| Broadcast | 一对多广播 |
| Send / Recv | 点对点通信 |

**重点学习**：

- Ring AllReduce
- Tree AllReduce
- Ring AllGather
- 通信拓扑
- 通信延迟
- 通信带宽
- 通信与计算重叠

### 5.3 GPU 互联与通信技术

**学习清单**：

- PCIe
- NVLink
- NVSwitch
- InfiniBand
- RoCE
- RDMA
- GPUDirect RDMA
- NCCL
- GPU P2P
- NUMA

**重点理解**：

1. PCIe 和 NVLink 的带宽、延迟差异。
2. 为什么 GPU 拓扑会影响 TP 性能？
3. 什么是 GPU P2P？
4. RDMA 为什么能够减少 CPU 参与？
5. NCCL 如何选择通信算法和通信路径？

### 5.4 Prefill / Decode 分离

这是值得重点关注的推理架构方向。

**学习清单**：

- Prefill / Decode 工作负载差异
- PD Disaggregation
- KV Cache Transfer
- KV Cache Connector
- Remote KV Cache
- RDMA KV Transfer
- Decode GPU 利用率
- 资源池化
- 调度与负载均衡

**重点理解**：

- 为什么 Prefill 和 Decode 分离？
- 如何在不同 GPU 之间传输 KV Cache？
- KV Cache 传输成本如何影响整体 TTFT？
- 如何决定 Prefill 和 Decode GPU 的资源比例？
- 如何根据负载动态调度两类资源？

### 5.5 第五阶段动手实验

建议：

1. 使用 2 张 GPU 部署 TP=2 模型。
2. 对比 TP=1 和 TP=2 的性能。
3. 使用 NCCL 测试 AllReduce。
4. 分析不同通信消息大小的性能。
5. 分析 NVLink / PCIe 通信差异。
6. 研究 Prefill / Decode 分离架构。
7. 对比不同并行策略的吞吐量和延迟。

**阶段验收**：能够设计多 GPU 推理架构，解释通信开销，分析并行策略对性能的影响。
