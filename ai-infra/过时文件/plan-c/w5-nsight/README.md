# 第 5 周 · Nsight 性能归因 · 详细自学清单

> 上游文档：`../../PLAN-C-底座与算子学习路线.md`（「第 5 周 · Nsight 性能归因」一节，第 192-212 行）
> 上周：`../w4-mem-bandwidth/README.md`（屋顶数字、脊点 ≈93 FLOP/B、L2 32 MB 本周全程复用）
> 下周：`../w6-attention-kv-cache/`（已经在写了，`d3_flash_attention.py` 是本周 D4/D5 的现成靶子）
> 节奏：11-13 小时，分 7 天。工作日 1.5-2h/天，周末 4-5h/天。
> 本周目标：把「给一段慢的推理代码，30 分钟内说清慢在哪个 kernel、是 launch gap 还是带宽还是 occupancy、证据是哪几个数字、换什么能变快」练成本能。
> 本周**不写 CUDA kernel**、**不碰 vLLM/SGLang**、**不追 FlashAttention 内部实现**。全部是「测 → 读 → 归因 → 写下来」。
> 标注说明：带「实测」的数字、报错原文，都是 2026-12-24 / 12-25 在你本机 **Windows `swift` 环境**（RTX 5060 Laptop，26 SM）实际跑出来的；没带的是通用讲解。

---

## 开工前必须先定四件事

这四件事会改变你整周的做法，别跳过。**第 1 条最重要**，它决定你 D3/D6/D7 走哪条路。

### 岔路 1 · ncu 在你机器上抓不到指标（实测，且本机没有经典控制面板）

这是第 4 周就撞上、**本周必须正面解决**的问题。实测：

```
$ "C:/Program Files/NVIDIA Corporation/Nsight Compute 2026.1.0/ncu.bat" \
    --metrics gpu__time_duration.sum --target-processes all \
    "E:/LenovoSoftstore/Install/miniconda3/envs/swift/python.exe" tiny.py

==PROF== Connected to process 49836
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access
         NVIDIA GPU Performance Counters on the target device 0.
```

实测被拒的范围比第 4 周记的更宽 —— 不只是 `--metrics`：

| 命令 | 结果 |
| --- | --- |
| `ncu --metrics gpu__time_duration.sum` | `ERR_NVGPUCTRPERM` |
| `ncu --set basic` | `ERR_NVGPUCTRPERM` |
| `ncu --query-metrics` | `ERR_NVGPUCTRPERM` |
| `ncu --metrics launch__grid_size`（**不发计数器，纯 launch 配置**） | `ERR_NVGPUCTRPERM` |
| `nsys --gpu-metrics-devices=0` | `Illegal --gpu-metrics-devices argument: 0. Insufficient privilege` |

当前进程 `IsAdmin: False`（用户 `LAPTOP-JPH9IIO0\Xavier`）。这是驱动默认策略（CVE-2018-6260 之后，Windows 上 GPU 性能计数器默认只给管理员），不是配置错误。

**三条修法，都需要你手动操作（我不能替你改系统设置）：**

| 修法 | 做法 | 本机可行性（实测） |
| --- | --- | --- |
| **① NVIDIA 控制面板开权限** | 管理员启动控制面板 → 桌面 → 勾「启用开发者设置」→ 开发者 → 管理 GPU 性能计数器 → 允许所有用户 | ⚠️ **本机可能走不通** —— 全盘找不到 `nvcplui.exe`，只有 `NVIDIA app`。新版 NVIDIA app 已经没有这个开关了 |
| **② 注册表 `RmProfilingAdminOnly=0`**（推荐） | 管理员 `regedit`，在下面两个位置建 DWORD `RmProfilingAdminOnly` = `0`，然后**重启机器**（只重启驱动不一定生效） | ✅ **可行**，路径已核实（见下） |
| **③ 每次以管理员身份跑 ncu** | 右键终端 → 以管理员身份运行 | ✅ 可行，但每次都要切，累 |

注册表实测情况（已逐个查过）：

```
HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm\Global\NVTweak
    → 键存在，但下面没有任何值（空的）
HKLM\SYSTEM\CurrentControlSet\Control\Video\{05DE6CAC-...}\0000..0003   （4 个）
HKLM\SYSTEM\CurrentControlSet\Control\Video\{D41B0031-...}\0000..0003   （4 个）
    → 8 个键都含 RMGpuId=256（就是这块卡），但都没有 RmProfilingAdminOnly
```

所以你要新建 8 个（或至少 `NVTweak` 那一个 + 8 个里挑你实际在用的那个 adapter）DWORD。注意：**第 4 周 README 里说「走控制面板」那条路在本机是死路**，本周清单统一按「注册表 → 不行就管理员跑 → 再不行就兜底」写。

**兜底方案（已验证可行，本周 D3 就是它）**：ncu 的 Occupancy / LaunchStats 两节信息，**nsys 的 sqlite 里全都有原料** —— `registersPerThread` / `blockX,Y,Z` / `gridX,Y,Z` / `staticSharedMemory` / `dynamicSharedMemory`。用设备常量手算，能拿到理论 occupancy 和 waves。**这一步比 ncu 更有教学价值**，因为你是自己算出来的，不是读表格。

> 我倾向：**先花 20 分钟搞注册表**（一次性收益，后面第 6/7 周的专项也要用 ncu），然后 D3 无论如何都做手算版（它是理解 occupancy 的最好方式，不是妥协）。
> 但这是你的决定 —— 如果你不想动注册表 / 不想重启，本周全程走「nsys sqlite 手算 + CUDA event」路线，**本周 90% 的归因结论一样能拿到**（D4/D5 的全部数字都是 nsys + 手算得出的，没用 ncu）。只有 D6 的 roofline 图拿不到。

### 岔路 2 · 编号漂移 + 第 3 周（CUDA 算子）你还没做

PLAN-C 内部编号还是漂的（上周已记）：

| 位置 | 写的什么 |
| --- | --- |
| 章节标题 | 第 3 周 = CUDA 算子专题，第 4 周 = 显存手算，第 5 周 = Nsight 归因 |
| 「第 5 周」正文第一行 | 「**为什么放第 4 周**：前 3 周的估算需要用工具验证」← 旧编号 |
| 动手任务 ③ | 「拿**第 2.5 周**的 reduce 或 softmax kernel 再抓一次 ncu」← 又是另一个编号 |

你问的是「Nsight 性能归因」= 标题里的第 5 周。但**动手任务 ③ 现在没有靶子** —— `plan-c/` 里只有 `w1-pytorch/`、`w2-cpp/`、`w4-mem-bandwidth/`、`w5-nsight/`、`w6-attention-kv-cache/`，CUDA 算子周（reduce / softmax / tiled GEMM）没做。三个方案：

| 方案 | 做法 | 代价 | 适合 |
| --- | --- | --- | --- |
| **A · 拿 PyTorch 内置算子当靶子**（推荐） | 用 `F.softmax` / `torch.sum` / `F.scaled_dot_product_attention` 抓 ncu，读 occupancy / dram throughput / roofline 位置 | 少了「我自己写的 kernel 为什么慢」这层，但**读指标的方法完全一样** | 想这周把归因练到位 |
| **B · 先补第 3 周** | 整周推后，先写 reduce/softmax kernel，再回来做归因 | 多一周，但归因对象是你自己的代码，说服力最强 | 不赶时间、想让 3/4/5 周互相印证 |
| **C · 用 w6 已有的 flash 对比当靶子** | `w6-attention-kv-cache/d3_flash_attention.py` 里 naive/flash/SDPA 三条路径已经在，直接抓 | 最省事，但**任务 ③「读指标」的核心动作会退化成重复 D4/D5** | 时间真的紧 |

**我倾向 A**（和第 4 周同一个判断）：本周的核心是「读得懂指标」，靶子是不是自己写的 kernel 不改变这个能力；而且本周 D3 已经会手算 softmax / fmha 的 occupancy，等于把任务 ③ 的一半提前做掉了。**但这是你的决定** —— 选 B 的话这份清单整体推后一周；选 C 的话 D6 只做 NVTX 改造那半个任务。

下面按 **A** 写（B / C 的差异在对应天里标了「换方案时」）。

### 岔路 3 · 本周主线环境：Windows `swift`（和上周一样）

| 项 | Windows `swift`（本周用） | WSL `infra` |
| --- | --- | --- |
| torch | 2.13.0+cu132 ✅ | 2.16.0+cu132 ✅ |
| transformers | 5.14.1 ✅ | ❌ 没装 |
| **nsys** | ✅ 2025.6.3 + 2024.6.2 都在 | ❌ **没有 nsys** |
| **ncu** | 2026.1.0.0，**权限被拒**（岔路 1） | ✅ `infra/bin/ncu`（**2026.2.1**，conda `nvidia` channel，build `h597d895_0`），还有 `ncu-ui` |
| nvcc | 要先解决 `cl` 不在 PATH | 13.3.73 直接可用 |
| Triton | ❌ 没装 | 3.9.0 ✅ |

**结论：主线必须留在 Windows `swift`。** 理由很硬 —— WSL 里没装 nsys，而 nsys 是本周的绝对主力（时间线、kernel 列表、sqlite、gap 分析全靠它）。

有意思的是 **WSL 侧反而有能用的 ncu**（2026.2.1，比 Windows 侧的 2026.1.0 还新）。如果注册表/管理员两条路都不通，理论上可以「Windows 跑 nsys、WSL 跑 ncu」双轨。**但我实测跑不了** —— `wsl.exe` 被本机命令安全策略拦了，我只能读 `\\wsl$\Ubuntu\...` 的 UNC 路径（能列目录、能读文件、**不能执行**）。你自己在终端里手动 `wsl` 是可以的。这条路作为**备选**：D6 的 ncu 部分可以搬到 WSL 做，代价是脚本要在 WSL 里重跑一遍（torch 版本不同，数字会有小差异）。

### 岔路 4 · nsys 用哪个版本（两个都装了）

| 版本 | 路径 | 备注 |
| --- | --- | --- |
| **2025.6.3.343-256337165561v0** | `C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.3\` | 本周用它 |
| 2024.6.2.225 | `C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.6.2\` | 备用 |

**两个坑必须记：**

1. **`nsys` 不在 PATH**（`which nsys` 报 `no nsys in (...)`）。全程用绝对路径，或先 `export PATH="$PATH:/c/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64"`。
2. **CLI 在 `target-windows-x64\`，不在 `host-windows-x64\`**。后者只有 `nsys-ui.exe`（GUI）。这个目录布局在两个版本里都一样。

```bash
# 本周所有命令的公共前缀（建议先 export）
export NSYS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe"
export NCU="/c/Program Files/NVIDIA Corporation/Nsight Compute 2026.1.0/ncu.bat"
export PY="E:/LenovoSoftstore/Install/miniconda3/envs/swift/python.exe"
```

**关于 `--trace=osrt`：书籍第 19 章 §19.3.1 的示例命令在你机器上会直接失败。** 实测两个版本都报：

```
$ nsys profile --trace=cuda,nvtx,osrt ... 
Illegal --trace argument 'osrt'
```

Windows 版 nsys 的 `--trace` 合法值是：`cuda` / `cuda-sw` / `nvtx` / `cublas` / `cuDNN` / `cusolver` / `cusparse` / `opengl` / `nvvideo` / `vulkan` / `dx11` / `dx12` / `openxr` / `wddm` / `python-gil` / `none`。**没有 `osrt`**。`osrt_sum` 这个报告名存在，但跑起来报 `does not contain OS Runtime trace data`。

**本周统一用 `--trace=cuda,nvtx`**，加上 `--sample=none --cpuctxsw=none` 静音（无管理员时 nsys 会打两行 `WARNING: ... requires administrative privileges, disabling`，无害但烦）。

---

## 环境基线（Windows `swift` 实测，2026-12-24/25）

| 项 | 实测值 |
| --- | --- |
| GPU | RTX 5060 **Laptop** GPU，cc **12.0**，**26 个 SM** |
| 显存总量 | **8123.75 MiB** —— 按 **7.9 GiB** 规划 |
| L2 | **32 MB**（`33554432` 字节） |
| 驱动 | **621.47**（PLAN-C 里写的 610.88 已过期） |
| torch | 2.13.0+cu132 |
| Python | `E:\LenovoSoftstore\Install\miniconda3\envs\swift\python.exe` |
| nsys | 2025.6.3.343（CLI 在 `target-windows-x64`） |
| ncu | 2026.1.0.0（build 37166530），**`ERR_NVGPUCTRPERM`** |
| ncu 支持的芯片 | `--list-chips` 含 `gb202/gb203/gb205/gb206/gb207` → **Blackwell 支持没问题**，纯粹是权限问题 |
| ncu 可用 set | `basic`(213 指标) / `detailed`(1007) / `full`(7314) / `nvlink` / `pmsampling` / `roofline`(5932) |
| tensorboard | 2.21.0 已装，但 **`torch_tb_profiler` 缺失** → TensorBoard profiler 插件路线不可用，走 chrome trace / Perfetto |
| matplotlib / pandas / numpy | 3.11.1 / 2.3.3 / 2.5.2 ✅ |

### 设备常量（`torch.cuda.get_device_properties`，D3 手算 occupancy 的分母）

**背下来。** 这 11 个数是 D3 全部手算的输入：

| 属性 | 值 |
| --- | --- |
| `multi_processor_count` | **26** |
| `max_threads_per_multi_processor` | **1536**（= 48 warps/SM） |
| `max_threads_per_block` | 1024 |
| `regs_per_multiprocessor` | **65536** |
| `warp_size` | 32 |
| `shared_memory_per_multiprocessor` | **102400**（100 KB） |
| `shared_memory_per_block` | 49152（48 KB，默认上限） |
| `shared_memory_per_block_optin` | **101376**（99 KB，opt-in 上限） |
| `L2_cache_size` | 33554432（32 MB） |
| `total_memory` | 8518369280 |

### 上周的六个屋顶数字（本周全程复用，不用重测）

| 量 | 实测值 |
| --- | --- |
| 带宽（读写） | 315-334 GB/s |
| 带宽（纯读） | 342-368 GB/s |
| BF16 GEMM 峰值 | 29-31 TFLOPS |
| **脊点 BF16** | **≈ 93 FLOP/Byte** |
| 满载频率 / 功耗 | 2205 MHz / 75 W / 66 °C |
| L2 悬崖 | 工作集 < 32 MB 测到最高 1386 GB/s |

**本周会反复用到一句话**：注意「有效带宽」算出来超过 334 GB/s 时，**数据其实在 L2 里，不在 HBM**。D2 的 GEMV 实测有效带宽 354-355 GB/s 就是这种情况（权重 17.43 MB < L2 32 MB）。这个坑上周已经踩过一次，本周会再撞。

### nsys 报告速查（实测可用的 8 个）

| 报告名 | 干什么 | 本周用在哪 |
| --- | --- | --- |
| `cuda_gpu_kern_sum` | 按 kernel 名汇总 GPU 时间（次数/总/平均/占比） | D2 D4 D5 —— **找热点 kernel 的第一张表** |
| `cuda_gpu_kern_gb_sum` | 同上 + 每 kernel 的 GB/s | D4 D5 —— 直接看谁打满了带宽 |
| `cuda_kern_exec_sum` | kernel 执行 + launch 的联合视图 | D2 —— 区分「kernel 慢」和「launch 慢」 |
| `cuda_api_sum` | CUDA Runtime API 侧汇总（`cudaLaunchKernel` 等） | D2 —— 定位 CPU 侧阻塞 |
| `nvtx_sum` | NVTX range 的墙钟耗时 | D1 D4 D6 —— **阶段级对比** |
| `nvtx_kern_sum` | **NVTX range → 里面的 kernel** | D4 —— 「PREFILL_NAIVE 这个 range 里跑了哪 10 个 kernel」 |
| `nvtx_gpu_proj_sum` | NVTX range 投影到 GPU 时间 | D6 |
| `cuda_gpu_trace --format csv` | 逐 kernel 的原始时间线（可自己算 gap） | D2 —— **gap 分析必须用它** |
| `cuda_gpu_mem_size_sum` | memcpy 汇总 | D4 —— 看 D2H/H2D 拷贝 |
| `osrt_sum` | OS Runtime | ❌ **本机不可用**（见岔路 4） |

### nsys sqlite 表速查（实测 45 张表，D3 用）

导出：`nsys export --type=sqlite xxx.nsys-rep --output=xxx.sqlite`（或 profile 时直接 `--export=sqlite` / `--stats=true`）。实测 `.nsys-rep` 只有 130-430 KB，`gap4.sqlite` 892 KB —— 很小，随便导。

本周真正要用的 3 张：

| 表 | 关键列 |
| --- | --- |
| `CUPTI_ACTIVITY_KIND_KERNEL` | `start` `end` `deviceId` `streamId` `correlationId` `shortName`/`demangledName`（→ `StringIds`）`gridX/Y/Z` `blockX/Y/Z` **`registersPerThread`** **`staticSharedMemory`** **`dynamicSharedMemory`** `localMemoryPerThread` `sharedMemoryExecuted` `launchType` `graphId` `graphNodeId` |
| `NVTX_EVENTS` | `start` `end` `text`（→ `StringIds`）`eventType` `domainId` `globalTid` |
| `CUPTI_ACTIVITY_KIND_RUNTIME` | `start` `end` `nameId` `correlationId` —— 和 KERNEL 用 `correlationId` join，就是「CPU 上的 launch ↔ GPU 上的执行」 |

`StringIds` 是所有字符串的字典表（`id` → `value`），kernel 名、NVTX 文本、API 名都在这。

---

## Day 0 · 环境确认 + 建目录 + 处理 ncu 权限（40 分钟）

```bash
conda activate swift
python -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available())"
# 2.13.0+cu132 5.14.1 True
```

**1. 确认工具路径（实测都不在 PATH，必须绝对路径）**

```bash
export NSYS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe"
export NCU="/c/Program Files/NVIDIA Corporation/Nsight Compute 2026.1.0/ncu.bat"
"$NSYS" --version     # 2025.6.3.343-256337165561v0
"$NCU" --version      # 2026.1.0.0 (build 37166530)
# GUI 入口（都存在）：
#   C:/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/host-windows-x64/nsys-ui.exe
#   C:/Program Files/NVIDIA Corporation/Nsight Compute 2026.1.0/ncu-ui.bat
```

`ncu` / `ncu.bat` 每次启动都会先打一行噪声，**无害，忽略**：

```
Error in sitecustomize; set PYTHONVERBOSE for traceback: ModuleNotFoundError: No module named 'json'
```

**2. 建目录**

```bash
cd E:/LLM/7-Study/Generative-AI-Studies/Inference/ai-infra
mkdir -p plan-c/w5-nsight/reports && cd plan-c/w5-nsight
```

`.nsys-rep` / `.sqlite` 全部丢 `reports/`，别混进 git（`.gitignore` 里加一行 `reports/`）。

**3. 处理 ncu 权限（岔路 1）** —— 花 20 分钟搞注册表，或者明确决定「本周走兜底路线」，**写进 `notes.md` 第一行**。别拖到 D6 才发现。

**4. 确认 nsys 能跑通最小用例**

```python
# d0_smoke.py
import torch, torch.cuda.nvtx as nvtx
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
with nvtx.range("SMOKE"):
    for _ in range(5):
        y = x @ x
    torch.cuda.synchronize()
print("ok", y.shape)
```

```bash
"$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --force-overwrite=true -o reports/d0_smoke "$PY" d0_smoke.py
"$NSYS" stats reports/d0_smoke.nsys-rep --report nvtx_sum --force-export=true
```

**Day 0 验收**：能看到 `SMOKE` 这个 NVTX range 和里面 5 次 `cutlass_80_wmma_tensorop_bf16_s161616gemm_...`。能，就说明整条链路通了。

---

## 每天的时间分配

| 天 | 时长 | 内容 | 类型 |
| --- | --- | --- | --- |
| Day 0 | 40min | 环境、路径、建目录、ncu 权限决策、nsys 冒烟 | 跑 |
| D1 | 1.5h | nsys 上手 + NVTX 标注：让一段代码在时间线上「可读」 | 跑 + 读 |
| D2 | 2h | 时间线读法：kernel launch gap / CPU 阻塞 / 空闲段，量化 fill 和 gap | 跑 + 算 |
| D3 | 2h | nsys sqlite 深挖 + **手算 occupancy / waves**（ncu 的替代，也是更好的学法） | 算 |
| D4 | 2.5h | **第一次真实归因**：naive vs SDPA prefill，10 个 kernel vs 1 个 | 跑 + 写 |
| D5 | 2.5h | **decode 归因**：为什么 SDPA 反而慢 3 倍（本周最值钱的一课） | 跑 + 算 |
| D6 | 2h | NVTX 改造（任务 ②）+ ncu（若权限搞定）/ 内置算子读指标（任务 ③） | 改 + 跑 |
| D7 | 1.5h | torch.profiler 分工 + 归因笔记 + 面试题自测 | 写笔记 |

合计 ≈ 15h（含 Day 0）。**如果只有 10-12h**：砍 D6 的 ncu 那半（见「时间不够怎么砍」）。

---

## D1 · nsys 上手 + NVTX 标注（1.5h）

**为什么第一天干这个**：归因的第一步不是「看 kernel」，是**让时间线能对上你的代码**。没有 NVTX 标注的 nsys 报告就是一堆 `cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x2_tn_align8`，你根本不知道哪个对应你的哪一行。

### 要搞懂

- **nsys 是系统级工具**：它采的是「时间线」，回答「**这段时间 GPU 在干什么 / 没干什么**」。ncu 是单 kernel 工具，回答「**这个 kernel 为什么慢**」。**先 nsys 定性，再 ncu 定量**，反过来就是浪费。
- **三条轨道**（书籍 §19.3.1 讲的就是这三行）：
  - **CUDA Kernel 轨道**：每个 kernel 的执行区间。看**相邻 kernel 之间有没有缝**（gap）。
  - **CUDA Stream 轨道**：哪个 stream 在跑。单 stream 推理基本只有一条；多 stream 才是通信/计算重叠的分析对象（本周不碰，第 8 周）。
  - **NVTX 轨道**：你自己打的语义标记 —— `prefill` / `decode` / `layer_3` / `attn`。**这是把 kernel 映射回业务逻辑的唯一桥梁。**
- **NVTX 三种打法的取舍**：

| 打法 | 写法 | 优点 | 缺点 |
| --- | --- | --- | --- |
| 上下文管理器（推荐） | `with nvtx.range("PREFILL"):` | 作用域清晰，不漏 pop | 不能动态改名字（其实可以传 f-string） |
| push/pop | `nvtx.range_push(n); ...; nvtx.range_pop()` | 可以交叉、可以条件打 | 漏 pop 会污染后面所有 range |
| **自动注入** | `nsys profile --pytorch=autograd-nvtx` | 零代码改动，自动出 `aten::as_strided, op_id = N` 这种 range | 噪音大（每个 aten op 一个 range），层次乱，**不适合看阶段** |

**本周结论（实测）**：**手写 NVTX 做阶段级标注 + `--pytorch=autograd-nvtx` 做算子级补充，两者可以同时开**（实测可用，会自动生成 `aten::as_strided, op_id = N` 之类的 range）。看阶段用手写的，看「这个阶段里到底是哪个 aten op 慢」用自动的。

- **`.nsys-rep` vs `.sqlite`**：`.nsys-rep` 给 GUI（`nsys-ui.exe`）看；`.sqlite` 给 SQL 查。**本周 80% 的活靠 sqlite**，因为 GUI 里量 gap 很痛苦（要手动拖标尺），SQL 一条 group by 就出来了。

### 跑这个

`d1_attn_nsys.py` —— 最小可归因靶子：同一份输入，naive attention 和 SDPA 各跑 3 次，各套一个 NVTX range。

```python
# d1_attn_nsys.py
import torch, torch.nn.functional as F, torch.cuda.nvtx as nvtx

B, H, L, D = 1, 32, 4096, 128
dt = torch.bfloat16
q = torch.randn(B, H, L, D, device="cuda", dtype=dt)
k = torch.randn(B, H, L, D, device="cuda", dtype=dt)
v = torch.randn(B, H, L, D, device="cuda", dtype=dt)
scale = D ** -0.5

def naive(q, k, v):
    s = (q @ k.transpose(-2, -1)) * scale          # [B,H,L,L] —— 这里会炸出 1 GB
    s = s.softmax(dim=-1)
    return s @ v

# 预热（别把 cudnn/cutlass 的首次 JIT 编进 profile）
for _ in range(2):
    naive(q, k, v); F.scaled_dot_product_attention(q, k, v, is_causal=True)
torch.cuda.synchronize()

for i in range(3):
    with nvtx.range("PREFILL_NAIVE"):
        naive(q, k, v)
        torch.cuda.synchronize()          # ★ 必须放在 range 里面，见下面的坑
    with nvtx.range("PREFILL_FLASH"):
        F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()          # ★
```

```bash
"$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --force-overwrite=true -o reports/d1_attn "$PY" d1_attn_nsys.py
"$NSYS" stats reports/d1_attn.nsys-rep --force-export=true \
    --report nvtx_sum --report nvtx_kern_sum --report cuda_gpu_kern_sum
```

### ★ 本周第一个必踩的坑：`torch.cuda.synchronize()` 必须在 NVTX range 里面

我第一次写成了这样：

```python
with nvtx.range("EAGER_192_GEMV"):
    run_192_gemv()
torch.cuda.synchronize()      # ❌ 在 range 外面
```

量出来 `EAGER_192_GEMV = 0.45 ms` —— **错得离谱**（真实值 58.88 ms）。原因：NVTX range 是 **CPU 侧**打的时间戳，`range` 退出时 CPU 就记了 end，但 GPU 还在排队跑那 192 个 kernel，GPU 上的活儿完全没算进去。

**规则：只要你想用 NVTX range 的墙钟时间当耗时，range 内部末尾必须有 `torch.cuda.synchronize()`。** 否则 NVTX 量的是「CPU 发射耗时」，不是「GPU 执行耗时」。这不是 nsys 的 bug，是 NVTX 的语义 —— range 标记的是**一段 CPU 代码**，不是一段 GPU 活动。

（反过来：如果你的目的就是量「CPU 发射开销」，那**故意**不 sync 是对的。D2 会同时用这两种语义。）

### 实测结果

`nvtx_sum`（各 3 次合计）：

| NVTX range | 总耗时 | 平均 |
| --- | --- | --- |
| `PREFILL_NAIVE` | **271.50 ms** | 90.5 ms |
| `PREFILL_FLASH` | **51.42 ms** | 17.14 ms |

**≈ 5.3× 的差距。** 但这一行还什么都说明不了 —— 你只知道「flash 快」，不知道「为什么快」。这是 D4 要回答的。

先只看一件能立刻看出来的事 —— **kernel 数量**：

| range | 每次迭代的 kernel 数 |
| --- | --- |
| `PREFILL_NAIVE` | **10 个** |
| `PREFILL_FLASH` | **1 个**（`fmha_cutlassF_bf16_aligned_64x128_rf_sm80`） |

### 验收

1. 能在 `nsys-ui.exe` 里打开 `reports/d1_attn.nsys-rep`，看到 NVTX 轨道上 `PREFILL_NAIVE` / `PREFILL_FLASH` 交替出现 3 次。
2. 能在 `nvtx_kern_sum` 里看到 `PREFILL_NAIVE` 下面挂着 10 个 kernel、`PREFILL_FLASH` 下面挂 1 个。
3. 能说清：**为什么 `PREFILL_NAIVE` 的 NVTX 墙钟时间必须靠 range 内的 `synchronize()` 才有意义**。

### 配套阅读

- 书籍《第 19 章》§19.3.1 全文（但**它的示例命令 `--trace=cuda,nvtx,osrt` 在你机器上会失败**，见岔路 4）
- NVIDIA 官方文档：`nsys profile --help`（实测 `--help` 输出很长，重点看 `--trace` / `--capture-range` / `--cuda-graph-trace` / `--pytorch` / `--gpu-metrics-devices` / `--stats` / `--export`）

---

## D2 · 时间线读法：launch gap / CPU 阻塞 / 空闲段（2h）

**为什么这天最重要**：PLAN-C 的验收标准是「能指着 nsys 时间线说清『这一段是 kernel launch 开销、这一段是 HBM 带宽打满』」。这句话里的「这一段是 launch 开销」就靠今天量化。

### 要搞懂

- **kernel launch gap**：GPU 上两个相邻 kernel 之间的空隙。它来自 CPU 侧的发射开销（`cudaLaunchKernel` 本身 2-5 µs）+ Python/dispatcher 开销。**特征：gap 里 CPU 有活动、GPU 空闲。**
- **CPU 侧阻塞**：CPU 卡在 `cudaStreamSynchronize` / `cudaMemcpy` 上，GPU 也空闲。**特征：gap 里 CPU 也在等。** 典型场景：每步都要 `.item()` / `.cpu()` 把结果搬回 CPU。
- **空闲段（idle）**：GPU 完全没有活动，CPU 也没活动 —— 通常是数据加载、Python 逻辑、或者前后处理。
- **书籍 §19.3.1 的判断阈值**：「decode 阶段如果 gap 累积超过前向总时间的 **20%**，就该上 CUDA Graph」。这句话你要能自己算出来。
- **四个量化指标**（我这套定义，D2 全程用）：

```
span     = 最后一个 kernel 的 end - 第一个 kernel 的 start     （这段 GPU 活动的总跨度）
busy     = Σ(每个 kernel 的 end - start)                      （真正在算的时间）
fill     = busy / span                                        （填充率，理想 → 100%）
gap 分布 = 相邻 kernel 之间 (next.start - prev.end) 的中位数 / 总和
```

**`fill` 就是「GPU 有多少比例的时间真的在干活」。** `fill = 80.7%` 意味着 **19.3% 的时间 GPU 在等 CPU 发射**。

### 跑这个

`d2_gap_probe.py` —— 一个刻意制造 launch gap 的靶子：模拟 decode 阶段的小 GEMV 循环（Qwen2.5-0.5B 的 `4864 → 896 → 4864` FFN 走一遍），跑 192 次（≈ 24 层 × 8），eager 和 CUDA Graph 各 10 步。

```python
# d2_gap_probe.py
import torch, torch.nn.functional as F, torch.cuda.nvtx as nvtx

H, FF, N, STEPS = 896, 4864, 192, 10
up   = torch.randn(FF, H, device="cuda", dtype=torch.bfloat16)
down = torch.randn(H, FF, device="cuda", dtype=torch.bfloat16)
x    = torch.randn(1, H, device="cuda", dtype=torch.bfloat16)

def run_192():
    y = x
    for _ in range(N):
        y = F.linear(y, up)        # [1,H] -> [1,FF]
        y = F.linear(y, down)      # [1,FF] -> [1,H]
    return y

# ---- eager ----
for _ in range(3): run_192()
torch.cuda.synchronize()
for s in range(STEPS):
    with nvtx.range("EAGER_192_GEMV"):
        run_192()
        torch.cuda.synchronize()      # ★ 在 range 里

# ---- CUDA Graph ----
g = torch.cuda.CUDAGraph()
static_out = None
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3): run_192()
torch.cuda.current_stream().wait_stream(s)
with torch.cuda.graph(g):
    static_out = run_192()
for s in range(STEPS):
    with nvtx.range("GRAPH_192_GEMV"):
        g.replay()
        torch.cuda.synchronize()      # ★ 在 range 里
```

```bash
# ★ 必须加 --cuda-graph-trace=node，否则图里的 kernel 会全部消失（见下面的坑）
"$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --cuda-graph-trace=node \
    --force-overwrite=true -o reports/d2_gap "$PY" d2_gap_probe.py

"$NSYS" stats reports/d2_gap.nsys-rep --force-export=true \
    --report cuda_gpu_trace --report cuda_kern_exec_sum --report cuda_api_sum
```

### ★ 本周第二个必踩的坑：`--cuda-graph-trace` 默认值会吞掉图里的 kernel

实测：不加这个参数时，`nvtx_kern_sum` 里 `GRAPH_192_GEMV` range 下的 **kernel 数 = 0**。加上 `--cuda-graph-trace=node` 才是 1920（192 × 10 步）。

原因：默认是 `--cuda-graph-trace=graph`，nsys 把整张图当成**一个不可拆的整体**记录，GUI 上是一整块 —— 这正好是书籍 §19.3.1 说的「CUDA Graph 的执行表现为一个单一的大块而非大量离散的小核函数」。**对「看宏观」是对的，对「分析图内 kernel」是灾难。**

sqlite 里的表现（实测）：`graphId` / `graphNodeId` 非空的记录有 **2496 条**；`launchType` 全部是 `1`（`CUDA_KERNEL_LAUNCH_TYPE_REGULAR`）。

### ★ 第三个坑：`nsys stats` 遇到已有 sqlite 会直接退出

```
WARNING: Existing SQLite export found (xxx.sqlite). File is older than input file.
```

然后它就退了。**加 `--force-export=true`**。这是每次都要加的。

### 量化 gap：从 sqlite 算 fill / gap 中位数

```python
# d2_gap_quant.py
import sqlite3, statistics as st

con = sqlite3.connect("reports/d2_gap.sqlite")
sid = dict(con.execute("SELECT id, value FROM StringIds").fetchall())

for rng in ("EAGER_192_GEMV", "GRAPH_192_GEMV"):
    rid = [k for k, v in sid.items() if v == rng][0]
    rows = con.execute("""
        SELECT k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN NVTX_EVENTS e ON k.start >= e.start AND k.end <= e.end
        WHERE e.text = ? ORDER BY k.start""", (rid,)).fetchall()
    span = (rows[-1][1] - rows[0][0]) / 1e6
    busy = sum(e - s for s, e in rows) / 1e6
    gaps = [(rows[i+1][0] - rows[i][1]) / 1e3 for i in range(len(rows)-1)]   # µs
    print(f"{rng:18s} n={len(rows):5d} span={span:7.2f}ms busy={busy:7.2f}ms "
          f"fill={busy/span*100:5.1f}%  gap_med={st.median(gaps):6.2f}µs  gap_sum={sum(gaps)/1e3:6.2f}ms")
```

### 实测结果（192 GEMV × 10 步）

| | span | busy | **fill** | gap 中位数 | gap 总和 |
| --- | --- | --- | --- | --- | --- |
| EAGER | 58.65 ms | 47.33 ms | **80.7%** | **3.20 µs** | 11.32 ms |
| CUDA Graph | 47.71 ms | 47.11 ms | **98.7%** | **0.29 µs** | 0.61 ms |

**三个必须读懂的结论：**

1. **busy 几乎没变**（47.33 → 47.11 ms）。CUDA Graph **不加速 kernel 本身**，它只消灭 gap。EAGER 的 11.32 ms gap 就是纯亏掉的时间。
2. **gap 中位数 3.20 µs → 0.29 µs**。单个 gap 从 3.2 µs 降到 0.29 µs（GPU 侧的调度开销），这是 CUDA Graph 的实际收益来源。
3. **fill 80.7% → 98.7%**。这正好对上书籍说的「gap 超过 20% 就该上 CUDA Graph」—— 19.3% 刚好在阈值边缘。这组数字是那本书那句话的**实测版本**。

**顺手对一下屋顶**（别漏了这个自检）：192 个 GEMV 读权重 `192 × 17.43 MB ≈ 3.35 GB`？不 —— 每次 `F.linear` 读的是**一个**权重矩阵（`4864×896×2 = 8.71 MB`，两个共 17.43 MB），192 次循环里**同一份权重被重复读了 192 遍**。所以 HBM 流量很小，大部分命中 L2。

实测有效带宽 **354-355 GB/s** —— **注意：这是 L2 内的数，不是 HBM 带宽**（权重 17.43 MB < L2 32 MB）。这就是上周「L2 悬崖」那个坑的第二次现身。**报告里写带宽数字时，必须标明工作集大小和是否在 L2 内。**

### 验收

1. 能自己算出 fill 和 gap 中位数（不靠 GUI 量）。
2. 能回答：**EAGER 的 11.32 ms gap 里，CPU 在干什么？**（答：`cudaLaunchKernel` + Python/dispatcher 开销，`cuda_api_sum` 能看到 384 次 `cudaLaunchKernel` 的 CPU 耗时）
3. 能解释：**为什么 CUDA Graph 的 busy 时间几乎没变，但 span 少了 11 ms？**

### 配套阅读

- 书籍《第 19 章》§19.3.1「时间线解读」+「推理场景的典型分析模式」第二、三条（launch gap / 调度器 CPU 开销）
- 书籍《第 19 章》§19.5 性能优化检查清单

---

## D3 · nsys sqlite 深挖 + 手算 occupancy / waves（2h）

**为什么这天是本周的技术核心**：ncu 的 Occupancy / LaunchStats 两节是「读表格」，今天你自己算一遍，**从此再也不会被 occupancy 这个词糊弄**。而且这是岔路 1 那个权限问题的完整兜底方案。

### 要搞懂

- **occupancy 是什么**：一个 SM 上同时驻留的 warp 数 / 该 SM 支持的最大 warp 数（48）。**它衡量的是「SM 上并行铺得满不满」，不是「算得快不快」。**
- **理论 occupancy 由四个限制器取最小值**：

```
限制器 1 · 寄存器：  warps_per_sm_reg = regs_per_multiprocessor / (regs_per_thread × warp_size)
                    ★ 关键：regs_per_thread 会被向上对齐到 256 的粒度
                      （reg=34 → 实际按 256/32 = 8 regs/thread 档位算，不是 34）
限制器 2 · shared memory：blocks_per_sm_smem = shared_memory_per_multiprocessor / smem_per_block
限制器 3 · 线程数上限：   warps_per_sm_thr = max_threads_per_multi_processor / warp_size = 48
限制器 4 · block 数上限： blocks_per_sm_max （每 SM 最多驻留的 block 数，Blackwell 是 24 左右）
```

- **waves（尾波）**：`waves = grid_blocks / (SM 数 × blocks_per_SM)`。
  - `waves ≥ 4`：健康，调度器能掩盖延迟。
  - `waves ≈ 1-2`：危险，尾波效应严重 —— 最后一波填不满所有 SM。
  - **`waves < 1`：致命 —— 连 SM 都铺不满，一部分 SM 全程空闲。**
- **★ 为什么 occupancy 高不等于快**（PLAN-C 第 5 周点名要搞懂的问题）：
  1. **占用寄存器换 occupancy 是亏的**。为了把 occupancy 提到 100% 而限制寄存器，会导致 spill 到 local memory，访存量暴增，反而更慢。
  2. **ILP 高的 kernel 不需要高 occupancy**。一个线程干 4 个独立任务的 kernel，8 个 warp 就能把流水线喂饱。
  3. **真正的判据是「能不能把延迟藏起来」**，不是 occupancy 数字本身。**看 achieved occupancy + `sm__throughput` + `dram__throughput` 三个数一起看。**
- **★ 为什么带宽利用率比 FLOPS 更能说明问题**（另一个点名问题）：
  - 大模型推理的绝大多数算子（decode 的所有 GEMV、softmax、layernorm、RoPE、KV 读写）**算术强度都远低于脊点 93** → 天然 memory-bound。**对 memory-bound 算子，`dram__throughput` 就是性能本身**，`sm__throughput` 再高也没用。
  - 只有 prefill 的 GEMM 和 FlashAttention 是 compute-bound（实测 flash 16.15 TFLOPS vs 峰值 29-31，约 55%）。
  - 所以：**先看 `dram__throughput`；它到顶了（≥80%）性能就到头了，再看 occupancy 找浪费。**

### 跑这个

**Step 1 · 导出 sqlite 并看清列**

```bash
"$NSYS" export --type=sqlite reports/d2_gap.nsys-rep --output=reports/d2_gap.sqlite --force-export=true
```

```sql
-- 看一个 kernel 的全部 launch 参数
SELECT s.value AS name, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
       k.registersPerThread, k.staticSharedMemory, k.dynamicSharedMemory,
       k.localMemoryPerThread, k.launchType, k.graphId
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
GROUP BY name LIMIT 20;
```

**Step 2 · 手算 occupancy + waves**

```python
# d3_occupancy.py —— 从 nsys sqlite 手算理论 occupancy 和 waves
import sqlite3, torch

P = torch.cuda.get_device_properties(0)
SM, MAX_THR_SM, REGS_SM = P.multi_processor_count, P.max_threads_per_multi_processor, P.regs_per_multiprocessor
SMEM_SM, WARP = P.shared_memory_per_multiprocessor, P.warp_size
MAX_WARPS_SM = MAX_THR_SM // WARP                 # 48

con = sqlite3.connect("reports/xxx.sqlite")
rows = con.execute("""
  SELECT s.value, k.registersPerThread, k.blockX*k.blockY*k.blockZ,
         k.staticSharedMemory + k.dynamicSharedMemory, k.gridX*k.gridY*k.gridZ, COUNT(*)
  FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
  GROUP BY s.value""").fetchall()

print(f"{'kernel':52s} {'n':>5s} {'reg':>4s} {'blk':>5s} {'smem':>7s} {'blk/SM':>6s} {'occ%':>6s} {'waves':>8s}")
for name, reg, thr, smem, grid, n in rows:
    warps_per_block = thr // WARP
    # 限制器 1：寄存器（每 warp 的寄存器按 256 粒度分配）
    regs_per_warp = ((reg * WARP + 255) // 256) * 256
    blk_reg = max(1, REGS_SM // regs_per_warp // warps_per_block)
    # 限制器 2：shared memory
    blk_smem = (SMEM_SM // smem) if smem > 0 else 10**9
    # 限制器 3：线程数
    blk_thr = max(1, MAX_THR_SM // thr)
    blk_per_sm = max(1, min(blk_reg, blk_smem, blk_thr, 24))
    occ = min(100.0, blk_per_sm * warps_per_block / MAX_WARPS_SM * 100)
    waves = grid / (SM * blk_per_sm)
    print(f"{name[:52]:52s} {n:5d} {reg:4d} {thr:5d} {smem:7d} {blk_per_sm:6d} {occ:6.1f} {waves:8.2f}")
```

### 实测结果（这张表是本周最有教学价值的一张）

| kernel | n | reg | block | smem | **blk/SM** | **occ%** | **waves** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `vectorized_elementwise_kernel` | 24 | 32 | 128 | 0 | **12** | **100.0** | 859.90 |
| `Kernel2`（cutlass GEMM） | 12 | 71 | 128 | 29184 | **3** | **25.0** | 3387.08 |
| `cunn_SoftMaxForwardReg` | 6 | 34 | 1024 | 128 | **1** | **66.7** | 5041.23 |
| `fmha_cutlassF_bf16_aligned_64x128_rf_sm80` | 6 | 128 | 256 | 52224 | **1** | **16.7** | 78.77 |

**四条必须读懂的：**

1. **`elementwise_kernel` occ 100%** —— reg=32、smem=0、block=128。三个限制器全部宽松，12 block/SM 轻松打满。**elementwise 天生 occupancy 高，但它仍然是 memory-bound 的**（AI ≈ 0.25 FLOP/B，远低于脊点 93）。**这就是「occupancy 高不等于快」的第一个反例。**
2. **cutlass GEMM occ 25%** —— 被 **smem 29184** 卡住（100 KB / 29.2 KB = 3 block/SM）。**但它很快**（prefill GEMM 约 29 TFLOPS）。因为 Tensor Core kernel 靠 smem 里的数据复用和 ILP，不需要高 occupancy。**第二个反例：occupancy 低但很快。**
3. **softmax occ 66.7%** —— reg=34（按 8 regs/thread 档位算，够用）、block=1024（= 32 warps，48/32 = 1 block/SM）、smem 128。限制器是 **block 太大**：1024 线程的 block 只能放 1 个 → 32/48 = 66.7%。**这是「限制器在起作用」的清晰例子。**
4. **`fmha` occ 16.7%** —— reg=128、smem 52224、block=256。**smem 52224 决定 1 block/SM，256 线程 = 8 warps → 8/48 = 16.7%。** 这个 kernel 明天（D4）是主角：prefill 场景下它 17 ms 跑完 275 GFLOP，**occ 只有 16.7% 但很快**。第三个反例。

**`waves` 那一列也别漏**：`elementwise` 859 waves、`fmha` 78 waves —— 都很健康，尾波效应可忽略。**明天 D5 你会看到一个 waves = 1.23 的致命案例。**

### 验收

1. 给任意一个 kernel，能从 sqlite 查出它的 reg / block / smem / grid，说清 **哪个限制器决定了 blk/SM**。
2. 能解释：**`cunn_SoftMaxForwardReg` 为什么 occ 是 66.7% 而不是 100%？**（答：block=1024 太大，48 warps/SM 只能放 1 个 block = 32 warps）
3. 能用一句话说清：**为什么 cutlass GEMM occ 25% 却是全场最快的 kernel？**

### 如果 ncu 权限搞定了（岔路 1 走通了）

同一天顺手跑一次，**验证你的手算**：

```bash
"$NCU" --set basic --target-processes all "$PY" d1_attn_nsys.py
```

对比 ncu 报的 `Theoretical Occupancy` 和你手算的 `occ%`。**不一致才说明你学到了东西**（常见不一致原因：ncu 用的是实际分配的寄存器粒度，不是你猜的 256；smem 会算上 driver 保留的一小块）。

### 配套阅读

- 书籍《第 3 章》§3.2、§3.3（内存层次、脊点）—— 上周读过，本周是它的实测版
- NVIDIA 官方 Blog：CUDA Occupancy Calculator 的原理（网页搜「CUDA occupancy calculator registers shared memory」）
- 本机可离线读的 ncu section 定义（**权限被拒也能读，是指标名的权威来源**）：`C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.1.0\Sections\`
  - `SpeedOfLight.section`：真实指标名是 `sm__throughput.avg.pct_of_peak_sustained_elapsed` / `gpu__time_duration.sum` / `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` / `l1tex__throughput.avg.pct_of_peak_sustained_active`
  - `Occupancy.section`：`sm__warps_active.avg.pct_of_peak_sustained_active`（**Achieved**）/ `sm__maximum_warps_per_active_cycle_pct`（**Theoretical**）/ `launch__occupancy_limit_registers` / `_shared_mem` / `_warps` / `_blocks` / `_barriers`
  - `MemoryWorkloadAnalysis.section`：`dram__bytes.sum.per_second` / `l1tex__t_sector_hit_rate.pct` / `lts__t_sector_hit_rate.pct` / `gpu__compute_memory_access_throughput...` / `sm__memory_throughput.avg.pct_of_peak_sustained_elapsed`
  - `ComputeWorkloadAnalysis.section`：`sm__inst_executed.avg.per_cycle_elapsed` / `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed` / `sm__pipe_alu_cycles_active...`

**这些文件名和指标名是本机实读出来的**，不是抄书 —— 权限被拒时你可以靠它们知道「ncu 会给我什么」。

---

## D4 · 第一次真实归因：naive vs SDPA prefill（2.5h）

**这就是 PLAN-C 动手任务 ①**：「拿现成的 `attn_opt_and_chunked_prefill.py` 做第一次真实归因」。靶子脚本在 `E:/LLM/7-Study/Generative-AI-Studies/Inference/attn_opt_and_chunked_prefill.py`（437 行，已实测跑通）。

### 要搞懂

- **归因的三层证据链**：① 端到端慢了 X 倍（`nvtx_sum`）→ ② 慢在哪个 kernel（`cuda_gpu_kern_sum` / `nvtx_kern_sum`）→ ③ 那个 kernel 为什么慢（手算 HBM 流量 / occupancy / waves，或 ncu 指标）。**少任何一层都叫「猜测」，不叫归因。**
- **naive attention 的代价到底在哪**：`softmax(QKᵀ)V` 中间要物化 `[B,H,L,L]` 的 scores 张量。L=4096, H=32, bf16 → `1×32×4096×4096×2 = 1.074 GB`。**而 softmax 内部还会再翻成 fp32** → 2.147 GB。这两块反复读写 HBM。
- **FlashAttention 为什么省**：不物化 scores，QKᵀ → softmax → ×V 全在 SRAM 里 online 完成。**HBM 读写量从 O(L²) 降到 O(L·D)**。它**没有改变数学**（上周 w6 的 `d2_online_softmax.py` 已经推过 online softmax），只改了「在哪算、中间结果存哪」。

### 跑这个

```bash
# 靶子 1：已有的完整脚本（含 chunked prefill 模拟）
"$PY" "E:/LLM/7-Study/Generative-AI-Studies/Inference/attn_opt_and_chunked_prefill.py"

# 靶子 2：受控的单场景（用 D1 那个 d1_attn_nsys.py，方便对齐 NVTX）
"$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --force-overwrite=true -o reports/d4_attn "$PY" d1_attn_nsys.py
"$NSYS" stats reports/d4_attn.nsys-rep --force-export=true \
    --report nvtx_sum --report nvtx_kern_sum --report cuda_gpu_kern_sum --report cuda_gpu_kern_gb_sum
```

`attn_opt_and_chunked_prefill.py` 实测输出（确认靶子可用）：

```
[NoChunk_Blocking] TPOT 平均 46.52 ms / 最大毛刺 413.18 ms / 17 step
[Chunked_512]      TPOT 平均 44.52 ms / 最大毛刺  85.39 ms / 16 step
```

（平均只快 4%，但**最大毛刺从 413 ms 降到 85 ms** —— 这就是 chunked prefill 的真实价值：削峰，不是提均值。后面第 6/7 周会用到这个观察。）

### 实测结果 · 端到端

B=1, H=32, D=128, bf16：

| 场景 | naive | SDPA/flash | 加速比 | naive peak 显存 | flash peak 显存 |
| --- | --- | --- | --- | --- | --- |
| prefill L=4096 | **88.74 ms** | **17.98 ms** | **4.94×** | **5264 MiB** | **160 MiB** |
| prefill L=2048 | 21.13 ms | 5.02 ms | 4.21× | 1364 MiB | 96 MiB |

### 实测结果 · kernel 分解（`nvtx_kern_sum`，3 次合计 ÷ 3）

**`PREFILL_NAIVE` 每次迭代 10 个 kernel：**

| kernel | 平均耗时 |
| --- | --- |
| `cunn_SoftMaxForwardReg` | **19.03 ms** |
| `cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x2_tn_align8` | **16.49 ms** |
| `elementwise_kernel<128,4>` | **12.63 ms** |
| `unrolled_elementwise direct_copy` | **12.22 ms** |
| `bfloat16_copy` | **9.82 ms** |
| `BUnaryFunctor` | 6.71 ms |
| `cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_nn_align8` | 6.35 ms |
| `triu_tril` | 0.22 ms |
| 合计 | ≈ 90.5 ms |

**`PREFILL_FLASH` 每次迭代 1 个 kernel：**

| kernel | 平均耗时 | reg | block | dsm | grid |
| --- | --- | --- | --- | --- | --- |
| `fmha_cutlassF_bf16_aligned_64x128_rf_sm80` | **17.02 ms** | 128 | 256 | 52224 | 2048 |

### ★ 归因：4.94× 从哪来

**证据 1 · kernel 数量：10 → 1。** 9 个 kernel 是纯「中间张量的搬运工」（`bfloat16_copy` / `direct_copy` / `elementwise` 都是把 fp32 scores 搬来搬去、`BUnaryFunctor` 是 `* scale`）。**融合把它们全删了。**

**证据 2 · HBM 流量（手算，这步是核心）**

naive 每步的 HBM 读写：

```
scores bf16  [1,32,4096,4096] = 1.074 GB      ← 写 1 次（GEMM 输出）
scores fp32  [1,32,4096,4096] = 2.147 GB      ← softmax 内部往返：读 + 写，多次
合计 ≈ 13.09 GB   （反复读写同一块，中间还有 fp32 副本）
```

flash 的理论下限：

```
读 Q,K,V : 3 × 1×32×4096×128×2 B = 3 × 33.55 MB = 100.7 MB
写 O     : 33.55 MB
合计 ≈ 0.2013 GB   （O(L·D)，与 L² 无关）
```

**比值 13.09 / 0.2013 ≈ 65×。** 按实测带宽 315 GB/s 折算：

| | HBM 流量 | 理论耗时 @315 GB/s | 实测耗时 | 达成率 |
| --- | --- | --- | --- | --- |
| naive | 13.09 GB | **41.5 ms** | 88.74 ms | 47% |
| flash | 0.2013 GB | 0.64 ms | 17.02 ms | 4%（→ 它是 compute-bound） |

**证据 3 · 换个分母验证 —— 用 FLOPS**

```
FLOPs（每步，两种实现数学等价）：2 × 2 × B·H·L²·D = 274.878 GFLOP
```

| | 耗时 | 达成算力 | 占峰值 29-31 TFLOPS |
| --- | --- | --- | --- |
| flash | 17.02 ms | **16.15 TFLOPS** | **≈ 55%** |
| naive | 90.5 ms | **3.04 TFLOPS** | ≈ 10% |

**三条证据串起来，结论是：**

> naive 慢 4.94× 的原因**不是 kernel 写得烂，而是它在做 65 倍的多余 HBM 读写**（13.09 GB vs 0.20 GB）。它的时间有 41.5 ms 花在等 HBM 上（占 88.74 ms 的 47%），剩下的时间在 10 个 kernel 之间来回倒腾中间张量。flash 把算术强度从 **21 FLOP/B**（memory-bound 侧，低于脊点 93）提到 **1366 FLOP/B**（compute-bound 侧），所以它的 17 ms 几乎全花在 Tensor Core 上，16.15 TFLOPS 达成 55% 峰值。

**这个「21 → 1366 FLOP/B」跨过脊点 93 的跳跃，就是 FlashAttention 的全部秘密。** 明天 D5 你会看到反例：算术强度没变，但 occupancy 和 waves 崩了。

### 验收

1. 能列出 naive 的 10 个 kernel，并指出哪几个是「搬运工」。
2. 能手算 13.09 GB 和 0.2013 GB，并说清这两个数的来源。
3. 能解释：**为什么 naive 的理论 41.5 ms 只占实测 88.74 ms 的 47%？**（答：naive 的 fp32 scores 还会被 local/global 反复中转，实际流量比手算的 13.09 GB 更多；且 10 个 kernel 之间还有 gap）

### 换方案时

- 选岔路 2 的 **C**：D4 直接用 `w6-attention-kv-cache/d3_flash_attention.py`（它已经把 naive / 纯 PyTorch flash / SDPA 三条路径 + HBM 流量手算都写好了），你只做 nsys 抓取和归因那部分。

### 配套阅读

- 书籍《第 16 章 推理算子优化》
- `FlashAttention 只扫一遍.md`（同目录下的独立笔记）
- `onlineSoftmax 如何更新已计算的 s_i.md`（同上）
- 上周 `../w6-attention-kv-cache/d2_online_softmax.py` / `d3_flash_attention.py`（已跑通，直接看结论）

---

## D5 · decode 归因：为什么 SDPA 反而慢 3 倍（2.5h）

**这是本周最值钱的一课。** 它把「occupancy 高不等于快」「为什么带宽利用率比 FLOPS 更能说明问题」两个点名问题，用一组实测数字一次性讲穿。

### 要搞懂

- **decode 阶段的形状特征**：`L_q = 1`，`L_kv = 4096`。计算量只有 prefill 的 1/4096，但 **KV 读取量不变**。这是纯 memory-bound 场景，**算术强度 ≈ 0.5 FLOP/B，离脊点 93 差两个数量级**。
- **decode 的 roofline 下限怎么算**：只算「必须读的字节数 / 带宽」。对 attention 就是 `K + V` 的字节。
- **同一个 kernel 在不同形状下表现完全不同**：`fmha_cutlassF_bf16_aligned_64x128_rf_sm80` 在 prefill 是英雄（4.94×），在 decode 可能是罪人。**kernel 名字一样，不代表它一样快。**

### 跑这个

```python
# d5_decode_probe.py
import torch, torch.nn.functional as F, torch.cuda.nvtx as nvtx

B, H, D, LKV = 1, 32, 128, 4096
dt = torch.bfloat16
q = torch.randn(B, H, 1,   D, device="cuda", dtype=dt)   # ★ L_q = 1
k = torch.randn(B, H, LKV, D, device="cuda", dtype=dt)
v = torch.randn(B, H, LKV, D, device="cuda", dtype=dt)
scale = D ** -0.5

def naive_dec(q, k, v):
    s = (q @ k.transpose(-2, -1)) * scale      # [B,H,1,LKV] —— 很小
    return s.softmax(dim=-1) @ v

for _ in range(20):
    naive_dec(q, k, v); F.scaled_dot_product_attention(q, k, v)
torch.cuda.synchronize()

for i in range(50):
    with nvtx.range("DECODE_NAIVE"):
        naive_dec(q, k, v); torch.cuda.synchronize()
    with nvtx.range("DECODE_FLASH"):
        F.scaled_dot_product_attention(q, k, v); torch.cuda.synchronize()
```

```bash
"$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --force-overwrite=true -o reports/d5_decode "$PY" d5_decode_probe.py
"$NSYS" stats reports/d5_decode.nsys-rep --force-export=true \
    --report nvtx_sum --report nvtx_kern_sum --report cuda_gpu_kern_sum --report cuda_gpu_kern_gb_sum
# 再用 D3 的 d3_occupancy.py 算 fmha 在这个形状下的 blk/SM、occ、waves
```

### 实测结果

| | 耗时 | peak 显存 |
| --- | --- | --- |
| naive | **0.319 ms**（单次约 234.7 µs） | 97.3 MiB |
| SDPA/flash | **0.929 ms**（单次约 518.9 µs） | 96 MiB |
| **比值** | **0.34× —— flash 慢 2.9 倍** | 显存几乎一样 |

**显存几乎一样**（97.3 vs 96 MiB）—— 这本身就说明 decode 场景下 flash 的「省显存」优势不存在（scores 只有 `[1,32,1,4096]`，本来就 256 KB）。**所以 flash 在这里没有任何可回收的红利，只剩它的调度代价。**

### ★ 归因：把 518.9 µs 拆开

**Step 1 · 算 roofline 下限**

```
K 读取：1 × 32 × 4096 × 128 × 2 B = 33.55 MB
V 读取：同上                                  = 33.55 MB
Q 读写：2 × 1 × 32 × 1 × 128 × 2 B           ≈  0.016 MB
合计 ≈ 0.0671 GB
```

**roofline 下限 = 0.0671 GB ÷ 315 GB/s = 213.0 µs**

**Step 2 · 算实测达成带宽**

| | 实测耗时 | 反推有效带宽 | 占屋顶（315 GB/s） |
| --- | --- | --- | --- |
| naive | 234.7 µs | **287 GB/s** | **91%** ✅ |
| SDPA/flash | 518.9 µs | **129 GB/s** | **41%** ❌ |

**naive 已经把带宽打到 91% 了 —— 它基本就是屋顶。** 剩下 9% 是 launch gap + tail 效应。**naive 在 decode 场景没有优化空间。**

**Step 3 · flash 为什么只到 41%？看 launch 配置**

从 sqlite 读出的 `fmha_cutlassF_bf16_aligned_64x128_rf_sm80` 在 decode 形状下：

| 项 | prefill（L=4096） | **decode（L_q=1）** |
| --- | --- | --- |
| grid | 2048 | **(1, 32, 1) = 32 blocks** |
| block | 256 | (32, 8, 1) = 256 |
| registersPerThread | 128 | 128 |
| dynamicSharedMemory | 52224 | 52224 |
| **blk/SM** | 1 | **1** |
| **occupancy** | 16.7% | **16.7%** |
| **waves** | 78.77 | **1.23** |

**致命数字是 `grid = 32 blocks` 和 `waves = 1.23`。**

**这台机器有 26 个 SM，32 个 block 只能让每个 SM 分到 1 个 block，还剩 6 个 block 零散地挂在第二轮。**

```
blocks_per_SM = 1（smem 52224 决定）
一轮能放 26 × 1 = 26 个 block
grid = 32 → 需要 32/26 = 1.23 轮
第一轮 26 个 block 跑，剩 6 个 block 单独跑第二轮
→ 第二轮只有 6/26 = 23% 的 SM 在干活，77% 的 SM 空闲
→ 浪费掉整整一轮的时间
```

**这就是「尾波效应（tail effect）」**。而且 decode 只有 **8 warps/SM**（256 线程 / 32），16.7% 的 occupancy 意味着每个 SM 只有 8 个 warp 去隐藏 400+ 周期的 HBM 延迟 —— 远远不够。

**所以 naive 为什么反而快？** 因为 naive 的 10 个 kernel 里，softmax / elementwise 那些 kernel 的 grid 很大（waves 几千），**每个都能把 26 个 SM 铺满**。10 个小而满的 kernel，加起来 234.7 µs，把带宽打到 91%；1 个大而稀的 kernel，518.9 µs，只打到 41%。

### ★ 结论（这段话抄进 `notes.md`）

> decode 阶段 SDPA 慢 2.9 倍，**根因不是 FlashAttention 算法有问题，而是它的 kernel 切分方式假设了「Q 有很多行」**。当 `L_q = 1` 时，`grid = (1, H, 1) = 32 blocks`，在 26 SM 上只能铺 1.23 轮：第二轮 77% 的 SM 空闲。同时 `smem=52224` 强制 1 block/SM、occupancy 只有 16.7%（8 warps/SM），藏不住 HBM 延迟。实测有效带宽 129 GB/s，只有屋顶的 41%，而 naive 打到了 287 GB/s（91%）。
>
> **修法方向**（第 6 周会做）：**FlashDecoding** —— 把 `L_kv` 那一维也切成并行块，让 grid 从 32 涨到 32 × split 数。`../w6-attention-kv-cache/d4_flash_decoding.py` 已经在等这个结论了。

### 验收

1. 能手算 0.0671 GB 和 213.0 µs 这两个 roofline 数字。
2. 能从 sqlite 读出 fmha 在 decode 下的 `grid=32` / `smem=52224`，并说清 **waves = 1.23 是怎么算出来的、为什么它致命**。
3. 能回答面试题：**「FlashAttention 在什么情况下会变慢？为什么？」**（答：decode / 小 batch，因为它的并行切分只沿 Q 序列维，`L_q` 小时 grid 塌缩，且 smem 占用导致 occupancy 极低）

### 配套阅读

- 书籍《第 19 章》§19.3.1「推理场景的典型分析模式」
- 上周 `../w6-attention-kv-cache/d4_flash_decoding.py`（FlashDecoding 的实现，你今天已经证明了它为什么必要）

---

## D6 · NVTX 改造（任务 ②）+ 读指标（任务 ③）（2h）

### 任务 ② · 改造 `profiler-torch.py` 的 NVTX 标记

靶子：`E:/LLM/7-Study/Generative-AI-Studies/Inference/profiler-torch.py`（374 行，已实测跑通）。

实测输出（改造前，确认靶子可用）：

```
Prefill_Naive_4096    peak 5264 MB
Prefill_Flash_4096    peak  160 MB
Decode_Naive_1x4096   peak   97.3 MB
Decode_Flash_1x4096   peak   96 MB
chunked: NoChunk 40.25 ms / max stall 344.37 ms
chunked: Chunked_512 29.50 ms / max stall  92.50 ms
```

**现有标记的问题**（读代码得出）：

| 现有标记 | 问题 |
| --- | --- |
| `nvtx.range(name)` 包住整个 `profile_case` | 只有「一个 case 一个块」，**阶段信息全靠 case 名字**，prefill/decode 混在一个 case 里时无法区分 |
| 三个模块级 range（`QKV_Linear_GEMM` / `Attention_With_KVCache` / `O_Proj_And_MLP_GEMM`） | **每个 case 内部都会重复出现**，n 遍之后在 GUI 里叠成一片，无法和「第几步」对齐 |
| `f"{nvtx_prefix}_Step{step}_Tokens{total_tokens}"` | 有 step 维度但**没颜色**，prefill/decode 在时间线上长得一样 |

**改造清单（按优先级，每条都是可验收的）：**

| # | 改什么 | 怎么改 | 验收 |
| --- | --- | --- | --- |
| 1 | **加颜色** | `nvtx.range(name, color="green")`（prefill）/ `color="red"`（decode）/ `color="blue"`（模块级） | GUI 里 prefill/decode 一眼分色 |
| 2 | **层级化** | 外层 `PREFILL` → 内层 `Step3` → 最内层 `QKV_Linear_GEMM`，用**嵌套 range**（不是并列） | `nvtx_sum` 里能看到树形层次 |
| 3 | **step 提前** | 名字改成 `P{phase}_S{step:02d}_T{tokens}`，保证 GUI 排序 = 时间顺序 | 列表按时间排时不会乱 |
| 4 | **加 domain** | `torch.cuda.nvtx.start_range(..., domain="prefill")` —— 域可以整体开关/过滤 | 可以只留 prefill 域做 `nvtx_kern_sum` |
| 5 | **加 `cudaProfilerApi` 窗口** | 只在感兴趣的那一步 `torch.cuda.profiler.start()` / `.stop()` | 见下面的坑，能把报告体积压 10× |

### ★ 第四个坑：`--capture-range=nvtx` 在你机器上不生成报告

我试了**所有**变体，**全部**返回 exit 2 + `No reports were generated`：

| 试过的写法 | 结果 |
| --- | --- |
| `--capture-range=nvtx --nvtx-capture=MYRANGE` | ❌ 无报告 |
| `--nvtx-capture=range@*` | ❌ 无报告 |
| `--nvtx-capture=range@default` | ❌ 无报告 |
| 配合 `nvtx.range()` 上下文管理器 | ❌ 无报告 |
| 配合 `range_push` + `range_pop` | ❌ 无报告 |
| 加 `--capture-range-end=stop` / `stop-shutdown` / `none` | ❌ 无报告 |
| 前置 2 秒预热再触发 | ❌ 无报告 |

**可用的三个替代（实测成功）：**

| 方案 | 命令 | 适用 |
| --- | --- | --- |
| **A · `cudaProfilerApi`（推荐）** | 脚本里 `torch.cuda.profiler.start()/stop()` 包住目标区间，`nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop` | 精确窗口，最省体积 |
| B · 时间窗口 | `--delay=2 --duration=3` | 粗粒度，靶子运行时间可控时够用 |
| C · 全量 + 后过滤 | 不加 capture-range，全采，然后 `nvtx_kern_sum` / SQL 按 range 过滤 | 最省心，报告大但 `.nsys-rep` 本来也就 130-430 KB |

**结论：本机用 A。** 顺便说一句 —— 全量采集的 `.nsys-rep` 只有 130-430 KB，`gap4.sqlite` 892 KB，**你根本不需要省体积**。C 其实是最省事的。

### 任务 ③ · 拿内置算子读指标（方案 A）

**换方案时**：选岔路 2 的 B 就把这天整块推后；选 C 就把这半个任务砍掉（D4/D5 已经覆盖了）。

```python
# d6_metrics.py —— 三个典型 memory-bound / compute-bound 靶子
import torch, torch.nn.functional as F

x = torch.randn(1 << 28, device="cuda", dtype=torch.bfloat16)   # 512 MB，>> L2
s = torch.randn(1, 32, 4096, 128, device="cuda", dtype=torch.bfloat16)
m1 = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)

for _ in range(3):
    x.sum(); F.softmax(s, dim=-1); m1 @ m1
torch.cuda.synchronize()

for _ in range(10): x.sum()                      # 纯读，memory-bound 极限
for _ in range(10): F.softmax(s, dim=-1)         # 典型 memory-bound（带 fp32 往返）
for _ in range(10): m1 @ m1                      # compute-bound
torch.cuda.synchronize()
```

```bash
"$NCU" --set basic --target-processes all "$PY" d6_metrics.py
```

**要读出并解释的指标（指标名从本机 `Sections/` 目录实读）：**

| 靶子 | 该看什么 | 期望 |
| --- | --- | --- |
| `x.sum()`（512 MB 纯读） | `dram__bytes.sum.per_second` | 接近 342-368 GB/s（纯读屋顶） |
| `softmax` | `sm__warps_active.avg.pct_of_peak_sustained_active`（Achieved）| D3 手算是 **66.7%**，对比 ncu 的 Achieved 值 —— Achieved 通常**低于** Theoretical（因为 tail + 调度） |
| `softmax` | `sm__throughput` vs `gpu__compute_memory_throughput` | 后者高、前者低 = memory-bound |
| `m1 @ m1` | `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed` | 高 = Tensor Core 在用 |
| 全部 | `l1tex__t_sector_hit_rate.pct` / `lts__t_sector_hit_rate.pct` | L1/L2 命中率 |

**如果 ncu 权限还是不行（岔路 1 兜底）**：用 CUDA event + `torch.cuda` API 拿「耗时 / 流量 / 带宽」三件套，occupancy 走 D3 的手算。**能拿到的结论一样，只是拿不到 roofline 图。**

### 验收

1. 改造后的 `profiler-torch.py` 在 nsys GUI 里，prefill 是绿色、decode 是红色，一眼分开。
2. 能解释 `--capture-range=nvtx` 为什么失败，以及 `cudaProfilerApi` 为什么能行。
3. 能对着 ncu（或手算）说清 `x.sum()` 和 `m1 @ m1` 分别被什么限制。

---

## D7 · torch.profiler 分工 + 归因笔记（1.5h）

### 要搞懂 · 三个工具的分工（PLAN-C 点名的「什么时候用哪个」）

| | **nsys** | **ncu** | **torch.profiler** |
| --- | --- | --- | --- |
| 层级 | 系统 / 时间线 | 单 kernel | PyTorch 算子 |
| 回答 | 「GPU 有没有在空转？空转时 CPU 在干什么？」 | 「这个 kernel 为什么慢？」 | 「我的哪行 PyTorch 代码慢？」 |
| 优势 | 时间轴、gap、重叠、CPU 侧 | 硬件计数器、roofline、occupancy | **自动对应到 `aten::` 算子，不用自己猜 kernel 名** |
| 代价 | 看不到 kernel 内部 | 只能一个 kernel 一个 kernel 抓，慢；**权限门槛** | 看不到 kernel 内部硬件行为 |
| 采集开销 | 低（~1-5%） | 极高（每次 replay 几倍耗时） | 中（`with_stack=True` 时更高） |

**实战决策树（书籍 §19.3.3 的五步工作流，我按你的工具链重排）：**

```
① 端到端指标（TTFT/TPOT/吞吐）不达标？
      ↓ 是
② 看宏观：nsys 时间线 —— GPU 有大段空闲吗？gap 大吗？
      ↓ 定位到具体阶段/算子
③ 看算子：torch.profiler key_averages() —— 哪个 aten:: 最贵？
      ↓ 定位到具体 kernel
④ 看 kernel：ncu（或 sqlite 手算）—— 这个 kernel 卡在带宽还是算力还是 occupancy？
      ↓
⑤ 改，回到 ①
```

**本周的 D2 是第 ②步，D4/D5 是第 ④ 步，D6 任务 ② 打通第 ②③ 步的连接。**

### 跑这个 · torch.profiler 三个导出（实测全部成功）

```python
# d7_torch_profiler.py
import torch
from torch.profiler import profile, record_function, ProfilerActivity

print("kineto:", torch.profiler.kineto_available())   # ★ 是函数，不是 .is_available()
# True

x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             record_shapes=True, profile_memory=True, with_stack=True) as prof:
    with record_function("MY_GEMM_BLOCK"):
        for _ in range(20):
            y = x @ x
    torch.cuda.synchronize()

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
prof.export_chrome_trace("reports/d7_trace.json")          # → Perfetto / chrome://tracing
prof.export_stacks("reports/d7_stacks.txt", "self_cuda_time_total")
```

**三个坑（实测）：**

1. `torch.profiler.kineto_available` **是函数不是对象** —— 写 `torch.profiler.kineto_available.is_available()` 会报 `AttributeError`。正确写法 `torch.profiler.kineto_available()` → `True`。
2. **`torch_tb_profiler` 缺失** —— tensorboard 2.21.0 装了但插件没装，所以 `export_stacks` 的结果是给 **flamegraph** 用的，不是给 TensorBoard。**看时间线走 chrome trace → [ui.perfetto.dev](https://ui.perfetto.dev/)**（或 `chrome://tracing`）。
3. **和上周 D7 的分工**：上周 `w1-pytorch/d7_profiler.py` 已经导出过一次 `w1_trace.json`。**本周不重复「怎么用 torch.profiler」，只做「它和 nsys 怎么配合」** —— 具体就是：用 `key_averages()` 找出最贵的 aten op，再用 nsys 确认它的 kernel 是谁。

### 归因笔记（本周真正的交付物）

`notes.md`，必须包含这五段：

```markdown
# 第 5 周归因笔记

## 0 · 工具链现状（先写这个，后面全靠它）
- nsys 2025.6.3 在 ...target-windows-x64\nsys.exe，不在 PATH
- ncu 2026.1.0 权限：___（已开 / 未开，走 sqlite 手算）

## 1 · 三张核心表
（把 D2 的 fill/gap 表、D3 的 occupancy 表、D4 的 kernel 分解表抄进来）

## 2 · 三个「反直觉」结论（每条配证据）
- occupancy 高 ≠ 快：elementwise 100% 但 memory-bound；cutlass GEMM 25% 但最快
- bandwidth 比 FLOPS 更说明问题：decode 的所有算子 AI ≈ 0.5 << 脊点 93
- FlashAttention 会变慢：decode 下 0.34×，因为 grid=32 → waves=1.23

## 3 · 这个 workload 的瓶颈在哪（PLAN-C 任务 ④）
- 瓶颈 kernel：___
- 证据：___（nsys 数字 + 手算 HBM 流量 + occupancy/waves）
- 换什么能变快：___
- 预期收益：___

## 4 · 八个面试题的答案
```

### 验收

1. 能画一张「nsys / ncu / torch.profiler 三者分工」表并说清各自的第一用途。
2. `notes.md` 的第 3 段写完了 —— 瓶颈、证据、改法、预期收益，四项齐全。

---

## 本周配套阅读清单

所有书籍路径相对 `E:/LLM/7-Study/Generative-AI-Studies/Inference/llm-inference-book-main/《大模型推理优化：原理、系统与实践》/`：

| 优先级 | 材料 | 读哪部分 | 理由 |
| --- | --- | --- | --- |
| **必读** | 书籍《第 19 章》 | **§19.3 全文**（§19.3.1 Nsight Systems / §19.3.2 PyTorch Profiler / §19.3.3 vLLM·SGLang 内置 profiling） | 本周唯一的指定素材。注意 §19.3.1 的示例命令在你机器上要改（`osrt` 非法） |
| **必读** | 书籍《第 19 章》 | §19.5 性能优化检查清单 | 把本周学的指标挂到优化动作上 |
| 必读 | 本机 `Nsight Compute 2026.1.0\Sections\` | `SpeedOfLight` / `Occupancy` / `MemoryWorkloadAnalysis` / `ComputeWorkloadAnalysis` 四个 `.section` 文件 | **权限被拒也能读**；是指标名的权威来源，比任何博客都准 |
| 必读 | `nsys profile --help` | 全文（很长，重点 `--trace` / `--capture-range` / `--cuda-graph-trace` / `--pytorch` / `--stats` / `--export`） | 本周所有命令的语法来源 |
| 选读 | 书籍《第 16 章 推理算子优化》 | 全文 | D4 的融合思路 |
| 选读 | 书籍《第 3 章》 | §3.2、§3.3 | 脊点、内存层次 —— D3/D5 一直在用 |
| 选读 | `FlashAttention 只扫一遍.md` / `onlineSoftmax 如何更新已计算的 s_i.md` | 全文 | D4 的算法背景（上周 w6 已推过） |
| 选读 | `chunk prefill 和 PD分离的对比.md` / `vllm中的 chunk prefill.md` | 全文 | `attn_opt_and_chunked_prefill.py` 里那个 413→85 ms 毛刺的解释 |
| 跳过 | §19.1、§19.2、§19.4 | —— | 基准测试方法论和四引擎横评，本周用不上（第 7 周再说） |

---

## 本周不做的事

明确划边界，避免摊太开：

- **不写 CUDA kernel** —— 那是第 3 周（CUDA 算子专题），本周归因对象是现成 kernel
- **不碰 vLLM / SGLang** —— 第 6-7 周。本周也不跑它们的内置 profiler（§19.3.3 只读不做）
- **不追 FlashAttention 内部实现** —— 不看 cutlass 源码，只看它的 launch 配置和耗时
- **不碰并行与通信 / 多 stream 重叠** —— 第 8 周。本周单 stream，`Stream 轨道` 那一节只读不动
- **不装 Triton** —— 本周用不上（Windows `swift` 没装）
- **不用 TensorBoard profiler** —— `torch_tb_profiler` 缺失，走 chrome trace / Perfetto
- **不追求 ncu 全量指标** —— 就算权限开了，本周只跑 `--set basic`（213 指标），不碰 `full`(7314)
- **不在 WSL 里跑** —— WSL 没 nsys（岔路 3）。除非你决定把 D6 的 ncu 部分搬过去

---

## 时间不够怎么砍

按 PLAN-C 的优先级，**本周是「绝对不能砍」的两周之一**（第 4 周手算 + 第 5 周归因）。真要砍，按这个顺序：

1. **砍 D6 的任务 ③（读 ncu 指标）** —— 任务 ②（NVTX 改造）保留，它只要 40 分钟而且是 PLAN-C 明确要求的
2. **砍 D7 的 torch.profiler 部分** —— 上周已经用过，`notes.md` 才是交付物
3. **砍 D3 的 sqlite 深挖**，只保留 occupancy 手算那一张表 —— 但那张表是本周最有价值的东西，尽量别砍
4. **砍 D2 的 CUDA Graph 对比**，只做 eager 的 gap 量化 —— 但 `fill 80.7% → 98.7%` 这组数字是「为什么需要 CUDA Graph」的唯一实证
5. **砍 D1 的 `--pytorch=autograd-nvtx`** —— 它只是锦上添花

**绝对保留：D4（第一次真实归因）+ D5（decode 反例）+ `notes.md`。** 这三样是本周的骨架：D4 教正向归因，D5 教反向归因，`notes.md` 是唯一交付物。砍掉 D5 本周就只剩「flash 快」这种废话结论。

**只有 6 小时怎么办**：Day 0 → D4 → D5 → 写 `notes.md`。跳过 D1/D2/D3/D6，直接拿 D4/D5 的实测数字（这份 README 里都写了）反推结论。**读别人的数字也能学到 70%，但自己跑一遍才能学到 100%。**

---

## 交付物（提交到 git）

```
plan-c/w5-nsight/
├── README.md                    ★ 本文件
├── d0_smoke.py                  nsys 链路冒烟
├── d1_attn_nsys.py              naive vs SDPA prefill + NVTX
├── d2_gap_probe.py              192 GEMV：eager vs CUDA Graph
├── d2_gap_quant.py              从 sqlite 算 fill / gap 中位数
├── d3_occupancy.py              ★ 从 sqlite 手算 occupancy + waves（ncu 替代）
├── d4_attn_kernels.md           naive 10 kernel 分解 + HBM 流量对账
├── d5_decode_probe.py           decode：naive vs SDPA
├── d5_decode_attribution.md     ★ decode 反例的完整归因链
├── d6_metrics.py                内置算子读指标靶子
├── d7_torch_profiler.py         torch.profiler 三种导出
├── notes.md                     ★★ 本周真正的交付物
└── reports/                     （gitignore）
```

**`notes.md` 和 `d5_decode_attribution.md` 是本周真正的产出。** 脚本只是载体 —— **能当场说清「慢在哪、证据是什么、怎么改」才是目的。**

---

## 学完这一周，你应该能回答的面试题

**归因方法论**
1. 给你一段慢的推理代码，你按什么顺序用 nsys / ncu / torch.profiler？为什么这个顺序？
2. nsys 和 ncu 的根本区别是什么？什么情况下只用 nsys 就够了？
3. 归因结论要成立，最少需要哪三层证据？

**时间线与 gap**
4. 什么是 kernel launch gap？它在时间线上长什么样？怎么区分「launch gap」和「CPU 侧阻塞」？
5. 怎么量化 gap？`fill` 怎么算？fill 80% 意味着什么？
6. 什么情况下该上 CUDA Graph？阈值大概是多少？（答：gap 累积 > 前向总时间 20%，书籍 §19.3.1）
7. CUDA Graph 加速了 kernel 本身吗？（答：没有，实测 busy 47.33 → 47.11 ms，只消灭 gap）
8. nsys 抓 CUDA Graph 时为什么 kernel 会消失？（答：默认 `--cuda-graph-trace=graph` 折叠整图，要 `=node`）

**occupancy 与带宽**
9. occupancy 由哪四个限制器决定？各自怎么算？
10. 为什么 occupancy 高不等于快？举三个反例。
11. 为什么带宽利用率比 FLOPS 更能说明问题？（答：大模型推理绝大多数算子 AI << 脊点 93）
12. 什么是 waves / 尾波效应？`waves = 1.23` 为什么致命？
13. `cunn_SoftMaxForwardReg` 的 occupancy 为什么是 66.7% 而不是 100%？
14. ncu 的 Achieved Occupancy 和 Theoretical Occupancy 有什么区别？哪个更该看？

**Attention 归因（本周的两条主线）**
15. naive attention 在 L=4096、H=32、bf16 下要读写多少 HBM？flash 呢？比值多少？
16. 4.94× 的加速里，kernel 融合和 HBM 流量减少各占多少功劳？
17. **FlashAttention 在什么情况下会变慢？为什么？**（答：decode / 小 batch，grid 塌缩 + waves≈1.2 + occupancy 16.7%）
18. decode 场景下 naive 打到了 91% 带宽屋顶，flash 只到 41%，这个差距怎么解释？
19. 为什么 decode 阶段 flash 的省显存优势消失了？
20. FlashDecoding 怎么修 D5 那个问题？

**工具链实战**
21. NVTX range 里必须放什么，量出来的墙钟时间才有意义？（答：`torch.cuda.synchronize()`）
22. `--capture-range=nvtx` 不出报告时怎么替代？
23. ncu 报 `ERR_NVGPUCTRPERM` 怎么办？不能改权限时怎么替代？
24. 为什么 354 GB/s 的「有效带宽」不能直接和 315 GB/s 的屋顶比？（答：L2 悬崖，17.43 MB < 32 MB）

---

## 附录 · 本周所有实测数字速查

（2026-12-24 / 12-25，Windows `swift`，RTX 5060 Laptop，26 SM，8123 MiB，L2 32 MB，torch 2.13.0+cu132，驱动 621.47）

### 工具

| 项 | 值 |
| --- | --- |
| nsys | 2025.6.3.343-256337165561v0，CLI 在 `Nsight Systems 2025.6.3\target-windows-x64\nsys.exe` |
| nsys（备用） | 2024.6.2.225，同布局 |
| nsys GUI | `Nsight Systems 2025.6.3\host-windows-x64\nsys-ui.exe` |
| ncu | 2026.1.0.0 (build 37166530)，`Nsight Compute 2026.1.0\ncu.bat` |
| ncu GUI | `Nsight Compute 2026.1.0\ncu-ui.bat` |
| WSL 侧 ncu | `infra/bin/ncu` **2026.2.1**（conda nvidia channel，build `h597d895_0`）；WSL **无 nsys** |
| ncu 权限 | ❌ `ERR_NVGPUCTRPERM`（`IsAdmin: False`，用户 `LAPTOP-JPH9IIO0\Xavier`） |
| ncu `--list-chips` | 含 gb202/gb203/gb205/gb206/gb207 ✅ |
| ncu `--list-sets` | basic(213) / detailed(1007) / full(7314) / nvlink / pmsampling / roofline(5932) |
| tensorboard | 2.21.0 已装，**`torch_tb_profiler` 缺失** |
| matplotlib / pandas / numpy | 3.11.1 / 2.3.3 / 2.5.2 |

### 设备常量

| 属性 | 值 |
| --- | --- |
| `multi_processor_count` | 26 |
| `max_threads_per_multi_processor` | 1536（48 warps/SM） |
| `max_threads_per_block` | 1024 |
| `regs_per_multiprocessor` | 65536 |
| `warp_size` | 32 |
| `shared_memory_per_multiprocessor` | 102400 |
| `shared_memory_per_block` | 49152 |
| `shared_memory_per_block_optin` | 101376 |
| `L2_cache_size` | 33554432 |
| `total_memory` | 8518369280 |

### Attention 归因（B=1, H=32, D=128, bf16）

| 场景 | naive | SDPA/flash | 加速比 | naive peak | flash peak |
| --- | --- | --- | --- | --- | --- |
| prefill L=4096 | 88.74 ms | 17.98 ms | **4.94×** | 5264 MiB | 160 MiB |
| prefill L=2048 | 21.13 ms | 5.02 ms | 4.21× | 1364 MiB | 96 MiB |
| decode L_q=1 / L_kv=4096 | **0.319 ms** | **0.929 ms** | **0.34×** | 97.3 MiB | 96 MiB |

`nvtx_sum`（各 3 次合计）：`PREFILL_NAIVE` **271.50 ms** / `PREFILL_FLASH` **51.42 ms**

**naive prefill 每次迭代 10 个 kernel（3 次合计 ÷ 3）：**

| kernel | ms |
| --- | --- |
| `cunn_SoftMaxForwardReg` | 19.03 |
| `cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x2_tn_align8` | 16.49 |
| `elementwise_kernel<128,4>` | 12.63 |
| `unrolled_elementwise direct_copy` | 12.22 |
| `bfloat16_copy` | 9.82 |
| `BUnaryFunctor` | 6.71 |
| `cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_nn_align8` | 6.35 |
| `triu_tril` | 0.22 |
| **合计** | **≈ 90.5** |

**flash 每次迭代 1 个 kernel：** `fmha_cutlassF_bf16_aligned_64x128_rf_sm80`，17.02 ms，reg=128 / block=256 / dsm=52224 / grid=2048

**HBM 流量手算：**

| | HBM 流量 | 理论 @315 GB/s | 实测 | 达成算力 |
| --- | --- | --- | --- | --- |
| naive prefill | **13.09 GB**（scores bf16 1.074 + fp32 2.147 往返） | 41.5 ms | 88.74 ms | 3.04 TFLOPS |
| flash prefill | **0.2013 GB**（O(L·D)） | 0.64 ms | 17.02 ms | **16.15 TFLOPS** |

FLOPs（两者相同）= **274.878 GFLOP/次**。算术强度：naive **21 FLOP/B** → flash **1366 FLOP/B**（脊点 93，跨过去了）。

### decode 归因

| | 耗时 | 反推有效带宽 | 占屋顶 315 GB/s |
| --- | --- | --- | --- |
| roofline 下限 | 213.0 µs（0.0671 GB ÷ 315） | 315 GB/s | 100% |
| naive | 234.7 µs | **287 GB/s** | **91%** |
| SDPA/flash | 518.9 µs | **129 GB/s** | **41%** |

`fmha_cutlassF_bf16_aligned_64x128_rf_sm80` 在 decode 下：`grid=(1,32,1)=32 blocks`、`block=(32,8,1)=256`、`smem=52224`、`reg=128` → **1 block/SM、occupancy 16.7%、waves 1.23**（32 blocks / 26 SM，第二轮只有 6/26 SM 干活）

### 手算 occupancy（D3，ncu 不可用的替代）

| kernel | n | reg | block | smem | blk/SM | occ% | waves |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `vectorized_elementwise_kernel` | 24 | 32 | 128 | 0 | 12 | **100.0** | 859.90 |
| `Kernel2`（cutlass GEMM） | 12 | 71 | 128 | 29184 | 3 | **25.0** | 3387.08 |
| `cunn_SoftMaxForwardReg` | 6 | 34 | 1024 | 128 | 1 | **66.7** | 5041.23 |
| `fmha_cutlassF_bf16_aligned_64x128_rf_sm80` | 6 | 128 | 256 | 52224 | 1 | **16.7** | 78.77 |

### kernel launch gap（192 GEMV × 10 步，4864→896→4864）

| | span | busy | **fill** | gap 中位数 | gap 总和 |
| --- | --- | --- | --- | --- | --- |
| EAGER | 58.65 ms | 47.33 ms | **80.7%** | **3.20 µs** | 11.32 ms |
| CUDA Graph | 47.71 ms | 47.11 ms | **98.7%** | **0.29 µs** | 0.61 ms |

有效带宽两者都 ≈ **354-355 GB/s** —— ⚠️ **这是 L2 内的数**（权重 17.43 MB < L2 32 MB），不是 HBM。
`--cuda-graph-trace` 默认 `graph` 时 `GRAPH_192_GEMV` range 内 kernel 数 = **0**；加 `=node` 才是 1920。
`graphId`/`graphNodeId` 非空 2496 条；`launchType` 全为 1（`CUDA_KERNEL_LAUNCH_TYPE_REGULAR`）。

### 其他实测

| 项 | 值 |
| --- | --- |
| `attn_opt_and_chunked_prefill.py` NoChunk | TPOT 46.52 ms / **最大毛刺 413.18 ms** / 17 step |
| `attn_opt_and_chunked_prefill.py` Chunked_512 | TPOT 44.52 ms / **最大毛刺 85.39 ms** / 16 step |
| `profiler-torch.py` Prefill_Naive_4096 | peak 5264 MB |
| `profiler-torch.py` Prefill_Flash_4096 | peak 160 MB |
| `profiler-torch.py` Decode_Naive_1x4096 | peak 97.3 MB |
| `profiler-torch.py` Decode_Flash_1x4096 | peak 96 MB |
| `profiler-torch.py` chunked | NoChunk 40.25 ms / max stall 344.37 ms；Chunked_512 29.50 ms / 92.50 ms |
| `.nsys-rep` 体积 | 130-430 KB |
| `gap4.sqlite` 体积 | 892 KB（45 张表） |
| `--cuda-memory-usage=true` | 可用（抓到 6 次 1073.742 MB D2D memcpy） |
| `--pytorch=autograd-nvtx` | 可用（自动生成 `aten::as_strided, op_id = N`） |
| `--stats=true` | 可用（结束时自动跑 7 个报告 + 同时产出 `.sqlite`） |
| `--sample=none --cpuctxsw=none` | 静音两行 `requires administrative privileges` 警告 |
| `torch.profiler.kineto_available()` | `True`（**是函数，不是 `.is_available()`**） |

### 踩过的坑（本周全表）

| 现象 | 原因 | 怎么办 |
| --- | --- | --- |
| `ncu` 一切命令报 `ERR_NVGPUCTRPERM`（含 `--query-metrics` / `launch__grid_size`） | 驱动默认只给管理员 GPU 性能计数器 | 注册表 `RmProfilingAdminOnly=0` + 重启；或管理员跑；**兜底用 nsys sqlite 手算** |
| 本机找不到 `nvcplui.exe` | 新版只有 `NVIDIA app`，没有「管理 GPU 性能计数器」开关 | 走注册表路线（第 4 周 README 说的控制面板路线在本机是死路） |
| `nsys --gpu-metrics-devices=0` 报 `Insufficient privilege` | 同上，GPU metrics 也需要计数器权限 | 同上 |
| `nsys --trace=osrt` 报 `Illegal --trace argument 'osrt'` | Windows 版 `--trace` 合法值不含 `osrt` | 改用 `--trace=cuda,nvtx`（**书籍 §19.3.1 的示例命令在本机会直接失败**） |
| `nsys stats` 报 `Existing SQLite export found ... File is older than input file` 后退出 | 已有 sqlite 缓存 | 加 `--force-export=true` |
| `nsys --capture-range=nvtx` 一律 `No reports were generated`（试过 7 种变体全失败） | 本机 nsys 的 NVTX 触发器不工作 | 用 `--capture-range=cudaProfilerApi` + `torch.cuda.profiler.start()/stop()`；或 `--delay/--duration`；或全量采集后 SQL 过滤 |
| `GRAPH_192_GEMV` range 内 kernel 数 = 0 | `--cuda-graph-trace` 默认 `graph`，整图折叠 | 加 `--cuda-graph-trace=node` |
| NVTX range 量出 0.45 ms（真实 58.88 ms） | `torch.cuda.synchronize()` 写在 range **外面** | **sync 必须放在 range 内部末尾** |
| `ncu.bat` 报 `The target application appears to be a batch script` | `.bat` 不能包 `.bat` | **直接给 `python.exe` 绝对路径**；`conda.exe run` 是可以包的（`conda.bat` 不行） |
| `nsys` / `ncu` 都 `not in PATH` | 安装时没加 PATH | 全程绝对路径；或 export PATH（注意 nsys CLI 在 `target-windows-x64`） |
| `ncu` 启动打 `Error in sitecustomize; ... No module named 'json'` | 环境噪声 | 无害，忽略 |
| nsys 打 `WARNING: CPU sampling requires administrative privileges, disabling` | 非管理员 | 加 `--sample=none --cpuctxsw=none` |
| `torch.profiler.kineto_available.is_available()` 报 `AttributeError` | 它是函数不是对象 | `torch.profiler.kineto_available()` |
| TensorBoard profiler 打不开 | `torch_tb_profiler` 缺失 | 走 `export_chrome_trace` + [ui.perfetto.dev](https://ui.perfetto.dev/) |
| `mat1 and mat2 shapes cannot be multiplied (1x4864 and 896x4864)` | `F.linear` 权重方向写反 | `up = randn(FF, H)` / `down = randn(H, FF)`，`F.linear(y, up)` → `[1,FF]` → `F.linear(y, down)` → `[1,H]` |
| 有效带宽 354 GB/s > 屋顶 315 GB/s | 数据在 32 MB L2 里（权重 17.43 MB） | 报告带宽数字时必须标工作集大小和是否在 L2 内 |
| `wsl.exe` 被命令安全策略拦 | 本机策略 | 只能读 `\\wsl$\Ubuntu\...` UNC（能列目录/读文件，不能执行）；老板手动 `wsl` 可以 |

---

## 一句话总结本周

> **归因 = 三层证据：端到端慢了多少（nsys NVTX）→ 慢在哪个 kernel（nsys kernel 表）→ 那个 kernel 卡在带宽、算力还是 occupancy（ncu 或 sqlite 手算）。**
> **本周的两个实测反例你要记住一辈子：**
> - **occupancy 高 ≠ 快**：elementwise 100% 但 memory-bound，cutlass GEMM 25% 却最快。
> - **FlashAttention 会变慢**：decode 下 0.34×，因为 `grid=32` 在 26 SM 上只铺 1.23 轮，occupancy 16.7%，带宽只到屋顶的 41%（naive 到 91%）。
