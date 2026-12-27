# 第 3 周 · CUDA 算子专题 · 详细自学清单

> 上游文档：`../PLAN-C-底座与算子学习路线.md`（「第 3 周 · CUDA 算子专题」一节）
> 上周：`../w2-cpp/README.md`
> 节奏：核心路径约 12.5 小时，Day 0 + 7 天。工作日 1h/天，周末 4–5h/天。
> 本周目标：把「写 kernel → 验正确 → 测 → 改快 → 再测」这个循环**亲手跑三遍**（reduce / softmax / GEMM）。每一版都要有正确性检查、前后对比数字，和一句「瓶颈从哪换到了哪」。
> 标注说明：带「实测」的数字、报错原文、预期输出，是 2026-12-24 到 25 在你本机 WSL 的 `infra` 环境里跑出来的；附录 A 的参考实现我全部编译、运行、和库实现对拍过。带「**未验证**」的只有两类：ncu 的输出（权限没开，见「先看清」第 1 条）、需要装包的选做。
> 编号提醒：上游文档的标题把这周叫「第 3 周」，正文里的交叉引用却还混着旧编号（这周被叫「第 2.5 周」、下周手算被叫「第 3 周」、归因周被叫「第 4 周」）。本文一律按**标题编号**：本周 = 第 3 周，手算 = 第 4 周，归因 = 第 5 周。

---

## 环境基线（WSL 侧实测，2026-12-24）

| 项 | 实际情况 |
| --- | --- |
| 系统 | WSL2 Ubuntu 26.04.1 LTS，`wsl -l -v` 显示 Running |
| nvcc | `infra` 里的 **13.3.73**（`~/miniconda3/envs/infra/bin/nvcc`） |
| ncu | `infra` 里**有**，Nsight Compute **2026.2.1** —— 但当前报 `ERR_NVGPUCTRPERM`，见下 |
| cuBLAS | `infra/lib/libcublas.so.13`，`nvcc -lcublas` 直接能链 |
| CUDA 小工具 | `cuobjdump`、`nvdisasm`、`ptxas`、`compute-sanitizer` 都在 `infra/bin` |
| g++ | 系统 15.2.0 |
| torch | 2.16.0+cu132，`allow_tf32=False`（所以 `torch.matmul` 是真 FP32） |
| ninja | **没装** → 选做的 PyTorch 扩展要先 `pip install ninja` |
| GPU | RTX 5060 Laptop GPU，芯片 **GB206**，**26 个 SM**；每 SM 1536 线程 / 65536 寄存器 / 100 KB SMEM（每 block 默认 48 KB）；**L2 32 MB** |
| 频率 | 空闲时 SM **180–210 MHz**、显存 405–810 MHz；负载下 SM 在 **1550–2805 MHz** 之间漂，显存 12001 MHz；`clocks.max.sm` = 3090 MHz；功耗墙 **75 W** |
| 理论上限 | HBM ≈ **384 GB/s**（128-bit × 24 Gbps，即 `clocks.mem` 12001 MHz × 2）；FP32 ≈ 26 SM × 128 lane × 2 × 主频 ≈ **18.5 TFLOPS @ 2.8 GHz**（低频档 1.55 GHz 时只有 ≈ 10） |
| 实测天花板 | 流式读 **343–349 GB/s**（约 90% 峰值）；cuBLAS FP32 GEMM **7.8–8.5 TFLOPS**（高频档），低频档 5.4 |

Windows 侧留作对照：nvcc 13.2.51 + MSVC 14.51（走 `vcvars64.bat`，实测可编可跑，见附录 C），Nsight Compute 2026.1.0。同一份代码在 Windows 下跑出来比 WSL **慢 10–15%**（实测 1024³：v2 5.37 vs 6.05 TFLOPS，cuBLAS 6.82 vs 7.83）—— 所以**所有对比固定在 WSL 做**，别混着来。

---

## 先看清五件事

### 1. ncu 现在用不了 —— 这是 Day 0 的第一件事

WSL 和 Windows 两侧实测是同一个错：

```
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.
```

连只列指标名的 `ncu --query-metrics` 都一样。原因是 Windows 驱动默认只允许管理员读 GPU 性能计数器，WSL 用的是同一份驱动。

[官方页面](https://developer.nvidia.com/ERR_NVGPUCTRPERM) 给了两条路，**都需要你本人以管理员身份操作**：

- **方式 A（一次开好，推荐）**：NVIDIA App（`C:\Program Files\NVIDIA Corporation\NVIDIA app\CEF\NVIDIA App.exe`）→ System → Advanced → Developer → **Manage GPU Performance Counters**，改成允许所有用户。官方说明：NVIDIA App 11.0.6 及以后在这里，NVIDIA Control Panel 从 R610 驱动起已弃用（你是 621.47）。菜单文字以官方页面为准。
- **方式 B（临时）**：以管理员身份打开一个终端，在里面 `wsl` 进来再跑 `ncu`。官方只写了「从管理员命令提示符运行」，**WSL 这条路我没法验证**。

开完用这一行确认（不再出现 `ERR_NVGPUCTRPERM` 即可）：

```bash
ncu --query-metrics | head -3
```

**开不了也别停**。本周每个 ncu 观察点旁边都写了「替代观测」，用 CUDA event 计时 + `cuobjdump` + occupancy API 一样能把三遍循环走完。但第 5 周（归因）之前必须把它解决。

### 2. 同一个 kernel，两次能差 40% —— 怎么测才不会被自己骗

实测现象：1024³ 的 GEMM 相隔约 20 分钟跑几轮，cuBLAS 从 7.8 掉到 5.4 TFLOPS，v0 从 2.0 涨到 3.4 ms；同时段 `nvidia-smi` 报的 SM 频率从 ~2800 MHz 掉到 ~1550 MHz。`torch.softmax` 也从 0.43 ms 掉到 0.59 ms。

查过的事：电源接着（99%）、温度 50–60 ℃、`nvidia-smi` 的 throttle 标志全是否、Windows 电源计划是「平衡」。**原因我没查清** —— 确定的只有现象本身：负载下 SM 频率在两个档位之间切，越小的 kernel 越受害。可以试的一件事（**未验证**）：测量前把 Windows 电源模式切到「最佳性能」，看数字是否更稳。

所以本周定三条铁律：

1. **只比同一次运行里的数字**。所有版本放在同一个程序里连续测（给的脚手架就是这么写的）；跨运行的绝对值不拿来做结论
2. **报比值，不报绝对值**。「v2 比 v1 快 4.2 倍」是稳的，「v2 是 6.2 TFLOPS」换一轮可能变成 4.1
3. **数字旁边记频率**。另开一个 WSL 终端跑下面这行，把当时的 SM 频率写进笔记：

   ```bash
   watch -n1 nvidia-smi --query-gpu=clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu --format=csv
   ```

`bench.h` 的 warmup 设成「至少 300 ms」是为了把频率从空闲的 180 MHz 拉上来 —— 实测从开始负载到爬上高频档要半秒到一秒。

**一个有用的副产品**：对频率不敏感的 kernel，就是真正被带宽卡死的 kernel。reduce v3 在两个频率档都是 343 GB/s（显存时钟一直稳在 12001 MHz），而 v1、v2 跟着频率漂，最多 20% —— 这本身就是一条瓶颈证据。

### 3. L2 有 32 MB：小数据上的「带宽」是假的

实测 reduce v3：512 MB 数据 **343 GB/s**；16 MB 数据 **525–680 GB/s** —— 后者超过了 HBM 的物理峰值 384 GB/s，因为 16 MB 整块驻留在 L2 里，根本没去 HBM。`torch.sum` 也一样（16 MB 时 420–650 GB/s）。

所以：**测带宽一律用远超 32 MB 的数据量**；小数据上的加速比只说明「L2 命中率变了」。GEMM 同理：1024³ 的三个矩阵一共 12 MB，全在 L2 里；4096³ 才是真的在跟 HBM 打交道。

### 4. 代码放哪：沿用你第 2 周的实际做法

第 2 周 README 建议把代码放 WSL 原生的 `~/ai-infra/plan-c/`，但你实际的产物（`hello`、`app`、`*.o`）都是 ELF，而且在 Windows 仓库的 `plan-c/w2-cpp/` 里 —— 说明你是在 WSL 里直接编 `/mnt/e` 下的文件。这样 README 和代码只有一份、不用同步，**本周继续这么做**：

```bash
mkdir -p /mnt/e/LLM/7-Study/Generative-AI-Studies/Inference/ai-infra/plan-c/w3-cuda && cd $_
```

`/mnt/e` 是大小写不敏感的挂载，文件名别只靠大小写区分；本周文件都很小，编译慢的问题可以忽略。

**开工口诀**：打开 WSL 终端 → `conda activate infra` → `cd` 到上面这个目录（没激活时 `nvcc`、`ncu` 都是 command not found）。编译模板：

```bash
nvcc -arch=sm_120 -O3 -o bench_reduce reduce.cu           # 不带 -arch 产物是 sm_75，测出来的数字全错（第 2 周讲过）
nvcc -arch=sm_120 -O3 -lcublas -o bench_gemm gemm.cu      # 用到 cuBLAS 才要 -lcublas
cuobjdump --list-elf bench_reduce                           # 确认是 sm_120.cubin
```

### 5. 先说结论：这周三个算子会跑出什么

上游计划的语气默认「手写的比库慢不少」。实测不是这样，提前知道免得怀疑自己：

| 算子（FP32） | 手写最佳版 | 库实现 | 差距 |
| --- | --- | --- | --- |
| reduce，512 MB | v3：1.56 ms，343 GB/s | `torch.sum`：1.54–1.60 ms，336–349 GB/s | **2–5%** |
| softmax，4096×4096 | v1：0.41–0.43 ms | `torch.softmax`：0.43 ms（高频档） | **持平** |
| GEMM，1024³ | v3：0.33 ms，6.5 TFLOPS | cuBLAS：0.27 ms，7.8 TFLOPS | 83% |
| GEMM，4096³ | v3：25 ms，5.4 TFLOPS | cuBLAS：16–17 ms，8.3 TFLOPS | 65% |

memory-bound 的算子（reduce、softmax）天花板就是带宽，写对了就能摸到；真正拉开差距的是 GEMM。这周的收获不在「打库」，在**每一级台阶为什么快**。

---

## 每天的时间分配

| 天 | 时长 | 内容 | 类型 |
| --- | --- | --- | --- |
| Day 0 | 1h | ncu 权限、目录、`bench.h` 计时脚手架、测天花板 | 跑 |
| D1 | 2h | 线程层级、显存层级延迟、访存合并 | 读 + 跑 |
| D2 | 2h | **Reduce 五版 + 两个对照实验**（第一遍完整循环） | 写 + 测 |
| D3 | 1.5h | **Softmax 两版** | 写 + 测 |
| D4 | 2h | GEMM v0 → v1（周末） | 写 + 测 |
| D5 | 2.5h | GEMM v2 → v3 + cuBLAS 对照（周末，v3 另加约 0.5h） | 写 + 测 |
| D6 | 1h | Roofline 预习（必做）+ 选做：包成 PyTorch 算子 | 算 + 读 |
| D7 | 1h | 回顾、笔记、面试题自测 | 写笔记 |

这是 9 周里最重的一周。砍法见文末「时间不够怎么砍」。

**参考代码怎么用**：附录 A 是我跑通的完整实现。每天的正文只给设计规格、提示和关键片段 —— 先照规格自己写，卡住 20–30 分钟再去附录对答案。直接抄一遍也能跑出数字，但「为什么快」就只剩背诵了。

---

## Day 0 · 权限 + 脚手架 + 天花板（1h）

### 1. 开 ncu 权限（10 分钟）

见「先看清」第 1 条。开不开得通都往下走，把结果记在 `notes.md` 第一行。

### 2. 建目录、放 `.gitignore`

按「先看清」第 4 条建目录。`.gitignore` 照抄第 2 周那份（默认全忽略，只跟踪白名单）：

```
*
!*/
!*.cu
!*.h
!*.py
!*.md
!.gitignore
```

### 3. 计时脚手架 `bench.h`（20 分钟）

后面每个程序都 `#include "bench.h"`。先自己敲一遍，敲的时候想清楚每一步在防什么：

```cuda
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x);                                       \
    if (e_ != cudaSuccess) {                                                           \
        printf("CUDA error: %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_));      \
        exit(1); } } while (0)

// warmup：至少 10 次、至少 warmup_ms 毫秒（把笔记本 GPU 的频率拉起来），最多 20000 次
// 计时：iters 次 CUDA event 计时，取中位数
template <typename Launch>
float bench_ms(Launch launch, int iters = 50, float warmup_ms = 300.f) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0;; ++i) {
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        float ms = std::chrono::duration<float, std::milli>(
                       std::chrono::steady_clock::now() - t0).count();
        if ((i >= 9 && ms >= warmup_ms) || i >= 19999) break;
    }
    cudaEvent_t beg, end;
    CUDA_CHECK(cudaEventCreate(&beg));
    CUDA_CHECK(cudaEventCreate(&end));
    std::vector<float> ts(iters);
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaEventRecord(beg));
        launch();
        CUDA_CHECK(cudaEventRecord(end));
        CUDA_CHECK(cudaEventSynchronize(end));
        CUDA_CHECK(cudaEventElapsedTime(&ts[i], beg, end));
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventDestroy(beg));
    CUDA_CHECK(cudaEventDestroy(end));
    std::sort(ts.begin(), ts.end());
    return ts[iters / 2];
}
```

五个要点：

- **用 CUDA event 而不是 `time.time()`**：承接第 1 周 D5。`cudaEventRecord(beg)` 和 `cudaEventRecord(end)` 是 GPU 流里的两个时间戳，`cudaEventSynchronize(end)` 等后者真正执行完再读差值
- **warmup 至少 10 次且至少 300 ms**：一是一次性的初始化要丢掉，二是把笔记本的频率拉上来（「先看清」第 2 条）。上限 20000 次是给几微秒的小 kernel 兜底的
- **50 次取中位数**：偶发抖动不会污染结果
- **每次 launch 后查错**：CUDA 的 launch 错误是延迟报的，不查就会在很远的地方崩（第 2 周 D5 讲过）
- **一个坑**：event 量的是「beg 事件执行到 end 事件执行」。kernel 只有几微秒时，launch 开销占大头 —— 所以每个算子的数据量都要够大，别用 1024 个元素测带宽

### 4. `hierarchy.cu`：线程编号长什么样（15 分钟）

代码在附录 A。它做两件事：用 `<<<2, 40>>>` 启动，打印几个关键线程的编号；再用两个运行时 API 拿不依赖 ncu 的硬信息。

实测输出（printf 的行序不固定，取决于 warp 调度）：

```
gridDim=(2,1,1) blockDim=(40,1,1)
global= 0  block=0  thread= 0  ->  warp_in_block=0  lane= 0  warpSize=32
global=31  block=0  thread=31  ->  warp_in_block=0  lane=31  warpSize=32
global=32  block=0  thread=32  ->  warp_in_block=1  lane= 0  warpSize=32
global=39  block=0  thread=39  ->  warp_in_block=1  lane= 7  warpSize=32
global=40  block=1  thread= 0  ->  warp_in_block=0  lane= 0  warpSize=32
global=71  block=1  thread=31  ->  warp_in_block=0  lane=31  warpSize=32
demo: regs/thread=8  static smem=0 B  maxThreadsPerBlock=1024  -> 6 blocks(256 thr)/SM  = 100% occupancy
```

读三样东西：

- `blockIdx.x * blockDim.x + threadIdx.x` 是全局编号；`threadIdx.x & 31` 是 warp 内的 lane 号，`threadIdx.x >> 5` 是 block 内第几个 warp
- block 开了 40 个线程：warp 1 只有 8 个 lane 活着（thread 32–39），另外 24 个空转 —— **block size 要取 32 的倍数**，否则最后一个 warp 白占调度位
- `cudaFuncGetAttributes` 给寄存器和 shared 用量，`cudaOccupancyMaxActiveBlocksPerMultiprocessor` 给「每个 SM 能同时放几个 block」。256 线程 × 6 = 1536，正好是每 SM 的线程上限。ncu 开不了的时候，这两个 API 加 `cuobjdump -res-usage` 就是你的 occupancy 工具

### 5. 测天花板（15 分钟）

`ref_torch.py`（附录 A）用同一套计时方法量三个库实现。这些数字是本周的北极星，抄进 `notes.md`（开头会有一行 Triton 的 `UserWarning`，无害，第 2 周见过）：

```bash
python3 ref_torch.py
```

我跑了两轮，正好各落在一个频率档上 —— 这张表本身就是「先看清」第 2 条的证据：

| 库调用 | 高频档（SM ~2800 MHz） | 低频档（SM ~1550 MHz） |
| --- | --- | --- |
| `torch.sum`，16 MB | 0.026 ms，653 GB/s | 0.040 ms，422 GB/s |
| `torch.sum`，512 MB | 1.54 ms，349 GB/s | 1.60 ms，336 GB/s |
| `torch.softmax`，1024×1024 | 0.018 ms，462 GB/s | 0.019 ms，432 GB/s |
| `torch.softmax`，4096×4096 | 0.430 ms，312 GB/s | 0.585 ms，229 GB/s |
| `torch.matmul`，1024³ | 0.273 ms，7.88 TFLOPS | 0.415 ms，5.18 TFLOPS |
| `torch.matmul`，2048³ | 2.02 ms，8.52 TFLOPS | 2.77 ms，6.20 TFLOPS |
| `torch.matmul`，4096³ | 16.6 ms，8.27 TFLOPS | 19.2 ms，7.16 TFLOPS |

自己核一下量级：HBM 峰值 384 GB/s，`torch.sum` 吃到了 88–91%；FP32 峰值约 18.5 TFLOPS（2.8 GHz），`torch.matmul` 只用到 45% —— FP32 的 GEMM 连库都吃不满峰值，这是你 GEMM 那两天的参照系。

### 验收

- `ncu --query-metrics` 要么能列出指标，要么你把 `ERR_NVGPUCTRPERM` 原文记进了笔记
- 能解释 `bench_ms` 里 warmup、中位数、event 各自在防什么
- `hierarchy.cu` 跑出上面 7 行；能说出 block size 为什么取 32 的倍数
- `notes.md` 里有 7 行库实现的数字和当时的 SM 频率

---

## D1 · 线程层级、显存层级、访存合并（2h）

**为什么先做实验再写算子**：reduce 的 v0→v3 为什么一级比一级快，答案全在这两个实验里。今天只跑程序、记数字、写解释，不写 kernel。

### 要搞懂

- 线程层级：thread → warp（32 个线程，SM 的最小调度单位）→ block（能共用 shared memory、能 `__syncthreads`）→ grid
- 显存层级：寄存器 → shared memory → L1/L2 → HBM。**延迟差一个数量级**，这是所有优化的出发点
- 访存合并（coalescing）：内存系统按 **32 B 的 sector** 搬运。一个 warp 的 32 个线程读连续的 4 B，正好 128 B = 4 个 sector，每个字节都用上；读得分散，搬来的 sector 里大部分字节是浪费的
- `float4` 向量化：一条指令读 16 B。它省的是**指令数**，不是字节数

### 跑这个 1：内存层级延迟（`latency.cu`，附录 A）

指针追逐（pointer chasing）：数组里每个位置存「下一个跳到哪」，线程只能一跳接一跳地走，每一跳都得等上一次访存回来 —— 量到的就是**纯延迟**。shared memory 版每个 lane 走自己的链；global 版每个 block 只让 1 个线程追，保证同一时刻只有一个请求在飞。

```bash
nvcc -arch=sm_120 -O3 -o latency latency.cu && ./latency
```

实测（程序先用 `spin` kernel 空转一秒半把频率拉上来）：

| 访问对象 | 延迟 / 跳 | 相对 shared |
| --- | --- | --- |
| shared memory（32 KB） | **12.8 ns** | 1× |
| global，16 KB（L1 命中） | **24.3 ns** | 1.9× |
| global，2 MB（L2 命中） | **110 ns** | 8.6× |
| global，512 MB（HBM） | **117–120 ns** | 9.2× |

三个要写进笔记的结论：

1. **shared 比 HBM 快 9 倍**。数据只要被用第二次，就值得先搬进 shared
2. **L2 命中和 HBM 的延迟在这张卡上几乎一样**（110 vs 118 ns）。L2 的价值在带宽和省 HBM 流量，不在延迟
3. **不热身量到的是另一个世界**：同一段代码在 GPU 没拉到高频档时测出来是 21.6 / 43 / 191 / 196 ns，慢 1.7 倍。这就是「先看清」第 2 条的实物证据

### 跑这个 2：访存合并（`coalesce.cu`，附录 A）

每个线程读 1 个 `float` 再把值写出去，读的地址是 `i * STRIDE`。`STRIDE = 1` 时相邻线程读相邻地址；`STRIDE = 32` 时相邻线程隔 128 B。发出的 load 指令数一样多，变的只是地址隔多远。

```bash
nvcc -arch=sm_120 -O3 -o coalesce coalesce.cu && ./coalesce
```

实测（1600 万次 load）：

```
stride=1          0.4492 ms   read   64 MB + write  64 MB  ->  298.8 GB/s total   (useful  149.4 GB/s)
stride=2          0.6211 ms   read  128 MB + write  64 MB  ->  324.2 GB/s total   (useful  108.1 GB/s)
stride=4          1.0281 ms   read  256 MB + write  64 MB  ->  326.4 GB/s total   (useful   65.3 GB/s)
stride=32         1.7722 ms   read  512 MB + write  64 MB  ->  340.8 GB/s total   (useful   37.9 GB/s)
float4 (x16M)     0.4243 ms   read   64 MB + write  64 MB  ->  316.4 GB/s total   (useful  158.2 GB/s)
```

先学会读这张表，这里有个我自己踩过的坑：

- **「useful」那一列只算了读进来的 64 MB，是错的口径**。这个 kernel 还写了 64 MB 出去，真正搬动的是 `read + write`。按 total 算，五行的带宽都在 300–340 GB/s —— **每一行都已经把带宽跑满了**
- 所以**时间正比于真正搬动的字节数**：搬 128 → 192 → 320 → 576 MB，时间 0.45 → 0.62 → 1.03 → 1.77 ms。想要 4 B 却搬来 32 B（`stride=32`），就是 4 倍的时间。不合并的访问不是「慢」，是**在替不用的字节付带宽**
- **float4 在这里只快 6%**（0.449 → 0.424 ms）。字节没变、bandwidth 已经跑满，一条指令搬 16 B 还是 4 B 区别不大。那 float4 什么时候有用？明天 reduce 的 v3b 会给出答案

> 把「useful」当带宽写进报告，是性能测量里最常见的自欺之一。以后每报一个 GB/s，先问自己分母里的字节算全了没有。

### 验收

- 能背出你这张卡上 shared / L1 / L2 / HBM 的延迟量级，并说出「shared 比 HBM 快 9 倍」对写 kernel 意味着什么
- 能解释 stride=32 为什么慢 4 倍、float4 为什么在这里只快 6%
- `notes.md` 里有上面两张表和三句自己的解释

### 配套阅读

- 书籍第 3 章 §3.1.2–3.1.3（SM 与 Warp）、§3.2 全节（内存层次）—— 昨天跑的数字对着书读
- CUDA C++ Best Practices Guide：「Coalesced Access to Global Memory」
- 选读：笔记 `为什么不把 SRAM 做到很大？.md`

---

## D2 · Reduce（2h）—— 第一遍完整循环

**今天把循环完整走一遍**：写最笨的版本 → 验正确 → 测 → 改一版 → 再验 → 再测。后面两个算子都是重复今天的手法。

| 版本 | 做什么 | 引入的概念 |
| --- | --- | --- |
| v0 | 每个线程读 1 个数，`atomicAdd` 到同一个全局地址 | 原子操作、争用、累加精度 |
| v0b | 对照实验：其它不变，`atomicAdd` 到 1024 个地址 | 证明 v0 慢在哪 |
| v1 | block 内 shared memory 树形归约 | shared memory、`__syncthreads`、两趟归约 |
| v2 | warp 内 `__shfl_down_sync` | warp 原语、为什么 warp 内不需要 shared |
| v3b | v1/v2 的归约不动，读改成每个线程 1 个 `float4` | 向量化的作用 |
| v3 | 在 v3b 上加 grid-stride loop | 每个线程多个在飞的 load |

v3b 是我在写这份清单时补的：没有它，你会和我一样把 v2→v3 的加速归错因。

### 脚手架怎么搭（`reduce.cu`，完整版在附录 A）

`main` 里的套路三个算子通用，今天看明白：

1. **host 上用 `double` 算参考和**。GPU 用 float 累加，和 double 比，相对误差应当在 1e-7 量级
2. **先验后测**：每个版本先跑 1 次、拷回来比对，通过了才进 `bench_ms`
3. **有效带宽 = 读掉的字节数 / 时间**。reduce 只读不写，就是 `n × 4 B`
4. **`profile` 参数**：加上它每个版本只跑 1 次、不计时，专门给 ncu 和 sanitizer 用（ncu 会把每个 kernel 重放几十遍，直接抓完整 benchmark 会跑到天荒地老）
5. **v1–v3 都是两趟**：第一趟每个 block 写一个部分和到 `partial`，第二趟 `reduce_final` 用 1 个 block 把它们加起来

### 第一步：v0 和它的对照（30 分钟）

v0 只有三行，照敲：

```cuda
__global__ void reduce_v0_atomic(const float* __restrict__ x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}
```

用默认的 512 MB 跑一遍（约需 1 分钟，v0 很慢）。实测：

```
v0_atomic_1addr      161.3072 ms       3.3 GB/s  rel_err=7.50e-01
```

**先看误差，再看速度**。误差 0.75 —— 结果是错的。在 16 MB（`./bench_reduce 4194304`）上误差是 3e-6 到 5e-6，64 MB 上 7e-5，128 MB 上 0.75。不是竞态，是 **float 只有 24 位尾数**：累加器涨过 2²⁶ 以后，相邻两个 float 的间距是 8，再加一个 0.5 等于没加，后面几千万个数全丢了。树形归约每一级的部分和都很小，所以后面各版的误差回到 1e-8 量级。

> 这是今天最重要的一个教训：**一个 kernel 可以跑得又慢又错，而你只盯着时间就只会看到慢**。

v0b 把目标地址从 1 个换成 1024 个，别的不动：

```cuda
__global__ void reduce_v0b_atomic1024(const float* __restrict__ x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&out[i & 1023], x[i]);
}
```

实测：**1.90–1.96 ms，274–283 GB/s —— 快 82–85 倍**。说明 `atomicAdd` 这条指令本身不慢（SASS 里就是一条 `RED`），v0 慢在 1.28 亿次原子操作**挤同一个地址、被排队串行化**：161 ms / 1.28 亿 ≈ 每次 1.2 ns。v0b 每个地址只承受 1/1024 的压力，就基本不排队了。

### 第二步：v1 → v2 → v3b → v3（60 分钟）

按下面的规格自己写。每写完一版：先看 `rel_err`（应在 1e-7 量级），再看时间，再回答「这一版改了什么、为什么快」。

**v1 · shared memory 树形归约**

- 声明 `__shared__ float s[1024]`，每个线程把自己的数写进 `s[tid]`（越界的写 0）
- `__syncthreads()` 一次，然后循环 `stride = blockDim.x/2 → 1`：`if (tid < stride) s[tid] += s[tid + stride];` 每轮后面跟一个 `__syncthreads()`
- 循环里的同步不能省：有人在写 `s[tid]`，下一轮有人要读它
- 最后 `tid == 0` 的线程把 `s[0]` 写进 `partial[blockIdx.x]`

**v2 · warp shuffle**

warp 内归约的核心就 5 行：

```cuda
float v = (i < n) ? x[i] : 0.f;
for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, offset);
// 循环结束后只有 lane 0 拿到整个 warp 的和
```

- lane = `threadIdx.x & 31`，warp 序号 = `threadIdx.x >> 5`。每个 warp 的和写进 `shared float warp_sum[8]`，`__syncthreads()`，再让第 0 个 warp 把这 8 个数归约一次
- **为什么 warp 内不需要 shared**：`__shfl_*_sync` 是 warp 内部直接交换寄存器，不过 shared memory，也不需要 `__syncthreads`
- 三条规矩，违反了结果就错且不报错：
  1. block size 必须是 32 的倍数
  2. 不要提前 `return`。`0xffffffff` 这个 mask 要求 32 个 lane 全在场，越界的线程用 0 参与而不是退出
  3. Volta 之后 warp 内不再保证隐式同步，`_sync` 版的 mask 参数就是在显式声明「谁在场」

**v3b · 归约不变，每个线程读 1 个 `float4`**

- 输入指针改成 `const float4*`，grid 用 `n / 4 / 256` 个 block，每个线程 `float4 v = x4[i];` 累加 4 个分量，然后走和 v2 一样的收尾
- `cudaMalloc` 的地址天然 16 B 对齐；要求 `n % 4 == 0`（尾部怎么处理留作思考题）

**v3 · 加 grid-stride loop**

- 循环写成 `for (int i = blockIdx.x * blockDim.x + tid; i < n4; i += gridDim.x * blockDim.x)`，grid 缩到 `26 * 8 = 208` 个 block，每个线程连续处理约 600 个 `float4`
- grid 取 208、416、1664 都行，实测都在 1.56–1.62 ms —— 只要每个线程手上有一二十个 load，具体多少个不重要

### 实测结果（512 MB，`./bench_reduce`，低频档那一轮）

```
v0_atomic_1addr      161.3072 ms       3.3 GB/s  rel_err=7.50e-01
v0b_atomic_1024        1.9577 ms     274.2 GB/s  rel_err=9.50e-08
v1_smem                4.7448 ms     113.1 GB/s  rel_err=9.50e-08
v2_shuffle             3.2403 ms     165.7 GB/s  rel_err=9.50e-08
v3_gs_f4               1.5635 ms     343.4 GB/s  rel_err=9.50e-08
v3b_f4_1load           1.6674 ms     322.0 GB/s  rel_err=1.43e-07
```

各版多轮的范围：v0 恒定 161 ms；v0b 1.90–1.96 ms；v1 3.9–4.7 ms（113–138 GB/s）；v2 3.0–3.2 ms（166–178 GB/s）；v3 恒定 1.56 ms / 343–344 GB/s。`torch.sum` 是 1.54–1.60 ms —— **v3 和库差 2–5%**。

### 怎么读这张表 —— 上游验收要的就是这段话

| 台阶 | 倍数 | 瓶颈从哪换到了哪 |
| --- | --- | --- |
| v0 → v0b | 82–85× | 同一地址的原子争用 → 没有争用，atomic 本身够快 |
| v0b → v1 | **反而慢 2 倍多** | 树形归约的尾巴太长：8 轮 shared 读写、8 次 `__syncthreads` |
| v1 → v2 | 1.2–1.5× | 尾巴变短（SASS 里是 10 条 `SHFL` 加 1 次同步），但每个线程仍然只运 4 B |
| v2 → v3b | 1.9× | **float4**：同样一次「发出去、等回来」，运回来 16 B 而不是 4 B |
| v3b → v3 | 1.07× | grid-stride：每个线程连发几百个 load，把延迟彻底摊薄 |

用一个式子把后四行串起来。每个 SM 上最多同时住 1536 个线程（6 个 256 线程的 block）：

> 吞吐 ≈ 同时在飞的 block 数 × 每个 block 搬的字节 ÷ 每个 block 的寿命（一次内存往返 ≈ 120 ns + 归约收尾）

- v1、v2 的收尾长、每个 block 只搬 1 KB，所以慢；归约从树形换成 shuffle，寿命短了一截
- v3b 的 float4 让同样的寿命里搬 4 KB，于是翻倍
- v3 的 grid-stride 让每个 block 搬约 2.4 MB，寿命被摊到看不见，才撞上带宽上限

这也解释了昨天的 coalesce：它没有收尾，所以每线程 4 B 也能跑到 300 GB/s，float4 自然只剩 6% 可赚。这条解释和我量到的 6 个点都对得上，但它是推断 —— ncu 开了之后拿 achieved occupancy 和 stall 原因来证伪它。

一句话版：**atomic 版到 shuffle 版快了约 50 倍（161 → 3.0–3.2 ms），瓶颈从原子争用换成了「每个 block 搬得太少、寿命太长」；换 float4 再快 2 倍，再加 grid-stride 撞上带宽天花板。**

### 选做：把两趟拆开计时（15 分钟）

想刨根问底的话，把第一趟 kernel 和 `reduce_final` 分别塞进 `bench_ms`。我量到的（低频档）：v1 第一趟 5.67 ms、v2 第一趟 3.49 ms、v3 第一趟 1.56 ms；`reduce_final` 处理 52 万个 partial 要 **0.23 ms**（1 个 block、1 个 SM，只有 8.8 GB/s），处理 v3 留下的 208 个只要 0.01 ms。所以 v1、v2 的时间里有 4–6% 花在收尾上 —— 这也是 grid-stride 的一个附带好处：partial 少了三个数量级。

### 再跑一遍小数据（10 分钟）

```bash
./bench_reduce 4194304        # 16 MB，整块在 L2 里
```

实测 v3 是 0.025–0.034 ms、**525–680 GB/s** —— 超过 HBM 峰值。对照 `ref_torch.py` 里 `torch.sum` 的 420–650 GB/s，同一个现象。把这个数字和「先看清」第 3 条一起写进笔记。

### ncu 观察点（权限开了才做，输出**未验证**）

```bash
ncu --set basic ./bench_reduce 134217728 profile
```

下面是**我的预测**，拿 ncu 的结果来对照，对不上就回去改上面那条解释：

| 看什么 | v0 | v2 | v3 |
| --- | --- | --- | --- |
| Duration | 极长 | 中 | 短 |
| Speed Of Light 的 Memory / Compute Throughput | 两项都很低 —— 既不是带宽也不是算力受限，这是「争用」在 ncu 里该有的样子 | 中等 | Memory 接近打满 |
| achieved occupancy | — | 偏低（block 寿命长但大部分时间在等） | 高 |

ncu 默认把频率锁在 base 档，它报的 Duration 比你 event 量的大，两边的绝对值不要混着比。

**替代观测**（现在就能做）：

- `cuobjdump -sass bench_reduce > reduce.sass`，搜 `reduce_v3`：数一数循环体里有几条 `LDG.128`、几条 `FADD`（实测是 5 条 `LDG.128` 配 30 条 `FADD`）
- `cuobjdump -res-usage bench_reduce`：各版都没有 spill（`LOCAL:0`）

### 顺手：用 sanitizer 确认没写错（10 分钟）

```bash
compute-sanitizer --tool memcheck ./bench_reduce 1048576 profile
```

实测三个程序都是 `ERROR SUMMARY: 0 errors`，1–3 秒跑完。**一定加 `profile` 参数**：对完整 benchmark 跑 sanitizer 我实测 10 分钟都没出来。`__syncthreads` 放错位置、shared 越界这类错误它都能当场报出来。

### 验收

- 六版的 `rel_err`、时间、GB/s 都在 `notes.md` 里，旁边记着 SM 频率
- 能用自己的话讲清上面那张「台阶表」，尤其是 v2→v3b 和 v3b→v3 各贡献多少
- 能解释 v0 的结果为什么错，以及为什么「先验后测」必须是顺序
- v3 的有效带宽在 `torch.sum` 的 5% 以内

---

## D3 · Softmax 两版（1.5h）

### 要搞懂

- **为什么先减 max**：`exp` 在 float 里到 88.7 就溢出。减掉行最大值后所有指数都 ≤ 0，`exp` 的结果落在 (0, 1]
- **softmax 是 memory-bound 的**：每个元素只做三四次运算，却要读 4 B、写 4 B。优化空间在**读写次数**，不在算力
- 三趟 vs 一趟的账：三趟把中间结果写到 HBM，总流量是 5 份；一趟读一次写一次，2 份。所以理论加速比上限是 **2.5×**
- 一趟的前提：**整行放进寄存器**。4096 列 / 256 线程 = 每个线程存 16 个 float
- 需要所有线程都拿到归约结果时怎么做：每个 warp 各自把 shared 里的 warp 部分和再归约一遍（冗余，但省掉第二次 `__syncthreads`），最后 `__shfl_sync` 把 lane 0 的值广播给整个 warp

### 设计规格（`softmax.cu`，完整版在附录 A）

两个版本都是**一个 block 负责一行**，`blockDim = 256`。

**v0 · 三趟**，三个 kernel 顺序 launch：

1. `row_max_kernel`：读整行，block 内求 max，写 `rowmax[r]`
2. `exp_sum_kernel`：再读整行，算 `expf(x - max)` 写进临时数组 `e`，同时求和写 `rowsum[r]`
3. `scale_kernel`：读 `e`，除以 `rowsum[r]`，写 `y`

**v1 · 一趟**：

```cuda
__global__ void softmax_v1_reg(const float* x, float* y, int cols, int per) {
    const float* row = x + (size_t)blockIdx.x * cols;
    float* out = y + (size_t)blockIdx.x * cols;
    float v[MAX_PER];
    float m = -INFINITY;
    for (int k = 0; k < per; ++k) {
        int j = threadIdx.x + k * blockDim.x;          // 相邻线程读相邻元素：访存合并
        v[k] = (j < cols) ? row[j] : -INFINITY;
        m = fmaxf(m, v[k]);
    }
    m = block_max_all(m);
    float s = 0.f;
    for (int k = 0; k < per; ++k) { v[k] = expf(v[k] - m); s += v[k]; }
    s = block_sum_all(s);
    float inv = 1.f / s;
    for (int k = 0; k < per; ++k) {
        int j = threadIdx.x + k * blockDim.x;
        if (j < cols) out[j] = v[k] * inv;
    }
}
```

- 索引是 `threadIdx.x + k * blockDim.x`，不要写成 `threadIdx.x * per + k`（那样相邻线程隔 16 个元素，回到昨天 `stride=16` 的情形）
- 用 `expf` 不要用 `__expf`：后者是快速近似，过不了 1e-5 的线
- `block_max_all` / `block_sum_all` 是昨天 v2 那套 shuffle 归约的「所有线程都要结果」版

### 验证

程序拿前 64 行和 CPU 上的 `double` 版对拍，再检查每行的和是不是 1。实测两个版本都是 `max_abs_err=2.7e-10`、`max|rowsum-1|=1.0e-07`，远好于 1e-5。想和 `torch.softmax` 直接比也行：把 `x`、`y` 存成二进制文件，Python 里 `torch.frombuffer` 读进来对比。

### 实测（`./bench_softmax 4096 4096`，高频档）

```
v0_3pass   max_abs_err=2.738e-10  max|rowsum-1|=1.008e-07
v1_1pass   max_abs_err=2.738e-10  max|rowsum-1|=1.008e-07
v0_3pass      1.0678 ms   v1_1pass      0.4324 ms   speedup x2.47
effective BW (2x bytes): v0 125.7 GB/s   v1 310.4 GB/s
```

两轮都是 **2.47 倍**，贴着理论上限 2.5。按 v0 真正搬的 5 份字节（320 MB）算，它自己也是 300 GB/s 左右 —— **v0 慢在总量，不在效率**。`torch.softmax` 在高频档是 0.430 ms —— **v1 和库持平**。

再跑一遍 `./bench_softmax 1024 1024`：输入只有 4 MB，全在 L2 里，加速比掉到 1.8–1.9 —— 省下来的 HBM 往返在 L2 命中面前没那么值钱了。

### 想清楚就行的延伸（10 分钟，不写代码）

既然「整行放寄存器」这么好用，FlashAttention 为什么不这么干？因为 attention 的 K/V 是整条序列，长度不定且动辄几万个 token，放不进任何一个 block 的寄存器或 shared，**必须分块流式处理**。而 softmax 的分母要到最后才知道，所以每处理一块就得把之前的结果按新的 max 重新缩放 —— 这就是 online softmax。读笔记 `onlineSoftmax 如何更新已计算的 s_i.md` 和 `Softmax 的数值稳定性问题.md`，第 6 周会亲手写它。

### ncu 观察点（**未验证**）

`ncu --set basic ./bench_softmax 4096 4096 profile`。预测：v1 的 Memory Throughput 接近打满、Compute Throughput 很低 —— memory-bound 在 ncu 里的长相；v0 的三个 kernel **各自**也接近带宽上限，慢的是总量。另一个要留意的地方：v1 在低频档会变慢（`torch.softmax` 从 0.43 掉到 0.59 ms），说明它并不是 100% 带宽受限，`expf` 那点计算在低频下露出来了。

### 验收

- 两版都通过 CPU `double` 对拍，误差远小于 1e-5
- 能算清三趟和一趟各碰了几次 HBM，并解释为什么加速比最多 2.5×
- 能说出 v1 索引为什么那样写
- 一句话：softmax 的优化空间在读写次数不在算力

---

## D4 · GEMM v0 → v1（2h）

GEMM 是这周唯一的 compute-bound 算子，也是唯二手写明显打不过库的。今天两级，明天两级。

### 要搞懂

- `C[i][j] = Σₖ A[i][k] · B[k][j]`，一共 `2·M·N·K` 次浮点运算。1024³ 是 21.5 亿次（2.15 GFLOP）
- **naive 的问题不是访存不合并**（固定 k 时一个 warp 读的 B 是连续的），而是**重复读**：A 的每个元素被读 N 次，B 的每个元素被读 M 次，全是等价的搬运
- **tiling**：把 `TILE × TILE` 的块先搬进 shared memory，块内每个元素被复用 TILE 次。global 读的次数直接除以 TILE
- **两个 `__syncthreads()` 各防什么**：第一个 —— 等所有线程搬完才能开始算；第二个 —— 等所有线程算完（还有人要读这一轮的 shared）才能覆盖写入下一轮。少任何一个都是数据竞争，而且**不报错、结果时对时错**

### 写这两个（先自己敲，再看附录 A 对答案）

```cuda
// v0：每个线程算 1 个输出元素，直接读全局内存
__global__ void gemm_v0_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}
```

启动用 `dim3(16, 16)` 的 block、`dim3(N/16, M/16)` 的 grid。先用 K = 64 的小矩阵手算两三个输出元素核对索引，再放大。

v1 在 v0 的基础上加 shared memory：

- `__shared__ float As[TILE][TILE], Bs[TILE][TILE]`，`TILE = 32`
- 沿 K 以 `TILE` 为步长循环，每轮：搬一块 → `__syncthreads()` → 内层 `k` 循环累加 `As[threadIdx.y][k] * Bs[k][threadIdx.x]` → `__syncthreads()`
- block 是 `(TILE, TILE)`，grid 是 `(N/TILE, M/TILE)`；本周的 GEMM 都假设 M、N、K 能被 tile 整除

**对拍用 cuBLAS**：`gemm.cu` 里链了 cuBLAS 当参考答案（行主序的 `C = A·B` 在 cuBLAS 的列主序视角下是 `C' = B'·A'`，两个算子都不转置，维度写成 `(N, M, K)` —— 我第一版把这两个算子写成了转置，参考答案整个是错的，四个 kernel 却报出同一个偏差。记住这个信号：**所有版本对着参考答案的偏差一模一样，先怀疑参考答案**）。实测四个版本在 1024³ 上和 cuBLAS 的最大绝对差是 2.1e-5（`|C|` 最大约 13），2048³ 和 4096³ 逐位相同 —— 因为它们都按 k 的顺序用 FFMA 累加。

### 实测（高频档那一轮，各版在同一进程内连测）

| 规模 | v0 | v1 | v1 / v0 |
| --- | --- | --- | --- |
| 1024³ | 1.98 ms，1.08 TFLOPS | 1.49 ms，1.44 TFLOPS | 1.33× |
| 2048³ | 16.9 ms，1.02 TFLOPS | 11.8 ms，1.46 TFLOPS | 1.43× |
| 4096³ | 151 ms，0.91 TFLOPS | 111 ms，1.24 TFLOPS | 1.36× |

（低频档的 1024³：v0 3.43 ms、v1 2.51 ms，比值不变。）

### v1 为什么只快 1.3–1.4 倍 —— 三个原因

1. **每个 SM 只放得下 1 个 block**。程序会打印 `blocks/SM: v1=1`：block 开了 32×32 = 1024 个线程，而每个 SM 的上限是 1536。等 global load 的时候没有别的 block 顶上来。这就是「block size 不是越大越好」的实物
2. **v1 把瓶颈从 global 换到了 shared**。`cuobjdump -sass` 里 v1 的内层是 32 条 `LDS` 配 32 条 `FFMA` —— 每做一次乘加要读两次 shared。shared 比 HBM 快 9 倍，但架不住读这么勤
3. **1024³ 全在 L2 里**。v0 的重复读大部分是 L2 命中，本来就不算太慢；到 4096³ 要真去 HBM 拿了，v0 才掉到 0.91 TFLOPS

把这三条记下来，明天逐条解决。

### 验收

- v0、v1 都和 cuBLAS 对拍通过
- 能解释两个 `__syncthreads()` 各防什么，并说出少一个会怎样
- 能用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 或 ncu 说出 v1 每个 SM 能放几个 block，以及为什么
- `notes.md` 里有上面那张表

---

## D5 · GEMM v2 → v3 + 对照 cuBLAS（2.5h）

### 要搞懂

- **寄存器分块**：v1 里每个线程读完 shared 只用 1 次。让每个线程算 `TM × TN` 个输出，读进来的数就用 `TM` 次或 `TN` 次 —— shared 读的次数按倍数往下掉
- **代价是寄存器**：`4×4` 的累加器占 16 个寄存器，加上操作数和地址，v2 一共 60 个。寄存器多了，每个 SM 能放的 block 就少 —— 这是 GEMM 调优里最核心的取舍
- **波次量化（wave quantization）**：26 个 SM 不整除任何 2 的幂。总 block 数除以「一波能装几个」，余数那一波是在浪费
- **先看编译器做了什么，再决定优化哪**。今天最重要的教训

### v2 · 寄存器分块（今天的主菜，60 分钟）

设计：

- 每个 block 负责 C 的 `64 × 64`（`BM = BN = 64`），每次沿 K 推进 `BK = 8`
- 256 个线程排成 `16 × 16`，每个线程算 `TM × TN = 4 × 4` 个输出
- 每一轮 K：256 个线程每人搬 2 个 A、2 个 B 进 shared → 同步 → 内层 8 个 k，每个 k 读 4 个 A、4 个 B，做 16 次乘加 → 同步
- grid 是 `dim3(N / 64, M / 64)`

这个的索引比 v1 难一截，卡住 30 分钟就看附录 A。几个容易错的地方：

- 线程的列号是 `t % 16`，行号是 `t / 16`（`t = threadIdx.x`），**别和全局的 row / col 搞混**
- 搬 A 的时候 256 个线程只覆盖 64×8 的一半，每人要搬两行：`ar` 和 `ar + 32`
- 累加器声明成 `float acc[TM][TN] = {}`，内层循环前加 `#pragma unroll`

实测（高频档）：

| 规模 | v1 | v2 | v2 / v1 |
| --- | --- | --- | --- |
| 1024³ | 1.49 ms，1.44 TFLOPS | 0.345 ms，6.23 TFLOPS | **4.3×** |
| 2048³ | 11.8 ms，1.46 TFLOPS | 2.88 ms，5.96 TFLOPS | 4.1× |
| 4096³ | 111 ms，1.24 TFLOPS | 26.4 ms，5.21 TFLOPS | 4.2× |

4 倍多从哪来：shared 读的复用率从 1 提到 4（每个读进来的数参与 4 次乘加）；block 从 1024 线程缩到 256，每个 SM 能放 4 个 block，互相填空档。

### v3 · float4 + padding（30 分钟）—— 一个「几乎没用」的实验

上游计划对 v3 的预期是「padding 消 bank conflict + float4 向量化加载」再快一截。实测：

| 规模 | v2 | v3 | v3 / v2 |
| --- | --- | --- | --- |
| 1024³ | 0.345 ms，6.23 TFLOPS | 0.332 ms，6.46 TFLOPS | 1.04× |
| 2048³ | 2.88 ms，5.96 TFLOPS | 2.78 ms，6.18 TFLOPS | 1.04× |
| 4096³ | 26.4 ms，5.21 TFLOPS | 24.8 ms，5.55 TFLOPS | 1.06× |

有一轮（2048³）v3 还比 v2 慢了 17%。**原因是编译器已经替你做掉了**。看 SASS：

```bash
cuobjdump -sass bench_gemm > gemm.sass      # 然后在文件里搜函数名
```

实测两个 kernel 的内层指令数一模一样：

| | FFMA | LDS.128 | 其它 |
| --- | --- | --- | --- |
| `gemm_v2_regtile` | 128 条 | 16 条 | `LDG.E` ×4，`STS` ×4 |
| `gemm_v3_vec` | 128 条 | 16 条 | `LDG.E.128` ×2，`STS` ×4，`STS.128` ×1 |

我手写的 v2 是 4 个独立的 `float` 读，编译器自己把它们合并成了一条 `LDS.128` —— 向量化它做了，bank conflict 也就不存在了。v3 手写的 float4 只省了 global → shared 那一段的指令数（4 条变 2 条），而那一段不是瓶颈。

所以照规格把 v3 写出来、量一遍、确认「没用」，再读 SASS 找到原因 —— 这半天的价值不比快 2 倍低：**不先看编译器和 ncu 就动手优化，很容易在一个不是瓶颈的地方花一下午。** 以后每次优化前，先问「瓶颈到底在哪，证据是什么」。

v3 的规格（想练手就写）：每个线程搬 1 个 `float4`，前 128 个线程搬 A、后 128 个搬 B；A 在 shared 里**转置**存（`AsT[k][row]`），这样计算时 A、B 都能用 `float4` 从 shared 读；A 那一维补 4 个 float 的 padding。

### v2 的真正瓶颈在哪

数一数：每 128 条 `FFMA` 配 16 条 `LDS.128`。每个 SM 住 4 个 block × 8 个 warp，每一轮 K 要从 shared 读 32 × 16 × 512 B = 256 KB，做 32 × 128 条 FFMA。shared 的带宽大约是每拍 128 B，读完要 2048 拍；128 个 FP32 lane 做完这些 FFMA 只要 1024 拍。**shared 读是计算的两倍长，所以 v2 是 shared 读带宽受限**，上限大约是 FP32 峰值的一半，实测 33–36%。

这也解释了两件事：

- 把 BK 从 8 调到 32（我试了一个通用写法的版本）：快 20–40%，但仍不如手写索引的 v2 —— 「每一轮等 global load」有点影响，不是主因
- 想再快，要把线程块从 `4×4` 开到 `8×8`（shared 读减半），再往后是双缓冲让「搬下一块」和「算这一块」重叠（`cp.async`）—— 那是专项 C 的内容，本周不做

### 和 cuBLAS 比（同一进程内连测，高频档）

| 规模 | v3 | cuBLAS | v3 / cuBLAS |
| --- | --- | --- | --- |
| 1024³ | 0.332 ms，6.46 TFLOPS | 0.274 ms，7.83 TFLOPS | 83% |
| 2048³ | 2.78 ms，6.18 TFLOPS | 2.06 ms，8.33 TFLOPS | 74% |
| 4096³ | 24.8 ms，5.55 TFLOPS | 16.3 ms，8.45 TFLOPS | 66% |

**差 1.2–1.5 倍**，不是几倍。剩下的差距在上文：shared 读的复用率、双缓冲、cuBLAS 针对 shape 自动挑的 tile。

### 波次量化：26 个 SM 的账

程序末尾会打印（不依赖 ncu，用的是 occupancy API）：

```
blocks/SM: v0=6 (grid 4096)  v1=1 (grid 1024)  v2=4 (grid 256)  v3=5 (grid 256)
```

- v2：60 个寄存器 × 256 线程 → 每个 SM 放 4 个 block → 一波 = 26 × 4 = **104 个**。1024³ 一共 16 × 16 = 256 个 block → 要跑 2.46 波 → 实际 3 波，最后一波只装了一半 → **效率 82%**
- v3：46 个寄存器 → 每个 SM 放 5 个 → 一波 130 个 → 256 / 130 = 1.97 波 → 2 波，效率 98%

这是 v3 那 4–6% 的主要来源 —— 不是 float4，是**寄存器少了、occupancy 高了**。拿 4096³ 一算（4096 个 block，几十波），这项损失就小了，所以 v3 在大矩阵上的相对优势反而更小。`cuobjdump -res-usage bench_gemm` 能看到每个 kernel 的 `REG` 和 `SHARED`。

### ncu 观察点（**未验证**）

上游验收要求「对着 ncu 指出 shared memory 复用是否生效」。证据链是 global load 的次数：

```bash
ncu --metrics l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,launch__registers_per_thread ./bench_gemm 1024 profile
```

- 预测：v0 的 global load 次数是 v1 的 **32 倍**（每个输出 2K 次读 → 2K/32 次读），这就是「shared 复用生效」的直接证据
- 预测：v2 和 v1 的 global load 次数一样（每个线程多搬了几倍，但 block 少了），差别在 shared 读的复用率 —— 这一项要配合 SASS 看
- 预测：`sm__throughput` 高、`dram__throughput` 低 = compute-bound，和 reduce、softmax 正好相反

**替代观测**：上文的 SASS 指令计数、`cuobjdump -res-usage`、程序自己打印的 blocks/SM。

### 验收

- v2、v3 和 cuBLAS 对拍通过；有一张 v0 → v1 → v2 → v3 → cuBLAS 的阶梯表，每级标着倍数
- 能说出 v1 只快 1.4 倍的三个原因，以及 v2 解决了其中哪几个
- 能解释 v3 为什么几乎没用（用 SASS 的指令计数当证据），以及那 4–6% 实际来自哪里
- 能算出 v2 在 1024³ 上的波次效率，并说出 26 这个数字带来的麻烦

---

## D6 · Roofline 预习 + 选做（1h）

### 必做：拿本周的数字手算一遍 roofline（30 分钟）

下周（手算周）要把这个方法用到模型上，今天先用手里的 kernel 练。只需要三个数：

- **算术强度** = 浮点运算次数 / 访存字节数（FLOP / Byte）
- 两个上限：算力 ≈ 18.5 TFLOPS（2.8 GHz），带宽 ≈ 384 GB/s
- **分界点** = 18.5 × 10¹² / 384 × 10⁹ ≈ **48 FLOP / Byte**。算术强度比它低就是 memory-bound，比它高才是 compute-bound

把这张表自己填完（括号里是我的数）：

| kernel | FLOP / Byte | 该受限于 | 理论最短时间 | 实测 | 吃到几成 |
| --- | --- | --- | --- | --- | --- |
| reduce v3，512 MB | 0.25 | 带宽 | 1.33 ms | 1.56 ms | 85% |
| softmax v1，4096² | ≤ 0.5 | 带宽 | 0.33 ms | 0.41–0.43 ms | 77–81% |
| GEMM v3，1024³ | 171 | 算力 | 0.12 ms | 0.33 ms | 35% |
| GEMM v0，1024³ | 0.25 | **带宽** | 22 ms（按 HBM 算） | 1.98 ms | — |

最后一行是今天要想明白的。v0 每个输出元素要读 `2K` 个 float（8 KB）做 `2K` 次运算，算术强度只有 0.25 —— 和 reduce 一个量级。全走 HBM 的话 8.6 GB 要 22 ms，实测 1.98 ms，快了 11 倍，是因为那 8.6 GB 流量绝大部分被 L2 接住了。所以更准确的说法是：**v0 卡在它自己制造的 8.6 GB 流量上（L2 带宽受限）**。

结论：**同一个 GEMM，naive 版是 memory-bound，tiling 之后才是 compute-bound。roofline 上的位置是「实现」的属性，不是「算子」的属性。** 这也是为什么手算显存和带宽这么重要 —— 模型里每个算子到底在哪，得自己算。

把 GEMM v3 那 35% 和昨天的分析对上：它离算力上限远，是因为 shared 读拖了后腿，不是算力不够。

### 选做：把 reduce 包成 PyTorch 算子（30 分钟）

**未验证** —— `infra` 里没装 ninja，`torch.utils.cpp_extension.load` 会直接报 `Ninja is required to load C++ extensions`（第 2 周实测）。先 `pip install ninja`。

上游计划把这一步定为「打通 CUDA → PyTorch 算子的链路，见到 dispatcher 实物」。最小的做法：把 v1 的 kernel 搬进一个 `.cu` 文件，末尾加绑定：

```cpp
#include <torch/extension.h>
// ... kernel 代码 ...

torch::Tensor block_reduce_sum(torch::Tensor x) {   // 返回每个 block 的部分和
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat32);
    int n = x.numel(), blocks = (n + 255) / 256;
    auto partial = torch::empty({blocks}, x.options());
    reduce_v1_smem<<<blocks, 256>>>(x.data_ptr<float>(), partial.data_ptr<float>(), n);
    return partial;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("block_reduce_sum", &block_reduce_sum); }
```

```python
from torch.utils.cpp_extension import load
mod = load(name="w3_reduce", sources=["w3_reduce.cu"], extra_cuda_cflags=["-arch=sm_120"], verbose=True)
part = mod.block_reduce_sum(x)       # 结果要再 .sum() 一下
```

想让它在 `torch.ops` 里出现（dispatcher 那条线），把 `PYBIND11_MODULE` 换成：

```cpp
TORCH_LIBRARY(w3, m) { m.def("reduce_sum(Tensor x) -> Tensor"); }
TORCH_LIBRARY_IMPL(w3, CUDA, m) { m.impl("reduce_sum", &block_reduce_sum); }
```

装好模块后 `torch.ops.w3.reduce_sum(x)` 就能调。跑通的标准：和 `torch.sum` 相对误差 < 1e-6。

### 验收

- 上面那张 roofline 表填完，每一行的数都能自己推出来
- 能解释为什么 GEMM v0 和 v3 在 roofline 上不在同一个区
- 选做做没做都行，做了就记下遇到什么报错

---

## D7 · 回顾 + 笔记（1h）

在 `notes.md` 里用自己的话回答（**不要抄这份清单的措辞**）：

1. thread → warp → block → grid，各自是什么的单位？warp 内归约为什么不需要 `__syncthreads`？
2. 在你这张卡上 shared / L1 / L2 / HBM 的延迟各是多少？相差多少倍？这对「数据要不要搬进 shared」意味着什么？
3. reduce v0 为什么只有 3.3 GB/s？v0b 为什么快 80 多倍？v0 的**结果**为什么是错的？
4. reduce v1→v2 为什么只快 1.2–1.5 倍，v2→v3 却快 2 倍？float4 和 grid-stride 各贡献了多少？
5. softmax 三趟变一趟，为什么最多只能快 2.5 倍？你量到多少？
6. GEMM v0→v1→v2 每一级快了多少、为什么？v1 为什么只快 1.4 倍？v2 的瓶颈在哪？v3 为什么几乎没用？
7. 26 个 SM 的波次量化怎么算？v2 在 1024³ 上损失了多少？
8. 为什么同一个 kernel 两次运行能差 40%？你定了哪三条规则保证数字可信？
9. 16 MB 的数据测出 680 GB/s，哪里「错」了？
10. 不靠 ncu，怎么知道一个 kernel 用了多少寄存器、每个 SM 能放几个 block、编译器把你的代码编译成了什么指令？

**周日花 20 分钟回顾**（计划里的每周固定动作）：这周哪条从「没听过」变成了「能讲清原理」。

---

## 本周配套阅读清单

书籍目录：`E:/LLM/7-Study/Generative-AI-Studies/Inference/llm-inference-book-main/《大模型推理优化：原理、系统与实践》/`

| 优先级 | 材料 | 读哪部分 | 配哪天 |
| --- | --- | --- | --- |
| 必读 | 书籍《第3章 GPU 硬件体系与推理性能建模》 | §3.1.2–3.1.3（SM、Warp）、§3.2 全节（内存层次） | D1 |
| 必读 | CUDA C++ Programming Guide（在线） | 「Thread Hierarchy」「Shared Memory」（含 *Shared Memory in Matrix Multiplication (C=AB)* 小例题）、「Warp Shuffle Functions」 | D1–D3 |
| 必读 | 书籍《第3章》 | §3.3.1–3.3.2（算术强度、各代 GPU 的 roofline 参数） | D6 |
| 必读 | 书籍《第16章 推理算子优化》 | §16.1.1–16.1.2（Prefill 的 GEMM、Decode 的 GEMV） | D4–D5 |
| 选读 | CUDA C++ Best Practices Guide（在线） | 「Shared Memory」「Coalesced Access to Global Memory」 | D1 |
| 选读 | 笔记 `Softmax 的数值稳定性问题.md`、`onlineSoftmax 如何更新已计算的 s_i.md` | 全文（共 74 行） | D3 |
| 选读 | 书籍《第16章》 | §16.2.1（FlashAttention kernel 解析）、§16.3（算子融合） | D3、D6 |

上游计划提到的 `operator-development/` 下只有一个 Triton 版的 vector add（第 2 周 D6 已经对照过），这周用不上。

---

## 本周不做的事

- **不碰 Tensor Core / `mma.sync` / `cp.async` / 双缓冲** —— 专项 C 的内容。v2 差 cuBLAS 的那 20–35% 就差在这些上，知道差距在哪就够了
- **不追平 cuBLAS** —— 65–83% 是这周合理的位置
- **不处理非整除的 shape** —— GEMM 都假设 M、N、K 被 tile 整除，reduce v3 假设 n 是 4 的倍数。尾部怎么处理留作思考题
- **不写 Triton** —— 专项 D
- **不装任何东西** —— nvcc、ncu、cuBLAS、sanitizer 都在 `infra` 里；ninja 只有选做才需要
- **不在 Windows 侧做对比测量** —— 慢 10–15%，会污染结论

---

## 时间不够怎么砍

上游计划给的底线是「只做 reduce 一个算子，保留 v0→v2」。照这个顺序砍：

1. 先砍 D6 的选做（PyTorch 扩展）
2. 再砍 GEMM v3 —— 但**读 SASS 那 10 分钟留着**，它是本周最有迁移价值的一课
3. 再砍 GEMM 整块（D4、D5），推到专项 C 的 Step 1 重做；上游计划允许
4. 再砍 softmax（D3），但把「三趟变一趟最多快 2.5 倍」这笔账算一遍，5 分钟
5. 最后砍 reduce 的 v3b、v3

**绝对保留**：Day 0 的脚手架 + D1 的两个实验 + reduce v0→v2。没有 D1 的延迟和访存数字，后面每一步「为什么快」都只能背结论。

---

## 交付物（提交到 git）

```
plan-c/w3-cuda/
├── README.md            这份清单
├── .gitignore
├── bench.h              计时脚手架
├── hierarchy.cu         latency.cu       coalesce.cu      (Day 0、D1)
├── reduce.cu            softmax.cu       gemm.cu          (D2–D5)
├── ref_torch.py         库实现的参考数字
├── notes.md             北极星数字 + 三个算子的阶梯表 + D7 十问
└── ncu/                 *.ncu-rep 或 ncu 的文本输出（权限开了才有）
```

这个目录就在 Windows 仓库里，照常 `git add` / `commit`。`notes.md` 和三张阶梯表是本周真正的产出 —— 代码只是载体。

---

## 学完这一周，你应该能回答的面试题

- GPU 的线程层级是怎样的？warp 是什么？block size 为什么不是越大越好？
- shared memory、L1、L2、HBM 的延迟大概差多少倍？shared memory 的 bank conflict 是怎么来的？
- 什么是访存合并？`float4` 向量化到底省了什么？什么时候用了也只快 6%？
- 手写一个数组求和的 CUDA kernel，怎么从最笨的版本一步步优化到接近带宽上限？每一步的瓶颈是什么？
- `__shfl_down_sync` 做归约为什么要用 `0xffffffff` 做 mask？Volta 之后 warp 内的同步语义变了什么？
- softmax 为什么要先减 max？三趟和一趟差在哪？为什么 FlashAttention 必须用 online softmax？
- 写一个 tiled GEMM，两个 `__syncthreads()` 各防什么？
- 什么是波次量化？26 个 SM 的卡上 tile 怎么选？
- 什么是 roofline？算术强度怎么算？为什么说 prefill 是 compute-bound、decode 是 memory-bound？
- 怎么正确地给 GPU kernel 计时？笔记本上测出来的数字为什么不可复现？
- 一个 kernel 跑得慢，你怎么定位瓶颈？不靠 profiler 能拿到哪些证据？

---

## 附录 A · 参考实现

全部在 WSL `infra`（nvcc 13.3.73，`-arch=sm_120 -O3`）下编译运行过，`compute-sanitizer --tool memcheck` 在 `profile` 模式下 0 errors。启动参数：

```bash
./bench_reduce                    # 默认 n = 2^27（512 MB）
./bench_reduce 4194304            # 16 MB，看 L2 效应
./bench_reduce 134217728 profile  # 每版只跑 1 次，给 ncu / sanitizer 用
./bench_softmax 4096 4096         # rows cols
./bench_gemm 1024                 # M = N = K
```

<details>
<summary>hierarchy.cu</summary>

```cuda
#include "bench.h"

// 线程层级：thread -> warp -> block -> grid
__global__ void whoami(int* out) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;        // 全局线程编号
    int lane = threadIdx.x & 31;                          // warp 内的第几个线程
    int warp_in_block = threadIdx.x >> 5;                 // block 内的第几个 warp
    if (g == 0 || g == 31 || g == 32 || g == 39 || g == 40 || g == 71) {
        printf("global=%2d  block=%d  thread=%2d  ->  warp_in_block=%d  lane=%2d  warpSize=%d\n",
               g, blockIdx.x, threadIdx.x, warp_in_block, lane, warpSize);
    }
    out[g] = g;
}

__global__ void demo(int* p) { *p = 1; }

int main() {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    printf("gridDim=(2,1,1) blockDim=(40,1,1)\n");
    int* d;
    CUDA_CHECK(cudaMalloc(&d, 256));
    whoami<<<2, 40>>>(d);
    CUDA_CHECK(cudaDeviceSynchronize());

    // 不依赖 ncu 也能拿到的两个硬信息：每个 kernel 用了多少寄存器 / shared，以及理论 occupancy
    cudaFuncAttributes a{};
    CUDA_CHECK(cudaFuncGetAttributes(&a, demo));
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, demo, 256, 0));
    printf("demo: regs/thread=%d  static smem=%d B  maxThreadsPerBlock=%d  -> %d blocks(256 thr)/SM  = %.0f%% occupancy\n",
           a.numRegs, (int)a.sharedSizeBytes, a.maxThreadsPerBlock, blocks,
           100.0 * blocks * 256 / p.maxThreadsPerMultiProcessor);
    cudaFree(d);
    return 0;
}
```

</details>

<details>
<summary>latency.cu</summary>

```cuda
#include "bench.h"
#include <algorithm>
#include <random>
#include <vector>

__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// shared memory：每个 lane 一条独立的链（间隔 32 个 int，避免 bank conflict）
__global__ void chase_shared(const int* __restrict__ chain, int len, int iters, unsigned long long* out) {
    extern __shared__ int s[];
    int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < len * 32; i += blockDim.x) s[i] = chain[i];
    __syncthreads();
    int idx = 0;
    unsigned long long t0 = gtimer();
    for (int i = 0; i < iters; ++i) idx = s[idx * 32 + lane];
    unsigned long long t1 = gtimer();
    if (idx == 123456789) out[0] = idx;
    if (threadIdx.x == 0) out[blockIdx.x] = t1 - t0;
}

// global memory：每个 block 只让 1 个线程追链，同一时刻只有 1 个请求在飞，量到的才是纯延迟
__global__ void chase_global(const unsigned* __restrict__ g, int iters, unsigned long long* out) {
    if (threadIdx.x != 0) return;
    unsigned idx = 0;
    unsigned long long t0 = gtimer();
    for (int i = 0; i < iters; ++i) idx = g[idx];
    unsigned long long t1 = gtimer();
    if (idx == 0x12345678u) out[0] = idx;
    out[blockIdx.x] = t1 - t0;
}

// 让所有 SM 空转一会儿，把笔记本 GPU 的频率从空闲档拉上来——不然量到的是低频下的延迟
__global__ void spin(long long cycles) {
    long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}
void warm_gpu() {
    for (int i = 0; i < 3; ++i) spin<<<26, 1024>>>(1500000000LL);   // 约 0.5 s/次（按 ~3 GHz 估）
    CUDA_CHECK(cudaDeviceSynchronize());
}

int main() {
    const int SM = 26, ITERS = 4096;
    unsigned long long* d_t;
    CUDA_CHECK(cudaMalloc(&d_t, SM * sizeof(unsigned long long)));
    std::vector<unsigned long long> h_t(SM);
    std::mt19937 rng(1);

    // ---- shared ----
    {
        int len = 256;                                  // 256 x 32 x 4 B = 32 KB
        std::vector<int> chain(len * 32);
        for (int l = 0; l < 32; ++l)
            for (int i = 0; i < len; ++i) chain[i * 32 + l] = rng() % len;
        int* d_c;
        CUDA_CHECK(cudaMalloc(&d_c, chain.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_c, chain.data(), chain.size() * sizeof(int), cudaMemcpyHostToDevice));
        auto run = [&] { chase_shared<<<SM, 32, len * 32 * sizeof(int)>>>(d_c, len, ITERS, d_t); };
        warm_gpu();
        run(); CUDA_CHECK(cudaDeviceSynchronize());
        run(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_t.data(), d_t, h_t.size() * 8, cudaMemcpyDeviceToHost));
        std::sort(h_t.begin(), h_t.end());
        printf("shared memory      : %6.2f ns / hop\n", (double)h_t[SM / 2] / ITERS);
        cudaFree(d_c);
    }

    // ---- global: 16 KB (L1) / 2 MB (L2) / 512 MB (HBM) ----
    struct { const char* name; int elems; } cases[] = {
        {"global 16KB (L1) ", 4096}, {"global 2MB (L2)  ", 512 * 1024}, {"global 512MB (HBM)", 128 << 20}};
    for (auto& c : cases) {
        std::vector<unsigned> perm(c.elems);
        for (int i = 0; i < c.elems; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        unsigned* d_g;
        CUDA_CHECK(cudaMalloc(&d_g, (size_t)c.elems * 4));
        CUDA_CHECK(cudaMemcpy(d_g, perm.data(), (size_t)c.elems * 4, cudaMemcpyHostToDevice));
        auto run = [&] { chase_global<<<SM, 32>>>(d_g, ITERS, d_t); };
        warm_gpu();
        run(); CUDA_CHECK(cudaDeviceSynchronize());
        run(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_t.data(), d_t, h_t.size() * 8, cudaMemcpyDeviceToHost));
        std::sort(h_t.begin(), h_t.end());
        printf("%s     : %6.2f ns / hop\n", c.name, (double)h_t[SM / 2] / ITERS);
        cudaFree(d_g);
    }
    cudaFree(d_t);
    return 0;
}
```

</details>

<details>
<summary>coalesce.cu</summary>

```cuda
#include "bench.h"
#include <vector>

constexpr int BLOCK = 256;

// 每个线程读 1 个 float，地址 = i * STRIDE：发出的 load 指令数相同，只是相邻线程读的地址隔得多远
template <int STRIDE>
__global__ void read_stride(const float* __restrict__ x, float* __restrict__ out, int count) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    float v = 0.f;
    if (i < count) v = x[(size_t)i * STRIDE];
    out[i] = v;                                   // 写出是为了让读不被编译器优化掉
}

// 同样读 count 个 float，但每个线程一次读 float4
__global__ void read_float4(const float4* __restrict__ x, float4* __restrict__ out, int count4) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < count4) out[i] = x[i];
}

int main() {
    int count = 1 << 24;                          // 16M 次 load
    float *d_x = nullptr, *d_o = nullptr;
    size_t max_bytes = (size_t)count * 32 * 4;
    CUDA_CHECK(cudaMalloc(&d_x, max_bytes));      // 最大 2 GB
    CUDA_CHECK(cudaMalloc(&d_o, count * 4));
    CUDA_CHECK(cudaMemset(d_x, 0, max_bytes));
    int grid = (count + BLOCK - 1) / BLOCK;
    // 内存系统按 32 B 的 sector 搬运：一个线程的 1 次 load 至少搬来 32 B
    // 注意这个 kernel 还把 count 个 float 写了出去（64 MB），算带宽时必须把它算进去
    size_t wb = (size_t)count * 4;
    auto report = [&](const char* name, float ms, size_t read_bytes) {
        printf("%-14s %9.4f ms   read %4.0f MB + write %3.0f MB  -> %6.1f GB/s total   (useful %6.1f GB/s)\n",
               name, ms, read_bytes / 1048576.0, wb / 1048576.0,
               (read_bytes + wb) / ms / 1e6, wb / ms / 1e6);
    };
    report("stride=1     ", bench_ms([&] { read_stride<1><<<grid, BLOCK>>>(d_x, d_o, count); }), wb);
    report("stride=2     ", bench_ms([&] { read_stride<2><<<grid, BLOCK>>>(d_x, d_o, count); }), wb * 2);
    report("stride=4     ", bench_ms([&] { read_stride<4><<<grid, BLOCK>>>(d_x, d_o, count); }), wb * 4);
    report("stride=32    ", bench_ms([&] { read_stride<32><<<grid, BLOCK>>>(d_x, d_o, count); }), wb * 8);
    report("float4 (x16M)", bench_ms([&] { read_float4<<<count / 4 / BLOCK, BLOCK>>>((float4*)d_x, (float4*)d_o, count / 4); }), wb);
    // 1 element/thread vs 4 elements/thread(float4): 同样 64 MB，谁先到
    cudaFree(d_x); cudaFree(d_o);
    return 0;
}
```

</details>

<details>
<summary>reduce.cu</summary>

```cuda
#include "bench.h"
#include <cmath>
#include <cstring>
#include <vector>

constexpr int BLOCK = 256;
constexpr int WARP = 32;

// v0：每个线程读 1 个数，直接 atomicAdd 到同一个全局地址
__global__ void reduce_v0_atomic(const float* __restrict__ x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}

// v0b（对照实验）：其它都不变，只是把目标地址从 1 个变成 1024 个
__global__ void reduce_v0b_atomic1024(const float* __restrict__ x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&out[i & 1023], x[i]);
}

// v1：block 内 shared memory 树形归约，每个 block 写一个 partial
__global__ void reduce_v1_smem(const float* __restrict__ x, float* __restrict__ partial, int n) {
    __shared__ float s[1024];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    s[tid] = (i < n) ? x[i] : 0.f;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = s[0];
}

// v2：warp 内 __shfl_down_sync 归约，每个 warp 写 1 个值到 shared，第 0 个 warp 收尾
__global__ void reduce_v2_shuffle(const float* __restrict__ x, float* __restrict__ partial, int n) {
    __shared__ float warp_sum[BLOCK / WARP];
    int tid = threadIdx.x;
    int lane = tid & (WARP - 1);
    int wid = tid / WARP;
    int i = blockIdx.x * blockDim.x + tid;
    float v = (i < n) ? x[i] : 0.f;
    for (int offset = WARP / 2; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    if (lane == 0) warp_sum[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = (lane < (int)(blockDim.x / WARP)) ? warp_sum[lane] : 0.f;
        for (int offset = WARP / 2; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, offset);
        if (lane == 0) partial[blockIdx.x] = v;
    }
}

// v3：grid-stride loop + float4，每个线程累计多个 float4 之后才参与归约
__global__ void reduce_v3_gs_f4(const float4* __restrict__ x4, float* __restrict__ partial, int n4) {
    __shared__ float warp_sum[BLOCK / WARP];
    int tid = threadIdx.x;
    int lane = tid & (WARP - 1);
    int wid = tid / WARP;
    int stride = gridDim.x * blockDim.x;
    float acc = 0.f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n4; i += stride) {
        float4 v = x4[i];
        acc += (v.x + v.y) + (v.z + v.w);
    }
    for (int offset = WARP / 2; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    if (lane == 0) warp_sum[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        acc = (lane < (int)(blockDim.x / WARP)) ? warp_sum[lane] : 0.f;
        for (int offset = WARP / 2; offset > 0; offset >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        if (lane == 0) partial[blockIdx.x] = acc;
    }
}

// 第二趟：一个 block 把所有 partial 加起来
__global__ void reduce_final(const float* __restrict__ partial, float* out, int m) {
    __shared__ float warp_sum[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    float acc = 0.f;
    for (int i = tid; i < m; i += blockDim.x) acc += partial[i];
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    if (lane == 0) warp_sum[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        acc = (lane < (int)(blockDim.x >> 5)) ? warp_sum[lane] : 0.f;
        for (int offset = 16; offset > 0; offset >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        if (lane == 0) *out = acc;
    }
}

int main(int argc, char** argv) {
    int n = (argc > 1) ? atoi(argv[1]) : (1 << 27);
    bool profile = (argc > 2 && strcmp(argv[2], "profile") == 0);
    size_t bytes = (size_t)n * sizeof(float);
    printf("n=%d  (%.1f MB)\n", n, bytes / 1048576.0);

    std::vector<float> h(n);
    unsigned seed = 42;
    for (int i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        h[i] = (seed >> 8) * (1.0f / 16777216.f);
    }
    double ref = 0;
    for (float v : h) ref += v;

    float *d_x, *d_out, *d_partial;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    int grid12 = (n + BLOCK - 1) / BLOCK;
    int n4 = n / 4;
    int grid3 = 26 * 8;
    int grid3b = (n4 + BLOCK - 1) / BLOCK;      // 每个线程只分到 1 个 float4
    int max_partial = grid12 > grid3 ? grid12 : grid3;
    CUDA_CHECK(cudaMalloc(&d_out, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial, (size_t)max_partial * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h.data(), bytes, cudaMemcpyHostToDevice));

    float gpu = 0.f, gpu_b[1024];
    auto report = [&](const char* name, float ms, float err) {
        printf("%-18s %10.4f ms  %8.1f GB/s  rel_err=%.2e\n", name, ms, bytes / ms / 1e6, err);
    };
    auto run = [&](const char* name, auto launch) {
        CUDA_CHECK(cudaMemset(d_out, 0, 1024 * sizeof(float)));
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(gpu_b, d_out, 1024 * sizeof(float), cudaMemcpyDeviceToHost));
        double sum = 0;
        for (int k = 0; k < 1024; ++k) sum += gpu_b[k];
        gpu = (float)sum;
        double err = fabs(gpu - ref) / ref;
        if (profile) { printf("%-18s rel_err=%.2e\n", name, err); return; }
        report(name, bench_ms(launch), err);
    };

    run("v0_atomic_1addr", [&] {
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
        reduce_v0_atomic<<<grid12, BLOCK>>>(d_x, d_out, n);
    });
    run("v0b_atomic_1024", [&] {
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, 1024 * sizeof(float)));
        reduce_v0b_atomic1024<<<grid12, BLOCK>>>(d_x, d_out, n);
    });
    run("v1_smem", [&] {
        reduce_v1_smem<<<grid12, BLOCK>>>(d_x, d_partial, n);
        reduce_final<<<1, 512>>>(d_partial, d_out, grid12);
    });
    run("v2_shuffle", [&] {
        reduce_v2_shuffle<<<grid12, BLOCK>>>(d_x, d_partial, n);
        reduce_final<<<1, 512>>>(d_partial, d_out, grid12);
    });
    run("v3_gs_f4", [&] {
        reduce_v3_gs_f4<<<grid3, BLOCK>>>((const float4*)d_x, d_partial, n4);
        reduce_final<<<1, 512>>>(d_partial, d_out, grid3);
    });
    // v3b（对照实验）：kernel 一字不改，只是让每个线程只分到 1 个 float4
    run("v3b_f4_1load", [&] {
        reduce_v3_gs_f4<<<grid3b, BLOCK>>>((const float4*)d_x, d_partial, n4);
        reduce_final<<<1, 512>>>(d_partial, d_out, grid3b);
    });

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_partial));
    return 0;
}
```

</details>

<details>
<summary>softmax.cu</summary>

```cuda
#include "bench.h"
#include <cmath>
#include <cstring>
#include <vector>

constexpr int BLOCK = 256;
constexpr int MAX_PER = 32;      // 每个线程最多缓存 32 个数 -> cols <= 8192

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

// 所有线程都拿到 block 级的和：每个 warp 各自把 shared 里的 warp 部分和再归约一遍（冗余，但不用第二次 __syncthreads）
__device__ __forceinline__ float block_sum_all(float v) {
    __shared__ float warp_val[BLOCK / 32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) warp_val[wid] = v;
    __syncthreads();
    v = (lane < BLOCK / 32) ? warp_val[lane] : 0.f;
    v = warp_sum(v);
    return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ float block_max_all(float v) {
    __shared__ float warp_val[BLOCK / 32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) warp_val[wid] = v;
    __syncthreads();
    v = (lane < BLOCK / 32) ? warp_val[lane] : -INFINITY;
    v = warp_max(v);
    return __shfl_sync(0xffffffffu, v, 0);
}

// ---- v0：三趟 ----
__global__ void row_max_kernel(const float* x, float* rowmax, int cols) {
    const float* row = x + (size_t)blockIdx.x * cols;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) m = fmaxf(m, row[j]);
    m = block_max_all(m);
    if (threadIdx.x == 0) rowmax[blockIdx.x] = m;
}
__global__ void exp_sum_kernel(const float* x, const float* rowmax, float* e, float* rowsum, int cols) {
    const float* row = x + (size_t)blockIdx.x * cols;
    float* er = e + (size_t)blockIdx.x * cols;
    float m = rowmax[blockIdx.x];
    float s = 0.f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = expf(row[j] - m);
        er[j] = v;
        s += v;
    }
    s = block_sum_all(s);
    if (threadIdx.x == 0) rowsum[blockIdx.x] = s;
}
__global__ void scale_kernel(const float* e, const float* rowsum, float* y, int cols) {
    const float* er = e + (size_t)blockIdx.x * cols;
    float* yr = y + (size_t)blockIdx.x * cols;
    float inv = 1.f / rowsum[blockIdx.x];
    for (int j = threadIdx.x; j < cols; j += blockDim.x) yr[j] = er[j] * inv;
}

// ---- v1：一趟，整行缓存在寄存器里 ----
__global__ void softmax_v1_reg(const float* x, float* y, int cols, int per) {
    const float* row = x + (size_t)blockIdx.x * cols;
    float* out = y + (size_t)blockIdx.x * cols;
    float v[MAX_PER];
    float m = -INFINITY;
    for (int k = 0; k < per; ++k) {
        int j = threadIdx.x + k * blockDim.x;          // 相邻线程读相邻元素：访存合并
        v[k] = (j < cols) ? row[j] : -INFINITY;
        m = fmaxf(m, v[k]);
    }
    m = block_max_all(m);
    float s = 0.f;
    for (int k = 0; k < per; ++k) { v[k] = expf(v[k] - m); s += v[k]; }
    s = block_sum_all(s);
    float inv = 1.f / s;
    for (int k = 0; k < per; ++k) {
        int j = threadIdx.x + k * blockDim.x;
        if (j < cols) out[j] = v[k] * inv;
    }
}

int main(int argc, char** argv) {
    int rows = (argc > 1) ? atoi(argv[1]) : 4096;
    int cols = (argc > 2) ? atoi(argv[2]) : 4096;
    bool profile = (argc > 3 && strcmp(argv[3], "profile") == 0);
    int per = (cols + BLOCK - 1) / BLOCK;
    size_t bytes = (size_t)rows * cols * sizeof(float);
    printf("rows=%d cols=%d  (input %.1f MB, %d values cached per thread)\n", rows, cols, bytes / 1048576.0, per);

    std::vector<float> h((size_t)rows * cols);
    unsigned seed = 3;
    for (auto& v : h) { seed = seed * 1664525u + 1013904223u; v = (seed >> 8) * (6.0f / 16777216.f) - 3.f; }

    float *d_x, *d_y, *d_e, *d_rm, *d_rs;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_e, bytes));
    CUDA_CHECK(cudaMalloc(&d_rm, rows * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rs, rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h.data(), bytes, cudaMemcpyHostToDevice));

    std::vector<float> got((size_t)rows * cols);
    auto check = [&](const char* name) {
        CUDA_CHECK(cudaMemcpy(got.data(), d_y, bytes, cudaMemcpyDeviceToHost));
        double err = 0, sum_dev = 0;
        for (int r = 0; r < 64; ++r) {                 // 前 64 行和 CPU double 版对拍
            double m = -1e300, s = 0;
            for (int j = 0; j < cols; ++j) m = fmax(m, (double)h[(size_t)r * cols + j]);
            for (int j = 0; j < cols; ++j) s += exp((double)h[(size_t)r * cols + j] - m);
            for (int j = 0; j < cols; ++j)
                err = fmax(err, fabs((double)got[(size_t)r * cols + j] - exp((double)h[(size_t)r * cols + j] - m) / s));
        }
        for (int r = 0; r < 64; ++r) {                 // 每行和应为 1
            double s = 0;
            for (int j = 0; j < cols; ++j) s += got[(size_t)r * cols + j];
            sum_dev = fmax(sum_dev, fabs(s - 1.0));
        }
        printf("%-10s max_abs_err=%.3e  max|rowsum-1|=%.3e\n", name, err, sum_dev);
    };

    auto v0 = [&] {
        row_max_kernel<<<rows, BLOCK>>>(d_x, d_rm, cols);
        exp_sum_kernel<<<rows, BLOCK>>>(d_x, d_rm, d_e, d_rs, cols);
        scale_kernel<<<rows, BLOCK>>>(d_e, d_rs, d_y, cols);
    };
    auto v1 = [&] { softmax_v1_reg<<<rows, BLOCK>>>(d_x, d_y, cols, per); };

    if (profile) { v0(); CUDA_CHECK(cudaDeviceSynchronize()); v1(); CUDA_CHECK(cudaDeviceSynchronize()); return 0; }

    v0(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize()); check("v0_3pass");
    v1(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize()); check("v1_1pass");

    float ms0 = bench_ms(v0), ms1 = bench_ms(v1);
    // 有效带宽按「必要字节数」算：读一遍 x + 写一遍 y
    printf("v0_3pass  %10.4f ms   v1_1pass  %10.4f ms   speedup x%.2f\n", ms0, ms1, ms0 / ms1);
    printf("effective BW (2x bytes): v0 %.1f GB/s   v1 %.1f GB/s\n", 2.0 * bytes / ms0 / 1e6, 2.0 * bytes / ms1 / 1e6);

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_e); cudaFree(d_rm); cudaFree(d_rs);
    return 0;
}
```

</details>

<details>
<summary>gemm.cu</summary>

```cuda
#include "bench.h"
#include <cmath>
#include <cublas_v2.h>
#include <vector>

constexpr int TILE = 32;                       // v1
constexpr int BM = 64, BN = 64, BK = 8;        // v2 / v3 的 block tile
constexpr int TM = 4, TN = 4;                  // 每个线程算 TM x TN 个输出

// v0：每个线程算 1 个输出元素，直接读全局内存
__global__ void gemm_v0_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}

// v1：shared memory tiling，每个线程仍只算 1 个输出
__global__ void gemm_v1_smem(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.f;
    for (int t = 0; t < K; t += TILE) {
        As[threadIdx.y][threadIdx.x] = A[row * K + t + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t + threadIdx.y) * N + col];
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    C[row * N + col] = acc;
}

// v2：寄存器 tiling，每个线程算 TM x TN = 4x4 个输出（block tile 64x64，16x16 个线程）
__global__ void gemm_v2_regtile(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];
    int t = threadIdx.x;
    int tx = t % 16, ty = t / 16;
    int blockRow = blockIdx.y * BM, blockCol = blockIdx.x * BN;
    float acc[TM][TN] = {};
    for (int t0 = 0; t0 < K; t0 += BK) {
        int ar = t / BK, ac = t % BK;             // A tile：256 个线程每个搬 2 个
        As[ar][ac]      = A[(blockRow + ar) * K + t0 + ac];
        As[ar + 32][ac] = A[(blockRow + ar + 32) * K + t0 + ac];
        int br = t / BN, bc = t % BN;             // B tile：每个搬 2 个
        Bs[br][bc]      = B[(t0 + br) * N + blockCol + bc];
        Bs[br + 4][bc]  = B[(t0 + br + 4) * N + blockCol + bc];
        __syncthreads();
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[ty * TM + i][k];
            #pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[k][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
            C[(blockRow + ty * TM + i) * N + blockCol + tx * TN + j] = acc[i][j];
}

// v3：float4 向量化 + A 转置存 shared + padding
__global__ void gemm_v3_vec(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float AsT[BK][BM + 4];            // AsT[k][row]
    __shared__ float Bs[BK][BN + 4];
    int t = threadIdx.x;
    int tx = t % 16, ty = t / 16;
    int blockRow = blockIdx.y * BM, blockCol = blockIdx.x * BN;
    float acc[TM][TN] = {};
    for (int t0 = 0; t0 < K; t0 += BK) {
        if (t < 128) {                           // 每个线程搬 1 个 float4：前 128 个搬 A，后 128 个搬 B
            int r = t >> 1, c4 = (t & 1) * 4;
            float4 v = *reinterpret_cast<const float4*>(A + (blockRow + r) * K + t0 + c4);
            AsT[c4 + 0][r] = v.x; AsT[c4 + 1][r] = v.y;
            AsT[c4 + 2][r] = v.z; AsT[c4 + 3][r] = v.w;
        } else {
            int u = t - 128, r = u >> 4, c4 = (u & 15) * 4;
            *reinterpret_cast<float4*>(&Bs[r][c4]) =
                *reinterpret_cast<const float4*>(B + (t0 + r) * N + blockCol + c4);
        }
        __syncthreads();
        for (int k = 0; k < BK; ++k) {
            float4 a = *reinterpret_cast<const float4*>(&AsT[k][ty * TM]);
            float4 b = *reinterpret_cast<const float4*>(&Bs[k][tx * TN]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
            C[(blockRow + ty * TM + i) * N + blockCol + tx * TN + j] = acc[i][j];
}

int main(int argc, char** argv) {
    int M = (argc > 1) ? atoi(argv[1]) : 1024;
    int N = M, K = M;
    bool profile = (argc > 2 && strcmp(argv[2], "profile") == 0);
    double flops = 2.0 * M * N * K;
    printf("M=N=K=%d  (%.2f GFLOP, each matrix %.0f MB)\n", M, flops / 1e9, M * (double)K * 4 / 1048576);
    size_t bytes = (size_t)M * K * sizeof(float);
    size_t bytesC = (size_t)M * N * sizeof(float);

    std::vector<float> hA((size_t)M * K), hB((size_t)K * N);
    unsigned seed = 7;
    auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return ((seed >> 8) * (1.0f / 16777216.f) - 0.5f); };
    for (auto& v : hA) v = rnd();
    for (auto& v : hB) v = rnd();

    float *d_A, *d_B, *d_C, *d_Cref;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));
    CUDA_CHECK(cudaMalloc(&d_Cref, bytesC));
    CUDA_CHECK(cudaMemcpy(d_A, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, hB.data(), bytes, cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    cublasCreate(&handle);
    float alpha = 1.f, beta = 0.f;
    // 行主序的 A(M,K) B(K,N) C(M,N)，按列主序读就是 A'(K,M) B'(N,K) C'(N,M)；
    // 要的 C' = B' x A'，所以两个算子都不转置，维度是 (N, M, K)
    auto cublas_run = [&] {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B, N, d_A, K, &beta, d_Cref, N);
    };
    cublas_run();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> ref((size_t)M * N);
    CUDA_CHECK(cudaMemcpy(ref.data(), d_Cref, bytesC, cudaMemcpyDeviceToHost));
    double refmax = 0;
    for (float v : ref) refmax = fmax(refmax, fabs((double)v));

    std::vector<float> got((size_t)M * N);
    auto run = [&](const char* name, auto launch, dim3 grid, dim3 block, bool is_cublas = false) {
        auto once = [&] {
            CUDA_CHECK(cudaMemset(d_C, 0, bytesC));
            if (is_cublas) { cublas_run(); CUDA_CHECK(cudaMemcpy(d_C, d_Cref, bytesC, cudaMemcpyDeviceToDevice)); }
            else launch<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
        };
        once();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_C, bytesC, cudaMemcpyDeviceToHost));
        double err = 0;
        for (size_t i = 0; i < got.size(); ++i) err = fmax(err, fabs((double)got[i] - ref[i]));
        if (profile) { printf("%-12s max_abs_diff=%.3e (ref max |C| = %.3f)\n", name, err, refmax); return; }
        float ms = bench_ms([&] { if (is_cublas) cublas_run(); else launch<<<grid, block>>>(d_A, d_B, d_C, M, N, K); });
        printf("%-12s %10.4f ms  %8.2f TFLOPS   max_abs_diff=%.3e\n", name, ms, flops / ms / 1e9, err);
    };

    run("v0_naive", gemm_v0_naive, dim3((N + 15) / 16, (M + 15) / 16), dim3(16, 16));
    run("v1_smem", gemm_v1_smem, dim3(N / TILE, M / TILE), dim3(TILE, TILE));
    run("v2_regtile", gemm_v2_regtile, dim3(N / BN, M / BM), dim3(256));
    run("v3_vec", gemm_v3_vec, dim3(N / BN, M / BM), dim3(256));
    run("cublas", gemm_v0_naive, dim3(1), dim3(1), true);

    // 理论 occupancy：每个 kernel 在每个 SM 上最多能同时驻留几个 block（不依赖 ncu）
    if (!profile) {
        int nb = 0, grid12 = (N + 15) / 16 * ((M + 15) / 16), grid1 = (N / TILE) * (M / TILE), grid23 = (N / BN) * (M / BM);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gemm_v0_naive, 256, 0);
        printf("blocks/SM: v0=%d (grid %d)  ", nb, grid12);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gemm_v1_smem, TILE * TILE, 0);
        printf("v1=%d (grid %d)  ", nb, grid1);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gemm_v2_regtile, 256, 0);
        printf("v2=%d (grid %d)  ", nb, grid23);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gemm_v3_vec, 256, 0);
        printf("v3=%d (grid %d)\n", nb, grid23);
        printf("one wave = 26 SM x blocks/SM; waves = grid / wave\n");
    }

    cublasDestroy(handle);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_Cref);
    return 0;
}
```

</details>

<details>
<summary>ref_torch.py</summary>

```python
"""PyTorch 原生实现的参考数字：torch.sum / torch.softmax / torch.matmul（在 infra 环境里跑）"""
import statistics
import time

import torch

torch.manual_seed(0)
print("torch", torch.__version__, "|", torch.cuda.get_device_name(0))
print("allow_tf32(matmul) =", torch.backends.cuda.matmul.allow_tf32)


def bench(fn, iters=50, warmup_ms=300):
    torch.cuda.synchronize()
    t0 = time.time()
    i = 0
    while True:
        fn()
        torch.cuda.synchronize()
        if (i >= 9 and (time.time() - t0) * 1e3 >= warmup_ms) or i >= 19999:
            break
        i += 1
    ts = []
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(iters):
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


# ---- reduce ----
for n in (1 << 22, 1 << 27):
    x = torch.rand(n, device="cuda")
    out = torch.empty(1, device="cuda")
    ms = bench(lambda: torch.sum(x, dim=0, out=out))
    print(f"torch.sum   n={n:>9}  {ms:10.4f} ms  {n * 4 / ms / 1e6:8.1f} GB/s")
    del x, out
    torch.cuda.empty_cache()

# ---- softmax ----
for rows, cols in ((1024, 1024), (4096, 4096)):
    x = torch.randn(rows, cols, device="cuda")
    out = torch.empty_like(x)
    ms = bench(lambda: torch.softmax(x, dim=-1, out=out))
    nbytes = rows * cols * 4
    print(f"torch.softmax {rows}x{cols:<5} {ms:10.4f} ms  effective {2 * nbytes / ms / 1e6:8.1f} GB/s")
    del x, out
    torch.cuda.empty_cache()

# ---- matmul ----
for m in (1024, 2048, 4096):
    a = torch.randn(m, m, device="cuda")
    b = torch.randn(m, m, device="cuda")
    c = torch.empty(m, m, device="cuda")
    ms = bench(lambda: torch.matmul(a, b, out=c))
    print(f"torch.matmul {m}^3  {ms:10.4f} ms  {2 * m**3 / ms / 1e9:8.2f} TFLOPS")
    del a, b, c
    torch.cuda.empty_cache()
```

</details>

---

## 附录 B · ncu 速查（命令和指标名**未验证**，权限开了之后先对一遍）

ncu 在 `~/miniconda3/envs/infra/bin/ncu`，2026.2.1。下面的命令和指标名是按 Nsight Compute 的通用写法给的；第一步先确认指标在这块卡上存在：

```bash
ncu --query-metrics | grep -E "^dram__throughput|^sm__throughput|^l1tex__data_bank"
```

### 四条够本周用的命令

```bash
# 1) 总览：每个 kernel 一张 Speed Of Light + Occupancy 小表，直接打到终端
ncu --set basic ./bench_reduce 134217728 profile

# 2) 只看关心的指标（逗号分隔，不要加空格）
ncu --metrics gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed ./bench_reduce 134217728 profile

# 3) 只抓名字匹配的 kernel，限前 2 次 launch
ncu -k "regex:v3" --launch-count 2 --set basic ./bench_reduce 134217728 profile

# 4) 存成报告文件，留到第 5 周用 GUI 看
ncu --set full -o ncu/reduce_v3 ./bench_reduce 134217728 profile
```

### 指标名 → 回答什么问题

| 指标 | 回答什么 | 用在哪个 kernel |
| --- | --- | --- |
| `gpu__time_duration.sum` | 跑了多久 | 全部 |
| `dram__throughput.avg.pct_of_peak_sustained_elapsed` | HBM 带宽用了几成 → 是不是 memory-bound | reduce、softmax、GEMM |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` | SM 吞吐用了几成 → 是不是 compute-bound | GEMM |
| `sm__warps_active.avg.pct_of_peak_sustained_active` | 实际 occupancy | reduce v2、GEMM v1 |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` | warp 有多少时间在等 global memory | reduce v2 |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` | 一共发了几次 global load | GEMM v0 vs v1 |
| `l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio` | 每次请求碰了几个 32 B 的 sector（合并度，理想 4.0） | 访存合并 |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`、`..._st.sum` | shared memory 的 bank conflict 次数 | GEMM v2 |
| `launch__registers_per_thread`、`launch__shared_mem_per_block_static` | 寄存器、shared 用量 | GEMM 全部 |

### 三个坑

- **ncu 默认锁频**（`--clock-control base`），它报的 Duration 比你 event 量的大。比趋势、比百分比，别比绝对值
- **每个 kernel 会被重放几十遍**（`--set full` 更多）。所以一定要用 `profile` 模式，每个 kernel 只 launch 一次
- **GUI**：`.ncu-rep` 要用 Nsight Compute 的图形界面打开。WSL 里 `ncu-ui` 需要 WSLg；或者拷到 Windows 用 2026.1 的界面打开 —— 但 WSL 这份是 2026.2.1 生成的，旧版能不能打开**未验证**。打不开就看终端输出，本周够用

---

## 附录 C · Windows / MSVC 路线（留作对照，不建议本周用）

第 2 周附录里那套 `export PATH=...` 的写法我这次在 Git Bash 里没跑通（`nvcc fatal : Cannot find compiler 'cl.exe' in PATH`）。走 `vcvars64.bat` 是通的，实测可编可跑：

```bat
@echo off
call "E:\LenovoSoftstore\Install\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d E:\LLM\7-Study\Generative-AI-Studies\Inference\ai-infra\plan-c\w3-cuda
nvcc -arch=sm_120 -Xcompiler -utf-8 -O3 -o bench_gemm.exe gemm.cu -lcublas
```

存成 `.bat` 双击或在命令行里跑。Windows 侧的 ncu 在：

```
C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.1.0\target\windows-desktop-win7-x64\ncu.exe
```

同一个权限错误它也会报（实测），开了权限之后两侧应该都能用。要用的话记住 Windows 的数字比 WSL 慢 10–15%，别跨侧比。
