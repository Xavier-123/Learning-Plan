# 第 6 周 · Attention 变体与 KV Cache · 详细自学清单

> 上游文档：`../../PLAN-C-底座与算子学习路线.md`（「第 6 周 · Attention 变体与 KV Cache」一节）
> 上周：`../w5-nsight/README.md`（nsys 的路径、非管理员用法那里已经踩平，本周 D4 直接拿来抓 kernel）
> 节奏：10-12 小时，分 7 天。工作日 1-1.5h/天，周末 4-5h/天。
> 本周目标：
> 1. 给一个模型 config，推导它每个 token 的 KV 字节数，说出 MHA / GQA / MQA / MLA 各自省在哪、代价是什么
> 2. 手推 online softmax，用纯 PyTorch 复现 FlashAttention 的分块循环，说清它省的是**哪部分** HBM 读写、**没有**改变什么
> 3. 画出 block table，讲清 PagedAttention 消除了哪两类显存浪费
> 4. 顺着 vLLM V1 源码走一遍「调度器分配块 → worker 写 KV → kernel 按 block table 读」，并解释自定义算子注册解决了什么
>
> 本周**不写 CUDA / Triton kernel**、**不启动 vLLM 服务**。kernel 的「循环结构」全部用 PyTorch eager 算子拼出来验证数学；真 kernel 只用 nsys 看它的 grid 长什么样。
> 标注说明：带「实测」的数字、报错原文，都是 2026-12-25 在你本机 **Windows `swift` 环境**实际跑出来的；没带的是通用讲解或规格书数字。脚本都在本目录，每段「实测输出」都能原样重跑（数字会抖，见「开工前」第 5 条）。

## 开工前必须先看清的六件事

### 1. 计划里让你跑的 `Level 6` 脚本只有一段注释，没有代码（实测）

```bash
$ wc -l "../../vllm-demo/Level 6 - 自定义核心算子与缓存机制.py"
12 ../../vllm-demo/Level 6 - 自定义核心算子与缓存机制.py
```

12 行全是 docstring：没有 `import`、没有注册任何算子。所以计划里「跑通它，解释它注册的自定义算子解决了什么问题」这一条**照原样做不了**。本周用 D6 替代：

- 读 vLLM 真实的注册代码：`vllm/model_executor/layers/attention/attention.py:847-930`、`vllm/utils/torch_utils.py:1028-1090`
- 跑 `d6_custom_op.py`：把 D3 的 FlashAttention 注册成自定义算子，逐条验证「注册」到底解决了什么（Dynamo 追图、`mutates_args`、调度开销、CUDA Graph）

### 2. 本地 vLLM 是 V1-only 的快照；计划和书上给的路径是 V0 的

`vllm-Guide/vllm/` 是 2026-12-22 的 main（commit `9ad071aadc`，`__version__ = "dev"`）。实测：

```bash
$ ls vllm-Guide/vllm/vllm/core/block_manager.py vllm-Guide/vllm/vllm/attention
ls: cannot access 'vllm-Guide/vllm/vllm/core/block_manager.py': No such file or directory
ls: cannot access 'vllm-Guide/vllm/vllm/attention': No such file or directory
```

计划里说的「读 `block_manager`」、书 §9.3.2 / §9.8 的阅读路线都是 V0 的目录结构。对照表（概念没变，文件名全换了）：

| V0（书 / 计划里的说法） | 本地 V1 快照里去哪找 | 管什么 |
| --- | --- | --- |
| `vllm/core/block_manager.py`（`BlockSpaceManager`） | `vllm/v1/core/kv_cache_manager.py` | 每个请求这一步要几块、能复用几块 |
| —— | `vllm/v1/core/block_pool.py`（`BlockPool`） | 全局物理块池 + 空闲队列 + 哈希表 |
| `vllm/core/block/…`（各种 allocator） | `vllm/v1/core/single_type_kv_cache_manager.py` + `kv_cache_coordinator.py` | 按注意力类型找前缀命中、做写时复制 |
| —— | `vllm/v1/core/kv_cache_utils.py` | 块、空闲队列（双向链表）、链式哈希 |
| `vllm/attention/layer.py`、`vllm/attention/ops/paged_attn.py` | `vllm/model_executor/layers/attention/attention.py` + `vllm/v1/attention/ops/` | 注意力层入口、Triton decode kernel |

D6 里有带行号的阅读顺序。

### 3. SDPA 没有 FlashAttention 后端；`enable_gqa=True` 和「多后端白名单」都有坑（实测）

```
FLASH_ATTENTION      判定 不可用，跑不起来（RuntimeError）  原因：Torch was not compiled with flash attention.
EFFICIENT_ATTENTION  判定 可用，跑得起来
CUDNN_ATTENTION      判定 可用，跑得起来（只收 fp16 / bf16）
MATH                 判定 可用（纯 PyTorch 算子拼出来的，永远能跑，但不是融合 kernel）
```

先看正确写法，再看三个坑。坑的共同点是「你以为在跑融合 kernel，其实不是」（decode：B=2，S=16384，32 个 Q 头 / 4 个 KV 头，K/V 共 67 MB）：

| 写法 | 实际发生了什么 |
| --- | --- |
| `sdpa_kernel([FLASH, CUDNN, EFFICIENT])` | 列表是**白名单，不是优先级**。调度器按自己的优先级选了 mem-efficient（实测 kernel 名 `fmha_cutlassF…`），和 `[CUDNN, EFFICIENT]` 的结果一样；只有 `sdpa_kernel([CUDNN_ATTENTION])` 才真跑 cuDNN |
| `sdpa_kernel([CUDNN_ATTENTION])` + `enable_gqa=True` | **0.239 ms，280 GB/s**，1 个融合 kernel，额外显存 0.1 MiB ✅ |
| `enable_gqa=True`，不限定后端 | **11.3 ms，5.9 GB/s** —— 掉进 MATH 后端：`direct_copy×5, gemv×2, softmax×1, bfloat16_copy×2`，K/V 被复制展开，额外显存 **1668 MiB** ❌ |
| `sdpa_kernel([EFFICIENT_ATTENTION])` + `enable_gqa=True` | 直接报 `No available kernel` |

**对你现有代码的影响**：`../../attn_opt_and_chunked_prefill.py` 的 `fused_flash_attention()`（第 56-104 行）用的正是第一行那种写法，所以它在你机器上跑的是 mem-efficient，不是注释里期望的 FlashAttention，也不是列表里排第二的 cuDNN。D1 实测同一形状下 mem-efficient 的 decode 比 cuDNN 慢 1.7-2.6 倍。改法一行：`sdpa_kernel([SDPBackend.CUDNN_ATTENTION])`。本周脚本里所有 SDPA 调用都只开 cuDNN。

### 4. 显存超了不会 OOM，会悄悄溢到系统内存（实测）

`d0_vram_fallback.py`：两个张量 `b.copy_(a)`，总占用逐档往上加：

| 总占用 | 占 8123 MiB | 拷贝带宽 |
| --- | --- | --- |
| 4.0 GiB | 51% | 314.9 GB/s |
| 6.0 GiB | 76% | 315.6 GB/s |
| 7.0 GiB | 88% | 315.8 GB/s |
| 7.6 GiB | 96% | **168.6 GB/s** |
| 8.0 GiB | 101% | **109.2 GB/s** |
| 8.6 GiB | 108% | **72.9 GB/s** |

一次 OOM 都没有 —— Windows 上的驱动把放不下的页换到系统内存，程序不报错，只是慢 3-4 倍。**「跑通了」不等于「没超」**。规则：`torch.cuda.max_memory_allocated()` 的峰值压在 7.1 GiB（约 90%）以内。D3 里 naive 注意力在 S=16384 时峰值 8448 MiB，就是悄悄溢出了（实测 1187 ms），脚本里加了 `safe_to_run()` 把这一行跳掉。

### 5. 计时抖动很大：只在同一次运行内比较

同一个脚本相邻两次运行，数字能差 2 倍（D5 的 PyTorch 按块循环一次 275 ms、一次 468 ms；D6 的 eager 一步 85 ms / 104 ms）。规律：

- **相对关系稳定**（谁比谁快几倍），**绝对值不稳定**。所以所有结论都是「同一次运行内 A vs B」，README 里给区间的地方就是两次运行的两个端点。
- 计时前看一眼有没有别的进程占着卡：`nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`。我自己被一个没杀干净的 Python 进程（PID 33148）污染过一轮数字，慢了 2.5 倍。
- 开头跑两个 sanity：4096³ 的 BF16 GEMM 应该在 4.4-4.5 ms（≈31 TFLOPS；状态差时 24-28），2 GiB 拷贝 ≈ 13.6 ms。不对就先别计时。

### 6. 工具可用性：nsys 能用、ncu 仍要管理员、Windows 没有 Triton

| 工具 | 状态（实测） | 本周怎么用 |
| --- | --- | --- |
| nsys | 可用，**不需要管理员**。路径 `C:/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe`（计划里写的少了一层 `target-windows-x64`） | D4：`--trace=cuda` 抓 kernel，`stats --report cuda_gpu_trace` 看 grid |
| ncu | 仍需管理员（第 4 周的 `ERR_NVGPUCTRPERM`） | 本周用不到 |
| Triton / inductor | Windows `swift` 里没装（`ModuleNotFoundError: No module named 'triton'`），`torch.compile(backend="inductor")` 报 `TritonMissing` | D6 只验证 Dynamo（`backend="eager"`）和函数化（`backend="aot_eager"`）两层 |
| WSL `infra` | 可达，有 Triton | 本周不需要；vLLM 的 Triton kernel 只读不跑 |

## 环境基线（Windows `swift` 实测，2026-12-25）

```
torch 2.13.0+cu132 | NVIDIA GeForce RTX 5060 Laptop GPU | cc 12.0 | 26 个 SM | L2 32 MB | 显存 8123 MiB
```

本周反复要用到的数字（第 4 周测的 + 本周 D0 / D6 新测的）：

| 量 | 值 | 本周哪里用 |
| --- | --- | --- |
| HBM 带宽（拷贝） | 315 GB/s（纯读 342-368） | decode 下限 = KV 字节 ÷ 315 GB/s |
| BF16 GEMM 峰值 | 30-31 TFLOPS | prefill 的 roofline 上限（D3 的 cuDNN 贴着它） |
| L2 | 32 MB | 工作集 < 32 MB 时带宽读数虚高（D4 第 4 段会撞上） |
| SRAM / SM | 100 KB（A100 160 KB，H100 228 KB） | FlashAttention 的 Q 块大小上限（D3 第 4 段） |
| 一次 eager 算子调用的 CPU 开销 | ≈ 21-24 µs（`x * 2`） | 「PyTorch 拼出来的 kernel」为什么慢 |
| CUDA Graph 里相邻 kernel 的间隔 | ≈ 1.2 µs | 录图能省掉什么、省不掉什么（D6 第 4 段） |

SDPA 默认 kernel：`fmha_cutlassF_bf16_aligned_64x128_rf_sm80`（mem-efficient / CUTLASS）。cuDNN 的 kernel 名：prefill 是 `cudnn_generated_fort_native_sdpa_sm120_flash_fprop_f16_knob_3_64x64x128`，decode 是 `…_sm80_flash_fprop_wmma_f16_knob_35_16x128x128_1x4x1_cga1x1x1_kernel0_0`。

## Day 0 · 环境体检 + 抓 config（30 分钟）

```bash
conda activate swift
cd E:/LLM/7-Study/Generative-AI-Studies/Inference/ai-infra
python -X utf8 plan-c/w6-attention-kv-cache/d0_sdpa_backends.py     # 约 1 分钟：SDPA 后端 / enable_gqa / D6 的依赖
python -X utf8 plan-c/w6-attention-kv-cache/d0_vram_fallback.py     # 约 1 分钟：亲眼看一次显存溢出
python -I -X utf8 plan-c/w6-attention-kv-cache/d0_fetch_configs.py  # 从 HF 拉 10 个模型的 config.json 到 _dl/
```

三个注意：

- 控制台是 GBK，中文输出必须带 `-X utf8`，否则表格全是乱码
- `d0_fetch_configs.py` 下载的 `config.json` 是外部数据，落在 `_dl/<model>/` 里；读它的 Python 用 `-I`（不把当前目录塞进 `sys.path`），脚本本身不放在那个目录里
- Llama-3-8B 是 gated 仓库，拉不到；D1 表里那一行按官方 config 手填（L32, H32, KV8, d128）

**`d0_sdpa_backends.py` 实测输出**（第 4 段，节选）：

```
--- KV 头 4 个（每 8 个 Q 头共享一个 KV 头）；K/V 共 67 MB，按 315 GB/s 读一遍要 0.213 ms
enable_gqa=True，不限定后端               11.305 ms     5.9 GB/s  额外显存峰值 1668.1 MiB  误差 1.2e-04  kernels {'direct_copy': 5, 'gemv': 2, 'softmax': 1, 'bfloat16_copy': 2}
enable_gqa=True + 只许 cuDNN             0.239 ms   280.3 GB/s  额外显存峰值    0.1 MiB  误差 1.5e-04  kernels {'cudnn': 2}
--- KV 头 1 个（每 32 个 Q 头共享一个 KV 头）；K/V 共 17 MB，按 315 GB/s 读一遍要 0.053 ms
    expand 视图的 shape (2, 32, 16384, 128)，stride (2097152, 0, 128, 1)（头那一维是 0）
enable_gqa=True，不限定后端               10.500 ms     1.6 GB/s  额外显存峰值 1572.1 MiB  误差 1.2e-04  kernels {'direct_copy': 5, 'gemv': 2, 'softmax': 1, 'bfloat16_copy': 2}
enable_gqa=True + 只许 cuDNN             0.220 ms    76.1 GB/s  额外显存峰值    0.3 MiB  误差 1.5e-04  kernels {'cudnn': 2}
expand 视图，不限定后端                       1.088 ms    15.4 GB/s  额外显存峰值    0.0 MiB  误差 1.5e-04  kernels {'fmha': 1}
expand 视图 + 只许 mem-efficient              1.078 ms    15.6 GB/s  额外显存峰值    0.0 MiB  误差 1.5e-04  kernels {'fmha': 1}
expand 视图 + 只许 cuDNN                       0.538 ms    31.2 GB/s  额外显存峰值    0.0 MiB  误差 1.5e-04  kernels {'cudnn': 1}
```

第 5 段的结论：`torch.library.custom_op` / `opcheck` / `torch._dynamo.explain` 都有；`torch.compile` 的 `eager`、`aot_eager` 能跑，`inductor` 跑不起来（`TritonMissing`）。

---

## 每天的时间分配

| 天 | 时长 | 内容 | 类型 |
| --- | --- | --- | --- |
| Day 0 | 30min | 环境体检、显存溢出演示、抓 10 个模型的 config | 跑 |
| D1 | 1.5h | MHA / GQA / MQA / MLA：结构、KV 显存推导、decode 带宽实测、权重吸收 | 读 + 跑 + 算 |
| D2 | 1.5h | Online softmax：手推 + 纯 PyTorch 分块实现对账 + 两段 merge | 读 + 写 |
| D3 | 2.5h | **FlashAttention（★ 本周主项目）**：分块循环、因果跳块、HBM 流量手算 | 写 + 跑 + 算 |
| D4 | 1.5h | FlashDecoding：split-KV 的三种合并、nsys 看 cuDNN 的 grid | 跑 |
| D5 | 2h | PagedAttention：两类浪费、block table、分块 decode、写时复制 | 跑 + 读 |
| D6 | 2h | vLLM V1 源码主线（块分配 → kernel）+ 自定义算子注册（Level 6 的替代） | 读 + 跑 |
| D7 | 1h | 画 block table、回顾、笔记、面试题自测 | 写笔记 |

合计 12.5 h；要压到 10 h 看「时间不够怎么砍」。

---

## D1 · 四种注意力变体：结构、KV 显存、带宽（1.5h）

### 要搞懂

**KV Cache 公式**（接第 4 周 D3）：`每 token 字节 = 2 × L × n_kv × d_h × dtype字节`（K、V 各一份）。四种变体改的都是 `n_kv × d_h` 这一项：

| 变体 | 结构 | 每 token 每层缓存的元素数（d=128） | 相比 MHA | 代价 |
| --- | --- | --- | --- | --- |
| MHA | 每个 Q 头配自己的 K、V 头 | `2 × n_h × d` = 32768 | 1× | KV 显存最大 |
| GQA | `n_kv = n_h / g`，同组 Q 头共享一个 KV 头 | `2 × n_kv × d`（n_kv=8：2048） | 省 `n_h / n_kv` 倍 | 质量略降；**kernel 必须原生支持分组**才能同时省带宽 |
| MQA | `n_kv = 1`，全部 Q 头共享 | `2 × d` = 256 | 省 `n_h` 倍 | 质量降得多；训练不稳定 |
| MLA | 缓存低秩潜向量 `c_kv`（512）+ 解耦的 RoPE key（64），不解压 | `512 + 64` = 576 | 比同规格 MHA 小 57 倍、比 GQA-8 还小 | score 的乘加数是 MHA 的 3 倍；需要专门的 kernel |

**GQA 的等价写法**：`kv_head = q_head // g`。不复制 K/V 的算法是把 Q 头按所属组重排成 `[B, n_kv, g, S, d]` 再做 einsum；vLLM 的 Triton kernel 里就是一行 `cur_kv_head = cur_head // kv_group_num`。

**MLA 的权重吸收**（DeepSeek-V2 论文 §2.1.1，d1 第 4 段用 float64 验证）：K 的非 RoPE 部分 = `W_UK · c_kv`，所以 `q_nope · (W_UK c_kv) = (W_UK^T q_nope) · c_kv` —— 把上投影矩阵乘到 Q 上，就不用把每个历史 token 的 `c_kv` 解压成 128 个头。同理 V 侧：`(P · c_kv) · W_UV`。算 score 的乘加数从 192（d_nope + d_rope）变成 576（d_c + d_rope），**FLOPs 3 倍，但 HBM 上每个 token 只读 576 个数** —— decode 是访存受限，这笔买卖划算。

### 跑这个

```bash
conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d1_variants.py          # 全跑，第 3 段约 2.5 GB 显存
conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d1_variants.py 4        # 只跑 MLA
```

| 段 | 看什么 | 对应代码 |
| --- | --- | --- |
| 1 | GQA / MQA 三种写法数值一致（展开版 / 分组 einsum / `enable_gqa`） | `sec1` 里的 `attn_grouped` |
| 2 | 7 个真实模型的 KV/token，和同规格 MHA 比 | `sec2` |
| 3 | decode 一步读多少 KV、实测多久、折成有效带宽 | `sec3` 的 `decode_grouped` |
| 3b | `enable_gqa=True` 在这个 torch 里到底跑了哪些 kernel | `sec3b` |
| 4 | MLA 显式展开 vs 权重吸收的恒等式 | `sec4` |

### 实测输出

第 1 段：

```
GQA (KV=4，每组 2 个 Q 头)
   展开版 vs 分组版 最大绝对误差 : 6.557e-07        展开版 vs SDPA 最大绝对误差 : 4.172e-07
   K、V 张量合计  32768 B；若 Q 头各存一份是  65536 B → KV 只剩 0.500
MQA (KV=1，8 个 Q 头共享)
   展开版 vs 分组版 最大绝对误差 : 9.537e-07        展开版 vs SDPA 最大绝对误差 : 4.768e-07
   K、V 张量合计   8192 B；若 Q 头各存一份是  65536 B → KV 只剩 0.125
```

第 2 段：

```
模型                       KV/token      同规格 MHA      省  4K×B16    32K×B1
Qwen2.5-0.5B              12288 B      86016 B    7.0×    0.75 GiB    384.0 MiB
Qwen2.5-7B                57344 B     401408 B    7.0×    3.50 GiB   1792.0 MiB
Qwen3-8B                 147456 B     589824 B    4.0×    9.00 GiB   4608.0 MiB
Mistral-7B-v0.1          131072 B     524288 B    4.0×    8.00 GiB   4096.0 MiB
Llama-3-8B（手填）           131072 B     524288 B    4.0×    8.00 GiB   4096.0 MiB
DeepSeek-V2-Lite          31104 B     221184 B    7.1×    1.90 GiB    972.0 MiB
DeepSeek-V3 / R1          70272 B    3997696 B   56.9×    4.29 GiB   2196.0 MiB
```

第 3 段（B=8，L=16384，32 个 Q 头，d=128，BF16；「有效 GB/s」= KV 字节 ÷ 实测时间）：

| 变体 | 实现 | KV 字节 | 实测 ms | 有效 GB/s | 额外显存峰值 | /理想 |
| --- | --- | --- | --- | --- | --- | --- |
| MHA | 展开成 MHA 再算 | 2.147 GB | 6.550 | 327.9 | 40 MiB | 1.04× |
| MHA | 分组循环（不复制） | 2.147 GB | 6.148 | 349.3 | 40 MiB | 1.11× |
| MHA | SDPA mem-efficient | 2.147 GB | 10.277 | 209.0 | 0.2 MiB | 0.66× |
| MHA | SDPA cuDNN | 2.147 GB | 5.883 | 365.0 | 0.2 MiB | 1.16× |
| GQA | 展开成 MHA 再算 | 0.537 GB | 17.348 | 30.9 | **2088 MiB** | 0.10× |
| GQA | 分组循环（不复制） | 0.537 GB | 6.526 | 82.3 | 12 MiB | 0.26× |
| GQA | **SDPA cuDNN + enable_gqa** | 0.537 GB | **1.502** | 357.4 | 0.2 MiB | 1.13× |
| MQA | 展开成 MHA 再算 | 0.067 GB | 16.035 | 4.2 | 2088 MiB | 0.01× |
| MQA | 分组循环（不复制） | 0.067 GB | 9.294 | 7.2 | 1.6 MiB | 0.02× |
| MQA | **SDPA cuDNN + enable_gqa** | 0.067 GB | **0.218** | 307.8 | 0.2 MiB | 0.98× |

理想下限分别是 6.817 / 1.704 / 0.213 ms（KV 字节 ÷ 315 GB/s）。上一次运行这组数字是 MHA 6.8 / 6.8 / 17.5 / 6.7 ms，GQA 21.3 / 6.9 / 1.7 ms，MQA 20.4 / 9.7 / 0.3 ms —— 绝对值变了，排序没变。

第 3b 段（B=1，抓 kernel 名）：

```
K、V 本身 64 MiB（8 个 KV 头）；若展开成 32 个 Q 头各一份 = 256 MiB
enable_gqa=True（不限定后端）            5.787 ms   峰值    898.0 MiB   kernels: direct_copy×5, gemv×2, softmax×1, bfloat16_copy×2
enable_gqa=True + 限定 cuDNN             0.281 ms   峰值      0.1 MiB   kernels: cudnn×2
手工 repeat_interleave 后再 SDPA          3.456 ms   峰值    256.0 MiB   kernels: direct_copy×2, fmha×1
```

第 4 段（float64）：

```
score   显式 vs 吸收 最大绝对误差 : 4.974e-14
softmax 显式 vs 吸收 最大绝对误差 : 7.550e-15
output  显式 vs 吸收 最大绝对误差 : 6.661e-15
   显式：算一个 score 乘加 d_nope + d_rope = 192 个数；但每个历史 token 都要先把 c_kv 解压成 16×(d_nope+d_v) = 4096 个数
   吸收：算一个 score 乘加 dc + d_rope = 576 个数，FLOPs 是显式的 3.00 倍；换来 HBM 上每个 token 只读 512+64 个数
```

### 读法：三条

1. **显存省了 ≠ 带宽省了。** 「分组循环」不复制 K/V，但每个组员各扫一遍 K/V：GQA 的时间（6.5 ms）和 MHA（6.1 ms）一样。只有 kernel 原生支持分组（cuDNN 那一行），时间才随 KV 字节等比例下降。
2. **融合 kernel 贴着带宽上限。** cuDNN 三行都在 308-365 GB/s，和纯读带宽（342-368）一个量级；mem-efficient 在 decode 形状上只有 cuDNN 速度的 38-57%（两次运行）。
3. **MLA 的卖点是「接近 MHA 的质量 + 比 GQA-8 还省」**，不是最小（MQA 更小）。吸收是精确恒等（误差 1e-14），不是近似。

### 验收

- 不看表，写出 Qwen2.5-7B 的 KV/token：`2 × 28 × 4 × 128 × 2 = 57344 B`；说出相比 MHA 省 `28 / 4 = 7` 倍
- 解释为什么「分组循环」省显存不省时间，以及 kernel 要为此做什么
- 默写 MLA 吸收的两条恒等式，并说出为什么 decode 时 3 倍 FLOPs 反而划算

### 配套阅读

- 书籍《第 4 章》§4.3.1（MQA）、§4.3.2（GQA）、§4.3.3（MLA）
- 书籍《第 5 章》§5.5（KV 压缩总览）
- 知识库 `4. 推理优化篇.md`「MQA / GQA」一节

---

## D2 · Online softmax：FlashAttention 的地基（1.5h）

**为什么先做这个**：计划里说得很对 —— 分块 online softmax 是理解 FlashAttention 的最快路径。D3 的 kernel 只是把今天的递推式搬进两层循环。

### 要搞懂

**三趟 softmax** 的问题不在 FLOPs，在读写的趟数：求 max 读一遍、exp 读一遍、求和读一遍、归一化再读一遍。分数矩阵 `S` 是 `S × S` 的，放不进 SRAM，每一趟都得落 HBM。

**online softmax**（Milakov & Gimelshein 2018）只维护两个标量：到目前为止的最大值 `m` 和指数和 `l`。每来一块：

```
m_new = max(m_old, 块内 max)
α     = exp(m_old − m_new)                 ← 修正因子：旧的 l 是按 m_old 算的，要缩放到 m_new
l_new = α · l_old + Σ exp(s − m_new)
```

FlashAttention 多带一个累加器 `acc`（未归一化的输出），同样乘 α：

```
acc_new = α · acc_old + Σ exp(s − m_new) · v        最终 out = acc / l
```

**两段合并**（D4 的 FlashDecoding、D5 的分块 decode 都要用）：各段的 `l` 是相对**各自的** max 算的，合并前必须换算到同一个 max：

```
m = max(m1, m2)
l = exp(m1 − m) · l1 + exp(m2 − m) · l2
o = ( exp(m1 − m) · l1 · o1 + exp(m2 − m) · l2 · o2 ) / l
```

vLLM 用的是等价的 LSE（log-sum-exp）写法：`lse = m + log l`，见 `vllm/v1/attention/ops/triton_merge_attn_states.py:166-206`（论文 arXiv 2501.01005 §2.2）。

### 跑这个

```bash
conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d2_online_softmax.py
```

脚本在 CPU 上跑（`dev = "cpu"`）：循环体里有 `.item()` 同步，放 GPU 上只会更慢。先自己拿笔跟着第 2 段的追踪表算一遍，再读 `online_softmax()` 的 10 行循环。

### 实测输出

```
1. 三趟 softmax vs 流式 softmax
chunk=        1  最大绝对误差 4.441e-16  最大元素的相对误差 0.00e+00  m=136.881  l=1.0143e+00
chunk=        7  最大绝对误差 4.441e-16  …
chunk=     1000  最大绝对误差 4.441e-16  …
chunk=  1000000  最大绝对误差 4.441e-16  …

2. 追踪表：x = [1 2 3 | 4 5 6 | 7 8]，chunk=3（拿笔跟着算一遍）
 块 元素          块内 max    新 m  α=e^(m_old-m_new)       l（累积后）
 0 [1, 2, 3]        3.0    3.0           0.000000     1.503215
 1 [4, 5, 6]        6.0    6.0           0.049787     1.578055
 2 [7, 8]           8.0    8.0           0.135335     1.581446
softmax(x)[0] = 0.000577   torch.softmax(x)[0] = 0.000577

3. 两段合并：merge((m1,l1,o1),(m2,l2,o2)) 与 LSE 写法
整段直接算                 : -1.9186611176
merge 两段（(m,l) 写法）   : -1.9186614752   误差 3.58e-07
merge 两段（LSE 写法）     : -1.9186614752   误差 3.58e-07
merge 两段（在 7 处切开）  : -1.9186614752   误差 3.58e-07

4. 三个反例
4a 去掉修正因子 α（块内 max 直接当全局 max）: 最大绝对误差 4.909e-01  ← 新块 max 更大时，旧累积没有被缩放，结果偏大
4b 不减 max 直接 exp：e^{max} = e^136.9 = inf
4c 平移不变性：softmax(x+1000) == softmax(x)? True

HBM 视角：
  三趟 softmax   : 读 x 4 遍（max / exp / sum / 归一化），写 2 遍（e、out）
  online softmax : 读 x 1 遍、写 out 1 遍 —— 前提是 (m, l) 留在寄存器里
```

### 读法

- **分块大小不影响结果**（4 种 chunk 误差都是 4.4e-16，一个 ulp）。这就是「FlashAttention 和朴素注意力数学等价」的证据，D3 第 1 段会再验一遍完整的注意力。
- **α 是整个算法的灵魂**：追踪表里 α = e^(3−6) = 0.0498、e^(6−8) = 0.135，每来一块新 max，旧累积就被缩一次。去掉它误差 0.49。
- 误差 3.58e-07 是 fp32 的 merge 噪声；整段直接算和分块算的区别只在舍入顺序。

### 验收

- 拿笔算追踪表的第 3 行：为什么 l 是 1.581446？
- 不看公式写出 `merge((m1, l1, o1), (m2, l2, o2))`，并说出**漏掉「把各段 `l` 换算到同一个 max」那一步**会发生什么（D4 第 2 段会让你亲眼看一次）

### 配套阅读

- 同目录笔记 `onlineSoftmax 如何更新已计算的 s_i.md`、`Softmax 的数值稳定性问题.md`、`思想的本质：一个全局计算能被增量化.md`
- 书籍《第 4 章》§4.2.1 的 online softmax 部分

---

## D3 · FlashAttention：分块循环、因果跳块、HBM 手算（2.5h，★ 本周主项目）

### 要搞懂

三个关键词对应三层：

| 关键词 | 做什么 | 省了什么 |
| --- | --- | --- |
| **Tiling** | 外层循环逐块加载 Q（`Br` 行），内层循环逐块加载 K/V（`Bc` 行），`S = Q Kᵀ` 只在 SRAM 里存在一小块 | **峰值显存**：`S × S` → `S × Br`（D3 第 2 段实测 528 MiB → 18.8 MiB） |
| **Online softmax** | 每个块只带 `(m, l, acc)` 三个状态往前走，不需要先看完一整行再归一化 | 让 tiling 成为**可能**（不然分块算不出 softmax） |
| **Kernel fusion** | matmul → softmax → matmul 在一个 kernel 里完成，中间结果不落 HBM | **HBM 流量**：`4S² + 4SD` → `3SD + 2S²D/Br`（D3 第 4 段） |

**它没有改变的**：
- **数学**：输出和朴素注意力逐元素相同（D3 第 1 段；fp32 下误差 2.4e-06）
- **FLOPs**：还是 `4·S²·d`（因果减半）。FlashAttention 是 IO 优化，不是算法加速 —— 所以 prefill 仍是 compute-bound，实测 cuDNN 跑在 28-32 TFLOPS，贴着这张卡的 GEMM 峰值
- **decode**：Q 只有 1 行时外层循环只有一次，分块没有可并行的东西 —— 那是 D4 的事

**HBM 流量手算**（单头、元素个数，D=128）：朴素实现读 Q、K、V 写 O 是 `4SD`，再把 `S` 写出去读回来、`P` 写出去读回来是 `4S²`。FlashAttention 至少读一遍 Q、K、V 写一遍 O（`3SD`），加上 K/V 被每个 Q 块重读一遍（`2S²D/Br`）。`Br` 受 FA1 论文的 SRAM 约束：`Br·D + 2·Bc·D + Br·Bc ≤ M`，所以 `Br` 越大越省 —— 这就是 Θ(N²d²/M) 里 M 在分母上的含义。

**因果跳块**：query 第 `i` 行只看 key 的前 `i+1` 个。Q 块 `i` 只需要内层循环到 `j < i + Br`，右下方的块整块不算；只有压在对角线上的块要 mask。

### 跑这个

```bash
conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d3_flash_attention.py        # 全跑，5-10 分钟（第 3、4 段是发射开销主导的，看机器状态）
conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d3_flash_attention.py 125    # 时间不够：只跑第 1、2、5 段，不到 1 分钟
```

主项目就是 `flash_attention()`（第 83-122 行，40 行）。先自己从 D2 的递推式出发写一遍，再对照：

```python
for i in range(0, S, Br):                      # 外层：这一块 Q 进「SRAM」
    m_i, l_i, acc = -inf, 0, 0
    for j in range(0, j_end, Bc):              # 内层：这一块 K/V 进「SRAM」
        s = (qi @ kj.transpose(-1, -2)).float() * scale
        if causal and j + Bc > i:              # 只有压在对角线上的块要 mask
            s = s.masked_fill(...)
        m_new = torch.maximum(m_i, s.amax(dim=-1))
        alpha = torch.exp(m_i - m_new)
        p = torch.exp(s - m_new[..., None])
        l_i = l_i * alpha + p.sum(dim=-1)
        acc = acc * alpha[..., None] + p.to(v.dtype) @ vj
        m_i = m_new
    out[:, :, i:i + Br] = acc / l_i[..., None]
```

### 实测输出

第 1 段（最大绝对误差，括号里是相对最大输出的误差；参考 = fp32 朴素实现，被测的都是 BF16）：

| 形状 | 因果 | PyTorch 分块版 | mem-efficient | cuDNN | BF16 朴素 |
| --- | --- | --- | --- | --- | --- |
| B2 H8 S300 D128 | 否 | 5.58e-03 (6.3e-03) | 2.03e-03 (2.3e-03) | 2.04e-03 (2.3e-03) | 9.17e-03 (1.0e-02) |
| B2 H8 S300 D128 | 是 | 1.10e-02 (3.3e-03) | 8.04e-03 (2.4e-03) | 8.04e-03 (2.4e-03) | 1.36e-02 (4.1e-03) |
| B2 H8 S1024 D128 | 是 | 9.81e-03 (2.5e-03) | 8.06e-03 (2.0e-03) | 8.06e-03 (2.0e-03) | 1.30e-02 (3.3e-03) |
| B1 H16 S515 D64 | 是 | 9.89e-03 (2.8e-03) | 7.20e-03 (2.0e-03) | 7.20e-03 (2.0e-03) | 1.36e-02 (3.9e-03) |
| B2 H4 S768 D128，GQA | 是 | 9.70e-03 (3.4e-03) | `No available kernel` | 7.39e-03 (2.6e-03) | 1.40e-02 (4.9e-03) |
| B1 H8 S4096 D128，**fp32** | 是 | **2.38e-06 (4.5e-07)** | — | — | — |

BF16 下所有实现都在几 e-3（bf16 只有 8 位尾数，这是 dtype 的上限；几列在同一个量级 = 在舍入噪声内一致）。最后一行 fp32 才是「FlashAttention 不做任何近似」的直接证据。

第 2 段（峰值显存增量 MiB，B=1，H=8，D=128，BF16，因果）：

| S | `S × S` 分数矩阵 | BF16 朴素 | PyTorch 分块版 | mem-efficient | cuDNN |
| --- | --- | --- | --- | --- | --- |
| 2048 | 64.0 | 132.0 | 10.8 | 4.0 | 4.0 |
| 4096 | 256.0 | 528.0 | 18.8 | 8.0 | 8.0 |
| 8192 | 1024.0 | 2112.0 | 34.8 | 16.0 | 16.0 |
| 16384 | 4096.0 | 跳过（预计 8448 MiB；实测过一次，靠系统内存兜底才跑完，1187 ms） | 66.8 | 32.0 | 32.0 |

朴素版每翻一倍长度显存涨 4 倍（`S²`），分块版涨 2 倍（`S × Br`）。纯 PyTorch 分块版的峰值就是最大的那一块中间量 `[H, Br, Bc]`，和 S 几乎无关。

第 3 段（耗时 ms，B=1，H=8，D=128，BF16，因果；括号里是有效 TFLOPS）：

| S | GFLOPs | BF16 朴素 | PyTorch 分块版 | mem-efficient | cuDNN | SDPA 默认 |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 2.1 | 0.550 (3.9T) | 42.3 (0.1T) | 0.238 (9.0T) | 0.124 (17.3T) | 0.232 (9.2T) |
| 2048 | 8.6 | 3.256 (2.6T) | 110.0 (0.1T) | 0.777 (11.1T) | 0.365 (23.5T) | 0.774 (11.1T) |
| 4096 | 34.4 | 13.57 (2.5T) | 561.2 (0.1T) | 2.742 (12.5T) | 1.199 (28.7T) | 2.742 (12.5T) |
| 8192 | 137.4 | 52.97 (2.6T) | 1589.8 (0.1T) | 10.47 (13.1T) | 4.338 (31.7T) | 10.53 (13.1T) |
| 16384 | 549.8 | 跳过 | 6883.7 (0.1T) | 43.32 (12.7T) | 18.66 (29.5T) | 43.21 (12.7T) |

「SDPA 默认」那一列和 mem-efficient 一列相同 —— 印证了「开工前」第 3 条：不限定后端时选的是 mem-efficient。PyTorch 分块版这一列两次运行差 2.5-3 倍（另一次是 14.2 / 49.2 / 180 / 681 / 2593 ms），因为它完全由 CPU 发射开销决定；其余四列两次运行相差基本在 10% 以内。

第 4 段：

```
SRAM 约束 Br·D + 2·Bc·D + Br·Bc ≤ M；K/V 流量 = 2·S²·D/Br，所以 Br 越大越省：
   这张卡 100KB      M =  51200 个 BF16  →  Br 最大  256（Bc=16）
   A100 160KB     M =  81920 个 BF16  →  Br 最大  512（Bc=16）
   H100 228KB     M = 116736 个 BF16  →  Br 最大  512（Bc=16）

      S  naive: 4S²+4SD       这张卡 100KB        A100 160KB        H100 228KB   PyTorch flash ≈6S²
   1024         4718592    1441792 ( 3.3×)    917504 ( 5.1×)    917504 ( 5.1×)       6291456
   4096        69206016   18350080 ( 3.8×)   9961472 ( 6.9×)   9961472 ( 6.9×)     100663296
  16384      1082130432  274726912 ( 3.9×) 140509184 ( 7.7×) 140509184 ( 7.7×)    1610612736
  65536     17213423616 4320133120 ( 4.0×) 2172649472 ( 7.9×) 2172649472 ( 7.9×)   25769803776

分块大小扫描（S=4096，因果，B=1 H=8；结果应全部相同）
   Br    Bc   内层迭代数     耗时 ms   每次迭代   最大绝对误差
   64    64       2080    1996.0      960 µs      1.32e-02
  128    64       1056    1056.3     1000 µs      1.32e-02
  128   128        528     497.5      942 µs      0.00e+00
  256   128        272     310.7     1142 µs      0.00e+00
  256   256        136     149.5     1099 µs      1.39e-02
```

另一次运行扫描里每次迭代约 345 µs（整体快 2.5-3 倍），结论一样：耗时 ∝ 内层迭代数。

第 5 段：

```
全部 (Q块,K块) 组合           : 1024
因果   实际迭代 / 其中要 mask  : 528 / 32      ← 少算 48.4% 的块
```

### 读法：四条

1. **峰值显存小 ≠ 流量小。** PyTorch 分块版的显存和真 kernel 一个量级（66.8 vs 32 MiB），但 HBM 流量是 `6S²`，比朴素还多 —— 每个块都要把 `s`、`p` 落一次 HBM 再读回来。**省流量靠的是 fusion，不是 tiling**，而 fusion 在 eager PyTorch 里做不出来。
2. **所以 PyTorch 分块版慢得离谱**（S=4096 时 561 ms，是 mem-efficient 的 205 倍；另一次运行 180 ms / 66 倍）：每次内层迭代发 16 个小 kernel，eager 下一次算子调用至少 20 µs 的 CPU 开销，一轮迭代就是几百微秒到 1 ms —— 「每次迭代」那一列量的全是发射开销。真 kernel 的一轮内层循环只碰 SRAM。
3. **分块大小不改变结果**（扫描里误差都在 bf16 噪声内），只改变迭代数；真 kernel 里 `Br` 还决定 HBM 流量。
4. **同一份算法，SRAM 从 100 KB 换到 160 KB，HBM 流量再减半。** A100 上的 FlashAttention 调优经验不能照抄到这张 100 KB 的卡上。

### 验收

- 从 D2 的递推式出发，不看代码写出 `flash_attention()` 的循环骨架
- 说出 FlashAttention 省了哪两样（峰值显存、HBM 流量）、没省哪样（FLOPs），以及哪一层靠的是 fusion
- 推一遍因果跳块：S=4096、Br=Bc=128 时内层迭代 528 次、其中 32 次要 mask
- 手算 S=4096、D=128、Br=256 的 HBM 流量，并解释为什么 `Br` 有上限

### 配套阅读

- 同目录笔记 `FlashAttention 只扫一遍.md`、`为什么不把 SRAM 做到很大？.md`
- 书籍《第 4 章》§4.2.1（FA1：tiling + online softmax + IO 复杂度推导）、§4.2.2（FA2：内外循环交换、减少非 matmul FLOPs）；§4.2.3（FA3）只读开头知道差异在哪
- 书籍《第 16 章》§16.2.1（FA kernel 的工程实现）
- 知识库 `4. 推理优化篇.md`「FlashAttention」一节

---

## D4 · FlashDecoding：decode 的并行度从哪来（1.5h）

### 要搞懂

FlashAttention 的 grid 是 `(B, H, ceil(S_q / Br))`。decode 时 `S_q = 1`，第三维是 1：一个 CTA 串行扫完这个头整条 KV。`B × H_kv` 个 CTA 少于 SM 数时，大部分 SM 在闲着。

FlashDecoding（Dao et al. 2023）把 KV 长度也切进 grid：`grid = (B, H_kv, num_splits)`。每段各算各的 online softmax，带出 `(o, l, m)` 三样，最后一个小 merge kernel 合并 —— 就是 D2 的 merge。

**适用区间**（D4 第 4、5 段实测）：只有「KV 短」或「工作项少」时并行度才是瓶颈；KV 一长，带宽先到顶，再切也没用。所以 vLLM 把 `num_splits` 当参数按形状决定。

### 跑这个

```bash
conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d4_flash_decoding.py        # 约 2 分钟
```

```bash
# nsys 抓 cuDNN decode kernel 的 grid（不需要管理员）
NSYS="C:/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe"
PY="E:/LenovoSoftstore/Install/miniconda3/envs/swift/python.exe"
cd E:/LLM/7-Study/Generative-AI-Studies/Inference/ai-infra
"$NSYS" profile --trace=cuda --force-overwrite=true -o "$TEMP/w6_d4" "$PY" -X utf8 plan-c/w6-attention-kv-cache/d4_nsys_target.py
"$NSYS" stats --report cuda_gpu_trace --format csv "$TEMP/w6_d4.nsys-rep" \
    | grep cudnn_generated | awk -F, '{print "grid " $4 "x" $5 "x" $6 ", " $7 " 线程/块"}' | uniq -c
```

第 3、4 段用 CUDA Graph 回放计时（`bench_graph`，第 48-72 行）：decode 的 kernel 只有几十微秒，eager 计时量到的大半是 CPU 在发 kernel。

### 实测输出

第 1 段（CTA 个数 = B × KV 头，括号里是 26 个 SM 的占用上限）：

| 模型（KV 头数） | B=1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B（4） | 4 (15%) | 8 (31%) | 16 (62%) | 32 (100%) | 64 | 128 |
| Llama-3-8B / Qwen3-8B / Mistral-7B（8） | 8 (31%) | 16 (62%) | 32 (100%) | 64 | 128 | 256 |
| MHA（32） | 32 (100%) | 64 | 128 | 256 | 512 | 1024 |

B=1 时 Llama-3-8B 只有 8 个 CTA，最多喂饱 8 个 SM；切成 8 段就是 64 个。

第 2 段（B=1，L=65536，纯 PyTorch 的 split-KV，三种合并的误差；参考输出最大绝对值 0.0262）：

| splits | 每段长度 | `(m, l)` 合并 | LSE 合并 | **只按 `l` 加权（错）** | CTA 数 | PyTorch 实测 ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 65536 | 1.48e-04 | 1.48e-04 | 1.48e-04 | 8 | 4.413 |
| 2 | 32768 | 1.51e-04 | 1.44e-04 | **1.14e-02** | 16 | 3.814 |
| 4 | 16384 | 1.49e-04 | 1.40e-04 | **1.15e-02** | 32 | 4.246 |
| 8 | 8192 | 1.40e-04 | 1.34e-04 | **9.48e-03** | 64 | 3.856 |
| 16 | 4096 | 1.91e-04 | 1.63e-04 | **9.13e-03** | 128 | 4.417 |
| 32 | 2048 | 1.51e-04 | 1.48e-04 | **7.86e-03** | 256 | 3.765 |

同一个头在 `n_splits=2` 时：`(m0, l0) = (4.56, 661)`，`(m1, l1) = (5.44, 279)` —— 两段的局部 max 不同，`l` 的基准就不同。KV 共 268 MB，下限 0.852 ms。

第 3 段（cuDNN decode，L=65536，CUDA Graph 计时）：

| B | KV 字节 | 实测 ms | 有效 GB/s | 相对 B=1 |
| --- | --- | --- | --- | --- |
| 1 | 0.268 GB | 0.767 | 349.9 | 1.00× |
| 2 | 0.537 GB | 1.467 | 366.1 | 1.91× |
| 4 | 1.074 GB | 3.231 | 332.3 | 4.21× |
| 8 | 2.147 GB | 6.245 | 343.9 | 8.14× |
| 16 | 4.295 GB | 12.493 | 343.8 | 16.3× |

第 4 段（cuDNN decode，B=1）：

| L | KV 字节 | GPU µs（Graph） | 有效 GB/s | /理想 | eager µs |
| --- | --- | --- | --- | --- | --- |
| 1024 | 4.2 MB | 19.4 | 216.7 | 0.69× | 151.7 |
| 2048 | 8.4 MB | 21.6 | 389.1 | 1.24× | 143.0 |
| 4096 | 16.8 MB | 27.2 | 616.5 | 1.96× | 148.1 |
| 8192 | 33.6 MB | 48.0 | 699.4 | 2.22× | 148.0 |
| 16384 | 67.1 MB | 206.4 | 325.1 | 1.03× | 214.4 |
| 32768 | 134.2 MB | 383.5 | 350.0 | 1.11× | 390.2 |
| 65536 | 268.4 MB | 754.8 | 355.6 | 1.13× | 762.0 |

（另一次运行 GPU 时间大多在 ±15% 内；差得最多的两行是 L=1024 的 33.8 µs 和 L=16384 的 260 µs / 258 GB/s。）

第 5 段（固定 67 MB 的 KV，只改 KV 头数）：

| KV 头 | L | 每组 Q 头 | GPU µs | 有效 GB/s | /理想 |
| --- | --- | --- | --- | --- | --- |
| 32 | 4096 | 1 | 223.4 | 300.4 | 0.95× |
| 16 | 8192 | 2 | 222.4 | 301.7 | 0.96× |
| 8 | 16384 | 4 | 226.2 | 296.7 | 0.94× |
| 4 | 32768 | 8 | 213.8 | 313.9 | 1.00× |
| 2 | 65536 | 16 | 228.1 | 294.2 | 0.93× |
| 1 | 131072 | 32 | 275.4 | 243.7 | **0.77×** |

（另一次运行：前五行 189-207 µs，KV 头 = 1 时 262 µs。）

nsys 抓到的 grid（每个形状预热 3 次 + 正式 1 次，所以左边是 4）：

```
    4 grid 1x32x1, 128 线程/块        ← decode(1, 32 KV 头, 4096)：B=1 × 32 头，没切
    4 grid 4x8x1                       ← decode(1, 8, 16384)：第 0 维是 4 段
    8 grid 16x2x1                      ← decode(1, 2, 65536)：切 16 段
    4 grid 1x8x4                       ← decode(4, 8, 4096)：batch 在第 0 维，第 2 维 4 段
    4 grid 32x32x1, 288 线程/块        ← prefill(1, 4096)：32×32 个 tile
```

### 读法：四条

1. **只按 `l` 加权是错的。** 第 2 段「只按 `l` 加权」那一列：`splits=1` 时没问题（只有一个 max），切 2 段起误差就到 1e-2，约占输出的四成（参考输出最大才 0.026）。我写这个脚本的第一版就是这么错的。正确做法是先把各段的 `l` 换算到全局 max（或用 LSE）。
2. **PyTorch 层面切 KV 不会更快**（第 2 段最后一列，3.8-4.4 ms，切多少段都差不多；下限 0.852 ms）：这里的矩阵乘是 cuBLAS 的 batched GEMV，本来就按输出元素并行。切分的收益只发生在融合 kernel 里 —— 那里并行的唯一来源是 grid。
3. **KV 够长时带宽先到顶。** L ≥ 16K 时 258-356 GB/s（两次运行），第 3 段 332-366 GB/s，都贴着纯读带宽；B 从 1 到 16 时间线性涨。这时 FlashDecoding 没有用武之地。
4. **短 KV 才是它的主场，但这张卡上量不到收益。** nsys 显示 cuDNN 的 decode kernel **自己就在做 split-KV**：KV 头 32 → 不切；8 → 切 4 段；2 → 切 16 段，总 CTA 数始终是 32 ≥ 26 个 SM，切了的形状后面还跟着一个 `cudnn::fusion::lean_reduction_kernel`（grid 1x32x1，1.0-1.8 µs）负责合并。第 5 段里 KV 头降到 1 时慢 1.24 倍（另一次 1.34 倍），是「工作项太少」唯一露头的地方。

另外两个现象记一下：L ≤ 8K 时「有效 GB/s」超过 HBM（最高 699），因为工作集 ≤ 34 MB，回放时 KV 一直在 32 MB 的 L2 里 —— 第 4 周讲过的 L2 假象；GPU 时间有约 20-30 µs 的地板，而 eager 调用要 150 µs（另一次 185-245 µs），差的 3-5 倍全是 CPU 发 kernel（第 7 周 CUDA Graph 的动机）。

### 验收

- 说出 FlashAttention 的 grid 为什么在 decode 时没有并行度，FlashDecoding 加了哪一维
- 写出 split-KV 的合并公式，并解释为什么不能只按 `l` 加权
- 说出 FlashDecoding 在什么条件下有收益、什么条件下没有，各举一个实测数字

### 配套阅读

- 书籍《第 16 章》§16.2.1 末尾（FlashDecoding 段）、§16.2.2（FlashInfer）
- 知识库 `4. 推理优化篇.md`「FlashDecoding」一节
- vLLM 的实现：`vllm/v1/attention/ops/triton_decode_attention.py:81`（stage 1，第 250 行 `grid = (batch, head_num, NUM_KV_SPLITS)`）、`:691`（stage 2 合并）、`triton_merge_attn_states.py:14`

---

## D5 · PagedAttention：两类浪费、block table、写时复制（2h）

### 要搞懂

**两类显存浪费**（计划的验收项）。论文口径是两类，书里把第一类拆成两种说法：

| 浪费 | 是什么 | 朴素做法里怎么产生 | PagedAttention 怎么消 |
| --- | --- | --- | --- |
| **内部碎片** | 占了位置、没装 KV | 静态分配按 `max_len` 给每个请求留位置，实际只用几百个 token（预留浪费）；按需连续分配时，最后一个 chunk 也没填满 | 按块分配，只在**最后一个没填满的块**里浪费，上限 `block_size − 1` 个 token |
| **外部碎片** | 总空闲够，但找不到一段**连续**空间 | 请求长度各异，释放出来的洞大小不一，新的长请求塞不进；要么搬家，要么失败 | 物理块不需要连续：逻辑上相邻的块在物理上可以散在整个池子里 |

附带的好处（不是「浪费」，但同一个机制带来的）：多个请求可以共享物理块 —— 并行采样 / beam search 共享 prompt 的 KV（写时复制），不同请求共享相同前缀（前缀缓存，链式哈希）。

**block table**：每个请求一张表，第 `j` 项是逻辑块 `j` 对应的物理块号。token `t` 的 KV 落在 `物理块 table[t // block_size]` 的第 `t % block_size` 个位置。kernel 顺着表逐块取，间接寻址只是每次多读一个整数。

**要画的那张图**（D7 交，这里是版式；数字取自 d5 第 2 段实测）：

```
逻辑视角：每个请求以为自己有一段连续的 KV                      物理视角：全局 KV 池，所有请求共用
request 0: [t0 … t15][t16 … t31][t32 … t47][t48 … t63]…
           逻辑块 0    逻辑块 1    逻辑块 2    逻辑块 3
               │           │           │           │
block_table[0] = [ 7,        1,         44,        59,  5, 49, 34, 28, … ]   ← 一行 int32，scheduler 填好、传给 kernel
               │           │           │           │
               ▼           ▼           ▼           ▼
            物理块 #7    物理块 #1   物理块 #44  物理块 #59        （不相邻、顺序乱、和别的请求混在一起）
slot      =  112 … 127    16 … 31     704 … 719   944 … 959        slot = 物理块号 × 16 + 块内偏移

token t 的位置：blk = block_table[b][t // 16]；off = t % 16；slot = blk × 16 + off
```

### 跑这个

```bash
conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d5_paged_attention.py          # 全跑
conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d5_paged_attention.py 1 0.3    # 第 1 段换到达率再看
```

| 段 | 看什么 | 对应代码 |
| --- | --- | --- |
| 1（选做，纯 CPU） | 三种分配方式跑同一批请求：吞吐、碎片失败、利用率 | `Arena`、`simulate()` |
| 2 | 真实张量上的分页 KV：`slot_mapping` 写入、按 block table 间接寻址、分块 decode | `make_paged()` 里的 `paged_decode` |
| 3 | 迷你 block manager：分配、引用计数、写时复制 | `MiniBlockManager` |

第 1 段是纯 CPU 模拟，计划里说「时间紧就只读源码不做模拟器」，砍的时候它第一个走。

### 实测输出

第 1 段（容量 100000 个 token，最长 4096，块大小 16，2000 步，每步平均到达 0.25 个请求）：

```
分配方式                       完成   碎片失败  显存不足   搬家    利用率   占用率    浪费
静态预留（每次占满 MAXLEN）       123      0        0       0     14.6%   94.9%   80.3%
连续按需（像 torch.cat 扩 KV）    497     15        0     62155    53.8%   53.8%    0.0%
分页（块大小 16）               508      0        0       0     58.0%   58.7%    0.7%
```

把到达率调到 0.3：连续分配的碎片失败涨到 56 次、搬家 91014 次，分页仍然是 0 次失败、浪费 0.8%。

第 2 段：

```
请求 0 的 block table（前 8 个逻辑块 → 物理块）   : [7, 1, 44, 59, 5, 49, 34, 28]
请求 0 前 20 个 token 的 slot（物理块×16+块内偏移）: [112, 113, …, 127, 16, 17, 18, 19]
300 个 token 占 19 块 = 304 个位置，最后一块浪费 4 个（最多 块大小-1）
方式 A gather + cuDNN   vs 连续存放参考 : 最大绝对误差 1.14e-03
方式 B 按块循环         vs 连续存放参考 : 最大绝对误差 9.64e-04
物理块全部打乱重排后 方式 B 的误差     : 最大绝对误差 9.64e-04   ← 逻辑块→物理块的映射怎么变都行

decode B=16 L=4096（256 个块/请求，K/V 共 268 MB）；按 315 GB/s 的下限是 0.852 ms
   连续存放 + cuDNN kernel            :  0.8-1.1 ms
   gather 成连续（拷贝一遍 K/V）+ cuDNN:  3.0-3.2 ms   ← 多出来的是把 K/V 读一遍再写一遍
   PyTorch 按块循环（不拷贝）         :    275-468 ms  ← 每个块发 ~10 个小 kernel，共 256 块
```

第 3 段（书 §5.3.1 的例子，8 个物理块，块大小 4）：

```
prefill 之后：       A: block table [0, 1]      B: block table [2]       空闲块 [3, 4, 5, 6, 7]
各自生成几个 token：  A: block table [0, 1, 3]  B: block table [2, 4]   空闲块 [5, 6, 7]
A 结束并释放之后：                            B: block table [2, 4]   空闲块 [5, 6, 7, 0, 1, 3]

并行采样 n=2：S0、S1 共享同一个 prompt
fork 之后：                 S0: [0, 1] 引用 [2, 2]    S1: [0, 1] 引用 [2, 2]
S0 写了一个 token 之后：    S0: [0, 2] 引用 [2, 1]    S1: [0, 1] 引用 [2, 1]   ← 块 1 被共享，谁要写谁搬走
各写各的之后：              块 0 仍然共享（它是满的，没人再往里写）
写时复制发生 1 次；现在占用 3 块，不共享的话两个样本各存一份要 4 块
```

### 读法：三条

1. **三种分配方式被同一个到达率和容量约束**，差别全在「能同时装下多少」和「浪费多少」：静态预留池子 95% 被占住却只有 15% 装着 KV（内部碎片）；连续分配一个位置都不浪费，但空闲的位置是碎的，占用率卡在 54%，还有 15 次碎片失败（外部碎片）；分页浪费不到 1%、0 次碎片失败，只会因为池子真的满了而失败。
2. **block table 是逻辑地址 → 物理地址的那一层翻译。** 第 2 段把所有物理块打乱重排、只改表，输出一个数都不变。真实的 kernel 里这张表就是多读的一个整数。
3. **「先 gather 成连续再调普通 kernel」不是 PagedAttention。** 它多一遍 K/V 的读写（3 ms vs 0.8 ms）；真正的 PagedAttention kernel 在一个 CTA 里顺着表循环。PyTorch 按块循环慢两三个数量级（275-468 ms），原因和 D3 一样：每个块都从 CPU 重新发 kernel。

### 验收

- 计划的验收项：**讲清 PagedAttention 解决了哪两类显存浪费**，每类各举一个第 1 段里的数字
- 画出 block table 示意图，标出 token `t` → 逻辑块 → 物理块 → slot 的三步
- 说出写时复制的触发条件（最后一块没满 **且** 被别人共享）和 vLLM 里对应的函数

### 配套阅读

- 书籍《第 5 章》§5.2.1（静态分配的三种浪费）、§5.2.2、§5.3.1（分页 + A/B 两个请求的例子）、§5.3.2（block table + kernel 伪代码）、§5.3.3（写时复制）、§5.3.4、§5.4（RadixAttention）、§5.6.1（APC）
- 书籍《第 16 章》§16.2.3（Paged KV kernel）
- 知识库 `4. 推理优化篇.md`「PagedAttention」「前缀缓存」两节
- 论文：Efficient Memory Management for LLM Serving with PagedAttention（Kwon et al., SOSP'23）§3、§4.1-4.2

---

## D6 · vLLM V1 源码主线 + 自定义算子注册（2h）

上午读源码（约 1 小时），下午跑 `d6_custom_op.py`（约 1 小时）。

### 要搞懂：一个请求的 KV 是怎么从调度器走到 kernel 的

```
scheduler（CPU）                                     worker（GPU）
────────────────────                                 ────────────────────────────────────────────
KVCacheManager.allocate_slots(req, num_new_tokens)   model_runner.execute_model()
  ├ get_computed_blocks       前缀命中几块              ├ BlockTables：把各请求的 block table 拼成一张 [B, max_blocks] 的表
  ├ allocate_new_blocks       新 token 需要几块          ├ compute_slot_mappings：block_id × block_size + offset
  └ cache_blocks              把写满的块登记进哈希表     ├ reshape_and_cache：新算出的 K/V 按 slot 写进池子
                                                     └ attention kernel：顺着 block table 逐块读
```

### 读这个（本地 `vllm-Guide/vllm/`，带行号）

按这个顺序读，每个文件只读「读什么」那一列，别通篇读：

| 顺序 | 位置 | 读什么 | 带着这个问题 |
| --- | --- | --- | --- |
| 1 | `vllm/v1/core/kv_cache_manager.py:519` `allocate_slots` | 先读 docstring：568-600 行的块布局图、606-613 行的三个阶段；然后函数体里只跟 5 个调用：`get_num_blocks_to_allocate`（:685）、空闲块检查（:699-740）、`remove_skipped_blocks`（:718）、`allocate_new_computed_blocks` / `allocate_new_blocks`（:763、:772）、`cache_blocks`（:805） | 一个请求这一步需要的块 = 哪几部分之和？ |
| 2 | 同文件 `:406` `get_computed_blocks` | 最大命中长度为什么是 `prompt_len − 1` | 为什么要留最后一个 token 重算？（算 logits 需要它的输出） |
| 3 | `vllm/v1/core/block_pool.py:109` `BlockPool` | `get_new_blocks`（:704）、`touch`（:816）、`free_blocks`（:840，注意 863-873 行：没进哈希表的块 LIFO 放回队头、缓存块 FIFO 放队尾）、`evict_blocks`（:877） | 引用计数归零的块为什么不直接复用？ |
| 4 | `vllm/v1/core/kv_cache_utils.py` | `KVCacheBlock`（:159）、`FreeKVCacheBlockQueue`（:247，第 2 周手写过的双向链表）、`hash_block_tokens`（:746） | 链式哈希 `hash(父块哈希, 本块 token_ids, extra_keys)` 为什么要带父块？ |
| 5 | `vllm/v1/core/single_type_kv_cache_manager.py` | `FullAttentionManager.find_longest_cache_hit`（:886，注释「A missing block implies every later block misses too」）、`_apply_cow`（:605） | 写时复制时谁拿新块？（要写的那个请求） |
| 6 | `vllm/v1/worker/gpu/block_table.py` | `BlockTables`（:34）、`compute_slot_mappings`（:242）和它调的 kernel（:347） | slot_mapping 就是 d5 第 2 段那个 `blk × 16 + off` |
| 7 | `vllm/v1/attention/ops/triton_decode_attention.py:81` | 114-161 行：grid 三个下标、`cur_kv_head = cur_head // kv_group_num`、按 block table 取物理块；192-199 行：online softmax 更新；250 行的 grid | 和 d5 的 `paged_decode` 逐行对上 |
| 8 | `vllm/v1/kv_cache_interface.py` | `compute_layer_kv_cache_shape_bytes`（:436）、`create_kv_cache_views`（:496）、`MLAAttentionSpec`（:657） | MLA 的 KV 池为什么和普通注意力形状不一样？ |

配套测试（读源码读不确定时看测试最快）：`tests/v1/core/test_single_type_kv_cache_manager.py`、`test_kv_cache_utils.py`、`test_prefix_caching.py`。

### 跑这个：自定义算子注册

```bash
conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d6_custom_op.py        # 约 2 分钟
```

脚本把 D3 的 `flash_attention` 注册成算子，三种方式：直接调 / `torch.library.custom_op` / vLLM 的 `Library.define + impl`（`direct_register_custom_op`，照抄 `vllm/utils/torch_utils.py:1028`）。

### 实测输出

第 1 段：

```
A 直接调 Python 函数 fa(q, k, v)              最大绝对误差 5.87e-03
B torch.ops.w6.flash_attention(q, k, v)        最大绝对误差 5.87e-03
C torch.ops.w6v.flash_attention(q, k, v)       最大绝对误差 5.87e-03
   B: w6::flash_attention(Tensor q, Tensor k, Tensor v, bool causal=False) -> Tensor
torch.library.opcheck：B、C 四项测试（schema / autograd / faketensor / aot_dispatch_dynamic）全部 SUCCESS
```

第 2 段（`torch._dynamo.explain`，输入 `[1, 8, 512, 64]`，块 128×128）：

```
A 直接调 Python 函数     图 1 个，断点 0 处，节点  365 个，追图 1.03 s
B 调用注册后的算子        图 1 个，断点 0 处，节点    1 个，追图 0.07 s
   A 的节点里出现最多的：getitem×72, mul×48, matmul×32, sub×32, exp×32, add×32
```

第 3 段（原地写入输出的算子，`torch.compile(backend="aot_eager")`）：

```
声明了 mutates_args=['output']        eager 正确，torch.compile 后 正确
没声明 mutates_args=()                eager 正确，torch.compile 后 错误（output 还是全 0，没有任何报错）
   opcheck 能提前抓到它：Argument output is not defined as mutable but was mutated
```

第 4 段：

```
4a. 每次调用 CPU 侧花多少微秒（算子是 x*2，GPU 侧几乎没有工作）
   直接调 Python 函数                       23.4 µs
   torch.library.custom_op 对象            +37 … +59 µs
   torch.ops.w6.dbl(x) / .default(x)       +58 µs
   Library.define/impl（vLLM 的做法）        +8 µs
   eager_bypass 包装（vLLM）                +5 µs（噪声内）

4b. CUDA Graph：decode 一步的 attention（B=1, H=8, L=16384, D=128，K/V 共 67 MB）
   这一步发了 2054 个 kernel（128 次内层循环，每次 16 个左右）；按 315 GB/s 读一遍要 213 µs
   eager（CPU 一个一个发 kernel）            :   85.5 ms      （另一次运行 104 ms）
   CUDA Graph 回放（只重放录好的 kernel）    :    2.56 ms    快 33×，和 cuDNN 的结果一致
   对照：cuDNN 的融合 decode kernel，同样录进图回放:   197 µs
```

### 读法：注册一个自定义算子，解决了五件事

| # | 解决什么 | 证据 | vLLM 里在哪 |
| --- | --- | --- | --- |
| 1 | **给编译器画边界**：Dynamo 不往里追，算子在图里是一个黑盒节点 | 第 2 段：365 个节点 vs 1 个 | vLLM 的注意力后端是 Triton kernel、C++ 扩展、依赖数据的 host 逻辑，Dynamo 追不动，也没必要追 —— kernel 里早就手工融合好了 |
| 2 | **声明原地修改**：函数化需要知道哪个参数会被写 | 第 3 段：没声明 → 写入被**静默丢掉**，不报错 | `attention.py:926` `mutates_args=["output", "output_block_scale"]` |
| 3 | **假实现**：追图 / 导出时只回答「输出长什么样」 | 不写 `register_fake` 直接报 `There was no fake impl registered … This is necessary for torch.compile/export/fx tracing to work` | `attention.py:872` `unified_kv_cache_update_fake` |
| 4 | **保序**：两个都是黑盒的算子之间没有数据依赖，编译器可能调换顺序 | —— | `attention.py:901` 注释：把写 KV 算子返回的假张量作为 `kv_cache_dummy_dep` 传给注意力算子，「creates a data dependency that ensures torch.compile preserves ordering between KV cache update and attention forward」 |
| 5 | **原地写固定地址的输出**：CUDA Graph 要求每次回放地址不变 | 第 4b 段：算子能被录进图 | `vllm/compilation/breakable_cudagraph.py:75` `eager_break_during_capture`：注意力是可断 CUDA Graph 的断点，`In-place output buffer required` |

再加一条工程上的：`torch.library.custom_op` 为了通用性每次调用多几十微秒（第 4a 段），所以 vLLM 自己用 `Library.define + impl`（只多 8 µs 左右），并在 eager 路径上用 `eager_bypass_custom_op`（`torch_utils.py:1069`）直接调原函数 —— 只在 Dynamo 追图时才走算子。

第 4b 段还有一个和 D3 对上的结论：回放的 2.56 ms ≈ 2054 个 kernel × 每个 1.2 µs 的固定间隔。**录图只去掉了 CPU 发射开销，两千多个小 kernel 还在**；融合 kernel 把整个循环塞进一个 CTA，同样的计算只要 197 µs。先融合，再录图。

注意第 2 段只验证到 Dynamo 和函数化两层：这张卡的环境没有 Triton，`inductor` 后端跑不起来，生成代码那一层没验证 —— 不过那一层对自定义算子同样只看 schema。

### 验收

- 计划的验收项：**解释注册的自定义算子解决了什么问题**（上面五条至少说出前三条，并各举一个实测现象）
- 读 `allocate_slots` 的 docstring，说出一个请求这一步要分配的块由哪几部分组成
- 说出 `mutates_args` 漏写会发生什么，以及用什么工具能提前抓到

### 配套阅读

- 书籍《第 9 章》§9.3.2（Block Manager，注意路径是 V0 的）、§9.4.1（PagedAttention 的工程实现）、§9.4.2（Prefix Caching）、§9.8（源码阅读路线）
- 书籍《第 17 章》开头（编译优化与图优化，第 7 周展开）
- PyTorch 官方教程 «Extending PyTorch» 的「Custom Operators» 一节：`torch.library.custom_op` / `register_fake` / `opcheck`
- vLLM 的 `vllm/utils/torch_utils.py:1028-1090`（`direct_register_custom_op`、`eager_bypass_custom_op`）

---

## D7 · 画图、回顾、笔记（1h）

1. **画 block table 示意图**（计划的动手项）：按 D5 的版式自己画一遍，数字换成 d5 第 2 段你跑出来的那一行
2. 把下面 12 个问题的答案写进 `notes.md`
3. 对照计划的验收项自测：GQA 相比 MHA 省多少、PagedAttention 解决哪两类浪费、注册的自定义算子解决什么问题

**12 个问题**（写下来的才算会）：

1. 写出 KV Cache 公式。Qwen3-8B 和 Llama-3-8B 的 KV 头数都是 8，为什么每 token 字节不一样？
2. GQA 相比 MHA 省多少？MLA 相比 GQA-8 呢？各自付出的代价是什么？
3. 「分组循环不复制 K/V」省了显存，为什么没省时间？kernel 要为此做什么？
4. 写出 online softmax 的递推式。`α` 是干什么的？去掉它会怎样？
5. 写出两段 `(m, l, o)` 的合并公式。为什么不能只按 `l` 加权？
6. FlashAttention 省了哪两样、没省哪样？哪一样靠 tiling、哪一样靠 kernel fusion？
7. 这张卡的 SRAM 是 100 KB，A100 是 160 KB。同一个 FlashAttention 在两者上的 HBM 流量差多少？为什么？
8. 因果掩码下 S=4096、Br=Bc=128 时内层迭代多少次？其中多少次要 mask？
9. FlashAttention 的 grid 在 decode 时为什么没有并行度？FlashDecoding 加了哪一维？什么条件下它没有收益？
10. PagedAttention 解决了哪两类显存浪费？各举一个数字。
11. token `t` 的 KV 在池子里的位置怎么算？写出三步。
12. vLLM 为什么把注意力注册成自定义算子？`mutates_args` 漏写会怎样？

**周日花 20 分钟回顾**（计划里的每周固定动作）：这周哪条从「没听过」变成了「能讲清原理」。

---

## 本周配套阅读清单

书籍路径相对 `E:/LLM/7-Study/Generative-AI-Studies/Inference/llm-inference-book-main/《大模型推理优化：原理、系统与实践》/`：

| 优先级 | 材料 | 读哪部分 | 理由 |
| --- | --- | --- | --- |
| 必读 | 书籍《第 4 章》 | §4.1.1-4.1.3、§4.2.1、§4.2.2、§4.3.1-4.3.3 | 注意力的计算流程与显存瓶颈、FA1/FA2、MQA/GQA/MLA —— 本周的理论底座 |
| 必读 | 书籍《第 5 章》 | §5.2.1-5.2.2、§5.3.1-5.3.4、§5.4、§5.6.1 | 碎片问题、分页、写时复制、RadixAttention、APC |
| 必读 | 书籍《第 16 章》 | §16.2.1-16.2.3 | FA / FlashDecoding / FlashInfer / Paged KV 的 kernel 视角 |
| 必读 | 同目录笔记 4 篇 | `FlashAttention 只扫一遍.md`、`onlineSoftmax 如何更新已计算的 s_i.md`、`Softmax 的数值稳定性问题.md`、`思想的本质：一个全局计算能被增量化.md` | D2、D3 的直觉版讲解，比论文好读 |
| 选读 | 书籍《第 9 章》 | §9.3.2、§9.4.1、§9.4.2、§9.8 | vLLM 的块管理与源码路线（路径按「开工前」第 2 条换成 V1） |
| 选读 | 知识库 `4. 推理优化篇.md` | FlashAttention、FlashDecoding、PagedAttention、MQA/GQA、前缀缓存各节 | 计划指定的素材 |
| 选读 | 书籍《第 4 章》 | §4.2.3、§4.4、§4.5 | FA3、稀疏 / 滑窗 / 线性注意力、Ring Attention —— 知道有这些分支即可 |
| 选读 | 书籍《第 17 章》 | 开头 | 编译优化与图优化，D6 的后半段、第 7 周的前置 |

论文（选读，按需）：FlashAttention（Dao et al. 2022）、FlashAttention-2（2023）、Flash-Decoding（Dao 2023 博客）、PagedAttention（Kwon et al., SOSP'23）、MQA（Shazeer 2019）、GQA（Ainslie et al. 2023）、DeepSeek-V2（MLA）、Efficient GPU KV Cache Management（`merge_attn_states` 用的 LSE 公式，arXiv 2501.01005）。

---

## 本周不做的事

- **不写 CUDA / Triton kernel** —— 第 3 周和之后的专项；本周只用 PyTorch 验证 kernel 里的循环结构
- **不启动 vLLM 服务、不跑 benchmark** —— 第 7 周；本周只读源码 + 用 PyTorch 模拟块管理
- **不做 MLA 的真实 kernel** —— 权重吸收只验代数恒等式；「矩阵吸收后的 MLA kernel」是 FlashInfer / 第 16 章的内容
- **不做 KV Cache 量化** —— 第 4 周算过字节数，实现放在量化专题
- **不推导 FlashAttention 的反向传播** —— 推理用不到
- **不追 cuDNN kernel 内部** —— 只用 nsys 看它 launch 了多大的 grid
- **不在 Windows 上装 Triton** —— D6 只需要 Dynamo 和函数化两层

## 时间不够怎么砍

计划里写着「时间紧，第 6 周只读源码不做模拟器」。真要砍，按这个顺序：

1. **砍 D5 第 1 段**（碎片模拟，纯 CPU）—— 只看 README 里的那张表，记住两类浪费的数字
2. **砍 D4 的 nsys 抓取** —— 只看 README 里那 5 行 grid；split-KV 的数值实验（第 2 段）保留
3. **砍 D3 第 3-5 段**，只跑 `d3_flash_attention.py 12`（第 1、2 段：数值 + 显存，不到 1 分钟）—— 耗时表、分块扫描、因果跳块看 README 里的表就行
4. **砍 D6 第 4 段**（调度开销 + CUDA Graph）—— 第 7 周还会正式讲 CUDA Graph
5. **砍 D1 第 4 段**（MLA 吸收）—— 改成只读 §4.3.3

**绝对保留**：D2 的 online softmax 推导、D3 第 1-3 段（FlashAttention 省了什么没省什么）、D5 第 2-3 段（block table + 写时复制）、D6 的源码主线（`allocate_slots`）和第 2-3 段（自定义算子为什么注册）。这五样是本周的骨架，也是计划三条验收的落点。

## 交付物（提交到 git）

```
plan-c/w6-attention-kv-cache/
├── d0_sdpa_backends.py     环境体检：SDPA 后端、enable_gqa 的坑、D6 的依赖
├── d0_vram_fallback.py     显存溢出到系统内存的演示
├── d0_fetch_configs.py     从 HF 拉 10 个模型的 config.json
├── d1_variants.py          MHA / GQA / MQA / MLA
├── d2_online_softmax.py    online softmax + 追踪表 + merge
├── d3_flash_attention.py   ★ 纯 PyTorch FlashAttention + HBM 手算
├── d4_flash_decoding.py    split-KV 三种合并 + batch / 长度缩放
├── d4_nsys_target.py       给 nsys 用的被测脚本
├── d5_paged_attention.py   碎片模拟 + 分块 decode + 迷你 block manager
├── d6_custom_op.py         自定义算子注册（Level 6 的替代）
├── block_table.md          ★ D7 画的 block table 示意图
└── notes.md                ★ D7 的 12 个问题 + 你的答案
```

`block_table.md` 和 `notes.md` 是本周真正的产出。脚本只是载体 —— **能当场推导、能讲清为什么才是目的**。

## 学完这一周，你应该能回答的面试题

- 给一个模型 config，算出每个 token 的 KV 显存；GQA 相比 MHA 省多少？MQA、MLA 呢？各自的代价是什么？
- MLA 的权重吸收是什么意思？为什么 3 倍 FLOPs 反而更快？
- 写出 online softmax 的递推式。FlashAttention 为什么能分块计算 softmax？
- FlashAttention 为什么快？它省了什么、没省什么？为什么说它是 IO 优化而不是算法优化？
- FlashAttention 的 HBM 访存量是多少？和 SRAM 大小的关系是什么？
- decode 阶段的注意力为什么慢？FlashDecoding 怎么解决？什么情况下它没用？
- split-KV 之后各段的结果怎么合并？为什么必须带上每段的最大值？
- vLLM 的 KV Cache 为什么分块？解决了哪两类显存浪费？块大小怎么选？
- block table 和 slot_mapping 是什么？kernel 怎么用它们？
- 什么是写时复制？什么条件下触发？前缀缓存怎么判断两个请求可以共享块？
- vLLM 为什么把注意力注册成自定义算子？注册时要注意什么？
- CUDA Graph 能解决 decode 的什么问题？它解决不了什么？

## 附录 · 本周所有实测数字速查

（2026-12-25，Windows `swift`，torch 2.13.0+cu132，RTX 5060 Laptop，26 SM，8123 MiB，L2 32 MB）

**环境**

| 项 | 实测 |
| --- | --- |
| SDPA 可用后端 | mem-efficient（CUTLASS，默认）、cuDNN（fp16 / bf16）、MATH；FlashAttention 不可用（`Torch was not compiled with flash attention.`） |
| `enable_gqa=True` 不限定后端 | 掉进 MATH：`direct_copy×5, gemv×2, softmax×1, bfloat16_copy×2`；额外显存 1668 MiB（B=2），慢 47 倍 |
| `sdpa_kernel([FLASH, CUDNN, EFFICIENT])` | 选的是 mem-efficient，不是 cuDNN（列表是白名单） |
| 显存溢出 | 不 OOM；96% 起 168.6 GB/s，101% 109.2，108% 72.9 |
| eager 算子调用开销 | `x * 2` 一次 21-24 µs |
| CUDA Graph 内 kernel 间隔 | ≈ 1.2 µs |
| Triton / inductor | 没装 / `TritonMissing` |

**KV/token（BF16）**

| 模型 | L | KV 头 | d | 类型 | KV/token | 同规格 MHA | 省 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | 24 | 2 | 64 | GQA | 12288 B | 86016 B | 7.0× |
| Qwen2.5-7B | 28 | 4 | 128 | GQA | 57344 B | 401408 B | 7.0× |
| Qwen3-8B | 36 | 8 | 128 | GQA | 147456 B | 589824 B | 4.0× |
| Mistral-7B-v0.1 | 32 | 8 | 128 | GQA（滑窗 4096） | 131072 B | 524288 B | 4.0× |
| Llama-3-8B（手填） | 32 | 8 | 128 | GQA | 131072 B | 524288 B | 4.0× |
| DeepSeek-V2-Lite | 27 | — | c=512, rope=64 | MLA | 31104 B | 221184 B | 7.1× |
| DeepSeek-V3 / R1 | 61 | — | c=512, rope=64 | MLA | 70272 B | 3997696 B | 56.9× |

每层每 token 的元素数：MHA 32768、GQA-8 2048、MLA 576、MQA 256。

**decode 一步的注意力**（B=8，L=16384，d=128，BF16）

| 变体 | KV 字节 | 下限 | cuDNN（+`enable_gqa`） | mem-efficient | 分组循环 | 展开成 MHA |
| --- | --- | --- | --- | --- | --- | --- |
| MHA | 2.147 GB | 6.817 ms | 5.88 ms（365 GB/s） | 10.28 ms | 6.15 ms | 6.55 ms |
| GQA-8 | 0.537 GB | 1.704 ms | 1.50 ms（357 GB/s） | 不可用 | 6.53 ms | 17.3 ms（显存 +2088 MiB） |
| MQA | 0.067 GB | 0.213 ms | 0.22 ms（308 GB/s） | 不可用 | 9.29 ms | 16.0 ms |

**FlashAttention**（B=1，H=8，D=128，因果，BF16；耗时 ms；范围是两次运行的端点）

| S | BF16 朴素 | PyTorch 分块版 | mem-efficient | cuDNN | 峰值显存：朴素 → 分块 → cuDNN（MiB） |
| --- | --- | --- | --- | --- | --- |
| 1024 | 0.45-0.55 | 14-42 | 0.23 | 0.12 | — |
| 2048 | 3.0-3.3 | 49-110 | 0.77 | 0.36-0.37 | 132.0 → 10.8 → 4.0 |
| 4096 | 13.0-13.6 | 180-561 | 2.73-2.74 | 1.20 | 528.0 → 18.8 → 8.0 |
| 8192 | 53 | 681-1590 | 10.4-10.5 | 4.34 | 2112.0 → 34.8 → 16.0 |
| 16384 | 跳过 | 2593-6884 | 40.5-43.3 | 17.7-18.7 | (8448) → 66.8 → 32.0 |

数值一致性：BF16 下各实现和 fp32 朴素实现的误差都在 2e-3 ~ 1.4e-2（bf16 舍入噪声）；fp32、S=4096 时 PyTorch 分块版误差 2.38e-06（相对 4.5e-07）。cuDNN 的有效算力 17-32 TFLOPS，贴着 GEMM 峰值。

HBM 流量（元素个数，D=128）：S=4096 时朴素 69206016、FlashAttention（Br=256）18350080（3.8×）、PyTorch 分块版 100663296。SRAM 100 KB → Br 256；160 KB / 228 KB → Br 512。因果跳块：S=4096、128×128 时 528 次迭代 / 32 次 mask，少算 48.4%。

**FlashDecoding**（cuDNN decode，CUDA Graph 计时）

| 现象 | 数字 |
| --- | --- |
| L=65536，B=1 → 16 | 0.767 → 12.493 ms（另一次 0.804 → 11.638），线性；332-366 GB/s |
| B=1，L=1024 → 65536 | 19.4 → 754.8 µs；约 20-30 µs 的地板；L ≥ 16K 才是 HBM 受限（258-356 GB/s） |
| eager 同一调用 | 143-151 µs（GPU 时间 19-48 µs 时；另一次 186-244 µs） |
| 固定 67 MB，KV 头 32 → 1 | 189-223 → 262-275 µs；只有 KV 头 = 1 时明显慢（慢 1.24-1.34 倍） |
| nsys grid | decode 总 CTA 恒为 32（32 头不切 / 8 头切 4 / 2 头切 16 / B=4 切 4）；prefill 32×32 |

**PagedAttention**

| 现象 | 数字 |
| --- | --- |
| 碎片模拟（到达率 0.25） | 静态：占用 94.9% / 利用 14.6% / 浪费 80.3%；连续：碎片失败 15、搬家 62155、占用 53.8%；分页：0 失败、浪费 0.7%、利用 58.0% |
| decode B=16，L=4096，268 MB | 连续 + cuDNN 0.8-1.1 ms；gather + cuDNN 3.0-3.2 ms；PyTorch 按块循环 275-468 ms |
| 物理块打乱重排 | 输出不变（误差 9.64e-04，和没打乱一样） |

**自定义算子**（D6）

| 现象 | 数字 |
| --- | --- |
| Dynamo 追图 | 直接调 365 个节点 / 1.03 s；注册后 1 个节点 / 0.07 s |
| 漏写 `mutates_args` | eager 正确；`torch.compile` 后输出全 0，不报错；`opcheck` 报 `Argument output is not defined as mutable but was mutated` |
| 每次调用的调度开销 | `custom_op` +35-60 µs；`Library.define/impl` +5-17 µs |
| decode 一步（L=16384） | eager 85-104 ms；CUDA Graph 回放 2.56 ms（2054 个 kernel）；cuDNN 融合 kernel 197-204 µs |

**踩过的坑**

| 现象 | 原因 | 怎么办 |
| --- | --- | --- |
| 中文输出乱码 | 控制台是 GBK | `python -X utf8` |
| 以为在跑 cuDNN，其实是 mem-efficient | `sdpa_kernel` 的列表是白名单，不是优先级 | 只写 `sdpa_kernel([SDPBackend.CUDNN_ATTENTION])` |
| `enable_gqa=True` 很慢、显存暴涨 | 掉进 MATH 后端，K/V 被复制展开 | 同上；MQA 还可以用 stride-0 的 `expand` 视图 |
| mem-efficient + `enable_gqa` 报 `No available kernel` | 这个 torch 的 CUTLASS kernel 不支持分组 | 走 cuDNN |
| cuDNN 报 `Expected … dtype: {Half, BFloat16}` | cuDNN 后端只收 fp16 / bf16 | 小张量验数学时不要限定后端 |
| 脚本「跑通了」但特别慢 | 显存溢出到系统内存，不报 OOM | 看 `max_memory_allocated`，压在 7.1 GiB 以内 |
| 两次运行差 2 倍 | 笔记本功耗 / 频率状态；或有残留进程占卡 | 同一次运行内比较；计时前查 `nvidia-smi --query-compute-apps` |
| split-KV 合并结果错四成 | 只按 `l` 加权，没把各段换算到同一个 max | 先乘 `exp(m_i − m)`，或用 LSE |
| PyTorch 分块 attention 慢得离谱 | 每次内层迭代发十几个小 kernel，全是发射开销 | 这是预期行为；真 kernel 在一个 CTA 里循环。计时时想量 GPU 就用 CUDA Graph |
| D3 的 `flash_attention` 拿去做 decode 只看前 128 个 token | 内层循环上界取的是 Q 的长度（自注意力时和 K 相等） | 按 K 的长度循环（d6 里的 `flash_attention_generic`） |
| 计划里的 nsys 路径找不到 | 少一层 `target-windows-x64` | 用「开工前」第 6 条的完整路径 |
| `torch.compile(backend="inductor")` 报 `TritonMissing` | Windows 没装 Triton | 用 `eager` / `aot_eager` 验证前两层 |
| `torch.allclose(...)` 返回的不是张量 | torch 2.13 里它返回 Python `bool` | 不要再 `.item()` |
| `conda run python -c "多行代码"` 报错 | `conda run` 不支持带换行的参数 | 用 `python.exe` 的绝对路径直接调 |
| d5 被安全扫描提示 `random.Random(seed)` 是弱随机 | 只是为了让模拟结果可复现，不是安全用途 | 无需处理 |
