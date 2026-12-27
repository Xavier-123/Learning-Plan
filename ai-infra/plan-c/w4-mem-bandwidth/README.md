# 第 4 周 · 显存与带宽手算 · 详细自学清单

> 上游文档：`../../PLAN-C-底座与算子学习路线.md`（「第 4 周 · 显存与带宽手算」一节）
> 上周：`../w2-cpp/README.md`（第 2 周主线在 WSL，但**本周主线回 Windows**，理由见「岔路 2」）
> 节奏：10-12 小时，分 7 天。工作日 1-1.5h/天，周末 4-5h/天。
> 本周目标：把「给一个模型配置 + 一个 batch/seq/dtype，2 分钟内算出它的权重显存、KV Cache、激活峰值、decode 单步理论耗时，并判断瓶颈在算力还是访存」练成本能。
> 本周**不写 CUDA kernel**、**不碰 vLLM**。全部是纸面手算 + PyTorch 验证。
> 标注说明：带「实测」的数字、报错原文，都是 2026-12-24 在你本机 **Windows `swift` 环境**实际跑出来的；没带的是通用讲解或规格书数字。

---

## 开工前必须先定三件事

这三件事会改变你整周的做法，别跳过。

### 岔路 1 · 计划里的「第 4 周」和你现在的进度对不上（编号漂移）

`PLAN-C` 文档内部编号已经漂了，三处互相矛盾：

| 位置 | 写的什么 |
| --- | --- |
| 章节标题 | 第 3 周 = CUDA 算子专题，第 4 周 = 显存与带宽手算，第 5 周 = Nsight 归因 |
| 「第 4 周」正文 | 「第 2.5 周写过的三个 kernel 现在是手算的验证靶子」 |
| 「优先级提醒」 | 「绝对不要砍的是第 3 周（手算）和第 4 周（归因）」← 这是**旧编号** |

你问的是「显存与带宽手算」，对应的是**标题里的第 4 周**。但它的动手任务里有一条依赖 CUDA 算子周：

> 拿第 2.5 周的 tiled GEMM 做一次「手算 vs 实测」对账

而 `plan-c/` 目录里现在只有 `w1-pytorch/` 和 `w2-cpp/` —— **CUDA 算子周（reduce / softmax / tiled GEMM）你还没做**。所以这条对账任务现在没有靶子。三个选项：

| 方案 | 做法 | 代价 | 适合 |
| --- | --- | --- | --- |
| **A · 先补第 3 周**（推荐） | 按顺序走：本周推后，先做 CUDA 算子周，再回来做第 4 周 | 整周时间后移，但第 4 周的对账任务能真做 | 你不赶时间、想让第 3/4 周互相印证 |
| **B · 用 PyTorch 内置算子当靶子** | 不写 kernel，直接拿 `torch.matmul` / `torch.sum` / `F.scaled_dot_product_attention` 做「手算 vs 实测」对账 | 少了「我自己写的 kernel 为什么慢」这一层，但对账的**方法论完全一样** | 你想这周就把手算练到位，CUDA 推到后面 |
| **C · 只做纯手算 + 模型显存验证** | 砍掉所有 ncu 对账，只做 estimator + 真实模型验证 + 纸面推演 | 最快，但「手算 vs 实测」这个核心动作没练到 | 时间真的被压到 6 小时以内 |

**我倾向 B**：本周的核心是「算得准」，靶子是不是自己写的 kernel 不影响这个能力；而 A 会让你多等一周。**但这是你的决定** —— 选 A 的话这份清单的 D6 直接跳过，D7 之后接 CUDA 周。

下面按 **B** 写（A / C 的差异在对应天里标了「换方案时」）。

### 岔路 2 · 本周主线环境：Windows `swift`，不是 WSL

第 2 周 README 把主线切到了 WSL（为了 `g++` + ASan + 编 vLLM）。但**本周用不上那些**，而且 WSL 侧缺关键包：

| 项 | Windows `swift`（本周用） | WSL `infra`（第 2 周用） |
| --- | --- | --- |
| torch | 2.13.0+cu132 ✅ | 2.16.0+cu132 ✅ |
| **transformers** | **5.14.1 ✅** | **没装 ❌** |
| safetensors / tokenizers / accelerate | ✅ 全有 | ❌ 都没有 |
| modelscope | 1.39.1 ✅ | ❌ 没有 |
| Triton | ❌ 没装 | 3.9.0 ✅ |
| ncu | Nsight Compute 2026.1（**权限被拒**，见岔路 3） | `infra/bin/ncu` 有（**我测不了**，`wsl.exe` 被本机策略拦） |
| 编译 CUDA | 要先解决 `cl` 不在 PATH | nvcc 13.3 直接可用 |

本周要跑真实模型做显存验证，**没 transformers 就做不了**。三条路：

- **B1（推荐）· 本周就在 Windows `swift` 跑**，WSL 留给第 3 周（CUDA 算子）和后面编 vLLM。理由：本周纯 Python，WSL 的增量（g++/ASan/nvcc）一样都用不上；`swift` 侧 transformers 现成。
- **B2 · 在 WSL `infra` 里 `pip install transformers`**（WSL 走 `127.0.0.1:7897` 代理，实测 PyPI 200 可达）。好处是主线统一，代价是多一次装包 + 本清单所有实测数字要在 WSL 重跑一遍（torch 版本不同，数字会有小差异）。
- **B3 · 双轨**：纸面手算在 WSL（无所谓环境），模型验证在 Windows。最省事但最乱，不推荐。

下面按 **B1** 写。

### 岔路 3 · ncu 在你机器上抓不到指标（实测）

Windows 侧实测（2026-12-24）：

```
$ "C:/Program Files/NVIDIA Corporation/Nsight Compute 2026.1.0/ncu.bat" \
    --metrics gpu__time_duration.sum,dram__bytes.sum \
    --target-processes all "E:/.../envs/swift/python.exe" tiny.py

==PROF== Connected to process 49836
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access
         NVIDIA GPU Performance Counters on the target device 0.
```

另外 `ncu.bat` **不能包 `conda run`**（会报 `The target application appears to be a batch script`），必须直接给 `python.exe` 的绝对路径。

两个修法，都需要你手动操作（我不能替你改系统设置）：

1. **开性能计数器权限**（一次性）：以管理员身份启动 NVIDIA 控制面板 → 菜单栏「桌面」勾选「启用开发者设置」→ 「开发者」→「管理 GPU 性能计数器」→ 选「允许所有用户访问 GPU 性能计数器」→ 应用。
2. **或者以管理员身份跑 ncu**（每次）。

**如果两条都不通**：本周所有「ncu 对账」改成「用 CUDA event 计时 + `torch.cuda` 显存 API 对账」。手算 vs 实测这个动作**不依赖 ncu** —— ncu 只是让归因更细。清单里 D6 我按「有 ncu / 没 ncu」两路都写了。

---

## 环境基线（Windows `swift` 实测，2026-12-24）

| 项 | 实测值 |
| --- | --- |
| GPU | RTX 5060 **Laptop** GPU，cc **12.0**，**26 个 SM** |
| 显存总量 | **8123.75 MiB**（`torch.cuda.get_device_properties().total_memory`）—— 按 **7.9 GiB** 规划，别按 8.5 GB |
| L2 | **32 MB** |
| torch | 2.13.0+cu132，`cuda.is_available() == True` |
| transformers | 5.14.1 |
| 模型下载 | `huggingface.co` **200 可达**（实测拉 Qwen2.5-0.5B 的 `model.safetensors` 988 MB，约 105 秒）；`modelscope.cn` API 也 200 |
| HF 缓存 | `C:\Users\Xavier\.cache\huggingface\hub\`（Windows 不支持 symlink，会打一条 `UserWarning`，无害） |
| ncu | Nsight Compute 2026.1.0.0，**`ERR_NVGPUCTRPERM`**（见岔路 3） |
| nsys | Nsight Systems 2024.6.2 / 2025.6.3 已装（本周用不上） |

### 本周必须记住的六个硬件数字（实测，不是规格书）

这几个数字是你所有手算的分母，**先背下来**。

| 量 | 实测值 | 怎么测的 | 备注 |
| --- | --- | --- | --- |
| **显存带宽（读写）** | **≈ 315-334 GB/s** | `b.copy_(a)`，工作集 ≥ 32 MB | 规格书是 384 GB/s，实测约 **82-87%** |
| **显存带宽（纯读）** | **≈ 342-368 GB/s** | `a.sum()`，1 GB 张量 | 纯读比读写快，符合预期 |
| **BF16 GEMM 峰值** | **≈ 29-31 TFLOPS** | `torch.matmul` 8192³ | 4096³ 只有 24.6 —— 小 shape 打不满 |
| **FP16 GEMM 峰值** | **≈ 30.9 TFLOPS** | 4096³ | 和 BF16 基本同档 |
| **FP32（默认）** | **≈ 9.7 TFLOPS** | 4096³，`allow_tf32=False` | 开 TF32 后 **16.7 TFLOPS** |
| **满载频率 / 功耗** | **2205 MHz / 75 W / 66 °C** | GEMM 循环中 `nvidia-smi` | 笔记本卡，功耗墙在 75 W 附近 |

**由此算出你这张卡的脊点（ridge point）**：

| 精度 | 脊点（用实测带宽 334 GB/s） | 脊点（用规格 384 GB/s） |
| --- | --- | --- |
| BF16 | **≈ 93 FLOP/Byte** | ≈ 81 |
| FP16 | ≈ 93 | ≈ 81 |
| FP32 / TF32 | ≈ 50 | ≈ 44 |

对比一下：A100 是 156、H100 是 295。**你的脊点只有 A100 的 60%** —— 意味着同样的算子在你卡上更容易落进 compute-bound 一侧。这不是好事也不是坏事，是你手算时必须用**自己卡的脊点**，别抄书上的 A100 数字。

### 一个必须先看懂的坑：32 MB L2 会让带宽读数虚高

实测（`copy_`，bf16，工作集从 1 MB 扫到 1 GB）：

| 工作集 | 测得带宽 |
| --- | --- |
| 1 MB | 183 GB/s（**launch 开销主导**，不是带宽） |
| 2 MB | 394 GB/s |
| 4 MB | 710 GB/s |
| 8 MB | 1155 GB/s |
| 16 MB | **1386 GB/s** ← 全在 L2 里 |
| **32 MB** | **315 GB/s** ← 悬崖 |
| 64 MB | 315 GB/s |
| 1 GB | 315 GB/s |

**结论**：工作集 < 32 MB 时你测的是 L2 带宽（最高 4.4 倍于 HBM），不是显存带宽。**任何带宽对账，工作集必须远大于 32 MB**，否则结论全错。这条在第 2.5 周 / 专项 C / 专项 D 里会反复咬人。

---

## Day 0 · 环境确认 + 建目录（30 分钟）

```bash
conda activate swift
python -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available())"
# 2.13.0+cu132 5.14.1 True
```

建目录（**在 Windows 仓库里**，本周代码不复杂，不需要 WSL）：

```bash
cd E:/LLM/7-Study/Generative-AI-Studies/Inference/ai-infra
mkdir -p plan-c/w4-mem-bandwidth && cd plan-c/w4-mem-bandwidth
```

预下载模型（Day 0 就下，别等到 D5 才发现下不动）：

```python
# d0_download.py
import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen2.5-0.5B",
                      allow_patterns=["*.json", "*.safetensors", "*.txt"])
print("ok:", p)
```

实测：约 105 秒，产物 `model.safetensors` **988,097,824 字节**（≈ 0.92 GiB）。

**如果 HF 慢/断**：换 ModelScope（实测 API 200）—— `pip install modelscope` 后 `modelscope.snapshot_download("Qwen/Qwen2.5-0.5B")`。`swift` 里 modelscope 1.39.1 已装。

顺手把 ncu 权限的事处理掉（岔路 3），处理不了就记一句「本周 ncu 不可用，走 event 计时路线」。

---

## 每天的时间分配

| 天 | 时长 | 内容 | 类型 |
| --- | --- | --- | --- |
| Day 0 | 30min | 环境、建目录、预下载模型、ncu 权限 | 跑 |
| D1 | 1.5h | 硬件屋顶实测：带宽 / 算力 / L2 悬崖 → 算出**你自己的脊点** | 跑 + 算 |
| D2 | 1.5h | 显存四件套：权重 / 梯度 / 优化器 / 激活，各占多少怎么算 | 读 + 算 |
| D3 | 2h | KV Cache 公式推导 + GQA/MHA/MQA/MLA 显存对比 | 算 |
| D4 | 2h | Prefill vs Decode 的 roofline 定位 + 理论 TPOT | 算 |
| D5 | 3h | **`estimator.py`（本周主项目）** + 真实模型验证（误差 < 15%） | 写 + 跑 |
| D6 | 1.5h | 「手算 vs 实测」对账（方案 B：拿 PyTorch 内置算子当靶子） | 跑 + 写 |
| D7 | 1h | 回顾、笔记、面试题自测 | 写笔记 |

---

## D1 · 先测出你自己卡的屋顶（1.5h）

**为什么第一天就干这个**：手算的所有结论都除以「带宽」和「算力」这两个分母。抄书上的 A100 数字会让你的估算差 2-3 倍。先测出来，填进你的 `notes.md`，后面每天用。

### 要搞懂

- **Roofline 模型**：横轴算术强度（FLOP/Byte），纵轴性能（FLOPS）。屋顶左边斜线是带宽屋顶（`Perf = AI × 带宽`），右边平线是算力屋顶（`Perf = 峰值算力`），交点是**脊点**。
- **判定规则**：`AI < 脊点` → memory-bound，性能由带宽决定；`AI > 脊点` → compute-bound，性能由算力决定。
- **算术强度怎么算**：`AI = FLOPs / 访存字节数`。注意分母是**实际从 HBM 读写的字节**，不是张量大小 —— 用了 tiling / 融合之后，HBM 访问量可能远小于张量总量。
- **为什么实测带宽永远达不到规格**：`copy_` 实测 315-334 GB/s vs 规格 384 GB/s（82-87%）。因为刷新、读写混合、TLB、访问模式不完美。
- **为什么小 GEMM 打不满峰值**：4096³ BF16 只有 24.6 TFLOPS，8192³ 才到 31。26 个 SM 需要足够多的 block 才能填满。

### 跑这个

新建 `d1_roofline.py`（把下面三段都跑一遍）：

```python
import torch
dev = "cuda"

def bench(fn, iters=50, warm=10):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record()
    for _ in range(iters): fn()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) / iters      # ms

# ---- 1. 带宽：工作集必须 >> L2 (32 MB) ----
for mb in [32, 128, 512, 1024]:
    n = mb * 1024 * 1024 // 2
    a = torch.empty(n, device=dev, dtype=torch.bfloat16)
    b = torch.empty(n, device=dev, dtype=torch.bfloat16)
    ms = bench(lambda: b.copy_(a))
    print(f"copy {mb:5d}MB  {ms:8.3f} ms  {(n*2*2)/1e9/(ms/1e3):8.1f} GB/s")
    del a, b; torch.cuda.empty_cache()

# ---- 2. 算力：扫 shape，看小 shape 掉多少 ----
for M, N, K in [(4096,4096,4096), (8192,8192,8192), (12288,12288,12288),
                (1,4096,4096), (32,4096,4096)]:
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    b = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
    ms = bench(lambda: torch.matmul(a, b), iters=30, warm=10)
    fl = 2 * M * N * K
    ai = fl / ((M*K + K*N + M*N) * 2)
    print(f"bf16 M={M:5d} N={N:5d} K={K:5d}  {ms:8.3f} ms  "
          f"{fl/(ms/1e3)/1e12:7.1f} TFLOPS  AI={ai:8.1f} FLOP/B")
    del a, b; torch.cuda.empty_cache()

# ---- 3. L2 悬崖 ----
for mb in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    n = mb * 1024 * 1024 // 2
    a = torch.empty(n, device=dev, dtype=torch.bfloat16)
    b = torch.empty(n, device=dev, dtype=torch.bfloat16)
    ms = bench(lambda: b.copy_(a), iters=200, warm=20)
    print(f"工作集 {mb:5d} MB  {(n*2*2)/1e9/(ms/1e3):8.1f} GB/s")
    del a, b; torch.cuda.empty_cache()
```

**实测输出（我这边跑出来的，你的应该接近）**：

```
copy    32MB     0.213 ms     315.1 GB/s
copy   128MB     0.853 ms     314.9 GB/s
copy   512MB     3.413 ms     314.6 GB/s
copy  1024MB     6.827 ms     314.6 GB/s

bf16 M= 4096 N= 4096 K= 4096     5.582 ms      24.6 TFLOPS  AI=  1365.3 FLOP/B
bf16 M= 8192 N= 8192 K= 8192    37.886 ms      29.0 TFLOPS  AI=  2730.7 FLOP/B
bf16 M=12288 N=12288 K=12288   129.890 ms      28.6 TFLOPS  AI=  4096.0 FLOP/B
bf16 M=    1 N= 4096 K= 4096     0.134 ms       0.2 TFLOPS  AI=     1.0 FLOP/B
bf16 M=   32 N= 4096 K= 4096     0.072 ms      14.9 TFLOPS  AI=    31.5 FLOP/B
```

**三个必须记住的观察**：

1. **M=1（GEMV）只有 0.2 TFLOPS**，AI = 1.0 FLOP/B —— 远低于脊点 93，**深度 memory-bound**。这就是 decode 阶段的全部故事。
2. **M=32 时 AI = 31.5**，仍然低于脊点 93 —— **batch 32 的 decode 依然 memory-bound**。要跨过脊点，BF16 下 batch 得 **≥ 93**。这解释了为什么 continuous batching 拼命想把 batch 做大。
3. **M=4096 的 AI = 1365 ≫ 脊点** —— 稳稳 compute-bound。这就是 prefill。

### 验收

在 `notes.md` 里写下：**你的实测带宽 / 实测 BF16 峰值 / 你算出的脊点**。三个数字，答不上来就重跑。

### 配套阅读

- 书籍《第 2 章》§2.5（Roofline 与推理瓶颈定位）—— 必读，本周的理论底座
- 书籍《第 3 章》§3.3（内存带宽与计算吞吐的平衡关系）—— 必读
- 书籍《第 3 章》§3.2.2（L2 Cache）—— 解释 D1 第 3 段的悬崖

---

## D2 · 显存四件套（1.5h）

### 要搞懂

推理和训练的显存构成完全不同，别混：

| 项 | 推理 | 训练 |
| --- | --- | --- |
| 权重 | ✅ 固定 | ✅ 固定 |
| 梯度 | ❌ 没有 | ✅ = 参数量 × 4B（FP32） |
| 优化器状态 | ❌ 没有 | ✅ Adam = 参数量 × 8B（两个动量，FP32） |
| 激活 | ✅ 单层峰值（用完就释放） | ✅ **所有层都要存**（反向要用） |
| KV Cache | ✅ **随 batch × seq 线性增长** | ❌ 没有 |

**推理的显存公式**：

```
M_total = M_weights + M_KV(B, s) + M_act_peak(B, s) + M_runtime
```

- `M_weights = 参数量 × 每参数字节数`（BF16/FP16 = 2，FP8 = 1，INT4 ≈ 0.5）
- `M_KV = 2 × layers × kv_heads × head_dim × seq × batch × bytes` ← **D3 专门推**
- `M_act_peak`：推理只存**当前层**的中间量，峰值通常在 FFN 的 gate/up 输出或 logits
- `M_runtime`：CUDA context + cuBLAS workspace + 碎片，**实测约 300-500 MB**，手算时先扣掉

**训练（混合精度 + Adam）的经典口算**：`16Ψ` 字节/参数（Ψ = 参数量）—— BF16 权重 2 + BF16 梯度 2 + FP32 主权重 4 + FP32 两个动量 8 = 16。第 8 周算 ZeRO 时会再用。

**单层参数量公式**（标准 MHA + SwiGLU）：

```
P_layer = 4d² + 3·d·d_ff + 2d
          ↑QKVO   ↑gate/up/down  ↑两个 RMSNorm
```

GQA 下 QKV 部分改成 `2d² + 2·n_kv·d_k·d`（K/V 变小了）。

### 跑这个

`d2_params.py` —— 用 meta device 数参数，**不占显存、不下权重**：

```python
import torch
from transformers import AutoConfig, AutoModelForCausalLM

for name in ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B"]:
    cfg = AutoConfig.from_pretrained(name)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg)
    P = sum(p.numel() for p in m.parameters())
    d, L = cfg.hidden_size, cfg.num_hidden_layers
    hd = d // cfg.num_attention_heads
    # 手算单层参数量（GQA）
    p_attn = 2*d*d + 2*cfg.num_key_value_heads*hd*d
    p_ffn  = 3*d*cfg.intermediate_size
    p_norm = 2*d
    p_layer = p_attn + p_ffn + p_norm
    p_emb  = cfg.vocab_size * d * (1 if cfg.tie_word_embeddings else 2)
    print(f"{name}")
    print(f"  config: L={L} d={d} H={cfg.num_attention_heads} KV={cfg.num_key_value_heads} "
          f"hd={hd} dff={cfg.intermediate_size} V={cfg.vocab_size} tie={cfg.tie_word_embeddings}")
    print(f"  实际参数 {P/1e9:.3f}B | 手算 {(p_layer*L+p_emb)/1e9:.3f}B "
          f"(layer {p_layer/1e6:.1f}M × {L} + emb {p_emb/1e6:.1f}M)")
    print(f"  BF16 权重 {P*2/1024**3:.3f} GiB | FP8 {P*1/1024**3:.3f} | INT4 {P*0.5/1024**3:.3f}")
    print(f"  训练(16Ψ) {P*16/1024**3:.1f} GiB")
```

**实测输出**：

```
Qwen/Qwen2.5-0.5B
  config: L=24 d=896 H=14 KV=2 hd=64 dff=4864 V=151936 tie=True
  实际参数 0.494B | 手算 0.494B (layer 15.6M × 24 + emb 136.1M)
  BF16 权重 0.920 GiB | FP8 0.460 | INT4 0.230
  训练(16Ψ) 7.4 GiB
```

**注意 `tie_word_embeddings`**：Qwen2.5-0.5B / 1.5B 是 `true`（embedding 和 lm_head 共享一份权重），7B 是 `false`（两份）。**手算时漏掉这个会差一整个 vocab×d**（0.5B 上是 136 M 参数 ≈ 28% 的误差）。

### 验收

给一个没见过的 config（自己编一个，比如 L=32, d=2048, H=16, KV=4, dff=5632, V=32000, tie=False），手算参数量，再用 `AutoModelForCausalLM.from_config` 验证，**误差 < 1%**。

### 配套阅读

- 书籍《第 2 章》§2.4.1（模型参数显存）、§2.4.3（激活峰值）
- `大模型推理全栈参数手册：从模型到硬件.md` §1.1、§1.7（真实 config 速查表）—— 当字典

---

## D3 · KV Cache 公式（2h）

**为什么单独给 2 小时**：这是面试最常问、也是最容易被追问到底的一层。要能**当场推导**，不是背公式。

### 要搞懂

**公式（BF16 KV Cache）**：

```
M_KV = 2 × layers × kv_heads × head_dim × seq_len × batch × bytes_per_elem
       ↑K和V    ↑层数      ↑KV头数      ↑每头维度
```

每一项的含义和「改哪项能省显存」：

| 项 | 含义 | 怎么减 |
| --- | --- | --- |
| `2` | K 和 V 各一份 | MLA 把它压成一份低秩隐变量（DeepSeek） |
| `layers` | 层数 | 换更浅的模型（不是优化手段） |
| `kv_heads` | **KV 头数** | **MHA→GQA→MQA**（最有效的手段） |
| `head_dim` | 每头维度 | 一般固定 128，Qwen2.5-0.5B 是 64 |
| `seq_len` | 序列长度 | 滑动窗口注意力、KV 剪枝（H2O/SnapKV） |
| `batch` | 并发请求数 | **不能减，减了吞吐就掉** —— 这是调度问题 |
| `bytes` | 每元素字节 | **KV 量化**：BF16(2) → FP8/INT8(1) → INT4(0.5) |

**四种注意力架构的 KV 显存**：

| 架构 | KV 头数 | KV/token 相对 MHA | 代表模型 |
| --- | --- | --- | --- |
| MHA | = H | 1× | Llama-2-7B |
| GQA | H/g（分组共享） | `n_kv / n_h` | Qwen2.5、Llama-3 |
| MQA | 1 | `1 / n_h` | Falcon、PaLM |
| MLA | 低秩隐变量 | 更小，且**每 token 固定** | DeepSeek-V2/V3 |

**GQA 省多少**：直接是 `n_kv / n_h` 的比值。Qwen2.5-7B 是 `4/28 = 1/7` → **省 7 倍**。

**KV Cache 增长特征**（三条都要能说）：
1. 随 seq **线性**增长 —— 每 token 每层增加 `2·n_kv·d_k·bytes`
2. 随 batch **线性**增长 —— 每个并发请求一份完整 KV
3. 三者（layers × seq × batch）**相乘** —— 所以长上下文 + 高并发会瞬间爆显存

**关键的量级直觉**（这些数字要能脱口而出）：

| 模型 | KV/token (BF16) | 4K×B1 | 4K×B32 |
| --- | --- | --- | --- |
| Qwen2.5-0.5B (L24, KV2, hd64) | **12 KiB** | 48 MiB | 1.5 GiB |
| Qwen2.5-1.5B (L28, KV2, hd128) | **28 KiB** | 112 MiB | 3.5 GiB |
| Qwen2.5-7B (L28, KV4, hd128) | **56 KiB** | 224 MiB | **7.0 GiB** |
| Llama-3-8B (L32, KV8, hd128) | **128 KiB** | 512 MiB | 16 GiB |

### 跑这个

`d3_kvcache.py` —— 拿真实模型实测 KV 字节数，和公式对账：

```python
import torch
from transformers import AutoModelForCausalLM

m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B",
                                         dtype=torch.bfloat16).cuda().eval()
cfg = m.config
hd = cfg.hidden_size // cfg.num_attention_heads

print(f"理论 KV/token = 2 × {cfg.num_hidden_layers} × {cfg.num_key_value_heads} "
      f"× {hd} × 2 = {2*cfg.num_hidden_layers*cfg.num_key_value_heads*hd*2} B")

for s in [128, 512, 1024, 2048, 4096]:
    ids = torch.randint(1000, 5000, (1, s)).cuda()
    with torch.no_grad():
        out = m(ids, use_cache=True)
    kv = out.past_key_values
    ts = []
    if hasattr(kv, "layers"):                     # transformers 5.x 的 DynamicCache
        for l in kv.layers: ts += [l.keys, l.values]
    else:                                        # 老版本
        for k, v in kv: ts += [k, v]
    nbytes = sum(t.numel() * t.element_size() for t in ts)
    print(f"seq={s:5d}  KV 实测 {nbytes/1024**2:8.2f} MiB  "
          f"({nbytes/s:8.1f} B/tok)  每 token 是否恒定: {nbytes/s:.0f}")
    del out, kv, ts; torch.cuda.empty_cache()
```

**实测输出**：

```
理论 KV/token = 2 × 24 × 2 × 64 × 2 = 12288 B
seq=  128  KV 实测     1.50 MiB  ( 12288.0 B/tok)
seq=  512  KV 实测     6.00 MiB  ( 12288.0 B/tok)
seq= 1024  KV 实测    12.00 MiB  ( 12288.0 B/tok)
seq= 2048  KV 实测    24.00 MiB  ( 12288.0 B/tok)
seq= 4096  KV 实测    48.00 MiB  ( 12288.0 B/tok)
```

**完全吻合，误差 0**。这就是公式可信的证据 —— 至少在 MHA/GQA 上是精确的。

### 动手推（纸面，不写代码）

1. **Qwen2.5-7B（GQA）在 4K 上下文、batch 32、BF16 下 KV Cache 占多少 GB？8 GB 的卡装得下吗？**
   答（自己先算，再看）：`2 × 28 × 4 × 128 × 4096 × 32 × 2 = 7,516,192,768 B = 7.0 GiB`。
   权重 BF16 是 `7.61e9 × 2 = 14.2 GiB`。**权重本身就装不下**，跟 KV 无关。要装下必须量化：INT4 权重约 3.6 GiB，剩约 3.9 GiB 给 KV → 约 7.3 万 token ≈ 17 个 4K 并发。

2. **同一个模型，如果把 GQA 换回 MHA（28 个 KV 头），KV 涨到多少？** 答：×7 = 49 GiB。这就是 GQA 的价值。

3. **KV Cache 量化到 FP8 能省多少？** 答：正好一半（`bytes` 从 2 → 1）。**注意这只省 KV，不省权重**。

### 验收

**2 分钟内**（掐表）算出：Llama-3-8B（L32, H32, KV8, hd128）、8K 上下文、batch 16、BF16 的 KV Cache 显存，并说出瓶颈在权重还是 KV。答案：`2×32×8×128×8192×16×2 = 16 GiB`，权重 15.0 GiB —— **两者同量级**，这正是 80 GB 卡上 Llama-3-8B 跑不了多少并发的原因。

### 配套阅读

- 书籍《第 5 章 KV Cache：推理系统的核心资源》§5.1、§5.2、§5.5.1（KV 量化）—— 必读
- 书籍《第 2 章》§2.4.2（KV Cache 显存增长模型）
- 知识库 `4. 推理优化篇.md` 的「E. 显存优化」→ 「注意力架构演进 (MQA / GQA)」一节

---

## D4 · Prefill vs Decode 的 roofline 定位（2h）

### 要搞懂

**两阶段的本质差异，用一个表格说清**：

| | Prefill | Decode |
| --- | --- | --- |
| 每步处理 token 数 | `s`（整个 prompt） | `1`（每请求） |
| 矩阵乘法形状 | `[s, d] × [d, d]` = **GEMM** | `[1, d] × [d, d]` = **GEMV** |
| 线性层算术强度 | `≈ s / b_w`（BF16 下 `≈ s/2`） | `≈ B / b_w`（BF16 下 `≈ B/2`） |
| 4K prompt / B=1 时的 AI | ≈ 2048 → **compute-bound** | ≈ 0.5 → **memory-bound** |
| 瓶颈 | 算力（Tensor Core） | 带宽（HBM） |
| 优化方向 | 提高 Tensor Core 利用率、FP8、TP | 减少搬运量（量化）、增大 batch、提高带宽 |
| 对应指标 | TTFT | TPOT |

**权重读取量决定理论 TPOT**：

```
decode 单步必须读完整权重 = 参数量 × bytes
理论 TPOT 下限 = 权重字节数 / 带宽
```

Qwen2.5-0.5B 实测：`0.920 GiB / 334 GB/s = 2.96 ms` → 理论 **338 tok/s**。

**Batch 增大为什么能提吞吐**：同一份权重被 B 个请求共享，读取量不变，产出 B 个 token → 吞吐线性涨，**直到 AI 越过脊点（BF16 下 B ≈ 93）**。这就是 continuous batching 的全部价值。

**为什么 prefill 和 decode 要分离部署（PD 分离）**：两者的瓶颈完全不同，混在一张卡上会互相干扰 —— decode 的长尾会被 prefill 的大 GEMM 阻塞（TTFT/TPOT 互相拖累）。第 7 周会展开。

### 跑这个

`d4_phases.py` —— 实测两个阶段，对比手算：

```python
import torch, time
from transformers import AutoModelForCausalLM

m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B",
                                         dtype=torch.bfloat16).cuda().eval()
P = sum(p.numel() for p in m.parameters())
print(f"参数 {P/1e9:.3f}B  权重 {P*2/1024**3:.3f} GiB  "
      f"手算 TPOT 下限 @334GB/s = {P*2/334e9*1e3:.3f} ms")

def bench(fn, iters=10, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters

print("--- Prefill ---")
for s in [512, 1024, 2048, 4096]:
    ids = torch.randint(1000, 5000, (1, s)).cuda()
    with torch.no_grad():
        t = bench(lambda: m(ids, use_cache=False))
    print(f"seq={s:5d}  {t*1e3:8.2f} ms  {s/t:8.1f} tok/s  {2*P*s/t/1e12:6.2f} TFLOPS")

print("--- Decode ---")
for B in [1, 4, 16, 64]:
    ids = torch.randint(1000, 5000, (B, 64)).cuda()
    with torch.no_grad():
        out = m(ids, use_cache=True)
        pkv = out.past_key_values
        nxt = torch.randint(1000, 5000, (B, 1)).cuda()
        t = bench(lambda: m(nxt, past_key_values=pkv, use_cache=True), iters=20, warm=5)
    print(f"B={B:4d}  {t*1e3:8.2f} ms/step  {B/t:9.1f} tok/s  "
          f"权重有效带宽 {P*2/t/1e9:6.1f} GB/s")
```

**实测输出**：

```
参数 0.494B  权重 0.920 GiB  手算 TPOT 下限 @334GB/s = 2.958 ms

--- Prefill ---
seq=  512   165.91 ms    3085.9 tok/s    3.05 TFLOPS
seq= 1024   224.46 ms    4562.0 tok/s    4.51 TFLOPS
seq= 2048   608.41 ms    3366.1 tok/s    3.33 TFLOPS
seq= 4096  1459.67 ms    2806.1 tok/s    2.77 TFLOPS

--- Decode ---
B=   1    33.35 ms/step       30.0 tok/s  权重有效带宽   29.6 GB/s
B=   4    33.03 ms/step      121.1 tok/s  权重有效带宽   29.9 GB/s
B=  16    31.61 ms/step      506.1 tok/s  权重有效带宽   31.3 GB/s
B=  64    35.01 ms/step     1828.2 tok/s  权重有效带宽   28.2 GB/s
```

### 这组数字里有三个必须搞懂的落差（本周最有价值的一课）

**落差 1 · decode 实测 33 ms vs 手算 2.96 ms —— 差 11 倍**

手算说「读 0.92 GiB 权重，334 GB/s 下 2.96 ms」，实测 33.35 ms。**权重有效带宽只有 29.6 GB/s**，是实测带宽的 9%。

原因**不是**带宽不够，而是 **HF transformers 的 Python 开销 + kernel launch 开销**。0.5B 模型 24 层，每层 7 个矩阵乘 + 若干 norm/rope，每步约 190 个 kernel。实测（`launch.py`）：192 个小 GEMV 串行 **7.04 ms，每次 36.6 µs**；同样 192 个走 **CUDA Graph 只要 0.995 ms，每次 5.2 µs** —— **7.1 倍**。

**这就是为什么手算只能给下限**：`理论下限 × (1 + 每步 kernel 数 × 单次 launch 开销)`。真实推理引擎（vLLM/SGLang）靠 CUDA Graph 把这一项压掉。

**落差 2 · batch 从 1 到 64，单步耗时几乎不变（33 → 35 ms）**

这**完全符合** memory-bound 的预期 —— 权重只读一份，batch 变大不多读数据。吞吐从 30 → 1828 tok/s，**线性涨了 61 倍**。这就是 continuous batching 的价值，也是「decode 是 memory-bound」最直接的实验证据。

**落差 3 · prefill 只跑到 2.8-4.5 TFLOPS，离峰值 31 差 7-11 倍**

按手算，prefill 应该是 compute-bound（AI ≈ 1000+），应该接近峰值。实测只有 3-4.5 TFLOPS。原因：0.5B 模型的矩阵太小（d=896），单次 GEMM 打不满 26 个 SM；加上 HF 的 attention 实现、norm/rope 这些 memory-bound 小算子占比高。

**关键结论**：算术强度告诉你「**理论上**该由什么限制」，但真实效率还取决于「**矩阵够不够大、kernel 够不够少**」。手算给的是**天花板**，不是预测值。**这一条是本周最容易被面试官追问的点。**

### 验收

能回答：「Qwen2.5-0.5B 在你这张卡上 decode 单步手算 2.96 ms，实测 33 ms，差在哪？为什么 batch 64 单步耗时和 batch 1 一样？」

### 配套阅读

- 书籍《第 2 章》§2.5.2（各算子算术强度）、§2.5.3（两阶段在 roofline 的位置）—— 必读
- 书籍《第 3 章》§3.3.3、§3.3.4（Batch Size 甜蜜区间）
- `大模型推理全栈参数手册：从模型到硬件.md` §5.1、§5.2（Decode/Prefill 吞吐理论上限）—— 里面有 H100 的对照数字

---

## D5 · `estimator.py`（3h，本周主项目）

### 需求

输入：模型名（HF 上能拉到 config 的）+ batch + seq_len + dtype
输出：权重显存、KV Cache 显存、激活峰值、decode 单步理论耗时、瓶颈判定

```
$ python estimator.py --model Qwen/Qwen2.5-7B --batch 32 --seq 4096 --dtype bf16
模型 Qwen/Qwen2.5-7B  (L=28 d=3584 H=28 KV=4 hd=128 dff=18944 V=152064 tie=False)
  参数量            7.61 B
  权重显存 (bf16)   14.18 GiB
  KV Cache          7.00 GiB   (56.0 KiB/token)
  激活峰值(估)      0.62 GiB
  runtime 开销      0.40 GiB
  ---------------------------------
  合计              22.20 GiB   → 8 GB 卡装不下 ❌
  decode 单步下限   45.4 ms  (@334 GB/s)  → 22.0 tok/s
  判定              decode 阶段 memory-bound (AI=16 < 脊点 93)
```

### 实现要点

- **参数来源**：`AutoConfig.from_pretrained(name)`，**不下载权重**。`from_config` + `torch.device("meta")` 数参数（0 显存）。
- **dtype 表**：`{"fp32":4, "bf16":2, "fp16":2, "fp8":1, "int8":1, "int4":0.5}`
- **激活峰值估法**（推理单层峰值，取几项的 max 而不是 sum）：

  ```
  logits    = seq × batch × vocab × bytes          ← 长 seq 时这项最大
  ffn_act   = 2 × seq × batch × d_ff × bytes       ← gate + up
  attn_scores = n_h × seq² × bytes                 ← 只在非 FlashAttention 时算
  M_act ≈ max(logits, ffn_act, attn_scores) + 若干残差
  ```

  **实测提醒**：Qwen2.5-0.5B 在 seq=4096 时实测激活增量 2249 MiB，而 `logits fp32` 理论值是 2374 MiB、`ffn` 76 MiB、`KV` 48 MiB —— **三项加起来超过实测**。说明 HF 内部对 logits 做了分块/复用，**不要把各项简单相加**。这也是为什么 D5 要求「误差 < 15%」而不是「精确」。

- **`--verify` 模式**（本周的验证环节）：真的把模型加载到 GPU，用 `torch.cuda.max_memory_allocated()` 对账。

### 验证：拿真实模型对账（误差目标 < 15%）

```python
# d5_verify.py
import torch
from transformers import AutoModelForCausalLM
import estimator

m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B",
                                         dtype=torch.bfloat16).cuda().eval()
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
base = torch.cuda.memory_allocated()
for s in [512, 1024, 2048, 4096]:
    ids = torch.randint(1000, 5000, (1, s)).cuda()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(): out = m(ids, use_cache=True)
    real = (torch.cuda.max_memory_allocated() - base) / 1024**3
    est  = estimator.estimate("Qwen/Qwen2.5-0.5B", batch=1, seq=s, dtype="bf16")
    err  = (est.total - est.weights - real) / real * 100
    print(f"seq={s:5d}  估算激活 {est.act:.3f} GiB  实测 {real:.3f} GiB  误差 {err:+.1f}%")
    del out; torch.cuda.empty_cache()
```

**实测参考值**（我这边跑出来的，`base` = 权重 950.2 MiB）：

| seq | 实测增量 | 其中 KV | 纯激活 |
| --- | --- | --- | --- |
| 512 | 187.3 MiB | 6.0 | ~181 |
| 1024 | 342.8 MiB | 12.0 | ~331 |
| 2048 | 654.0 MiB | 24.0 | ~630 |
| 4096 | 2250.1 MiB | 48.0 | ~2202 |

**权重那一项必须精确对上**（实测 allocated 0.928 GiB vs 公式 0.920 GiB，差 0.9%）。激活那一项允许 15% 以内。

### 验收

- `estimator.py` 对 Qwen2.5-0.5B / 1.5B / 7B / Llama-3-8B 都能跑
- 权重显存估算误差 < 2%（这个应该几乎精确）
- 激活显存估算误差 < 15%
- KV Cache 估算误差 < 1%（D3 已证明公式精确）
- 能对任意输入判断「装得下吗」和「decode 是 compute-bound 还是 memory-bound」

### 配套阅读

- 书籍《第 2 章》§2.3（FLOPs 估算）—— 顺手把 `2 × tokens × params` 这个近似公式记下来
- `大模型推理全栈参数手册：从模型到硬件.md` 全文 —— 这是你 estimator 的参数来源

---

## D6 · 「手算 vs 实测」对账（1.5h）

> **换方案时**：
> - 选了 **A**（先补第 3 周）→ 本天跳过，做完 CUDA 周再回来，那时靶子换成你自己的 tiled GEMM。
> - 选了 **C**（只做纯手算）→ 本天跳过。
> - 选了 **B**（本清单默认）→ 照下面做，靶子是 PyTorch 内置算子。

### 目标

把 D1-D4 学的东西串起来：**先手算，再实测，再解释差距**。这个动作练三遍。

### 三次对账

**对账 1 · `torch.matmul`（compute-bound 的典型）**

手算：M=N=K=8192，BF16
- FLOPs = `2 × 8192³ = 1.10e12`
- 访存 = `(8192² × 3) × 2 B = 402 MB`
- AI = 2731 FLOP/B ≫ 脊点 93 → **compute-bound**
- 理论上限 = 峰值 31 TFLOPS → **35.5 ms**

实测：**37.9 ms**（29.0 TFLOPS）→ **达到峰值 94%**。

结论：compute-bound 的算子，手算很准。**差距来源：cuBLAS 内部 tiling 不完美 + 功耗墙（实测 75 W / 2205 MHz）。**

**对账 2 · `torch.sum`（memory-bound 的典型）**

手算：1 GB FP32 张量归约
- FLOPs ≈ `2.7e8`（n 次加法）
- 访存 = 1 GB
- AI ≈ 0.25 FLOP/B ≪ 脊点 → **memory-bound**
- 理论上限 = `1 GB / 342 GB/s = 2.92 ms`

实测：**2.922 ms**（367.5 GB/s）→ **几乎完美吻合**。

结论：memory-bound 的算子，手算**极准**。因为它的时间真的只由带宽决定。

**对账 3 · decode 单步（混合，最有嚼头）**

手算：`0.920 GiB / 334 GB/s = 2.96 ms`（只算权重读取）
实测：HF 33.35 ms（有效带宽 29.6 GB/s）

拆解差距（用 D4 的 launch 实测数据）：

| 成分 | 估算 | 依据 |
| --- | --- | --- |
| 权重读取 | 2.96 ms | 手算 |
| 190 个 kernel launch × 36.6 µs | 6.95 ms | 实测 192 个小 GEMV = 7.04 ms |
| Python / HF 调度开销 | ~23 ms | 剩下的 |
| **合计** | **~33 ms** ✅ | 和实测对上 |

**再验一次**：把 190 个 GEMV 换成 CUDA Graph 重放，实测 **3.51 ms**（有效带宽 281.7 GB/s）—— 离手算下限 2.96 ms 只差 19%。**这一步证明手算是对的，慢的是 HF。**

### 写这个

`d6_reconcile.md`，三行表格，每行：算子 / 手算 / 实测 / 差多少 / 差距来源。**每一条差距都要有证据**（实测数字或 ncu 指标），不能只写「访存未合并」这种猜测。

### 如果 ncu 权限搞定了（岔路 3 走通了）

补抓一次 `torch.matmul` 和 `torch.sum`，看这几个指标：

```bash
"C:/Program Files/NVIDIA Corporation/Nsight Compute 2026.1.0/ncu.bat" \
  --metrics gpu__time_duration.sum,dram__bytes.sum,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active \
  --target-processes all "E:/LenovoSoftstore/Install/miniconda3/envs/swift/python.exe" d6_target.py
```

**注意**：必须给 `python.exe` 绝对路径，**不能写 `conda run -n swift python`**（实测报 `The target application appears to be a batch script`）。

判读：`sm__throughput` 高 → compute-bound；`dram__throughput` 高 → memory-bound；两个都低 → **被别的东西限制**（launch 开销、occupancy、依赖）。

**ncu 没搞定也不影响本周验收** —— 上面三次对账全部只用 CUDA event 和显存 API 就能完成。

### 验收

三张对账表都写完，每条差距都有实测证据。能口头说清：「为什么 compute-bound 的算子手算也只到 94%，而 memory-bound 的能到 100%？」

### 配套阅读

- 书籍《第 3 章》§3.2.5（内存层次总览表）
- 书籍《第 16 章 推理算子优化》§16.1 开头 —— 看真实 kernel 的优化点长什么样

---

## D7 · 回顾 + 笔记（1h）

在 `notes.md` 里用自己的话回答（**不要抄这份清单的措辞**）：

1. 你这张卡的实测带宽、实测 BF16 峰值、脊点分别是多少？为什么不能抄 A100 的 156？
2. 推理显存有哪几项？哪一项随 batch × seq 增长？哪一项固定？
3. 写出 KV Cache 公式，逐项说明「改哪项能省显存」。GQA 相比 MHA 省多少、为什么？
4. Prefill 和 Decode 的算术强度各是多少？为什么同一个矩阵乘法在两个阶段落在 roofline 的不同侧？
5. Qwen2.5-0.5B 在你卡上 decode 手算 2.96 ms，实测 33 ms。**差在哪？** 怎么验证你的解释？
6. 为什么 batch 64 的 decode 单步耗时和 batch 1 一样？吞吐涨了多少倍？
7. 为什么 L2 = 32 MB 会让带宽对账出错？什么条件下测出来的才是真显存带宽？
8. `estimator.py` 里哪一项估得最准、哪一项误差最大、为什么？

**周日花 20 分钟回顾**（计划里的每周固定动作）：这周哪条从「没听过」变成了「能讲清原理」。

---

## 本周配套阅读清单

所有书籍路径相对 `E:/LLM/7-Study/Generative-AI-Studies/Inference/llm-inference-book-main/《大模型推理优化：原理、系统与实践》/`：

| 优先级 | 材料 | 读哪部分 | 理由 |
| --- | --- | --- | --- |
| 必读 | 书籍《第 2 章》 | §2.3、§2.4、§2.5 全文 | 本周理论底座：FLOPs / 显存 / Roofline |
| 必读 | 书籍《第 3 章》 | §3.2、§3.3 | 内存层次 + 脊点 + Batch 甜蜜区间 |
| 必读 | 书籍《第 5 章》 | §5.1、§5.2、§5.5.1 | KV Cache 原理、碎片问题、KV 量化 |
| 必读 | `大模型推理全栈参数手册：从模型到硬件.md` | 全文（21 KB） | 真实模型/硬件参数速查，estimator 的数据源 |
| 选读 | 知识库 `4. 推理优化篇.md` | 「E. 显存优化」全节 | 计划指定的素材：量化与 KV Cache 章节 |
| 选读 | 书籍《第 6 章》 | §6.1 开头 | 量化基础，理解 INT4/FP8 的字节数怎么来的 |
| 选读 | 书籍《第 19 章》 | §19 开头 | 基准测试指标（TTFT/TPOT），D4 用得上 |

---

## 本周不做的事

明确划边界，避免摊太开：

- **不写 CUDA kernel** —— 那是第 3 周（CUDA 算子专题）
- **不碰 vLLM / SGLang** —— 第 6-7 周
- **不碰并行与通信** —— 第 8 周
- **不跑 FP8/INT4 真实推理** —— 8 GB 卡跑不动，本周只做字节数换算
- **不追求 `estimator.py` 覆盖所有模型** —— 覆盖 4 个 Qwen/Llama 就够
- **不装 Triton** —— 本周用不上（Windows `swift` 没装，WSL 有）
- **不用 nsys** —— 本周是单 kernel / 单步耗时，CUDA event 够了

---

## 时间不够怎么砍

按计划里的优先级，**本周是「绝对不能砍」的两周之一**（手算 + 归因）。真要砍，按这个顺序：

1. 砍 D6 的对账 3（decode 拆解），只做对账 1、2 —— 但这一步其实是本周最值钱的一课，砍了很可惜
2. 砍 D5 的 `--verify` 模式，只写 estimator 不验证 —— 但「误差 < 15%」这个验收就没了
3. 砍 D2 的训练显存（16Ψ）那部分，只做推理四件套
4. 砍 D1 的 L2 悬崖实验（但**必须记住 32 MB 这个数**，否则后面几周会踩坑）

**绝对保留：D3 的 KV Cache 公式推导 + D4 的 prefill/decode 对比 + D5 的 estimator.py。** 这三样是本周的骨架，也是面试最常问的。

---

## 交付物（提交到 git）

```
plan-c/w4-mem-bandwidth/
├── d0_download.py          预下载 Qwen2.5-0.5B
├── d1_roofline.py          带宽 / 算力 / L2 悬崖实测
├── d2_params.py            meta device 数参数 + 手算公式对账
├── d3_kvcache.py           KV Cache 实测 vs 公式
├── d4_phases.py            prefill / decode 实测
├── d5_verify.py            estimator 验证脚本
├── estimator.py            ★ 本周主项目
├── d6_reconcile.md         三张对账表
└── notes.md                ★ D7 的八个问题 + 你的答案 + D1 的三个屋顶数字
```

`estimator.py` 和 `notes.md` 是本周真正的产出。脚本只是载体 —— **能当场算出来才是目的**。

---

## 学完这一周，你应该能回答的面试题

- 给一个模型 config，2 分钟内算出它的 KV Cache 显存，并判断 decode 是算力受限还是访存受限
- KV Cache 公式每一项是什么？GQA 相比 MHA 省多少？MLA 又省在哪？
- 为什么 prefill 是 compute-bound、decode 是 memory-bound？用算术强度说明
- decode 阶段每出一个 token 要读多少字节权重？它如何决定理论 TPOT？
- Batch Size 增大为什么能提高 decode 吞吐？涨到多少会失效？（答：AI 越过脊点）
- 你的卡脊点是多少？为什么不能照抄 A100 的 156？
- 权重、梯度、优化器状态、激活值各占多少显存？训练为什么是 16Ψ？
- 手算 decode 单步 3 ms，实测 33 ms，差在哪？怎么验证？
- 为什么 L2 大会让带宽对账得出错误结论？
- 推理的激活峰值和训练的激活峰值有什么本质区别？

---

## 附录 · 本周所有实测数字速查

（2026-12-24，Windows `swift`，RTX 5060 Laptop，26 SM，8123 MiB，L2 32 MB）

**硬件屋顶**

| 量 | 实测 | 规格书 |
| --- | --- | --- |
| 带宽（读写） | 315-334 GB/s | 384 GB/s |
| 带宽（纯读） | 342-368 GB/s | — |
| BF16 GEMM | 29-31 TFLOPS | — |
| FP16 GEMM | 30.9 TFLOPS | — |
| FP32（no TF32） | 9.7 TFLOPS | — |
| FP32（TF32） | 16.7 TFLOPS | — |
| 满载 | 2205 MHz / 75 W / 66 °C | TGP 45-100 W |
| **脊点 BF16** | **≈ 93 FLOP/B** | ≈ 81（按 384 GB/s） |

**L2 悬崖**：工作集 < 32 MB 时测到最高 1386 GB/s（L2），≥ 32 MB 稳定 315 GB/s（HBM）。

**Qwen2.5-0.5B**（L24 d896 H14 KV2 hd64 dff4864 V151936 tie=True）

| 项 | 值 |
| --- | --- |
| 参数量 | 494,032,768（0.494 B） |
| BF16 权重（公式） | 0.920 GiB |
| 权重（实测 allocated） | 0.928 GiB |
| KV/token | 12288 B = 12 KiB（实测与公式完全一致） |
| decode 手算下限 | 2.958 ms @334 GB/s |
| decode 实测（HF） | 33.35 ms（B=1），有效带宽 29.6 GB/s |
| decode 实测（CUDA Graph 纯 GEMV） | 3.507 ms，有效带宽 281.7 GB/s |
| 192 个小 GEMV | eager 7.04 ms（36.6 µs/个）→ Graph 0.995 ms（5.2 µs/个） |
| prefill 实测 | seq 512→3.05 TFLOPS，1024→4.51，4096→2.77 |
| prefill 激活增量 | seq 512→187 MiB，1024→343，2048→654，4096→2250 |

**各模型 KV/token（BF16）**

| 模型 | L | KV | hd | KV/token |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | 24 | 2 | 64 | 12 KiB |
| Qwen2.5-1.5B | 28 | 2 | 128 | 28 KiB |
| Qwen2.5-7B | 28 | 4 | 128 | 56 KiB |
| Llama-3-8B | 32 | 8 | 128 | 128 KiB |

**踩过的坑**

| 现象 | 原因 | 怎么办 |
| --- | --- | --- |
| `ncu` 报 `ERR_NVGPUCTRPERM` | 性能计数器默认只给管理员 | NVIDIA 控制面板开「允许所有用户访问」，或以管理员跑 |
| `ncu` 报 `target application appears to be a batch script` | `ncu.bat` 不能包 `conda run` | 直接给 `python.exe` 绝对路径 |
| HF 下载打 `UserWarning: ... symlinks` | Windows 不支持 symlink | 无害，或设 `HF_HUB_DISABLE_SYMLINKS_WARNING=1` |
| 小工作集带宽「虚高」到 1386 GB/s | 数据全在 32 MB L2 里 | 带宽对账时工作集必须 >> 32 MB |
| `AutoModelForCausalLM.from_config` 占显存 | 默认在 CPU 建 | 外面套 `with torch.device("meta")` |
| `DynamicCache` 没有 `key_cache` 属性 | transformers 5.x 改了结构 | 用 `kv.layers[i].keys / .values`，或 fallback 到迭代 |
