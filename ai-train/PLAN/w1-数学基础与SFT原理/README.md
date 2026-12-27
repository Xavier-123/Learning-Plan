# 第 1 周 · 数学基础与 SFT 原理 —— 自学课程清单

> 上级计划：[`PLAN-大模型后训练拔尖学习路线.md`](../../PLAN-大模型后训练拔尖学习路线.md) 的「第 1 周 · 数学基础与 SFT 原理」。
> 本周目标：补齐后训练所需的数学基础，理解 SFT 的训练目标，并能脱离框架手写带 Loss Mask 的 SFT Loss。

## 本文件怎么用

| 约定 | 说明 |
| --- | --- |
| 节奏 | 7 天，每天 4 小时：理论 60 分钟 → 源码 60 分钟 → 代码实践 90 分钟 → 实验总结 30 分钟 |
| 每天的结构 | 课程清单（学什么 / 怎么学 / 多久 / 完成标准）→ 知识点精讲 → 代码 → 自测题 → 当日产出 |
| 代码 | 代码块上方的文件名就是建议的保存路径（统一放在 `code/`）。**全部代码都在本机实跑通过**，环境见 [0.2](#env)，逐项验证结果见[附录 F](#verify) |
| ⚑ | 标 ⚑ 的段落是实测踩到的坑，优先看 |
| 前置 | 不从零补概念。已经熟的条目直接做「完成标准」里的自测，过了就跳 |

## 目录

- [0. 开课前准备](#prep)
- [1. 本周知识地图](#map)
- [2. 七天总表](#week)
- [Day 1 · 后训练全景 + 概率论](#day-1)
- [Day 2 · 信息论 + 从最大似然推导交叉熵](#day-2)
- [Day 3 · 优化理论 + 统计学](#day-3)
- [Day 4 · 强化学习基础 + SFT 训练方式](#day-4)
- [Day 5 · 源码阅读](#day-5)
- [Day 6 · 手写 SFT Loss + 两套数据](#day-6)
- [Day 7 · 实验 1：原始数据 SFT 基线](#day-7)
- [附录 A · 自测题参考答案](#answers) · [B · 源码阅读工作表](#worksheet) · [C · 实验记录模板](#record) · [D · 常见坑清单](#pitfalls) · [E · 参考资料](#refs) · [F · 验证记录](#verify)

---

<a id="prep"></a>
## 0. 开课前准备

### 0.1 本周产出（周五晚上逐项核对）

来自总计划，括号里是本文件里对应的交付物：

- [ ] 1 份算法原理总结：交叉熵、KL 散度、AdamW（Day 1–3 的 `notes/`，用自己的话写，不抄本文件）
- [ ] 手写 SFT Loss（含 Loss Mask），与 `CrossEntropyLoss` 比对一致（[6.3](#sft-loss-code) 的 `sft_loss.py`；一致性由 `test_sft_loss.py` 第 [1] 项证明）
- [ ] 两套 SFT 数据：原始数据 / 高质量数据（[6.5](#data-prep) 的 `prepare_data.py` 跑两次）
- [ ] 实验 1：原始数据 SFT 的训练曲线与验证集结果（[Day 7](#day-7) 的 `train_sft.py` + `plot_curves.py`）

此外每周固定五件事：1 个算法原理总结、1 次源码阅读与代码注释（Day 5）、1 个独立实验（实验 1）、1 份实验记录（[附录 C](#record) 模板）、1 次技术复盘（Day 7 最后 30 分钟）。

### 0.2 环境与版本<a id="env"></a>

本文件的所有代码在下面这套环境里实测通过。版本很重要：transformers 5.x 相对 4.x 有多处不兼容改动，见 0.3。

| 项 | 本机实测 |
| --- | --- |
| conda 环境 | `llamafactorry`（Python 3.12.13） |
| torch | 2.13.0+cu132，CUDA 可用 |
| transformers / trl / peft | 5.27.0 / 1.12.0 / 0.20.0 |
| bitsandbytes / datasets / accelerate | 0.50.2 / 5.2.0 / 1.14.0 |
| GPU | RTX 5060 Laptop，8 GB（Blackwell） |
| 已装 | matplotlib 3.11.1、pandas 3.0.5、tensorboard 2.21.0 |
| **未装** | flash-attn、deepspeed、liger-kernel、pytest（所以测试脚本用纯 `assert`，不依赖 pytest） |
| 控制台 | Windows，默认 GBK 编码（见 [Day 1 的 ⚑](#gbk)） |

自检命令（在本目录下执行）：

```bash
conda activate llamafactorry
python -c "import torch, transformers, trl, peft, datasets; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, trl.__version__, peft.__version__, datasets.__version__)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
```

本机输出：`2.13.0+cu132 True 5.27.0 1.12.0 0.20.0 5.2.0`。版本不同也能跑，但要先看 0.3。

### 0.3 ⚑ transformers 5.x 与 4.x 的不兼容点（都在本机 5.27.0 上核实过）

| 4.x 的写法 | 5.27.0 的实际情况 | 本文件代码的做法 |
| --- | --- | --- |
| `Trainer(tokenizer=tok)` | 构造函数里没有 `tokenizer` 参数了 | `processing_class=tok` |
| `TrainingArguments(warmup_ratio=0.03)` | 字段已不存在。`warmup_steps` 传小于 1 的浮点数表示「占总步数的比例」 | 自己换算成整数步再传，两个大版本都适用 |
| `gradient_checkpointing=True` | 字段还在但已弃用（v6 移除），新名是 `activation_checkpointing` | 用 `activation_checkpointing=True` |
| `group_by_length=True` | 字段不存在，改为 `train_sampling_strategy="group_by_length"` | Day 5 选做 |
| `evaluation_strategy=` | 已移除，只用 `eval_strategy=` | 用 `eval_strategy` |
| `apply_chat_template(msgs, tokenize=True)` 返回 `list[int]` | 返回 dict（含 `input_ids`、`attention_mask`） | 写 `return_dict=True` 后取 `["input_ids"]` |
| `from_pretrained(torch_dtype=...)` | 改名为 `dtype=` | `dtype=torch.bfloat16` |
| 加载模型不联网 | 默认启用「Hub kernels」，会联网下载 `kernels-community/*` 的优化算子；离线时直接报错 | `use_kernels=False`（全局开关是环境变量 `USE_HUB_KERNELS`） |

### 0.4 目录约定

本周目录（本文件所在目录）下：

```text
w1-数学基础与SFT原理/
├── README.md              ← 本文件
├── code/                  ← 本文件里的代码块，按标注的文件名保存
├── notes/                 ← 每日笔记：d1-overview.md、d2-derivation.md、d4-cards.md …
├── data/raw/              ← prepare_data.py --name raw 的输出（train.jsonl / val.jsonl / report.txt）
├── data/hq/               ← prepare_data.py --name hq --filter 的输出
└── outputs/exp1_raw/      ← train_sft.py 的输出（log_history.json、run_summary.json、curves.png）
```

下文所有命令都假设当前目录是本周目录、脚本在 `code/` 下。

### 0.5 显存预算：8 GB 显卡怎么跑 Qwen3-4B

显存大头只有三类：**权重、梯度 + 优化器状态、激活值**。全参微调时每个参数要占约 12～16 字节（bf16 权重 2 + bf16 梯度 2 + 两个 fp32 的 Adam 矩 8，混合精度实现另有 4 字节的 fp32 母权重），4B 模型就是 48～64 GB，还没算激活值——单张 8 GB 卡不可能。LoRA / QLoRA 只给新增的低秩矩阵存梯度和优化器状态，所以瓶颈变成「基座权重放不放得下」。

| 方式 | 基座权重占用 | Qwen3-0.6B 实测峰值 | Qwen3-4B | 结论（8 GB 卡） |
| --- | --- | --- | --- | --- |
| 全参微调 | bf16，2 字节/参数 | 7.17 GB（bs 4、长度 256、8bit AdamW） | ≈ 48 GB 起 | 不可行，需要多卡 DeepSpeed ZeRO-3 |
| LoRA | bf16，2 字节/参数 | 4.39 GB（bs 4、长度 256） | 权重就要 8 GB | 4B 不可行；Qwen3-1.7B（权重 3.4 GB）可行 |
| QLoRA | 4bit NF4，约 0.5 字节/参数 | 4.20 GB（bs 4、长度 256） | 6.09 GB（bs 1、长度上限 1024，实测） | 可行，8 GB 卡上跑 4B 的唯一途径 |

本周实验 1 的推荐配置因此是 **Qwen3-4B-Base + QLoRA**（见 [Day 7](#day-7)）。第 2 周的「全参 vs LoRA」对比需要更大的卡，或临时租一台多卡机器。

两点提醒：

- QLoRA 的峰值显存与样本的实际长度有关。4B 的实测用的是 alpaca，最长样本 454 个 token；换成接近 1024 的长样本会更高，估计 7 GB 左右（未实测）。显存不够时先把 `--max_len` 降到 512。
- 量化有代价。0.6B 上训练前的验证集 `nll`：bf16 基座（LoRA）是 2.162，4bit 基座（QLoRA）是 2.285——QLoRA 的起点更差，需要在实验记录里注明用的是哪种方式。

> 模型按总计划固定为 Qwen3-4B（`Qwen/Qwen3-4B-Base`）。Hub 上已有更新的 Qwen3.5 系列，但它的模板和模型结构（含循环 / 卷积层）都不同，本周不要换，避免引入额外变量。

---

<a id="map"></a>
## 1. 本周知识地图

每个箭头都是「左边不懂，右边就学不下去」的依赖关系。

```text
概率论 ──链式法则──► 自回归分解 ──► 最大似然估计 ──► 交叉熵 = 熵 + KL 散度 ◄── 信息论
  │                                        │                     │
  │ 期望 / 方差                            ▼                     ▼
  └──► 蒙特卡洛估计的 1/√N 规律          SFT Loss          KL Penalty（Reference Model，第 3～6 周）
        （batch、group size、评测集大小）     │
                                            │
优化理论：SGD ─► AdamW ─► 梯度裁剪 / 学习率调度 ──► Trainer 训练循环 ◄── sft_loss.py + train_sft.py
                                            ▲
统计学：分布与采样、置信区间、假设检验 ─────┘（读实验结果时用）

强化学习基础：MDP ─► Policy ─► Value / Q / Advantage ──► 策略梯度 / PPO（第 5 周）
```

一句话版本：**SFT 就是在「自回归分解」给出的条件分布上做最大似然，损失函数是交叉熵，等价于把模型往数据分布拉近（最小化 KL）；AdamW 负责怎么走，梯度裁剪和学习率调度负责走得多稳。**

---

<a id="week"></a>
## 2. 七天总表

| 天 | 理论（60 min） | 源码（60 min） | 动手（90 min） | 当日产出 |
| --- | --- | --- | --- | --- |
| [1](#day-1) | 后训练全景；条件概率、期望、方差、KL 散度 | 通读综述 arXiv 2604.07941 的引言与统一框架 | `day1_prob_kl.py` | 全景笔记 |
| [2](#day-2) | 信息论；从最大似然推导交叉熵 | 对照 `ForCausalLMLoss`（先只看它做了什么） | `day2_mle_ce.py` | 公式推导笔记 |
| [3](#day-3) | SGD、AdamW、梯度裁剪、学习率调度；统计学 | `torch.optim.AdamW`、`get_cosine_schedule_with_warmup` | `day3_optim.py`、`day3_stats.py` | 优化与采样笔记 |
| [4](#day-4) | MDP、Policy、Value、Advantage；Full / LoRA / QLoRA | `peft` 的 `LoraLayer.update_layer` | `day4_rl_basics.py`、`day4_lora.py` | 概念卡 |
| [5](#day-5) | Chat Template、Loss Mask、Packing | `CrossEntropyLoss`、`Trainer`、`DataCollator`、`SFTTrainer` | `day5_ce_internals.py` + 工作表 | 源码注释 + 工作表 |
| [6](#day-6) | 序列处理：Padding、截断、Dynamic Batching | 回读自己的 `sft_loss.py` | `sft_loss.py`、`test_sft_loss.py`、`chatml.py`、`test_chatml.py`、`prepare_data.py` | 手写 Loss 脚本、两套数据集 |
| [7](#day-7) | 训练动力学：loss 曲线怎么读 | 回读 `Trainer.training_step` 的梯度累积逻辑 | `train_sft.py`、`plot_curves.py`、`check_ga.py` | 训练曲线、实验记录、复盘 |

---

<a id="day-1"></a>
## Day 1 · 后训练全景 + 概率论

> 一句话目标：建立「后训练 = Rollout / Reward / Policy Optimization / Evaluation 四个环节一起迭代」的整体认识；把条件概率、期望方差、KL 散度练到不查资料就能写出来。

### 1.1 课程清单

| # | 内容 | 怎么学 | 时长 | 完成标准（能对自己回答） |
| --- | --- | --- | --- | --- |
| 1.1 | 后训练全景：传统三阶段（SFT → RM → PPO）与多阶段迭代体系（SFT → 偏好优化 → 推理 RL → Agentic RL → 蒸馏 / 评测 / 回流）；技术趋势表 | 读总计划第一节，合上资料画一张自己的流程图 | 20 min | 四个环节各指什么？SFT / DPO / PPO / GRPO 的训练轨迹分别来自哪里？ |
| 1.2 | 通读综述 *Large Language Model Post-Training: A Unified View of Off-Policy and On-Policy Learning*（arXiv 2604.07941，Zhao et al., 2026） | 只读引言与统一框架部分。记下 3 个本周能回答、3 个要等后面周次的问题 | 40 min | 作者用什么维度组织后训练方法？off-policy 与 on-policy 的分界是什么？SFT 落在哪里？ |
| 1.3 | 条件概率与链式法则 | 手推一遍自回归分解式 | 10 min | 为什么自回归模型定义的是一个合法的概率分布？ |
| 1.4 | 期望与方差 | 推导 $\mathrm{Var}[\bar X_N]=\sigma^2/N$ | 10 min | 要把估计误差减半，样本量要乘几？ |
| 1.5 | KL 散度：定义、非负性、不对称性、支撑集条件；用样本估计 KL | 先证非负，再跑 `day1_prob_kl.py` | 20 min | 自测题 Q2、Q3、Q5 全部能答 |

源码时段（60 min）用于 1.2 的综述；代码时段跑下面的脚本并把输出与自己的推导对照。

### 1.2 知识点精讲

**后训练全景。** 总计划把后训练拆成四个必须一起看的环节：Rollout（数据 / 轨迹怎么来）、Reward（好坏怎么判）、Policy Optimization（怎么更新）、Evaluation（是否真的变好）。第 1 周只碰其中两块：Policy Optimization 里最简单的 SFT，以及 Evaluation 里最基础的「验证集损失」。综述（1.2）的主线是**轨迹的来源**：用外部写好的固定数据训练叫 off-policy（SFT、DPO 都属于这一类），用当前策略实时生成的数据训练叫 on-policy（PPO、GRPO 属于这一类）。摘要里还把后训练方法的作用分成三类——让有用行为变得可达（support expansion）、改进已有行为（policy reshaping）、在阶段之间保持行为（behavioral consolidation）。读的时候把每遇到一个方法就问：它的数据从哪来？它改变的是这三件事里的哪一件？

**链式法则 → 自回归分解。** 对任意序列，由条件概率的定义 $P(A\mid B)=P(A,B)/P(B)$ 反复展开：

$$
P(y_1,\dots,y_T\mid x)=\prod_{t=1}^{T}P(y_t\mid x,y_{<t})
$$

语言模型就是这张式子右边的每一个因子：输入前缀 $x,y_{<t}$，输出一个在词表上的概率分布（logits 过 softmax）。两边取对数，连乘变求和：

$$
\log P(y\mid x)=\sum_{t=1}^{T}\log P(y_t\mid x,y_{<t})
$$

这是后面所有损失的源头：**序列的负对数似然 = 逐 token 负对数似然之和**。

**期望、方差与 $1/\sqrt N$。** $\mathbb E_{x\sim p}[f(x)]=\sum_x p(x)f(x)$。当求和算不动（词表太大、轨迹空间太大）时用样本平均估计：$\hat\mu_N=\frac1N\sum_i f(x_i)$，它无偏，且 $\mathrm{Var}[\hat\mu_N]=\sigma^2/N$，标准误为 $\sigma/\sqrt N$。要让误差减半，样本量要乘 4。这一条贯穿整个计划：batch size、GRPO 的 group size、评测集大小，全在用它换稳定性。

**KL 散度。** 度量「用分布 Q 近似分布 P」时多付出的代价：

$$
D_{\mathrm{KL}}(P\Vert Q)=\sum_x P(x)\log\frac{P(x)}{Q(x)}=\mathbb E_{x\sim P}\!\left[\log\frac{P(x)}{Q(x)}\right]
$$

三个必须会的性质：

1. **非负**，且当且仅当 $P=Q$ 时取 0。证明用不等式 $\log u\le u-1$：
   $-D_{\mathrm{KL}}(P\Vert Q)=\mathbb E_{P}\big[\log\frac{Q}{P}\big]\le\mathbb E_{P}\big[\frac{Q}{P}-1\big]=1-1=0$。
2. **不对称**：$D_{\mathrm{KL}}(P\Vert Q)\ne D_{\mathrm{KL}}(Q\Vert P)$，它不是距离。约定：竖线左边是「样本的来源」，期望里的样本从它采。
3. **支撑集**：若 $P(x)>0$ 而 $Q(x)=0$，则 KL 为 $+\infty$。

**用样本估计 KL（KL Penalty 的实际算法）。** RLHF 里要算 $D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{ref})$，而手里的回答 $y_i$ 是从当前策略 $\pi_\theta$ 采的，正好是期望里的分布，可以直接做蒙特卡洛估计。两种常用估计量（令 $r_i=\pi_{ref}(y_i)/\pi_\theta(y_i)$）：

- $k_1$：$\frac1N\sum_i\big[\log\pi_\theta(y_i)-\log\pi_{ref}(y_i)\big]$，直接但小批量时可能为负、方差大
- $k_3$：$\frac1N\sum_i\big[r_i-1-\log r_i\big]$，每一项恒 $\ge 0$，期望仍等于 KL

两者都无偏，差别只在方差。下面的脚本会展示：两个分布接近时 $k_3$ 的方差小两个数量级；但 Q 在 P 的低概率区给了很大概率时 $r_i$ 的右尾很重，$k_3$ 的方差反而更大。没有免费的午餐。

### 1.3 代码：`code/day1_prob_kl.py`

<a id="gbk"></a>

> ⚑ **Windows 控制台编码**：本机控制台默认 GBK，`print` 里出现 `⇔`、`−`（U+2212 减号）、`P̂` 这类字符会直接抛 `UnicodeEncodeError` 把脚本打断。所以所有脚本开头都有两行 `sys.stdout.reconfigure(errors="replace")` 兜底，并且输出里只用 GBK 能表示的符号（`‖ ≥ √ × → · α` 都可以；`− ⇔ ² ✓ ✗` 不行，用 ASCII 代替）。

**文件：`code/day1_prob_kl.py`**

```python
"""
Day 1 练习：链式法则、期望与方差、熵 / 交叉熵 / KL、KL 的采样估计。
只依赖 torch：python day1_prob_kl.py
建议先手推，再跑代码对答案；每个 print 都对应理论清单里的一个知识点。
"""
import itertools
import math
import sys

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")   # Windows 控制台默认 GBK：无法编码的字符替换成 ?，避免 print 报错中断

torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)

# =============================================================================
# 1. 链式法则 → 自回归分解：P(y_1..y_T | x) = Π_t P(y_t | x, y_<t)
#    用一个玩具「语言模型」验证：cond[t] 是 (V**t, V) 的 logits 表，
#    第 i 行表示「前缀编号为 i」时下一个 token 的打分（x 视为固定条件，省略不写）。
# =============================================================================
V, T = 5, 3                                   # 词表大小 5，序列长度 3
cond = [torch.randn(V**t, V) for t in range(T)]


def prefix_id(prefix):
    """把前缀（token 下标元组）编码成行号：按 V 进制理解，空前缀 → 0。"""
    idx = 0
    for tok in prefix:
        idx = idx * V + tok
    return idx


def log_prob_next(prefix, tok):
    """log P(y_t = tok | prefix)。模型 forward 的最后一步就是它：logits → log_softmax → 取目标位置。"""
    return cond[len(prefix)][prefix_id(prefix)].log_softmax(dim=-1)[tok]


def sequence_log_prob(seq):
    """log P(y_1..y_T | x) = Σ_t log P(y_t | y_<t, x)。
    概率的连乘在 log 空间变成求和 —— 这就是 NLL 损失可以「逐 token 求和」的原因。"""
    return sum(log_prob_next(seq[:t], tok) for t, tok in enumerate(seq))


all_seqs = list(itertools.product(range(V), repeat=T))
total = torch.stack([sequence_log_prob(s).exp() for s in all_seqs]).sum()
print(f"[1 链式法则] {len(all_seqs)} 条完整序列的概率之和 = {total:.6f}（应为 1：自回归模型定义了一个合法分布）")

seq = (1, 3, 0)
steps = [log_prob_next(seq[:t], tok) for t, tok in enumerate(seq)]
print(f"            序列 {seq} 的逐步 log 概率 = {[f'{x:.4f}' for x in steps]}")
print(f"            log P(序列) = {sum(steps):.4f}  →  这条样本的 NLL = {-sum(steps):.4f}")

# =============================================================================
# 2. 期望与方差：蒙特卡洛估计的标准差随样本量 N 按 1/√N 下降。
#    后面 batch size、GRPO 的 group size、评测集大小为什么「越大越稳」，都是这一条。
# =============================================================================
p = torch.tensor([0.1, 0.2, 0.3, 0.4])
x = torch.tensor([0.0, 1.0, 2.0, 3.0])          # 随机变量 X 的取值
e_exact = (p * x).sum()                          # E[X] = Σ x·p(x)
var_exact = (p * (x - e_exact) ** 2).sum()       # Var[X] = E[(X − E[X])²]
print(f"\n[2 期望/方差] E[X] = {e_exact:.4f}   Var[X] = {var_exact:.4f}   σ = {var_exact.sqrt():.4f}")

TRIALS = 4000                                    # 每种 N 重复 4000 次独立估计
for n in (1, 10, 100, 1000, 10000):
    samples = torch.multinomial(p.repeat(TRIALS, 1), n, replacement=True)   # (TRIALS, n) 类别下标
    est = x[samples].mean(dim=1)                 # 每一行 = 用 n 个样本对 E[X] 做的一次估计
    print(f"   N={n:>5}  估计量均值={est.mean():.4f}  估计量标准差={est.std():.4f}  理论值 σ/√N={var_exact.sqrt() / math.sqrt(n):.4f}")


# =============================================================================
# 3. 熵、交叉熵、KL 的关系：H(P, Q) = H(P) + KL(P ‖ Q)
# =============================================================================
def entropy(p):
    """H(P) = −Σ p log p：用 P 自己编码 P 的样本的平均代价（理论下界）。p=0 的项按 0·log0 = 0 处理。"""
    p = p[p > 0]
    return -(p * p.log()).sum()


def cross_entropy(p, q):
    """H(P, Q) = −Σ p log q：用 Q 编码「来自 P 的样本」的平均代价。"""
    keep = p > 0                                  # 只在 P 有概率质量的位置上求和
    return -(p[keep] * q[keep].log()).sum()


def kl_divergence(p, q):
    """KL(P ‖ Q) = Σ p log(p/q) ≥ 0，当且仅当 P = Q 时取 0。方向约定：P 是采样来源，Q 是被比较的模型。"""
    keep = p > 0
    if (q[keep] == 0).any():                      # P 有质量而 Q 概率为 0 → 代价无穷大
        return float("inf")
    return (p[keep] * (p[keep].log() - q[keep].log())).sum()


P = torch.tensor([0.9, 0.05, 0.04, 0.01])          # P：集中在一个 token 上（比如模型很有把握）
Q = torch.tensor([0.25, 0.25, 0.25, 0.25])        # Q：均匀（比如模型完全不会猜）
H_P, H_PQ = entropy(P), cross_entropy(P, Q)
KL_PQ, KL_QP = kl_divergence(P, Q), kl_divergence(Q, P)
print(f"\n[3 熵/交叉熵/KL] P = {[round(v, 4) for v in P.tolist()]}   Q = {[round(v, 4) for v in Q.tolist()]}")
print(f"                H(P) = {H_P:.4f}   H(P,Q) = {H_PQ:.4f}")
print(f"                H(P) + KL(P‖Q) = {H_P + KL_PQ:.4f}  →  交叉熵 = 熵 + KL；熵与模型无关，所以最小化交叉熵 <=> 最小化 KL")
print(f"                KL(P‖Q) = {KL_PQ:.4f}   KL(Q‖P) = {KL_QP:.4f}  →  KL 不对称，不能当距离用")


# =============================================================================
# 4. KL 的采样估计：KL Penalty 在代码里到底怎么算。
#    训练时手里只有「当前策略 P = π_θ」采出来的样本，要估计
#        KL(P ‖ Q) = E_{y~P}[ log P(y) − log Q(y) ]        （Q = π_ref，即 Reference Model）
#    下面两种估计量的期望都是 KL，差别在方差。
# =============================================================================
def kl_k1(logp, logq):
    """k1：直接对 log(P/Q) 取样本均值。无偏；单个样本可正可负，小批量时估计值可能为负。"""
    return (logp - logq).mean(dim=-1)


def kl_k3(logp, logq):
    """k3：令 r = Q/P，对 (r - 1) - log r 取样本均值。
    每一项恒 ≥ 0（因为 log r ≤ r - 1），期望仍等于 KL。这是 GRPO 类实现里常见的「低方差 KL」估计量
    （Schulman 的 k3）；你用的框架默认用 k1 / k2 / k3 中的哪一个，第 6 周读 OpenRLHF 源码时核对。"""
    r = (logq - logp).exp()
    return (r - 1 - r.log()).mean(dim=-1)


def study(p_, q_, n, gen):
    """从 P 采 n 个样本估计一次 KL，重复 TRIALS 次；返回 k1、k3 估计量的 (均值, 标准差)。"""
    idx = torch.multinomial(p_.repeat(TRIALS, 1), n, replacement=True, generator=gen)   # (TRIALS, n)
    logp, logq = p_[idx].log(), q_[idx].log()
    out = []
    for f in (kl_k1, kl_k3):
        est = f(logp, logq)
        out += [est.mean().item(), est.std().item()]
    return out


cases = [
    ("两个分布接近（训练初期、约束生效时的常见情形）",
     torch.tensor([1.0, 0.8, 0.5, 0.2]).softmax(dim=-1), torch.tensor([0.9, 0.9, 0.4, 0.3]).softmax(dim=-1)),
    ("Q 在 P 的低概率区给了很大概率（比值 r 会很大）",
     torch.tensor([5.0, 2.0, 1.0, 0.0]).softmax(dim=-1), torch.full((4,), 0.25)),
]
gen = torch.Generator().manual_seed(0)
for name, Pc, Qc in cases:
    print(f"\n[4 KL 采样估计] {name}")
    print(f"   P = {[round(v, 4) for v in Pc.tolist()]}\n   Q = {[round(v, 4) for v in Qc.tolist()]}")
    print(f"   真值 KL(P‖Q) = {kl_divergence(Pc, Qc):.4f}")
    for n in (4, 32, 256):
        k1m, k1s, k3m, k3s = study(Pc, Qc, n, gen)
        print(f"   每次估计用 n={n:>3} 个样本:  k1 = {k1m:.4f} ± {k1s:.4f}   k3 = {k3m:.4f} ± {k3s:.4f}")
print("   结论：两个分布接近时 k3 方差小得多且恒非负；但当 Q 在 P 的低概率区给了很大概率时，")
print("        比值 r 的右尾很重，k3 的方差反而超过 k1。没有免费的午餐：选哪种估计量取决于两个分布差多远。")
```

运行要点（本机输出）：

- `[2]` 的估计量标准差与理论值 $\sigma/\sqrt N$ 逐行吻合：N=100 时 0.1000，N=10000 时 0.0100。
- `[3]` 交叉熵 1.3863 = 熵 0.4194 + KL 0.9669；反向 KL(Q‖P) = 1.3450，两者不相等。
- `[4]` 分布接近时（真值 0.0050），n=4 的估计：k1 为 0.0034 ± 0.0502，k3 为 0.0050 ± 0.0004；分布差距大时（真值 1.0757）：k1 为 1.0829 ± 0.4354，k3 为 1.0916 ± 1.5529。

### 1.4 自测题

1. 写出自回归分解式，并说明为什么语言模型的「序列概率」可以逐 token 计算。
2. 证明 $D_{\mathrm{KL}}(P\Vert Q)\ge 0$，等号何时成立。
3. RLHF 里估计 $D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{ref})$ 时，样本来自哪个分布？为什么必须是它？
4. 评测 200 题：模型 A 80%，模型 B 81%。能说 B 更好吗？（先凭直觉答，Day 3 用 `day3_stats.py` 验证。）
5. $k_1$、$k_3$ 估计量各自的性质？什么时候 $k_3$ 的方差反而更大？

参考答案见[附录 A](#answers)。

### 1.5 当日产出

`notes/d1-overview.md`：后训练流程图 + 四环节各自的输入输出 + 综述的 6 个问题（3 个已能答、3 个待后续）+ 上面 5 道自测题的答案。

---

<a id="day-2"></a>
## Day 2 · 信息论 + 从最大似然推导交叉熵

> 一句话目标：能从「最大化数据的似然」一步步推出 $\mathcal L_{\mathrm{SFT}}$，并说清楚它同时是交叉熵、是 KL；能解释困惑度和两种「平均」的差别。

### 2.1 课程清单

| # | 内容 | 怎么学 | 时长 | 完成标准 |
| --- | --- | --- | --- | --- |
| 2.1 | 自信息、熵、交叉熵、联合 / 条件熵、互信息（决策树里叫「信息增益」） | 读 MML 第 6 章相关小节，自己算一遍下面例子的熵 | 20 min | 交叉熵 = 熵 + KL 的推导能默写 |
| 2.2 | **从最大似然估计推导交叉熵**（本周必会） | 合上任何资料，从似然函数写到 SFT 损失，再从经验分布写到 KL | 25 min | 推导里每一步都说得出理由（5 个步骤，见 2.2） |
| 2.3 | 困惑度；token 级平均 vs 样本级平均；训练损失 vs 测试损失 | 跑 `day2_mle_ce.py`，对照输出理解 | 15 min | 自测题 Q3、Q4 |

源码时段：打开 `transformers/loss/loss_utils.py`，只看 `ForCausalLMLoss` 这 15 行做了什么（不用看懂为什么），Day 5 再回头精读。

### 2.2 知识点精讲

**信息论的五个量（单位是 nats，即以 e 为底；以 2 为底则叫 bits）。**

| 量 | 定义 | 直觉 |
| --- | --- | --- |
| 自信息 | $I(x)=-\log p(x)$ | 小概率事件发生时「很惊讶」 |
| 熵 | $H(P)=-\sum_x p(x)\log p(x)=\mathbb E_P[I]$ | 分布自身的平均惊讶程度；用 P 自己编码 P 的样本的最短平均码长 |
| 交叉熵 | $H(P,Q)=-\sum_x p(x)\log q(x)=\mathbb E_P[-\log q]$ | 用 Q 编码「来自 P 的样本」的平均代价 |
| 条件熵 | $H(Y\mid X)=H(X,Y)-H(X)$ | 知道 X 之后 Y 还剩多少不确定 |
| 互信息 | $I(X;Y)=H(Y)-H(Y\mid X)=H(X)-H(X\mid Y)$ | 知道 X 之后 Y 的不确定性减少了多少；决策树 ID3 里的「信息增益」就是它 |

对语言模型：模型在位置 $t$ 对真实 token 的「惊讶度」是 $-\log\pi_\theta(y_t\mid x,y_{<t})$，训练损失就是它在数据上的平均值。

**推导：从最大似然到交叉熵（5 步）。**

设训练集 $\mathcal D=\{(x^{(i)},y^{(i)})\}_{i=1}^{N}$，模型是 $\pi_\theta$。

1. **似然。** 假设样本独立同分布，看到这份数据的概率是 $L(\theta)=\prod_{i=1}^{N}\pi_\theta(y^{(i)}\mid x^{(i)})$。最大似然估计就是选让这份数据最「不奇怪」的 $\theta$。
2. **取对数。** 连乘不好算、数值会下溢，取负对数把连乘变求和：$-\log L(\theta)=-\sum_i\log\pi_\theta(y^{(i)}\mid x^{(i)})$。最小化它等价于最大化 $L(\theta)$。
3. **自回归分解。** 用 Day 1 的链式法则展开每个样本：$\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(y_t\mid x,y_{<t})$。注意每个条件概率都在**真实的上文** $y_{<t}$ 上求值（teacher forcing）。于是

$$
\mathcal L_{\mathrm{SFT}}=-\sum_{i}\sum_{t}\log\pi_\theta\big(y^{(i)}_t\mid x^{(i)},y^{(i)}_{<t}\big)
$$

这正是总计划里的 SFT 目标（那里省略了样本下标）。

4. **写成期望。** 把每个「(上文, 下一个 token)」对当作一个样本，数据集就定义了一个经验分布 $\hat p$（每对按出现频率取质量）。损失除以 token 总数后，恰好是 $-\log\pi_\theta(y_t\mid x,y_{<t})$ 在 $\hat p$ 下的期望，也就是模型与数据之间的**交叉熵** $H(\hat p,\pi_\theta)$（在「上文 → 下一个 token」的条件分布意义上）。**最大化似然 = 最小化交叉熵。**
5. **再写成 KL。** 由 $H(\hat p,\pi_\theta)=H(\hat p)+D_{\mathrm{KL}}(\hat p\Vert\pi_\theta)$，而 $H(\hat p)$ 只由数据决定、与 $\theta$ 无关，所以**最小化交叉熵 = 最小化 KL**。按 KL 的链式法则，这个 KL 等于「在每个上文上，数据的下一个 token 分布与模型分布之间的 KL，按上文出现频率取平均」。KL 非负、仅在两个分布相等时为 0：SFT 训练到的极限就是把训练集里的条件分布背下来——这也正是小数据训多了会过拟合的原因。

三个说法是同一件事：**最大化似然 ⇔ 最小化交叉熵 ⇔ 最小化与经验分布的 KL**。下面的代码用两条路线训练同一个玩具模型，得到的概率表逐位一致（最大差 $5\times10^{-7}$）。

**困惑度（PPL）。** $\mathrm{PPL}=\exp(\text{平均 NLL})$（nats）。可以理解为「模型在每个位置等效地在多少个候选 token 里犹豫」：平均 NLL 2.0 对应 PPL 7.4，3.0 对应 20.1。它只是损失函数的单调变换，没有额外信息；报告里两种写一个即可。

**三种「平均」，读日志前先确认是哪种。**

| 口径 | 公式 | 谁在用 | 特点 |
| --- | --- | --- | --- |
| 样本级平均 | 每条样本内部先平均，再对样本平均 | 一种可选口径，用之前要确认框架是否支持 | 长短样本权重相同 |
| token 级平均 | batch 内所有有效 token 等权：$\sum\text{NLL}/\#\text{token}$ | `CrossEntropyLoss(reduction="mean")`；HF Trainer、TRL 的默认口径 | 长样本主导 |
| 累积窗口 token 级 | 梯度累积时用整个窗口的 token 总数做分母 | Trainer 的 `num_items_in_batch`（Day 5） | 保证每个 token 等权，与 batch 怎么切无关 |

代码的 `[5]` 用同一批数据演示前两种口径能差多少：token 级 1.49，样本级 2.33。

**训练损失 vs 测试损失。** 训练损失永远偏乐观（模型见过这些样本）。代码 `[2]`：只有 100 条数据时训练 NLL 1.32、测试 NLL 2.35；数据到 10 万条两者收敛到同一个值。所以实验 1 必须报验证集指标。

### 2.3 代码：`code/day2_mle_ce.py`

**文件：`code/day2_mle_ce.py`**

```python
"""
Day 2 练习：最大似然估计（MLE）→ 交叉熵 → KL，三者是一回事。
用「下一个 token 分布」的玩具模型验证：
  (1) 最大化似然 == 最小化交叉熵（两条路线训练结果一致），最优解就是经验分布；
  (2) 交叉熵 = 熵 + KL；数据越多，模型离真实分布越近；
  (3) 训练损失 vs 测试损失；困惑度 PPL = exp(平均 NLL)；
  (4) log-softmax 的数值稳定性；
  (5) token 级平均 vs 样本级平均。
只依赖 torch：python day2_mle_ce.py
"""
import math
import sys

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")   # Windows 控制台默认 GBK：无法编码的字符替换成 ?，避免 print 报错中断

torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)

# -----------------------------------------------------------------------------
# 玩具设定：C 种上文（理解为 C 种 prompt），每种上文下有 V 个候选的下一个 token。
# P* 是真实分布（数据从这里采），模型 Q_θ = softmax(logits) 是一张可训练的 C×V 表。
# -----------------------------------------------------------------------------
C, V = 4, 20
P_STAR = (torch.randn(C, V) * 2.0).softmax(dim=-1)


def sample_data(n):
    """采 n 条样本 (c, y)：c ~ Uniform，y ~ P*(·|c)。合起来就是训练集 D。"""
    c = torch.randint(0, C, (n,))
    y = torch.multinomial(P_STAR[c], 1, replacement=True).squeeze(1)
    return c, y


def nll(logits, c, y):
    """负对数似然：NLL(θ) = -(1/N) Σ_i log Q_θ(y_i | c_i)。最小化 NLL <=> 最大化似然 Π_i Q_θ(y_i|c_i)。
    这里的 (1/N) 是「样本级平均」；LLM 把每条样本展开成逐 token 求和，就是 SFT 损失。"""
    logq = logits.log_softmax(dim=-1)
    return -logq[c, y].mean()


def empirical_distribution(c, y):
    """经验分布 P_hat(y|c) = count(c, y) / count(c)，w_c = count(c) / N 是上文的边缘分布。"""
    counts = torch.zeros(C, V).index_put_((c, y), torch.ones(c.numel()), accumulate=True)
    n_c = counts.sum(dim=1, keepdim=True)
    p_hat = torch.where(n_c > 0, counts / n_c.clamp(min=1), torch.full_like(counts, 1.0 / V))
    return p_hat, n_c.squeeze(1) / c.numel()


def cross_entropy_empirical(logits, p_hat, w_c):
    """与经验分布的交叉熵：H(P_hat, Q_θ) = Σ_c w_c Σ_y P_hat(y|c)·(-log Q_θ(y|c))。
    它与 NLL 是同一个量（下面用数值验证）。由 H(P_hat, Q) = H(P_hat) + KL(P_hat‖Q)，且 H(P_hat) 与 θ 无关，
    得到：最小化交叉熵 <=> 最小化 KL <=> 最大化似然。"""
    logq = logits.log_softmax(dim=-1)
    return (w_c[:, None] * p_hat * -logq).sum()


def kl_rows(p, q, w):
    """按上文加权平均的 KL：Σ_c w_c Σ_y p(y|c)·log[p(y|c)/q(y|c)]，p=0 的项跳过。"""
    keep = p > 0
    terms = torch.where(keep, p * (p.clamp_min(1e-30).log() - q.clamp_min(1e-30).log()), torch.zeros_like(p))
    return (w[:, None] * terms).sum()


def entropy_rows(p, w):
    """按上文加权平均的熵：Σ_c w_c·H(p(·|c))。"""
    keep = p > 0
    terms = torch.where(keep, -p * p.clamp_min(1e-30).log(), torch.zeros_like(p))
    return (w[:, None] * terms).sum()


def fit(logits, objective, steps=400, lr=0.2):
    """用 Adam 直接优化 logits 表。"""
    opt = torch.optim.Adam([logits], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        objective(logits).backward()
        opt.step()
    return logits.detach()


# =============================================================================
# (1) 最大化似然 == 最小化交叉熵
# =============================================================================
c, y = sample_data(2000)
p_hat, w_c = empirical_distribution(c, y)

l1 = torch.zeros(C, V, requires_grad=True)      # 路线 A：直接最小化 NLL
l2 = torch.zeros(C, V, requires_grad=True)      # 路线 B：最小化「与经验分布的交叉熵」
fit(l1, lambda l: nll(l, c, y))
fit(l2, lambda l: cross_entropy_empirical(l, p_hat, w_c))
Q1, Q2 = l1.softmax(dim=-1), l2.softmax(dim=-1)

print(f"[1] 路线 A（最大化似然）与路线 B（最小化交叉熵）得到的概率表最大差 = {(Q1 - Q2).abs().max():.2e}")
print(f"    logits 最大差 {((l1 - l2) - (l1 - l2).mean(dim=1, keepdim=True)).abs().max():.2e}（已去掉每行的整体平移："
      f"logits 每行同加一个数不改变 softmax，是无梯度方向，数值噪声只会在那里漂移）")
print("    最优解就是经验分布（频率表）:", torch.allclose(Q1, p_hat, atol=1e-2))
H_hat, H_hat_Q = entropy_rows(p_hat, w_c), cross_entropy_empirical(l1, p_hat, w_c)
KL_hat_Q = kl_rows(p_hat, Q1, w_c)
print(f"    训练后  H(P_hat) = {H_hat:.4f}   H(P_hat, Q) = {H_hat_Q:.4f}   KL(P_hat‖Q) = {KL_hat_Q:.4f}")
print(f"    验证    H(P_hat) + KL(P_hat‖Q) = {H_hat + KL_hat_Q:.4f}")

# =============================================================================
# (2) 数据量 N 与「模型离真值有多近」
# =============================================================================
print("\n[2] 数据越多，MLE 越接近真实分布（用 5 万条独立测试集评估）")
c_te, y_te = sample_data(50_000)
w_uniform = torch.full((C,), 1.0 / C)
for n in (100, 1000, 10_000, 100_000):
    c_tr, y_tr = sample_data(n)
    l = torch.zeros(C, V, requires_grad=True)
    fit(l, lambda l: nll(l, c_tr, y_tr), steps=600)
    with torch.no_grad():
        train_nll, test_nll = nll(l, c_tr, y_tr).item(), nll(l, c_te, y_te).item()
        kl_true = kl_rows(P_STAR, l.softmax(dim=-1), w_uniform).item()
    print(f"    N={n:>6}  训练 NLL={train_nll:.4f}  测试 NLL={test_nll:.4f}  KL(P*‖Q)={kl_true:.4f}")

# =============================================================================
# (3) 困惑度：PPL = exp(平均 NLL)。可理解为「模型在每个位置等效地在多少个候选里犹豫」
# =============================================================================
print()
for ce in (1.0, 2.0, 3.0):
    print(f"[3] 平均 NLL = {ce:.1f} nats  →  PPL = exp(NLL) = {math.exp(ce):.1f}")

# =============================================================================
# (4) 数值稳定性：为什么必须是 log_softmax，而不是 softmax 之后再 log
# =============================================================================
x = torch.tensor([0.0, 0.0, 0.0, -200.0])
big = torch.tensor([1000.0, 1000.0, 0.0])
print("\n[4] logits = [0, 0, 0, -200] 时，最后一个类别的 log 概率：")
print(f"    log(softmax(x)) = {x.softmax(dim=-1).log()[-1].item()}   ← exp(-200) 在 float32 下下溢为 0，log(0) = -inf")
print(f"    log_softmax(x)  = {x.log_softmax(dim=-1)[-1].item()}   ← 内部按 x - logsumexp(x) 计算，稳定")
print("    logits = [1000, 1000, 0] 时：")
print(f"    朴素公式 exp(x)/Σexp(x) = {(big.exp() / big.exp().sum()).tolist()}   ← exp(1000) = inf，出现 nan")
print(f"    torch.softmax(x)        = {[round(v, 4) for v in big.softmax(dim=-1).tolist()]}   ← 内部先减去最大值")

# =============================================================================
# (5) token 级平均 vs 样本级平均：同一批数据，两种「平均」给出不同的损失
# =============================================================================
nll_a = torch.tensor([2.0, 1.0, 0.5, 0.25, 0.1, 0.1])   # 样本 A：6 个 token
nll_b = torch.tensor([4.0, 4.0])                        # 样本 B：2 个 token，质量明显更差
all_nll = torch.cat([nll_a, nll_b])
token_mean = all_nll.mean()                             # 每个 token 等权（HF Trainer / TRL 的默认口径）
sample_mean = torch.stack([nll_a.mean(), nll_b.mean()]).mean()   # 每条样本等权
print(f"\n[5] token 级平均 = {token_mean:.4f}   样本级平均 = {sample_mean:.4f}")
print("    token 级平均下长样本主导损失；样本级平均下，短样本（哪怕只有 2 个 token）也占 50% 权重。读日志时先确认是哪一种。")
```

运行要点（本机输出）：

- `[1]` 两条路线的概率表最大差 4.77e-07；最优解与频率表一致；交叉熵 1.5433 = 熵 1.5429 + KL 0.0004。
- `[2]` N=100 时训练 NLL 1.32、测试 NLL 2.35、KL(真值‖模型) 0.79；N=100000 时变成 1.53 / 1.53 / 0.0004。
- `[4]` `log(softmax(x))` 给出 `-inf`，`log_softmax(x)` 给出 −201.0986。

### 2.4 自测题

1. 合上资料写出 2.2 的五步推导，每一步注明「用了什么假设或性质」。
2. 为什么 $H(\hat p)$ 与 $\theta$ 无关？这一步在推导里起了什么作用？
3. 训练损失从 2.3 降到 1.2，PPL 从多少降到多少？
4. 什么样的数据会让 token 级平均和样本级平均差很多？
5. 为什么 `log_softmax(x)` 比 `log(softmax(x))` 稳定？
6. 交叉熵对 logits 的梯度是什么？哪些位置的梯度恒为 0？（Day 6 的 `test_sft_loss.py` 第 [5] 项会验证。）

### 2.5 当日产出

`notes/d2-derivation.md`：五步推导 + 三个等价关系 + 自测题答案。

---

<a id="day-3"></a>
## Day 3 · 优化理论 + 统计学

> 一句话目标：能写出 AdamW 的更新式并解释它与「Adam + L2」的区别；知道 warmup、梯度裁剪各自防的是什么；能用置信区间和配对检验判断「两个模型的差异是不是噪声」。

### 3.1 课程清单

| # | 内容 | 怎么学 | 时长 | 完成标准 |
| --- | --- | --- | --- | --- |
| 3.1 | SGD 与 mini-batch：batch 内平均梯度是全体梯度的无偏估计，方差 ∝ 1/B | 手推无偏性 | 10 min | 有效 batch = bs × grad_accum × 卡数，为什么能这样拆？ |
| 3.2 | 动量与 Adam：一阶矩、二阶矩、偏差修正 | 手算 Adam 的第一步更新量 | 15 min | 解释「第一步步长 ≈ lr，与梯度大小无关」 |
| 3.3 | AdamW：解耦的权重衰减 | 对照 `torch/optim/adamw.py` 里的单步更新 | 10 min | 说清 Adam+L2 与 AdamW 的衰减力度差异来自哪里 |
| 3.4 | 梯度裁剪、学习率调度（warmup / cosine / WSD）、混合精度与显存估算 | 整理一张 SFT 常用超参范围表 | 15 min | 为实验 1 选出一组起点超参并说明理由 |
| 3.5 | 统计学：分布与采样、重要性采样、置信区间、假设检验 | 跑 `day3_stats.py` | 10 min | Day 1 自测题 Q4 的正确答案 |

源码时段：`torch/optim/adamw.py`（单张量更新路径）、`torch/nn/utils/clip_grad.py::clip_grad_norm_`、`transformers/optimization.py::get_cosine_schedule_with_warmup`。

### 3.2 知识点精讲

**SGD 与 mini-batch。** $\theta\leftarrow\theta-\eta\,\frac1B\sum_{i=1}^{B}\nabla\ell_i(\theta)$。mini-batch 平均梯度是全体数据梯度的无偏估计，方差与 $1/B$ 成正比（Day 1 的 $1/\sqrt N$）。一个优化器步骤消费的样本数叫**有效 batch**：`bs × grad_accum × 卡数`。梯度累积与「一次性喂大 batch」在数学上等价（都是全部样本损失之和除以同一个分母），数值上只差 bf16 噪声——Day 7 的 `check_ga.py` 会实测这一点。

**Adam。** 对每个参数维护梯度的指数滑动平均 $m$（方向）和梯度平方的指数滑动平均 $v$（尺度）：

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$
$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad \hat v_t=\frac{v_t}{1-\beta_2^t},\qquad
\theta_t=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon}
$$

$\hat m,\hat v$ 是偏差修正：$m,v$ 从 0 起步，前几步被初值「拽低」，除以 $1-\beta^t$ 补回来。直觉：SGD 的步长正比于梯度大小，Adam 的每个坐标步长都约为 $\eta\cdot\mathrm{sign}(g)$。一个直接推论是**第一步**：$\hat m_1=g$、$\hat v_1=g^2$，更新量恒为 $\eta\cdot g/(|g|+\varepsilon)\approx\eta$，与梯度大小无关（代码 `[1.2]`：梯度只有 $10^{-6}$，参数照样移动了 $0.99\,\eta$）。训练一开始所有参数同时走出 lr 大小的步子，很容易把预训练权重打坏——**这就是要 warmup 的原因**。

**AdamW。** 把权重衰减从梯度里拿出来，直接作用在参数上：

$$
\theta_t\leftarrow\theta_{t-1}-\eta\Big(\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon}+\lambda\,\theta_{t-1}\Big)
\quad\Longleftrightarrow\quad
\theta\leftarrow\theta(1-\eta\lambda);\ \ \theta\leftarrow\theta-\eta\frac{\hat m}{\sqrt{\hat v}+\varepsilon}
$$

若把 L2 项加进梯度（`Adam(weight_decay=λ)`），它会一起被 $\sqrt{\hat v}$ 缩放：梯度大的参数 $\sqrt{\hat v}$ 大，衰减几乎失效；梯度小的参数反而被猛拉向 0。代码 `[1.3]` 用两个梯度尺度相差 $10^4$ 倍的参数演示：Adam+L2 让它们分别变成 0.978 和 0.574，AdamW 让两者统一变成 0.938。

**梯度裁剪。** 全局范数裁剪：若 $\|g\|_2>c$，则 $g\leftarrow c\,g/\|g\|_2$。它只缩短步长、不改变方向。SFT 里偶尔出现的难样本会产生梯度范数尖峰，把当前步的更新带偏；裁剪把尖峰步的破坏限制住，正常步不受影响（代码 `[3]`：200 步里 96 步被裁，最大范数从 34.3 压到 1.0）。

**学习率调度。** 先线性 warmup 从 0 升到峰值，再衰减。常见衰减形状：cosine（降到 0）、linear、inverse-sqrt、WSD（warmup–stable–decay，长时间保持恒定再快速衰减）。transformers 5.27 里可选的调度器名：`linear`、`cosine`、`cosine_with_restarts`、`polynomial`、`constant`、`constant_with_warmup`、`inverse_sqrt`、`reduce_lr_on_plateau`、`cosine_with_min_lr`、`cosine_warmup_with_min_lr`、`warmup_stable_decay`。

**SFT 常用超参范围。** 下表是社区常见取值，用来选起点，不是定论（TRL 文档给 adapter 的建议是学习率约 1e-4；其余是常见工程取值，自己的数据上要扫）。

| 超参 | 全参 SFT | LoRA / QLoRA |
| --- | --- | --- |
| 学习率 | 1e-5 ～ 2e-5 | 1e-4 ～ 2e-4 |
| warmup | 总步数的 3% ～ 10% | 同左 |
| weight decay | 0 ～ 0.1 | 0 |
| 梯度裁剪 | 1.0 | 1.0 |
| Adam β | (0.9, 0.999) 或 (0.9, 0.95) | 同左 |
| 训练轮数 | 2 ～ 3 | 2 ～ 3 |
| 有效 batch | 32 ～ 128 条样本 | 同左 |
| LoRA r / α | — | 8 ～ 64 / 取 2r |
| LoRA dropout | — | 0.05 ～ 0.1 |

**混合精度与显存。** bf16 有 8 位指数、7 位尾数：动态范围够、精度低。训练时前向和反向用 bf16，优化器状态用 fp32。所以「升到 fp32 再算 log 概率」不是可选项：bf16 只有约 3 位十进制有效数字（Day 6 第 [6] 项实测 15.250 vs 15.2757）。

**统计学四件事。**

1. *采样与温度。* 模型输出是一个 categorical 分布。温度 $T$ 把 logits 除以 $T$ 再 softmax：$T\to0$ 趋近贪心，$T$ 大则更平坦。top-k 只保留概率最高的 k 个；top-p（nucleus）保留累计概率达到 p 的最小集合。这些是第 5 周以后 Rollout 的开关，SFT 阶段不用。
2. *重要性采样。* $\mathbb E_{x\sim p}[f(x)]=\mathbb E_{x\sim q}\big[\frac{p(x)}{q(x)}f(x)\big]$。用 q 的样本估计 p 下的期望，权重 $p/q$；p 与 q 差得越远权重方差越大（代码 `[3]`：权重范围 0.05 ～ 20.1）。这是 PPO 重要性比和第 10 周 off-policy 轨迹复用的共同基础。
3. *置信区间。* 准确率是比例，用 Wilson 区间。宽度与 $1/\sqrt N$ 成正比：80% 准确率下，100 题的 95% 区间是 ±7.8 个百分点，10000 题是 ±0.8 个百分点。
4. *假设检验。* 比较两个模型必须用同一批题、看**配对差**。配对 bootstrap：有放回地重抽题目，得到差值的经验分布；95% 区间不含 0 才叫显著（代码 `[2]`：同样「修好 6 题」，净提升 0 时不显著，净提升 3 个百分点时显著）。

### 3.3 代码：`code/day3_optim.py`

**文件：`code/day3_optim.py`**

```python
"""
Day 3 练习（一）：手写 SGD / AdamW、warmup + 余弦学习率调度、梯度裁剪，并与官方实现逐项对齐。
只依赖 torch（比对学习率调度时会用到 transformers，没装会自动跳过）。
python day3_optim.py
"""
import math
import sys

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")   # Windows 控制台默认 GBK：无法编码的字符替换成 ?，避免 print 报错中断

torch.manual_seed(0)
torch.set_printoptions(precision=6, sci_mode=False)


# =============================================================================
# 1. 手写优化器
# =============================================================================
class OptimizerHand:
    """优化器的公共部分：持有参数列表；zero_grad 把上一步的梯度清零（torch 优化器默认不会自动清）。"""

    def __init__(self, params, lr):
        self.params, self.lr = list(params), lr

    @torch.no_grad()
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()


class SGDHand(OptimizerHand):
    """最朴素的随机梯度下降：θ ← θ − η·g，g 是 mini-batch 上的平均梯度。"""

    @torch.no_grad()
    def step(self):
        for p in self.params:
            p.add_(p.grad, alpha=-self.lr)


class AdamWHand(OptimizerHand):
    """AdamW（Loshchilov & Hutter, 2017）。与「Adam + L2 正则」的区别只在权重衰减放在哪里。"""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr)
        self.eps, self.wd = eps, weight_decay
        self.b1, self.b2 = betas
        self.t = 0
        # m：梯度的一阶矩（方向），v：梯度平方的二阶矩（每个参数自己的梯度尺度）
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)               # m ← β1·m + (1−β1)·g
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)        # v ← β2·v + (1−β2)·g²
            m_hat = m / (1 - self.b1 ** self.t)                      # 偏差修正：t 很小时 m、v 被初值 0「拽低」了
            v_hat = v / (1 - self.b2 ** self.t)
            p.mul_(1 - self.lr * self.wd)                            # ① 解耦的权重衰减：直接按 lr·wd 缩小参数
            p.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)   # ② θ ← θ − lr·m̂ / (√v̂ + ε)


def make_problem():
    """带不同曲率的二次函数：loss(w) = 0.5·Σ a_i·(w_i − t_i)²。各维梯度尺度差异大，适合观察自适应优化器。"""
    g = torch.Generator().manual_seed(0)
    a = torch.rand(50, generator=g) * 10 + 0.1
    t = torch.randn(50, generator=g)
    return lambda w: 0.5 * (a * (w - t) ** 2).sum()


def run(opt_factory, steps):
    w = (torch.randn(50, generator=torch.Generator().manual_seed(1)) / 10).requires_grad_(True)   # 待优化参数
    opt, loss_fn = opt_factory([w]), make_problem()
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(w).backward()
        opt.step()
    return w.detach().clone()


w_hand = run(lambda ps: AdamWHand(ps, lr=1e-2, weight_decay=0.1), steps=60)
w_torch = run(lambda ps: torch.optim.AdamW(ps, lr=1e-2, weight_decay=0.1), steps=60)
w_sgd = run(lambda ps: SGDHand(ps, lr=1e-3), steps=60)
loss_fn = make_problem()
w0 = torch.randn(50, generator=torch.Generator().manual_seed(1)) / 10
print(f"[1] 60 步后  手写 AdamW vs torch.optim.AdamW 最大参数差 = {(w_hand - w_torch).abs().max():.2e}")
print(f"    最终 loss：SGD(lr=1e-3) = {loss_fn(w_sgd):.4f}   AdamW(lr=1e-2) = {loss_fn(w_torch):.4f}   起点 = {loss_fn(w0):.4f}")

# -----------------------------------------------------------------------------
# 1.2 Adam 的第一步：步长≈lr，与梯度大小无关 —— 这就是大模型需要 warmup 的原因
# -----------------------------------------------------------------------------
p = torch.tensor([1.0])
p.grad = torch.tensor([1e-6])                  # 一个极小的梯度
AdamWHand([p], lr=1e-3, weight_decay=0.0).step()
print(f"\n[1.2] 梯度只有 1e-6，Adam 的第一步仍然把参数移动了 {abs(p.item() - 1.0):.2e} ≈ lr。")
print("      每个参数不管梯度多小都会走出约 lr 的步长；训练一开始所有参数同时这样动，很容易把预训练权重打坏，")
print("      所以先让 lr 从 0 线性升到目标值（warmup）。")


# -----------------------------------------------------------------------------
# 1.3 「Adam + L2」vs「AdamW」：衰减力度是否受梯度尺度影响
# -----------------------------------------------------------------------------
def decay_demo(make_opt, steps=50, lr=0.01, wd=0.1):
    """两个参数初值都是 1。「数据梯度」是零均值的噪声（数据本身并不希望参数移动），
    但两个参数的梯度尺度相差 4 个数量级。观察 50 步后各自被衰减了多少。
    返回最后 10 步的平均值，抹掉 Adam 在零均值噪声下 ±lr 的来回抖动。"""
    p = torch.ones(2)
    scale = torch.tensor([10.0, 1e-3])
    opt = make_opt([p], lr=lr, weight_decay=wd)
    history = []
    for t in range(steps):
        opt.zero_grad()
        p.grad = scale * (1.0 if t % 2 == 0 else -1.0)
        opt.step()
        history.append(p.detach().clone())
    return torch.stack(history[-10:]).mean(dim=0).tolist()


adam_l2, adamw = decay_demo(torch.optim.Adam), decay_demo(torch.optim.AdamW)
print(f"\n[1.3]          梯度尺度=10     梯度尺度=1e-3     （初值都是 1.0）")
print(f"      Adam+L2   {adam_l2[0]:.4f}        {adam_l2[1]:.4f}         ← 衰减项混入梯度后被 sqrt(v) 缩放：各参数衰减力度天差地别")
print(f"      AdamW     {adamw[0]:.4f}        {adamw[1]:.4f}         ← 每步统一缩小 lr·wd = {0.01 * 0.1:.3f}，与梯度尺度无关")

# =============================================================================
# 2. 学习率调度：线性 warmup + 余弦衰减
# =============================================================================
def cosine_warmup_factor(step, warmup_steps, total_steps):
    """返回第 step 步的「相对峰值学习率的倍数」。前 warmup_steps 步线性从 0 升到 1，之后按余弦降到 0。"""
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


WARMUP, TOTAL = 20, 200
factors = [cosine_warmup_factor(s, WARMUP, TOTAL) for s in range(TOTAL)]
print(f"\n[2] warmup={WARMUP}  total={TOTAL}   lr 倍数：step 0 = {factors[0]:.3f}  step 10 = {factors[10]:.3f}  "
      f"step 20 = {factors[20]:.3f}  step 110 = {factors[110]:.3f}  step 199 = {factors[199]:.4f}")
try:
    from transformers import get_cosine_schedule_with_warmup
    dummy = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    sched = get_cosine_schedule_with_warmup(dummy, num_warmup_steps=WARMUP, num_training_steps=TOTAL)
    ref = [sched.lr_lambdas[0](s) for s in range(TOTAL)]
    print(f"    与 transformers.get_cosine_schedule_with_warmup 的最大差 = {max(abs(a - b) for a, b in zip(factors, ref)):.2e}")
except ImportError:
    print("    （未安装 transformers，跳过与官方实现的比对）")

# =============================================================================
# 3. 梯度裁剪：g ← g · max_norm / (‖g‖ + 1e-6)，仅当 ‖g‖ > max_norm 时生效
# =============================================================================
def clip_grad_norm_hand_(params, max_norm):
    """torch.nn.utils.clip_grad_norm_ 的等价手写（整体范数裁剪）。"""
    grads = [p.grad.detach() for p in params if p.grad is not None]
    total_norm = torch.sqrt(sum((g.float() ** 2).sum() for g in grads))   # 用 float32 累加平方和
    coef = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(coef.to(g.dtype))
    return total_norm.item()


torch.manual_seed(0)
pa, pb = torch.zeros(100), torch.zeros(100)      # 手写版、官方版各用一组参数，但梯度必须是同一份
qa, qb = torch.zeros(100), torch.zeros(100)
g1, g2 = torch.randn(100) * 5, torch.randn(100) * 5
pa.grad, pb.grad = g1.clone(), g2.clone()
qa.grad, qb.grad = g1.clone(), g2.clone()
norm_hand = clip_grad_norm_hand_([pa, pb], max_norm=1.0)
norm_torch = torch.nn.utils.clip_grad_norm_([qa, qb], max_norm=1.0).item()
after = torch.sqrt(pa.grad.float().pow(2).sum() + pb.grad.float().pow(2).sum()).item()
print(f"\n[3] 裁剪前全局梯度范数：手写 = {norm_hand:.6f}  torch = {norm_torch:.6f}   裁剪到 1.0 后 = {after:.6f}")
print(f"    两个实现的梯度逐元素一致: {torch.equal(pa.grad, qa.grad) and torch.equal(pb.grad, qb.grad)}")

# 3.2 为什么需要裁剪：SFT 里偶发的难样本会造成梯度范数尖峰
torch.manual_seed(1)
norms = torch.randn(200) * 0.3 + 1.0
norms[::37] *= 30                                # 每隔一段出现一个「尖峰 batch」
clipped = norms.clamp(max=1.0)
print(f"    模拟 200 步的梯度范数：最大 {norms.max():.1f}，均值 {norms.mean():.2f}；"
      f"裁剪到 1.0 后最大 {clipped.max():.1f}，均值 {clipped.mean():.2f}，有 {int((norms > 1).sum())} 步被裁剪")
print("    裁剪只缩小步长、不改变方向：正常步不受影响，尖峰步的破坏被限制住。")
```

运行要点（本机输出）：手写 AdamW 与 `torch.optim.AdamW` 60 步后最大参数差 1.79e-07；余弦调度与 `transformers.get_cosine_schedule_with_warmup` 逐点最大差 0；梯度裁剪与官方实现逐元素一致。输出开头可能有一行 `triton not found; flop counting will not work ...`，那是 torch 的 FLOP 统计模块在导入时发的警告（由 transformers 间接引入），与本脚本无关，可以忽略。

### 3.4 代码：`code/day3_stats.py`

**文件：`code/day3_stats.py`**

```python
"""
Day 3 练习（二）：采样、置信区间、假设检验（配对 bootstrap）、重要性采样、温度 / top-k / top-p。
只依赖 torch：python day3_stats.py
"""
import math
import sys

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")   # Windows 控制台默认 GBK：无法编码的字符替换成 ?，避免 print 报错中断

torch.manual_seed(0)

# =============================================================================
# 1. 置信区间：评测集多大才够？
# =============================================================================
def wilson_ci(k, n, z=1.96):
    """比例的 Wilson 置信区间（默认 95%）。比「p ± 1.96·√(p(1−p)/n)」的正态近似更稳，n 小或 p 接近 0/1 时也适用。"""
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, center - half, center + half


print("[1] 准确率约 80% 时，评测集大小 N 决定「误差棒」有多宽")
for n in (100, 200, 1000, 10000):
    p, lo, hi = wilson_ci(int(0.8 * n), n)
    print(f"    N={n:>5}:  准确率 {p * 100:.1f}%   95% 置信区间 [{lo * 100:.1f}%, {hi * 100:.1f}%]   宽度 {(hi - lo) * 100:.1f} 个百分点")


# =============================================================================
# 2. 假设检验：两个模型的准确率差是「真提升」还是「噪声」？
# =============================================================================
def paired_bootstrap(correct_a, correct_b, n_boot=10000, seed=0):
    """同一批题上比较两个模型。correct_* 是 0/1 向量：第 i 个元素 = 第 i 题是否答对。
    做法：有放回地重抽 N 道题共 n_boot 次，每次计算 acc_A − acc_B，得到「差值」的经验分布。
    95% 区间不包含 0 → 差异显著；包含 0 → 不能下结论。"""
    g = torch.Generator().manual_seed(seed)
    a = torch.as_tensor(correct_a, dtype=torch.float32)
    b = torch.as_tensor(correct_b, dtype=torch.float32)
    idx = torch.randint(0, a.numel(), (n_boot, a.numel()), generator=g)
    diff = a[idx].mean(dim=1) - b[idx].mean(dim=1)
    return a.mean().item() - b.mean().item(), diff.quantile(0.025).item(), diff.quantile(0.975).item()


N = 200
base = torch.zeros(N)
base[:160] = 1.0                                       # 模型 B：200 题答对 160 题（80%）
wrong_idx = torch.arange(160, N)

case1 = base.clone()
case1[wrong_idx[:6]] = 1.0                             # 情形 1：A 修好 6 题、同时弄坏 6 题 → 净提升 0
case1[torch.arange(0, 6)] = 0.0
case2 = base.clone()
case2[wrong_idx[:6]] = 1.0                             # 情形 2：A 修好 6 题、没有弄坏任何题 → +3 个百分点

print(f"\n[2] 同一批 {N} 道题上比较两个模型（配对 bootstrap，95% 区间）")
for name, a in (("净提升 0（修好 6 题、弄坏 6 题）", case1), ("提升 3 个百分点（修好 6 题）", case2)):
    d, lo, hi = paired_bootstrap(a, base)
    verdict = "不显著：区间包含 0" if lo <= 0 <= hi else "显著：区间不含 0"
    print(f"    {name}:  Δ = {d * 100:+.1f} 个百分点   区间 [{lo * 100:+.1f}%, {hi * 100:+.1f}%]  →  {verdict}")
print("    注意：同样 6 道题的变化，净效应不同结论就不同。比较两个模型时必须用同一批题、看配对差。")

# =============================================================================
# 3. 重要性采样：用「另一个分布采的样本」估计「目标分布下的期望」
#    （第 5 周 PPO 的重要性比、第 10 周 off-policy 轨迹复用，都建立在这一条上）
# =============================================================================
p = torch.tensor([1.0, 2.0, 3.0, 4.0]).softmax(dim=-1)     # 目标分布：我们关心的
q = torch.tensor([4.0, 3.0, 2.0, 1.0]).softmax(dim=-1)     # 提议分布：样本实际的来源
f = torch.tensor([0.0, 1.0, 2.0, 3.0])                     # 想估计 E_p[f(X)]
n = 200_000
samples = torch.multinomial(q, n, replacement=True)
naive = f[samples].mean()                                  # 直接拿 q 的样本求平均：有偏
weighted = (f[samples] * (p[samples] / q[samples])).mean() # 每个样本乘上重要性权重 p/q：无偏
print(f"\n[3] 目标 E_p[f] = {(p * f).sum():.4f}")
print(f"    直接用 q 的样本求平均        = {naive:.4f}   ← 有偏")
print(f"    加重要性权重 p/q 后求平均    = {weighted:.4f}   ← 无偏：E_q[(p/q)·f] = Σ q·(p/q)·f = E_p[f]")
print(f"    权重 p/q 的范围 = [{(p / q).min():.2f}, {(p / q).max():.2f}]。p 与 q 差得越远，权重方差越大 —— 这就是 PPO 要 clip 重要性比的原因。")

# =============================================================================
# 4. 采样策略：温度、top-k、top-p（第 5 周以后 Rollout 的基础）
# =============================================================================
def top_k_top_p_filter(logits, top_k=0, top_p=1.0):
    """把不该被采到的位置的 logits 置为 −inf（softmax 后概率为 0）。函数返回过滤后的 logits。"""
    if top_k > 0:
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]      # 第 k 大的 logit
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)                 # 按概率从高到低累加
        keep = cum - sorted_logits.softmax(dim=-1) < top_p                 # 累加值（不含当前项）< top_p 的保留
        sorted_logits = sorted_logits.masked_fill(~keep, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    return logits


logits = torch.tensor([5.0, 4.0, 3.0, 1.0, 0.0, -1.0, -2.0])
fmt = lambda t: [f"{v:.3f}" for v in t.tolist()]
print(f"\n[4] logits = {fmt(logits)} 对应的采样分布")
print(f"    温度 T=0.1: {fmt((logits / 0.1).softmax(-1))}   ← 趋近贪心")
print(f"    温度 T=1.0: {fmt(logits.softmax(-1))}")
print(f"    温度 T=2.0: {fmt((logits / 2.0).softmax(-1))}   ← 更平坦、更多样")
print(f"    top_k=2   : {fmt(top_k_top_p_filter(logits, top_k=2).softmax(-1))}")
print(f"    top_p=0.9 : {fmt(top_k_top_p_filter(logits, top_p=0.9).softmax(-1))}   ← 保留累计概率到 90% 的最小集合")
```

运行要点（本机输出）：`[2]` 净提升 0 时差值的 95% 区间为 [−3.5%, +3.5%]（含 0，不显著），净提升 3 个百分点时为 [+1.0%, +5.5%]（显著）。所以 Day 1 自测题 Q4 的答案是：200 题上 80% 对 81%，差 2 道题，**不能**说 B 更好。

### 3.5 自测题

1. 写出 AdamW 的更新式，并指出它与 Adam + L2 的唯一区别。
2. 为什么需要 warmup？与 Adam 的哪条性质有关？
3. `bs=1, grad_accum=16` 与 `bs=16, grad_accum=1` 是否等价？在什么意义上等价？
4. 梯度裁剪会改变梯度方向吗？`clip_grad_value_`（逐元素裁剪）呢？
5. 两个模型在同一批 200 题上 80% 对 83%，要判断是否显著还需要什么信息？
6. 重要性采样的权重是什么？什么时候它的方差会爆炸？

### 3.6 当日产出

`notes/d3-optim-stats.md`：AdamW 推导 + 超参范围表 + 为实验 1 选定的起点超参及理由 + 自测题答案。

---

<a id="day-4"></a>
## Day 4 · 强化学习基础 + SFT 训练方式

> 一句话目标：把 Policy / Value / Advantage 的定义和关系算清楚（不是背下来）；能说清 KL 散度在 Reference Model、KL Penalty 里扮演的角色；能解释 LoRA / QLoRA 为什么省显存。

### 4.1 课程清单

| # | 内容 | 怎么学 | 时长 | 完成标准 |
| --- | --- | --- | --- | --- |
| 4.1 | MDP：状态、动作、转移、奖励、折扣；LLM 生成过程如何对应成 MDP | 读 Spinning Up 的 *Key Concepts in RL* | 15 min | 能把「金融问答生成」写成一个 MDP |
| 4.2 | Trajectory / Return / Value / Q / Advantage；$\mathbb E_\pi[A]=0$ | 跑 `day4_rl_basics.py`，手算 2 状态例子里的 $V(0)$ | 20 min | 自测题 Q1、Q2 |
| 4.3 | **KL 在 Reference Model / KL Penalty 中的角色**（本周必答） | 读 InstructGPT 论文里带 KL 惩罚的 RLHF 目标，再对照 DeepSeekMath 的对应段落 | 15 min | 自测题 Q3、Q4 |
| 4.4 | Full Fine-tuning / LoRA / QLoRA | 读 LoRA 论文的方法一节；QLoRA 论文的方法部分概览 | 10 min | 自测题 Q5、Q6 |

源码时段：`peft/tuners/lora/layer.py` 的 `LoraLayer.update_layer`（A、B 的形状、初始化、缩放系数）与 `Linear.forward`，对照 `day4_lora.py` 里自己写的版本。

### 4.2 知识点精讲

**LLM 生成就是一个 MDP。**

| MDP 的要素 | 在 LLM 生成里是什么 |
| --- | --- |
| 状态 $s_t$ | 前缀：$(x, y_{<t})$，即 prompt 加已生成的 token |
| 动作 $a_t$ | 下一个 token（动作空间就是词表） |
| 转移 $P(s_{t+1}\mid s_t,a_t)$ | 确定性：把新 token 拼到前缀后面 |
| 策略 $\pi(a\mid s)$ | 语言模型本身：$\pi_\theta(y_t\mid x,y_{<t})$ |
| 轨迹 $\tau$ | 一个完整回答 |
| 奖励 $r$ | 通常只在轨迹结束时给（结果奖励）：答对、通过测试用例等 |
| 回报 $G_t=\sum_{k}\gamma^k r_{t+k}$ | 折扣累计奖励；LLM 的 RL 通常取 $\gamma=1$ |

**Value、Q、Advantage。**

$$
V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s],\qquad
Q^\pi(s,a)=\mathbb E_\pi[G_t\mid s_t=s,a_t=a],\qquad
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

- $V^\pi(s)$：从状态 $s$ 出发、以后都按策略 $\pi$ 走，期望能拿多少回报。
- $A^\pi(s,a)$：在 $s$ 上选动作 $a$，比「按 $\pi$ 的平均水平」好多少。$A>0$ 就该提高这个动作的概率，$A<0$ 就该降低。
- 关键性质：$\mathbb E_{a\sim\pi}[A^\pi(s,a)]=0$（对动作取期望，$Q$ 的均值就是 $V$）。所以 $V$ 只是一个**不引入偏差的基线**：从回报里减掉它不改变梯度的期望，只降低方差。第 5 周推导策略梯度 $\nabla J=\mathbb E[\nabla\log\pi(a\mid s)\,A(s,a)]$ 时会用到。
- 用 Advantage 做策略改进：每个状态选 $A$ 最大的动作，新策略不差于旧策略。

代码里的 2 状态例子：从起点出发，「先绕路再拿 10」比「马上拿 1」好，$A(s_0,\text{绕路})=+3.88$、$A(s_0,\text{马上})=-3.88$；蒙特卡洛 40 万条轨迹与精确解一致（4.8821 对 4.8803）。它对应 LLM 里「先写推理过程（中间没有奖励）再给出正确答案」。

预告：PPO 用一个 Critic 网络估计 $V$；GRPO 不用 Critic，用同一道题多个回答的平均奖励当基线（第 6 周）。

**SFT 与 RL 的目标放在一起看。**

| | SFT | RL（PPO / GRPO） |
| --- | --- | --- |
| 目标 | 最大化数据似然（= 最小化交叉熵） | 最大化期望奖励，同时受 KL 约束 |
| 数据 | 固定的外部数据（off-policy） | 当前策略实时生成（on-policy） |
| 每个 token 的学习信号 | 回答里的每个 token 都照学 | 只有 Advantage 非零的轨迹参与；比平均好就加强 |
| Reference Model | 没有 | 有，通常就是 SFT 模型 |

**KL 在 Reference Model / KL Penalty 中的角色。** RLHF 的目标（InstructGPT）：

$$
\max_\theta\ \mathbb E_{x\sim\mathcal D,\;y\sim\pi_\theta(\cdot\mid x)}\big[r_\phi(x,y)\big]-\beta\,D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid x)\,\Vert\,\pi_{ref}(\cdot\mid x)\big)
$$

KL 项把当前策略拴在参考模型（通常是 SFT 模型）附近，起四个作用：

1. **防止奖励过优化（reward hacking）。** 奖励模型只在训练分布附近可靠；策略跑远之后奖励分数还在涨，回答质量却可能变差。
2. **保底多样性，防止模式坍缩。** 无约束地最大化奖励，容易塌缩到少数几个高分回答。
3. **稳定性。** 限制每次更新的幅度，on-policy 采样假设才近似成立，训练不容易崩。
4. **保住 SFT 学到的语言能力。** 偏离太远，格式、风格、指令跟随都会退化。

方向与估计：写的是 $D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{ref})$，期望里的样本是 $\pi_\theta$ 生成的回答——正好就是训练时手里的样本，所以用 Day 1 的 $k_1$ 或 $k_3$ 逐 token 估计。$\beta$ 控制拴得多紧：调大更保守、奖励涨得慢；调小更激进、容易过优化。在代码里它通常以三种形态出现：放进每个 token 的奖励里（$r_t\leftarrow r_t-\beta\log\frac{\pi_\theta}{\pi_{ref}}$，InstructGPT / PPO 的做法，KL 会参与 Advantage 的估计）；作为单独一项加在损失上（DeepSeekMath 的 GRPO）；或者像 DPO 那样隐含在系数 $\beta$ 里（第 3 周）。不管哪种形态，**KL 都是必看的健康指标**：太小的策略没动，突然飙高通常伴随 reward hacking 或不稳定。

**Full Fine-tuning、LoRA、QLoRA。**

- **全参微调**：更新所有参数。效果上限最高，但每个参数都要存梯度和优化器状态，显存约 12～16 字节/参数（见 [0.5](#prep)）。
- **LoRA**：冻结 $W_0$，只学一个低秩增量 $W=W_0+\frac{\alpha}{r}BA$，其中 $A\in\mathbb R^{r\times d_{in}}$ 随机初始化，$B\in\mathbb R^{d_{out}\times r}$ 初始化为 0。这样训练开始时 $BA=0$，模型行为与原模型完全相同。可训练参数量是 $r(d_{in}+d_{out})$，通常只占 1%～2%。$\alpha/r$ 是缩放系数，让换 $r$ 时不用重调学习率。推理时可以把增量并回原权重 $W\leftarrow W_0+\frac{\alpha}{r}BA$，零额外开销。Qwen3 的线性层有 7 个：`q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`，通常全部挂上 LoRA。
- **QLoRA**：把冻结的基座权重存成 4bit（NF4，针对正态分布权重的量化；再做一次「常数的量化」省显存），前向时临时反量化成 bf16 计算，反向只穿过 LoRA 分支。基座从 2 字节/参数降到约 0.5 字节/参数，4B 模型才能塞进 8 GB。注意 4bit 基座不能直接合并 LoRA，要重新加载一份 bf16 基座再合并（`train_sft.py` 的 `merge_and_save`）。

| 方式 | 可训练参数 | 显存 | 速度 | 适用 |
| --- | --- | --- | --- | --- |
| 全参 | 100% | 最高 | 慢 | 数据多、领域迁移大、有大规模算力 |
| LoRA | 1%～2% | 中（bf16 基座） | 快 | 常规微调，24 GB 级别的卡 |
| QLoRA | 1%～2% | 低（4bit 基座） | 略慢于 LoRA | 消费级显卡，如本周的 8 GB |

### 4.3 代码：`code/day4_rl_basics.py`

**文件：`code/day4_rl_basics.py`**

```python
"""
Day 4 练习：用一个 2 状态的 MDP 把 Policy / Value / Advantage 算清楚，并用蒙特卡洛验证。
只依赖 torch：python day4_rl_basics.py
"""
import sys

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")   # Windows 控制台默认 GBK：无法编码的字符替换成 ?，避免 print 报错中断

torch.manual_seed(0)


def r4(t):
    """把张量格式化成 4 位小数的嵌套列表，便于打印。"""
    return [[round(x, 4) for x in row] for row in t.tolist()]


# -----------------------------------------------------------------------------
# MDP = (S, A, P, R, γ)。这里 S = {0, 1, 终止态 2}，A = {0, 1}，转移是确定性的：
#   s=0: a=0 → s=1, r=0          s=1: a=0 → 终止, r=10    （先绕路，再拿大奖）
#        a=1 → 终止, r=1               a=1 → s=0,  r=0     （马上拿小奖励 / 空手回到起点）
#
# 对应到 LLM：状态 = (prompt, 已生成的 token)，动作 = 下一个 token，一条轨迹 = 一个完整回答，
#            奖励通常只在轨迹结束时给出（outcome reward）。这里的「绕路再拿大奖」就相当于
#            「先写推理过程（中间没有奖励）再给出正确答案」。
# -----------------------------------------------------------------------------
N_S, N_A, GAMMA = 2, 2, 0.9                                  # N_S 是非终止状态数
NEXT = torch.tensor([[1, 2], [2, 0]])                        # NEXT[s, a] = 下一个状态（2 表示终止）
REWARD = torch.tensor([[0.0, 1.0], [10.0, 0.0]])             # REWARD[s, a]
policy_logits = torch.tensor([[0.0, 0.0], [2.0, -1.0]])      # π(a|s) = softmax(policy_logits[s])
PI = policy_logits.softmax(dim=-1)


def next_state_value(V):
    """E[V(s')]：转移到终止态时价值记为 0（终止态没有未来）。"""
    return torch.where(NEXT < N_S, V[NEXT.clamp(max=N_S - 1)], torch.zeros_like(REWARD))


def policy_value(pi):
    """策略评估：解贝尔曼方程 V(s) = Σ_a π(a|s)·[R(s,a) + γ·V(s')]。
    转移确定性 → V = (I − γ·P_π)^(-1)·r_π，其中 r_π[s] = Σ_a π(a|s)·R(s,a)，
    P_π[s, s'] = Σ_{a: NEXT[s,a] = s'} π(a|s)。终止态不进入方程。"""
    r_pi = (pi * REWARD).sum(dim=1)
    P_pi = torch.zeros(N_S, N_S)
    for s in range(N_S):
        for a in range(N_A):
            s2 = int(NEXT[s, a])
            if s2 < N_S:
                P_pi[s, s2] += pi[s, a]
    return torch.linalg.solve(torch.eye(N_S) - GAMMA * P_pi, r_pi), r_pi, P_pi


def q_and_advantage(V):
    """Q^π(s,a) = R(s,a) + γ·E[V(s')]；Advantage A^π(s,a) = Q^π(s,a) - V^π(s)。"""
    Q = REWARD + GAMMA * next_state_value(V)
    return Q, Q - V[:, None]


V, r_pi, P_pi = policy_value(PI)
Q, ADV = q_and_advantage(V)

print("[1] 策略 π(a|s)：")
for s in range(N_S):
    print(f"    s={s}: π(a=0)={PI[s, 0]:.4f}  π(a=1)={PI[s, 1]:.4f}")
print(f"    即时奖励期望 r_π = {[round(v, 4) for v in r_pi.tolist()]}   转移矩阵 P_π = {r4(P_pi)}")
print(f"\n[2] 状态价值 V^π(s)（从 s 出发、以后都按 π 走，能拿到的期望折扣回报）= {[round(v, 4) for v in V.tolist()]}")
print(f"    动作价值 Q^π(s, a) = {r4(Q)}")
print(f"    优势   A^π(s, a) = Q - V = {r4(ADV)}")
print("    读法：A>0 表示「这个动作比策略在该状态下的平均表现好」，应该提高它的概率；A<0 则应该降低。")

# 两项自检
v_check = (PI * Q).sum(dim=1)                              # 把解代回贝尔曼方程右边
a_expect = (PI * ADV).sum(dim=1)                           # Advantage 对动作取期望
print(f"\n[3] 自检 1：把 V 代回贝尔曼方程，Σ_a π(a|s)·Q(s,a) = {[round(v, 4) for v in v_check.tolist()]}，与 V 一致: {torch.allclose(v_check, V)}")
print(f"    自检 2：E_a~π[A(s,a)] = [{a_expect[0]:.1e}, {a_expect[1]:.1e}]，都约为 0。")
print("    baseline V(s) 只与状态有关：减掉它不改变梯度的期望，只降低方差（第 5 周推导策略梯度时会用到）。")

# 用 Advantage 做「策略改进」：每个状态都选 A 最大的动作
greedy = ADV.argmax(dim=1)
print(f"\n[4] 对 A 取 argmax 得到贪心策略：s=0 选 a={int(greedy[0])}，s=1 选 a={int(greedy[1])}"
      f"  →  即「先到 s=1 再拿 10」，新策略的 V(s=0) = {GAMMA * 10:.2f} > {V[0]:.2f}")


# -----------------------------------------------------------------------------
# 5. 蒙特卡洛验证：V 和 Q 的定义就是「回报的期望」，直接采样来验证上面的精确解
# -----------------------------------------------------------------------------
def mc_returns(pi, n, first_action=None, max_steps=200):
    """从 s=0 出发按策略 π 采样 n 条轨迹，返回每条轨迹的折扣回报 G_0 = Σ_t γ^t·r_t。
    first_action 用于强制第一步的动作：这样得到的回报均值就是 Q^π(s=0, first_action)。"""
    s = torch.zeros(n, dtype=torch.long)
    G = torch.zeros(n)
    alive = torch.ones(n, dtype=torch.bool)
    for t in range(max_steps):
        if not alive.any():
            break
        a = torch.zeros(n, dtype=torch.long)
        a[alive] = torch.multinomial(pi[s[alive]], 1, replacement=True).squeeze(1)   # 已终止的轨迹不再采样
        if t == 0 and first_action is not None:
            a[:] = first_action                             # 覆盖第一步动作
        s_alive = s[alive]
        G[alive] += (GAMMA ** t) * REWARD[s_alive, a[alive]]
        # 更新状态：已终止轨迹的状态是 2，不能直接用来索引 NEXT[.]（只有 2 行）。
        # 先 clamp 住保证索引合法，再用 where 保留它们原来的状态 2。
        s = torch.where(alive, NEXT[s.clamp(max=N_S - 1), a], s)
        alive &= s < N_S                                    # 到达终止态的轨迹不再累计回报
    return G


N_TRAJ = 400_000
mc_v = mc_returns(PI, N_TRAJ).mean().item()
mc_q0 = mc_returns(PI, N_TRAJ, first_action=0).mean().item()
mc_q1 = mc_returns(PI, N_TRAJ, first_action=1).mean().item()
print(f"\n[5] 蒙特卡洛（{N_TRAJ:,} 条轨迹） vs 精确解")
print(f"    V(s=0)  : MC = {mc_v:.4f}   精确 = {V[0]:.4f}")
print(f"    Q(s0,a0): MC = {mc_q0:.4f}   精确 = {Q[0, 0]:.4f}")
print(f"    Q(s0,a1): MC = {mc_q1:.4f}   精确 = {Q[0, 1]:.4f}")
print(f"    MC 的 Advantage = Q - V = {mc_q0 - mc_v:.4f}   精确 = {ADV[0, 0]:.4f}")
print("    这正是 PPO / GRPO 里 Advantage 的现实形态：真实任务没有已知的 MDP，V 和 Q 只能靠采样估计，")
print("    估计误差（蒙特卡洛噪声）就是后面所有「方差控制」技巧要解决的问题。")
```

### 4.4 代码：`code/day4_lora.py`

**文件：`code/day4_lora.py`**

```python
"""
Day 4 练习：手写 LoRA 层并验证三件事：
  (1) 初始化时 LoRA 分支输出为 0，不改变原模型；
  (2) 训练只更新 A、B，基座权重不变；merge（合并）前后输出一致，推理零额外开销；
  (3) 可训练参数量 = r × (in + out)，比全量微调少几个数量级。
最后用官方 peft 做同样的验证。python day4_lora.py
"""
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")   # Windows 控制台默认 GBK：无法编码的字符替换成 ?，避免 print 报错中断

torch.manual_seed(0)
torch.set_printoptions(precision=6, sci_mode=False)


class LoRALinear(nn.Module):
    """y = W0·x + (α / r)·B·A·x。W0 冻结；A ∈ R^{r×in}、B ∈ R^{out×r} 是新增的低秩可训练矩阵。"""

    def __init__(self, in_features: int, out_features: int, r: int = 4, alpha: float = 8.0, dropout: float = 0.0):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)   # 预训练权重 W0
        self.base.weight.requires_grad_(False)                         # 冻结：不计算梯度、不进优化器
        self.r, self.alpha = r, alpha
        self.scaling = alpha / r                                        # 缩放系数：换 r 时保持输出尺度基本不变
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))           # A：随机初始化（与 nn.Linear 默认一致）
        # B 全 0 → 训练起点 B·A = 0，模型行为与原模型完全相同
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 两个分支相加。LoRA 分支先降维 (in → r) 再升维 (r → out)，计算量远小于基座分支
        return self.base(x) + self.dropout(x) @ self.lora_A.T @ self.lora_B.T * self.scaling

    @torch.no_grad()
    def merge(self):
        """把 LoRA 并回基础权重：W0 ← W0 + scaling·B·A。之后推理没有任何额外计算。"""
        self.base.weight.add_(self.scaling * (self.lora_B @ self.lora_A))

    def trainable_parameters(self):
        return [self.lora_A, self.lora_B]


def demo_handwritten():
    layer = LoRALinear(64, 32, r=4, alpha=8)
    n_base = layer.base.weight.numel()
    n_lora = sum(p.numel() for p in layer.trainable_parameters())
    print(f"[0] 基座参数 {n_base}   LoRA 可训练参数 {n_lora} = r × (in + out) = 4 × (64 + 32)"
          f"   占比 {n_lora / n_base:.2%}")

    x, target = torch.randn(8, 64), torch.randn(8, 32)   # 固定的一个玩具任务：让输出逼近 target
    w0 = layer.base.weight.detach().clone()

    layer.train()
    with torch.no_grad():
        base_out = layer.base(x)
    print("[1] 初始化时 LoRA 层输出 == 基座输出:", torch.allclose(layer(x), base_out))

    opt = torch.optim.AdamW(layer.trainable_parameters(), lr=1e-2)
    first = None
    for _ in range(300):
        loss = F.mse_loss(layer(x), target)
        first = loss.item() if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    layer.eval()
    out_trained = layer(x)
    print(f"[2] 训练 300 步：MSE {first:.4f} → {loss.item():.4f}")
    print("    基座权重未被更新:", torch.equal(layer.base.weight, w0),
          "  基座权重的梯度为 None:", layer.base.weight.grad is None)

    layer.merge()
    print("    merge 后基座输出 == merge 前 LoRA 层输出:", torch.allclose(layer.base(x), out_trained, atol=1e-5))


def demo_peft():
    """官方 peft 的 LoRA：确认行为与手写版一致（初始化等价、只训练 adapter、可合并）。"""
    from peft import LoraConfig, get_peft_model

    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1, self.act, self.fc2 = nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 32)

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    torch.manual_seed(0)
    model = TinyMLP()
    x, target = torch.randn(8, 64), torch.randn(8, 32)
    with torch.no_grad():
        out_before = model(x)
    w_before = {k: v.clone() for k, v in model.named_parameters()}

    peft_model = get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["fc1", "fc2"])
    )
    trainable = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    print("\n[peft] 可训练参数名:", trainable)
    with torch.no_grad():
        print("[peft] 包装后（初始化时）输出 == 原模型输出:", torch.allclose(peft_model(x), out_before, atol=1e-6))

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(300):
        loss = F.mse_loss(peft_model(x), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    peft_model.eval()
    with torch.no_grad():
        out_adapter = peft_model(x)
    # PEFT 把原层包成 lora.Linear：原权重挂在 <原名>.base_layer 下面
    base_now = {k.replace(".base_layer", ""): v for k, v in peft_model.base_model.model.named_parameters() if "lora_" not in k}
    print("[peft] 训练后基座权重没有变化:", all(torch.equal(base_now[k], v) for k, v in w_before.items()))
    adapter_keys = [k for k in peft_model.state_dict() if "lora_" in k]
    print(f"[peft] 训练 300 步后 MSE = {loss.item():.4f}；adapter 权重（保存进 adapter 文件的就是这些）: {adapter_keys}")
    merged = peft_model.merge_and_unload()
    with torch.no_grad():
        out_merged = merged(x)
    print("[peft] merge_and_unload 后输出与合并前一致:", torch.allclose(out_merged, out_adapter, atol=1e-5))


if __name__ == "__main__":
    demo_handwritten()
    demo_peft()
```

运行要点（本机输出）：手写版里基座参数 2048 个、LoRA 可训练参数 384 个（$4\times(64+32)$，占 18.75%），训练 300 步后基座权重逐元素不变，合并前后输出一致；peft 版可训练参数只有 4 个 `lora_A / lora_B` 张量，`merge_and_unload()` 后输出与合并前一致。

### 4.5 自测题

1. 把「金融问答生成」描述成 MDP：状态、动作、轨迹、奖励各是什么？
2. 写出 $A^\pi(s,a)$ 的定义，并证明 $\mathbb E_{a\sim\pi}[A^\pi(s,a)]=0$。这对第 5 周的策略梯度意味着什么？
3. RLHF 目标里 KL 项的方向是什么？样本来自哪个分布？$\beta$ 调大调小各会怎样？
4. KL「放进奖励」和「作为单独的损失项」两种做法有什么不同？
5. LoRA 的可训练参数量怎么算？$B$ 为什么初始化为 0？
6. QLoRA 训练完能直接在 4bit 基座上合并 LoRA 吗？应该怎么做？

### 4.6 当日产出：概念卡

`notes/d4-cards.md`，每张卡 3～5 行：MDP、Policy、Trajectory、Return、Value、Q、Advantage、baseline、Reference Model、KL Penalty、Full FT、LoRA、QLoRA。每张卡必须有：一句定义 + 一个公式或数字 + 「和前面哪张卡有关」。

---

<a id="day-5"></a>
## Day 5 · 源码阅读

> 一句话目标：沿着一条样本在框架里走过的路径（模板 → tokenize → collate → 模型 forward → loss → 梯度累积 → 日志）读一遍源码，把 Day 2 的公式和 Day 6 要手写的代码在源码里对上号。

### 5.1 课程清单

| # | 内容 | 怎么学 | 时长 | 完成标准 |
| --- | --- | --- | --- | --- |
| 5.1 | Chat Template：Jinja 模板怎样把 messages 渲染成文本；训练模板的 `{% generation %}` 标记 | 读 `trl/chat_templates/qwen3_training.jinja`，与官方模板对比 | 15 min | 能指出空思考块 `<think>\n\n</think>\n\n` 是哪一段模板产生的 |
| 5.2 | Loss Mask：label 里的 −100 是在哪些位置、由谁写入的 | 读 TRL `_prepare_dataset` 里的 `build_labels` | 15 min | 三类 mask（prompt、padding、历史轮次）各由谁产生 |
| 5.3 | `ForCausalLMLoss` / `fixed_cross_entropy`：shift、升精度、`num_items_in_batch` | 逐行注释这 30 行 | 15 min | 工作表 B1–B3 |
| 5.4 | `Trainer` 训练循环：梯度累积时 loss 怎样归一化 | 按 5.2 第 5、6 行的顺序读 | 35 min | 工作表 B4–B9 |
| 5.5 | Collator：`DataCollatorForLanguageModeling(mlm=False)` 与 `DataCollatorForSeq2Seq` | 跑 `day5_ce_internals.py` 的 [C] | 10 min | 自己写的 collator 与官方逐元素一致 |
| 5.6 | Packing：三种策略、`seq_lengths`、对注意力实现的要求 | 读 `pack_dataset` 的 docstring 和 `SFTTrainer.__init__` 里 packing 相关分支 | 20 min | 工作表 B10–B12 |

源码时段就是 5.3–5.6；代码时段跑 `day5_ce_internals.py`，并填写[附录 B](#worksheet) 的工作表。

### 5.2 阅读路线

路径都相对于 conda 环境的 `Lib/site-packages/`（本机是 `E:\LenovoSoftstore\Install\miniconda3\envs\llamafactorry\`）。**行号只对本机的版本有效**（transformers 5.27.0 / trl 1.12.0 / peft 0.20.0 / torch 2.13.0），换版本请按函数名搜索。

| 顺序 | 文件 · 函数（本机行号） | 带着这些问题读 |
| --- | --- | --- |
| 1 | `transformers/models/qwen3/modeling_qwen3.py` · `Qwen3ForCausalLM.forward`（488 行调用 `self.loss_function`） | 传了 `labels` 时 loss 是在模型内部算的；`num_items_in_batch` 是经 `**kwargs` 一路传进来的 |
| 2 | `transformers/loss/loss_utils.py` · `ForCausalLMLoss`（53）、`fixed_cross_entropy`（36） | 为什么先 `logits.float()`？shift 是怎么做的？`num_items_in_batch` 有无时 `reduction` 有什么不同？ |
| 3 | `torch/nn/functional.py` · `log_softmax`（2287）、`cross_entropy`（3472） | `log_softmax` 的实现是 `x - logsumexp(x)`；`ignore_index` 与 `reduction` 怎样配合 |
| 4 | `transformers/data/data_collator.py` · `torch_default_data_collator`（123）、`DataCollatorForSeq2Seq`（492）、`DataCollatorForLanguageModeling`（624） | `labels` 是在哪一步从 `input_ids` 复制出来的？padding 位置填什么？ |
| 5 | `transformers/trainer.py` · `_inner_training_loop`（1598）→ `get_batch_samples`（2326）→ `_get_num_items_in_batch`（2343）→ `training_step`（2088）→ `compute_loss`（2167）→ `_maybe_log_save_evaluate`（2275） | 一个优化器步骤里 loss 被除了几次？日志里的 `loss` 是什么的平均？ |
| 6 | `transformers/trainer.py` · `evaluation_loop`（2948）→ `prediction_step`（3237） | `eval_loss` 按样本平均还是按 token 平均？换 batch size 会变吗？ |
| 7 | `transformers/tokenization_utils_base.py` · `apply_chat_template`（3044）→ `transformers/utils/chat_template_utils.py` · `render_jinja_template`（764） | `add_generation_prompt`、`return_dict`、`return_assistant_tokens_mask` 各做了什么 |
| 8 | `trl/trainer/sft_trainer.py` · `SFTTrainer.__init__`（搜 `self.padding_free =`）、`_prepare_dataset`（1424）、`compute_loss`（1749） | TRL 默认在哪些 token 上算 loss？packing 对注意力实现有什么要求？它比 Trainer 多算了哪些指标？ |
| 9 | `trl/data_utils.py` · `_tokenize`（401）、`pack_dataset`（845）；`trl/chat_template_utils.py` · `has_generation_markers`（37）、`is_chat_template_stop_token_trained`（886）、`get_training_chat_template`（1032）；`trl/chat_templates/qwen3_training.jinja` | 三种 packing 策略的差别；`{% generation %}` 标记怎样变成 mask |
| 10（选做） | `peft/tuners/lora/layer.py` · `LoraLayer.update_layer`（215）、`Linear`（869）；`peft/tuners/tuners_utils.py` · `merge_and_unload`（696）；`peft/utils/other.py` · `prepare_model_for_kbit_training`（151）；`bitsandbytes/nn/modules.py` · `Params4bit`（213）、`Linear4bit`（504） | Day 4 手写的 LoRA 与官方差在哪；QLoRA 的 4bit 权重什么时候被反量化 |

### 5.3 知识点精讲

**Chat Template。** 一段 Jinja2 模板，输入 `messages`（和可选的 `tools`），输出一段文本。模板里混着两类东西：普通文本，和 `<|im_start|>`、`<|im_end|>` 这种**特殊 token**。`apply_chat_template(tokenize=True)` 渲染完直接交给 tokenizer，特殊 token 被识别成单个 id。训练时用的是同一段模板，所以「推理时模型看到的格式」和「训练时学的格式」一致——这是 SFT 之后模型会「对话」的全部原因。`add_generation_prompt=True` 只在末尾追加 `<|im_start|>assistant\n`，让模型接着写；训练数据不需要它。

**Loss Mask。** 损失只在部分位置上计算，做法是把这些位置的 label 设成 −100（`ignore_index`），`cross_entropy` 会跳过它们。一次 SFT 里有三类被 mask 的位置：

| 位置 | 谁写进去的 | 为什么要 mask |
| --- | --- | --- |
| prompt（system / user / 工具返回） | 数据处理阶段：按模板分段，非 assistant 段标 −100 | 不希望模型学着「生成用户的话」 |
| padding | collator | 不是真实 token |
| 历史轮次的 reasoning | 模板（Qwen3 官方模板会去掉最后一轮之前的思考内容） | 这些内容推理时不会再出现 |

注意 shift：位置 $t$ 的 logits 预测的是 $y_{t+1}$，所以「第 $t$ 个 token 参与 loss」等价于「label[t] ≠ −100 且 t ≥ 1」。

**Trainer 的梯度累积：`num_items_in_batch`。** 这是本天最重要的一段。一个优化器步骤的流程（已去掉与本题无关的分支）：

```text
batch_samples, num_items = get_batch_samples(epoch_iterator, k)   # 先取出 k 个 micro-batch
                                                                  # num_items = 这 k 个 batch 里 labels != -100 的 token 总数
for inputs in batch_samples:                                      # k = gradient_accumulation_steps
    loss = compute_loss(model, inputs, num_items)                 # = sum(有效 token 的 NLL) / num_items
    if not loss_is_scaled_for_ga:                                 # 这个损失是否已经按累积窗口归一化
        loss = loss / k                                           #   否：Trainer 替你除以 k
    accelerator.backward(loss)                                    # 梯度累加进 .grad
clip_grad_norm_(…, max_grad_norm)                                 # 裁剪
optimizer.step()                                                  # 更新
```

两个要点：

1. `_get_num_items_in_batch` 在数 token 时用的是 `labels[..., 1:]`——第 0 个位置永远没有预测目标，不多数这一个。它数的是**整个累积窗口**的 token 总数，所以每个 micro-batch 的损失是 `sum / 窗口内 token 总数`：各 micro-batch 的损失加起来正好等于整个窗口的 token 级平均。这样 `bs=4×accum=2` 与 `bs=8×accum=1` 的梯度在数学上完全相同（Day 7 的 `check_ga.py` 实测）。
2. `training_step` 用 `loss_is_scaled_for_ga` 决定要不要再除以 $k$。模型的 `forward` 接受 loss 相关参数（`model_accepts_loss_kwargs`）且传入了 `num_items_in_batch` 时，默认认为已经归一化，不再除。**自定义 `compute_loss` 时必须想清楚自己的损失属于哪一类**：返回「micro-batch 内 token 平均」就让它除以 $k$（默认行为，此时 `num_items_in_batch` 为 `None`）；返回 `sum / num_items_in_batch` 就不除。两者都正确，混用就错了 $k$ 倍。

日志里的 `loss`：Trainer 把两次日志之间每个 micro-batch 返回的损失累加，再除以期间的**优化器步数**。在 `sum / num_items` 的约定下，这恰好是每个优化器步骤的 token 级平均损失。

**多卡：`average_tokens_across_devices`。** `num_items_in_batch` 会跨进程求和（分母是所有卡的 token 总数），而 DDP 对各卡梯度取平均（相当于除以进程数），所以 `compute_loss` 的末尾把 loss 乘回 `num_processes // tensor_parallel_size`。本机单卡，这条路径没有实测。

**评估：`eval_loss` 是怎么平均的。** `prediction_step` 对每个 batch 用同样的方式算出一个损失，然后 `evaluation_loop` 执行 `losses.repeat(batch_size)`——把 batch 级的损失复制给 batch 里的每条样本，最后对所有样本求平均。所以 **`eval_loss` 是「各 batch 损失的（按样本数加权的）平均」，受 batch 划分影响**，不是严格的 token 加权平均。Day 7 的 `train_sft.py` 另外记录了 `eval_nll`（整个验证集的 NLL 总和 ÷ token 总数），它不随 batch size 变化；本机冒烟测试里两者相差约 0.009（1.500 对 1.508）。

**Collator。** `DataCollatorForLanguageModeling(mlm=False)` 做的事：把变长样本 pad 到等长 → `labels = input_ids.clone()` → 把 `labels` 里等于 pad token id 的位置换成 −100。它**不区分 prompt 和回答**：除 padding 外的所有 token 都参与 loss。它还有个副作用：正文里如果本来就出现了 pad token，这些位置也会被屏蔽（Day 5 代码 [C] 的最后一项）。`DataCollatorForSeq2Seq` 则直接使用样本自带的 `labels`，只负责把 `labels` 补齐；样本没有 `labels` 时它返回的 `labels` 就是 `None`，所以带 mask 的 labels 要在数据集里自己构造好。TRL 的 `SFTTrainer` 默认用的是前者。

**TRL 默认在哪些 token 上算 loss。** `_prepare_dataset` 的 `build_labels` 只在 mask 存在时才写 −100，注释原文是「With no applicable mask, every token contributes (labels == input_ids)」。而两个开关的默认值是：`completion_only_loss=None`——只对带 `prompt` / `completion` 列的数据集生效，messages 格式的对话数据被当作语言建模数据，**整条序列都算 loss**；`assistant_only_loss=False`。也就是说，把 messages 格式的数据直接喂给 `SFTTrainer`，默认会连 system 和 user 的内容一起训练。要只训 assistant，需设 `assistant_only_loss=True`；若模板里没有 `{% generation %}` 标记，TRL 会用 `get_training_chat_template` 换成自带标记的训练模板。本周的 `chatml.py` 自己构造 mask，默认只训练 assistant 的内容。

**Packing。** 多条短样本拼成一条定长序列，省掉 padding 的浪费，对 alpaca 这种平均不足 100 token 的数据能省大量算力。TRL 提供三种策略：

| 策略 | 做法 | 代价 |
| --- | --- | --- |
| `bfd`（默认） | Best Fit Decreasing 装箱，保留样本边界；超长样本截断、丢弃溢出部分 | 超长样本丢 token |
| `bfd_split` | 同上，但溢出部分切出来装进别的箱子 | 不丢 token，但可能把一段对话切成两半 |
| `wrapped` | 不管边界，首尾相接填满 | 样本在中间被切断，可能学到「跨样本的衔接」 |

packing 后数据集多出一列 `seq_lengths`（每条装箱里各样本的长度），collator 据此生成 `position_ids`，并要求注意力实现支持「同一箱内的样本互相不可见」——TRL 只信任 FlashAttention 的各个变体，否则给出警告：不同样本之间会发生 cross-contamination。本机未装 flash-attn，所以本周不启用 packing（`train_sft.py` 用 `bs=1` 规避 padding 浪费）。

### 5.4 代码：`code/day5_ce_internals.py`

三个小实验，分别对应阅读路线的第 2–4 行：[A] 手写 `log_softmax + nll_loss + reduction`，与 `nn.CrossEntropyLoss` 在 6 种 `reduction × label_smoothing` 组合下比对损失与梯度；[B] 用一个 2 层的小模型验证「模型内部 loss」「`logits[:-1]` 对 `labels[1:]`」「先补位再 shift」三条路线的结果相同，并检查因果性；[C] 手写 causal LM 的 collator，与官方两个 collator 比对。

**文件：`code/day5_ce_internals.py`**

```python
"""
Day 5 练习：把「框架替你做的事」自己写一遍，再与官方实现逐项对齐。
  A. torch.nn.CrossEntropyLoss 的内部：log_softmax + nll_loss，三种 reduction、ignore_index、label_smoothing
  B. 因果语言模型的「错位」：与 transformers 模型内部算出的 loss 对齐
  C. DataCollator：padding 与 labels 构造，与 DataCollatorForLanguageModeling / DataCollatorForSeq2Seq 对齐
python day5_ce_internals.py
"""
import sys

import torch
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")   # Windows 控制台默认 GBK：无法编码的字符替换成 ?，避免 print 报错中断


# =============================================================================
# A. CrossEntropyLoss 的等价手写
# =============================================================================
def cross_entropy_hand(logits, target, ignore_index=-100, reduction="mean", label_smoothing=0.0):
    """torch.nn.CrossEntropyLoss 的等价手写（覆盖 LLM 训练会用到的全部路径）。
    logits: (..., C) 未归一化的分数；target: (...) 类别下标，等于 ignore_index 的位置不计损失。"""
    # (1) log-softmax 内部是 x - logsumexp(x)：先减最大值再取 exp，上溢 / 下溢都不会发生。
    #     统一转 float32：bf16 只有约 3 位有效数字。
    logp = F.log_softmax(logits.float(), dim=-1)
    valid = target != ignore_index                       # 哪些位置计入损失
    safe_target = target.masked_fill(~valid, 0)          # -100 不是合法下标：先换成 0 让 gather 不越界
    nll = -logp.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)       # 目标类别的负 log 概率
    if label_smoothing > 0:                              # 目标分布 = (1-ε)·onehot + ε/C
        nll = (1 - label_smoothing) * nll + label_smoothing * (-logp.mean(dim=-1))
    if reduction == "none":                              # 被忽略的位置记 0（与 torch 行为一致）
        return nll.masked_fill(~valid, 0.0)
    nll = torch.where(valid, nll, torch.zeros_like(nll))
    if reduction == "sum":
        return nll.sum()
    return nll.sum() / valid.sum().clamp(min=1)          # mean 的分母是「有效元素个数」，不是总位置数


def test_cross_entropy_internals():
    N, C = 12, 9
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(N, C, generator=g) * 4
    target = torch.randint(0, C, (N,), generator=g)
    target[[1, 4, 5]] = -100                             # 三个被忽略的位置（模拟 prompt / padding）
    print("[A] CrossEntropyLoss 的内部 = log_softmax + nll_loss + reduction")
    for reduction in ("none", "sum", "mean"):
        for ls in (0.0, 0.1):
            ref = F.cross_entropy(logits, target, ignore_index=-100, reduction=reduction, label_smoothing=ls)
            ours = cross_entropy_hand(logits, target, reduction=reduction, label_smoothing=ls)
            diff = (ref - ours).abs().max().item()
            assert diff <= 1e-6 * (1 + ref.abs().max().item()), (reduction, ls, diff)   # 相对误差 1e-6
    print("    reduction x label_smoothing 共 6 种组合，与 torch 的相对差 < 1e-6")
    row = cross_entropy_hand(logits, target, reduction="none")
    print(f"    reduction='none' 的逐元素输出（下标 1、4、5 是被忽略的位置，值为 0）:")
    print(f"        {[round(v, 3) for v in row.tolist()]}")
    a, b = logits.clone().requires_grad_(True), logits.clone().requires_grad_(True)
    cross_entropy_hand(a, target).backward()
    F.cross_entropy(b, target, ignore_index=-100).backward()
    print(f"    对 logits 的梯度与 torch 最大差 {(a.grad - b.grad).abs().max().item():.1e}；"
          f"被忽略位置的梯度 = {a.grad[1].abs().max().item():.1e}（prompt / padding 不产生任何梯度）")
    n_valid = (target != -100).sum().item()
    as_sum = F.cross_entropy(logits, target, ignore_index=-100, reduction="sum").item()
    as_mean = F.cross_entropy(logits, target, ignore_index=-100).item()
    print(f"    mean 的分母是有效元素个数 {n_valid}（不是 {N}）：{as_sum:.6f} / {n_valid} = {as_sum / n_valid:.6f} == {as_mean:.6f}")


# =============================================================================
# B. 因果语言模型的「错位」
# =============================================================================
def test_causal_shift():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    # 随机初始化一个极小的因果 LM（词表 32，1 层）—— 只为看清张量形状与错位，不关心它学没学会东西
    cfg = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    model = LlamaForCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (2, 9))
    labels = ids.clone()
    labels[:, :4] = -100                                 # 前 4 个位置是 prompt
    with torch.no_grad():
        loss_model = model(input_ids=ids, labels=labels).loss            # 路线 1：labels 传进模型，内部计算
        logits = model(input_ids=ids).logits                             # 路线 2：只取 logits，自己算
        V = logits.size(-1)
        loss_hand = cross_entropy_hand(logits[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1))
        # 路线 3：transformers 5.x 内部的写法 —— 不截 logits，而是在 labels 右侧补一个 -100 再左移。
        #         多出来的最后一个位置 label 是 -100，等价于被丢弃。两种写法数值相同。
        padded = F.pad(labels, (0, 1), value=-100)
        loss_v5 = cross_entropy_hand(logits.reshape(-1, V), padded[:, 1:].reshape(-1))
    print(f"\n[B] 输入形状 input_ids={tuple(ids.shape)} → logits={tuple(logits.shape)}")
    print(f"    路线 1  模型内部 loss            = {loss_model.item():.6f}")
    print(f"    路线 2  logits[:-1] vs labels[1:] = {loss_hand.item():.6f}")
    print(f"    路线 3  补位写法                  = {loss_v5.item():.6f}")
    assert abs(loss_model.item() - loss_hand.item()) < 1e-5 and abs(loss_model.item() - loss_v5.item()) < 1e-5
    # 「错位」的直观含义：位置 t 的 logits 预测的是 ids[t+1]
    with torch.no_grad():
        one = model(input_ids=ids[:, :5]).logits          # 只喂前 5 个 token
    assert torch.allclose(one[0, 3], logits[0, 3], atol=1e-4)     # 因果注意力：位置 3 的输出只依赖 0..3
    print("    因果性自检：只喂前 5 个 token，位置 3 的 logits 与喂全序列时相同 → 第 t 个位置只看得到 y_<=t。")


# =============================================================================
# C. DataCollator：padding 与 labels
# =============================================================================
def collate_causal_lm_hand(examples, pad_id, label_pad_id=-100):
    """右 padding 到 batch 内最长。
      - 样本自带 labels（prompt 位置已经是 -100）：原样保留，padding 位置补 label_pad_id（== DataCollatorForSeq2Seq）
      - 样本没有 labels：labels = input_ids，padding 位置补 label_pad_id（== DataCollatorForLanguageModeling(mlm=False)）
    collator 从不「决定」哪些位置参与训练，它只负责把已经决定好的 mask 补齐到等长。"""
    maxlen = max(len(x["input_ids"]) for x in examples)
    input_ids, attention_mask, labels = [], [], []
    for x in examples:
        ids, pad = list(x["input_ids"]), maxlen - len(x["input_ids"])
        lab = list(x["labels"]) if "labels" in x else list(ids)
        input_ids.append(ids + [pad_id] * pad)
        attention_mask.append([1] * len(ids) + [0] * pad)       # attention_mask 标记「哪些是真 token」
        labels.append(lab + [label_pad_id] * pad)               # labels 标记「哪些位置要算 loss」
    return {"input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(attention_mask), "labels": torch.tensor(labels)}


def test_collators():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import DataCollatorForLanguageModeling, DataCollatorForSeq2Seq, PreTrainedTokenizerFast
    # 手工拼一个 6 个词的玩具 tokenizer，避免为了测 collator 去下载模型
    vocab = {"[PAD]": 0, "[UNK]": 1, "你": 2, "好": 3, "世": 4, "界": 5}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]")
    keys = ("input_ids", "attention_mask", "labels")

    plain = [{"input_ids": [2, 3, 4]}, {"input_ids": [5, 2]}]
    ours = collate_causal_lm_hand(plain, tok.pad_token_id)
    ref = DataCollatorForLanguageModeling(tok, mlm=False)(plain)
    print("\n[C] 两条样本 [2,3,4] 与 [5,2] 组 batch 后：")
    print(f"    input_ids      = {ours['input_ids'].tolist()}")
    print(f"    attention_mask = {ours['attention_mask'].tolist()}   ← 0 = padding，注意力不看这些位置")
    print(f"    labels         = {ours['labels'].tolist()}   ← -100 = 不算 loss（padding 位置）")
    assert all(torch.equal(ours[k], ref[k]) for k in keys)
    print("    与 DataCollatorForLanguageModeling(mlm=False) 完全一致")

    masked = [{"input_ids": [2, 3, 4], "labels": [-100, -100, 4]}, {"input_ids": [5, 2], "labels": [-100, 2]}]
    ours2 = collate_causal_lm_hand(masked, tok.pad_token_id)
    ref2 = DataCollatorForSeq2Seq(tok, label_pad_token_id=-100)(masked)
    assert all(torch.equal(ours2[k], ref2[k]) for k in keys)
    print(f"    样本自带 mask（prompt 位置 -100）：labels = {ours2['labels'].tolist()}   与 DataCollatorForSeq2Seq 完全一致")

    # 注意：DataCollatorForLanguageModeling 是按「token id == pad_token_id」来屏蔽的。
    # 如果正文里真的出现了 pad token（Qwen 的 pad 是 <|endoftext|>），这些位置也会被悄悄 mask 掉。
    trick = DataCollatorForLanguageModeling(tok, mlm=False)([{"input_ids": [2, 0, 3]}])
    print(f"    正文里出现 pad token 的情况：input_ids=[2,0,3] → labels={trick['labels'][0].tolist()}"
          f"   ← 正文中的 0 也被屏蔽了；所以 completion-only mask 要自己构造，再交给 Seq2Seq collator 补齐")


if __name__ == "__main__":
    test_cross_entropy_internals()
    test_causal_shift()
    test_collators()
    print("\nALL PASSED")
```

运行要点（本机输出）：[A] 6 种组合的损失与 torch 相对差都小于 1e-6，对 logits 的梯度最大差 0，被忽略位置的梯度为 0；`mean` 的分母是有效元素个数 9 而不是 12。[B] 三条路线都是 3.508828；只喂前 5 个 token 时，位置 3 的 logits 与喂全序列时相同（第 $t$ 个位置只看得到 $y_{\le t}$）。[C] 手写 collator 的输出与 `DataCollatorForLanguageModeling(mlm=False)`、`DataCollatorForSeq2Seq` 完全一致。

### 5.5 自测题

1. `ForCausalLMLoss` 里为什么先 `logits = logits.float()`？去掉会怎样？
2. `_get_num_items_in_batch` 数的是哪些位置？为什么用 `labels[..., 1:]` 而不是 `labels`？
3. 自定义 `compute_loss` 返回「micro-batch 内 token 平均」时，`loss_is_scaled_for_ga` 应该是什么？返回 `sum / num_items_in_batch` 时呢？
4. 日志里的 `loss` 和 `eval_loss` 分别是怎样平均出来的？哪个会受 batch size 影响？
5. 把 messages 格式的数据直接交给 TRL 的 `SFTTrainer`，默认在哪些 token 上计算 loss？怎样改成只算 assistant？
6. `packing="bfd"` 与 `"wrapped"` 的区别是什么？packing 时为什么对注意力实现有要求？

### 5.6 当日产出

`notes/d5-source-notes.md`：阅读路线 1–9 里每个函数用自己的话写 3～5 行注释 + [附录 B](#worksheet) 的工作表（12 格全部填满）。

---

<a id="day-6"></a>
## Day 6 · 手写 SFT Loss + 两套数据

> 一句话目标：不借助任何训练框架，写出带 Loss Mask 的 SFT Loss，并与 `CrossEntropyLoss` 逐 batch、逐梯度比对一致；说清 mask 是在哪一步、依据什么产生的；准备出「原始」和「高质量」两套数据。

### 6.1 课程清单

| # | 内容 | 怎么学 | 时长 | 完成标准 |
| --- | --- | --- | --- | --- |
| 6.1 | 序列处理三件事：padding、截断、dynamic batching | 读 `train_sft.py` 的 `make_collator` 与 `SFTDataset` | 15 min | 能解释为什么本周「超长样本丢弃」而不是「截断」 |
| 6.2 | **手写带 Loss Mask 的 SFT Loss**（本周核心） | 先自己写，再对照 `sft_loss.py`；跑 `test_sft_loss.py` | 35 min | 8 项测试全过；每项在防什么错都说得出来 |
| 6.3 | Chat Template 与 Loss Mask 的来源 | 读 Qwen3 官方模板；跑 `test_chatml.py` | 20 min | 6 类样本与官方模板逐 token 一致 |
| 6.4 | 数据清洗：格式归一、长度统计、质量过滤、去重 | 跑两遍 `prepare_data.py`，读 `report.txt` | 20 min | 两套数据 + 一张长度分布表 |

源码时段：回读自己写的 `sft_loss.py`，再与 Day 5 读过的 `ForCausalLMLoss` 对照，确认两边的 shift、升精度、分母完全一致。

### 6.2 知识点精讲

**Padding。** 一个 batch 里样本长短不一，要补齐到最长的那个。补上的位置需要三处同步：`input_ids` 填 pad token id，`attention_mask` 填 0（注意力不看这些位置），`labels` 填 −100（不算损失）。训练用右 padding；推理生成时用左 padding，这样新 token 总是紧跟在 prompt 后面。本周实验用 `bs=1`，根本没有 padding，问题被绕开了。

**截断。** 样本超过 `max_len` 时有三种处理：

| 做法 | 后果 | 适用 |
| --- | --- | --- |
| 丢弃（本周的做法） | 损失一部分样本，但留下的都是完整对话 | 数据充足、长样本占比低时 |
| 保留开头（TRL 的默认 `truncation_mode="keep_start"`） | 回答被切掉尾部，结尾的 `<\|im_end\|>` 没了——等于在教模型「不用停下来」 | 预训练式的语料 |
| 保留结尾（`keep_end`，TRL 已标为弃用） | prompt 的开头被切，上下文不完整 | 很少用 |

所以 SFT 的习惯是先在数据侧统计长度分布（`prepare_data.py` 的 `report.txt`），再定 `max_len`，而不是盲目截断。alpaca 的 p99 是 256 个 token，`max_len=1024` 基本不丢样本。

**Dynamic batching。** padding 是纯浪费，常见的三种省法：按长度分桶（`train_sampling_strategy="group_by_length"`），让同一 batch 里的样本长度接近；按 token 数而不是样本数来组 batch；packing（Day 5）。本周用 `bs=1 × grad_accum=16`：没有 padding 浪费，有效 batch 仍是 16，代价是 GPU 利用率偏低——对 8 GB 的卡来说这是最稳妥的起点。

**再强调一次错位。** 位置 $t$ 的 logits 预测的是第 $t+1$ 个 token。所以「第 $t$ 个 token 参与 loss」的含义是：它的 label 不是 −100，并且由前一个位置的 logits 来预测。prompt 的最后一个位置（`assistant\n` 之后）的 logits 负责预测回复的第一个 token，因此**回复的第一个 token 一定是参与训练的**；序列最后一个位置的 logits 没有预测目标，永远不产生 loss。

<a id="sft-loss-code"></a>
### 6.3 代码：`code/sft_loss.py`

设计上的几个决定，每个都对应一类常见的 bug：

| 决定 | 防的是什么错 |
| --- | --- |
| 两个版本：逐步拆开的教学版 `sft_loss_explicit`、融合算子版 `sft_loss` | 教学版每一步都能打印出来看；融合版少一个 $(N, V)$ 的中间张量。两者数值等价（测试 [2]） |
| `log_softmax` / `cross_entropy` 之前 `.float()` | bf16 只有约 3 位有效数字，直接在 bf16 里取 log 概率误差明显（测试 [6]） |
| `gather` 之前把无效 label 换成合法下标 | −100 不是合法下标，直接 gather 会越界 |
| 用 `torch.where(valid, -logp, 0)` 而不是乘以 mask | 万一某个位置的概率是 0，log 是 −inf，−inf × 0 = nan |
| 分母 `clamp(min=1)` | 整个 batch 恰好全是 mask 时返回 0 而不是 nan（测试 [4]）；`CrossEntropyLoss` 此时返回 nan |
| 统计量都返回「可加的求和量」 | 跨 batch、跨进程先求和再相除，才是精确的 token 加权平均 |

四种聚合口径（`reduction` 参数与 `num_items_in_batch`）：

| 取值 | 公式 | 谁在用 |
| --- | --- | --- |
| `token_mean`（默认） | 有效 token 的 NLL 之和 ÷ 有效 token 数 | `CrossEntropyLoss(reduction="mean")`；单 batch 评估 |
| `token_sum` | 只求和 | 调用方自己给分母 |
| `seq_mean` | 每条样本内部先平均，再对样本平均 | 对照用：让长短样本等权（测试 [3]） |
| `num_items_in_batch=N` | NLL 之和 ÷ N | Trainer 梯度累积：N 是整个累积窗口的 token 总数 |

**文件：`code/sft_loss.py`**

```python
"""
第 6 天核心产出：手写带 Loss Mask 的 SFT Loss（不依赖任何训练框架）。
自测见 test_sft_loss.py：与 torch.nn.CrossEntropyLoss(ignore_index=-100) 逐 batch、逐梯度比对。

两种实现，数值完全等价（由测试保证），用途不同：
  sft_loss_explicit   —— 逐步拆开的「教学版」：log-softmax -> gather -> mask -> 聚合，每一步都能打印出来看
  sft_loss            —— 「训练版」：用 F.cross_entropy 融合算子完成同样的事，少一个 (N, V) 大小的中间张量
"""
import sys

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100        # 约定：label 等于它的位置不计损失（也是 torch CrossEntropyLoss 的默认 ignore_index）


def sft_loss_explicit(logits, labels, ignore_index=IGNORE_INDEX, reduction="token_mean", num_items_in_batch=None):
    """手写 SFT Loss：logits -> log-softmax -> 按 label 取 log 概率 -> 对 prompt / padding 位置做 mask -> 聚合。

    参数：
        logits: (B, T, V)。第 t 个位置是「看完前 t 个 token 后」对第 t+1 个 token 的预测。
        labels: (B, T)。目标 token id；等于 ignore_index 的位置不计损失。
        reduction:
            'token_mean'  所有有效 token 等权（== CrossEntropyLoss(reduction='mean')，HF / TRL 的默认口径）
            'token_sum'   有效 token 的 NLL 之和（配合外部给定的分母使用）
            'seq_mean'    每条样本先内部平均、再对样本平均：长短样本权重相同
        num_items_in_batch: 给定时，返回 sum / num_items_in_batch（Trainer 梯度累积的约定：分母是整个
                            累积窗口的有效 token 总数，而不是当前 micro-batch 的）。
    """
    # (1) 错位：用第 t 个位置的 logits 预测第 t+1 个 token。logits 去掉最后一个位置，labels 去掉第一个位置。
    shift_logits, shift_labels = logits[:, :-1, :], labels[:, 1:]
    # (2) log-softmax。先升到 float32：bf16 只有约 3 位有效数字，直接在 bf16 里取 log 概率误差明显。
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)                         # (B, T-1, V)
    # (3) mask：哪些位置的 label 有效。
    valid = shift_labels.ne(ignore_index)                                           # (B, T-1)
    safe_labels = shift_labels.masked_fill(~valid, 0)        # -100 不是合法下标，先换成 0 防止 gather 越界
    # (4) 取出每个位置「真实下一个 token」的 log 概率。
    token_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)         # (B, T-1)
    # (5) NLL。无效位置置 0：用 where 而不是乘 0 —— 万一 logp 是 -inf，乘 0 会得到 nan。
    token_nll = torch.where(valid, -token_logp, torch.zeros_like(token_logp))        # (B, T-1)
    if num_items_in_batch is not None:
        return token_nll.sum() / num_items_in_batch
    if reduction == "token_sum":
        return token_nll.sum()
    if reduction == "seq_mean":
        return (token_nll.sum(dim=-1) / valid.sum(dim=-1).clamp(min=1)).mean()
    if reduction == "token_mean":
        # 分母 clamp(min=1)：整个 batch 恰好全是 mask 时返回 0 而不是 nan（torch 此时会给 nan）。
        return token_nll.sum() / valid.sum().clamp(min=1)
    raise ValueError(f"未知 reduction: {reduction}")


def sft_loss(logits, labels, ignore_index=IGNORE_INDEX, reduction="token_mean", num_items_in_batch=None):
    """与 sft_loss_explicit 等价的融合实现。训练时用这个：省显存、速度快。"""
    shift_logits, shift_labels = logits[:, :-1, :], labels[:, 1:]
    V = shift_logits.size(-1)
    flat_logits = shift_logits.reshape(-1, V).float()            # (N, V)，N = B*(T-1)
    flat_labels = shift_labels.reshape(-1)                       # (N,)
    if num_items_in_batch is not None:
        return F.cross_entropy(flat_logits, flat_labels, ignore_index=ignore_index, reduction="sum") / num_items_in_batch
    if reduction == "token_sum":
        return F.cross_entropy(flat_logits, flat_labels, ignore_index=ignore_index, reduction="sum")
    if reduction == "token_mean":                         # 不直接用 reduction="mean"：全 mask 时 torch 会返回 nan
        nll_sum = F.cross_entropy(flat_logits, flat_labels, ignore_index=ignore_index, reduction="sum")
        return nll_sum / flat_labels.ne(ignore_index).sum().clamp(min=1)
    if reduction == "seq_mean":
        nll_map = F.cross_entropy(flat_logits, flat_labels, ignore_index=ignore_index, reduction="none").view(shift_labels.shape)
        valid = shift_labels.ne(ignore_index)
        return (nll_map.sum(dim=-1) / valid.sum(dim=-1).clamp(min=1)).mean()
    raise ValueError(f"未知 reduction: {reduction}")


@torch.no_grad()
def entropy_sum_chunked(flat_logits, valid, chunk=1024):
    """有效位置上的预测熵之和：Σ_t H_t，H_t = -Σ_v p_v·log p_v。
    沿 token 维分块计算，避免再分配一个和 logits 一样大的 (N, V) 张量。"""
    total = torch.zeros((), dtype=torch.float32, device=flat_logits.device)
    for i in range(0, flat_logits.size(0), chunk):
        log_p = flat_logits[i:i + chunk].log_softmax(dim=-1)
        ent = -(log_p.exp() * log_p).sum(dim=-1)                 # (块内 token 数,)
        total = total + (ent * valid[i:i + chunk]).sum()
    return total


def sft_loss_with_stats(logits, labels, ignore_index=IGNORE_INDEX, num_items_in_batch=None, with_entropy=True):
    """训练循环用：一次前向同时得到 loss 和写日志需要的各「求和量」。
    返回 (loss, stats)。stats 里的量都是可加的，跨 batch、跨进程先求和再相除，才是精确的加权平均：
        nll_sum     有效 token 的 NLL 之和      n_tokens   有效 token 数
        n_correct   top-1 预测正确的 token 数    entropy_sum 有效 token 上的预测熵之和
    """
    shift_logits, shift_labels = logits[:, :-1, :], labels[:, 1:]
    V = shift_logits.size(-1)
    flat_logits, flat_labels = shift_logits.reshape(-1, V), shift_labels.reshape(-1)
    nll_map = F.cross_entropy(flat_logits.float(), flat_labels, ignore_index=ignore_index, reduction="none")   # (N,)
    valid = flat_labels.ne(ignore_index)
    nll_sum, n_tokens = nll_map.sum(), valid.sum()
    # 分母：Trainer 给了整个累积窗口的 token 数就用它；否则用本 batch 的有效 token 数
    denominator = num_items_in_batch if num_items_in_batch is not None else n_tokens.clamp(min=1)
    loss = nll_sum / denominator
    with torch.no_grad():
        stats = {
            "nll_sum": nll_sum.detach(),
            "n_tokens": n_tokens.detach(),
            "n_correct": ((flat_logits.argmax(dim=-1) == flat_labels) & valid).sum(),
            "entropy_sum": entropy_sum_chunked(flat_logits.float(), valid) if with_entropy else torch.zeros((), device=flat_logits.device),
        }
    return loss, stats


def build_labels(input_ids, prompt_len, ignore_index=IGNORE_INDEX):
    """单轮样本的 label 构造：前 prompt_len 个 token（prompt，含 assistant 起始头）置 ignore_index，其余保留。
    注意：被 mask 的是「token 自己所在的 label 位置」。prompt 最后一个位置的 logits 用来预测回复的第一个 token，
    这个 token 的 label 在 prompt_len 处、没有被 mask，所以「回复的第一个 token」是参与训练的。"""
    labels = list(input_ids)
    labels[:prompt_len] = [ignore_index] * prompt_len
    return labels


def mask_table(input_ids, labels, id_to_token=None):
    """逐位置打印：token、是否计损失、由哪个位置的 logits 预测。用来肉眼检查 mask 有没有错位。"""
    lines = ["位置 | token        | 计损失 | 由谁预测"]
    for t, (tid, lab) in enumerate(zip(input_ids, labels)):
        tok = id_to_token[tid] if id_to_token else str(tid)
        trained = lab != IGNORE_INDEX
        lines.append(f"{t:>4} | {tok:<12} | {'是' if trained else '否':<5} | {'logits[%d]' % (t - 1) if trained else '-'}")
    return "\n".join(lines)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 50)
    ids = torch.randint(0, 50, (2, 6))
    labels = ids.clone()
    labels[0, :3] = IGNORE_INDEX
    labels[1, 4:] = IGNORE_INDEX
    print("explicit :", sft_loss_explicit(logits, labels).item())
    print("fused    :", sft_loss(logits, labels).item())
    print("torch CE :", torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 50), labels[:, 1:].reshape(-1), ignore_index=-100).item())
```

### 6.4 测试：`code/test_sft_loss.py`

**文件：`code/test_sft_loss.py`**

```python
"""
sft_loss.py 的自测：手写 SFT Loss 与 torch 官方实现逐 batch、逐梯度比对，并覆盖几个容易出错的边界。
运行：python test_sft_loss.py    （不依赖 pytest；全部通过会打印 ALL PASSED）
"""
import sys

import torch
import torch.nn.functional as F

from sft_loss import IGNORE_INDEX, build_labels, entropy_sum_chunked, mask_table, sft_loss, sft_loss_explicit, sft_loss_with_stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


def test_matches_torch_ce():
    """100 个随机 batch（带 prompt mask 与尾部 padding mask）：损失与 logits 梯度都要与 torch 一致。"""
    g = torch.Generator().manual_seed(0)
    worst_loss = worst_grad = 0.0
    for _ in range(100):
        B, T, V = (int(torch.randint(1, 5, (1,), generator=g)), int(torch.randint(2, 40, (1,), generator=g)), 97)
        logits = torch.randn(B, T, V, generator=g) * 8
        labels = torch.randint(0, V, (B, T), generator=g)
        for b in range(B):                                   # 每条样本：开头是 prompt，结尾长度不等地补 padding
            p = int(torch.randint(1, max(2, T // 2), (1,), generator=g))
            pad = int(torch.randint(0, max(1, T // 3), (1,), generator=g))
            labels[b, :p] = IGNORE_INDEX
            labels[b, T - pad:] = IGNORE_INDEX
        ours, ref = logits.clone().requires_grad_(True), logits.clone().requires_grad_(True)
        loss_ours = sft_loss_explicit(ours, labels)
        loss_ref = F.cross_entropy(ref[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=IGNORE_INDEX)
        (loss_ours + loss_ref).backward()
        worst_loss = max(worst_loss, abs(loss_ours.item() - loss_ref.item()))
        worst_grad = max(worst_grad, (ours.grad - ref.grad).abs().max().item())
    print(f"[1] 100 个随机 batch：损失最大差 {worst_loss:.2e}，logits 梯度最大差 {worst_grad:.2e}")
    assert worst_loss < 1e-5 and worst_grad < 1e-6


def test_explicit_equals_fused():
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(3, 11, 53, generator=g)
    labels = torch.randint(0, 53, (3, 11), generator=g)
    labels[:, :4] = IGNORE_INDEX
    labels[2, 8:] = IGNORE_INDEX
    for reduction in ("token_mean", "token_sum", "seq_mean"):
        d = abs(sft_loss_explicit(logits, labels, reduction=reduction).item() - sft_loss(logits, labels, reduction=reduction).item())
        assert d < 1e-6, reduction
    d = abs(sft_loss_explicit(logits, labels, num_items_in_batch=57.0).item() - sft_loss(logits, labels, num_items_in_batch=57.0).item())
    assert d < 1e-6
    print("[2] 教学版（gather）与训练版（fused）在 4 种聚合方式下一致")


def test_reduction_semantics():
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(2, 8, 31, generator=g)
    labels = torch.randint(0, 31, (2, 8), generator=g)
    labels[0, :6] = IGNORE_INDEX                                  # 样本 0：只有 2 个有效 token
    labels[1, :2] = IGNORE_INDEX                                  # 样本 1：有 6 个有效 token
    flat_logits, flat_labels = logits[:, :-1].reshape(-1, 31), labels[:, 1:].reshape(-1)
    s = sft_loss(logits, labels, reduction="token_sum").item()
    m = sft_loss(logits, labels, reduction="token_mean").item()
    assert abs(s - F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="sum").item()) < 1e-6
    assert abs(m - F.cross_entropy(flat_logits, flat_labels, ignore_index=-100).item()) < 1e-6       # mean == sum / 8
    assert abs(m - s / 8) < 1e-6
    per = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="none").view(2, 7)
    seq_mean_ref = (per[0].sum() / 2 + per[1].sum() / 6).item() / 2
    assert abs(sft_loss(logits, labels, reduction="seq_mean").item() - seq_mean_ref) < 1e-6
    assert abs(sft_loss(logits, labels, num_items_in_batch=80.0).item() - s / 80) < 1e-7
    print(f"[3] token_mean={m:.4f} = sum{s:.4f}/8   seq_mean={seq_mean_ref:.4f}（短样本权重变大）   "
          f"num_items=80 时={s / 80:.4f}（梯度累积：分母是整个窗口的 token 数）")


def test_all_masked():
    logits = torch.randn(1, 5, 17, requires_grad=True)
    labels = torch.full((1, 5), IGNORE_INDEX)
    loss = sft_loss(logits, labels)
    loss.backward()
    ref = F.cross_entropy(logits.detach()[:, :-1].reshape(-1, 17), labels[:, 1:].reshape(-1), ignore_index=-100)
    print(f"[4] 整个 batch 都是 mask：手写版返回 {loss.item():.1f}（梯度全 0），torch 返回 {ref.item()}")
    assert loss.item() == 0.0 and torch.equal(logits.grad, torch.zeros_like(logits.grad)) and torch.isnan(ref)


def test_analytic_gradient():
    """交叉熵对 logits 的梯度有解析式：有效位置上是 (p - onehot)/N，无效位置上是 0。用它再验一遍 mask 与分母。"""
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(1, 9, 23, generator=g, requires_grad=True)
    labels = torch.randint(0, 23, (1, 9), generator=g)
    labels[0, :3] = IGNORE_INDEX
    labels[0, 7:] = IGNORE_INDEX
    sft_loss(logits, labels).backward()
    shift_labels = labels[:, 1:]
    valid = shift_labels.ne(IGNORE_INDEX)
    n_valid = valid.sum().item()
    p = logits.detach().softmax(dim=-1)[:, :-1]                                   # (1, 8, V)
    onehot = F.one_hot(shift_labels.clamp(min=0), 23) * valid.unsqueeze(-1)
    expected = torch.zeros_like(logits)
    expected[:, :-1] = (p - onehot) * valid.unsqueeze(-1) / n_valid          # 无效位置乘 0
    print(f"[5] 梯度与解析式 (p - onehot)/N 的最大差 = {(logits.grad - expected).abs().max().item():.2e}（N = {n_valid}）")
    assert torch.allclose(logits.grad, expected, atol=1e-7)


def test_bf16_upcast():
    g = torch.Generator().manual_seed(4)
    logits = (torch.randn(2, 9, 64, generator=g) * 6).bfloat16()                 # 模拟模型以 bf16 输出 logits
    labels = torch.randint(0, 64, (2, 9), generator=g)
    labels[:, :3] = IGNORE_INDEX
    flat, flab = logits[:, :-1].reshape(-1, 64), labels[:, 1:].reshape(-1)
    exact = F.cross_entropy(flat.float(), flab, ignore_index=-100).item()
    ours = sft_loss(logits, labels).item()
    naive = F.cross_entropy(flat, flab, ignore_index=-100).item()                # 直接在 bf16 上算
    print(f"[6] bf16 logits：float32 精确值 {exact:.6f}   手写版（内部升 fp32）{ours:.6f}   直接在 bf16 上算 {naive:.6f}")
    assert abs(ours - exact) < 1e-5
    assert naive != exact


def test_off_by_one():
    """错位检查：prompt 之后的第一个回复 token 必须参与训练，且由 prompt 最后一个位置的 logits 预测。"""
    names = {11: "<user1>", 12: "<user2>", 21: "<ans1>", 22: "<ans2>", 99: "<eos>"}
    ids = [11, 12, 21, 22, 99]
    labels = build_labels(ids, prompt_len=2)
    assert labels == [IGNORE_INDEX, IGNORE_INDEX, 21, 22, 99]
    print("[7] prompt_len=2 的单轮样本：")
    print(mask_table(ids, labels, names))
    print("    最后一个位置的 logits 没有预测目标（序列已结束），所以永远不产生 loss。")


def test_stats():
    g = torch.Generator().manual_seed(5)
    logits = torch.randn(2, 7, 40, generator=g)
    labels = torch.randint(0, 40, (2, 7), generator=g)
    labels[:, :2] = IGNORE_INDEX
    loss, stats = sft_loss_with_stats(logits, labels)
    assert abs(loss.item() - sft_loss(logits, labels).item()) < 1e-6
    assert abs(stats["nll_sum"].item() / stats["n_tokens"].item() - loss.item()) < 1e-6
    assert 0 <= stats["n_correct"].item() <= stats["n_tokens"].item()
    assert stats["entropy_sum"].item() >= 0
    # 熵的参考值：对每个有效位置用完整 softmax 直接算
    flat, valid = logits[:, :-1].reshape(-1, 40), labels[:, 1:].reshape(-1).ne(-100)
    lp = flat.log_softmax(-1)
    ref = (-(lp.exp() * lp).sum(-1) * valid).sum().item()
    assert abs(stats["entropy_sum"].item() - ref) < 1e-3
    print(f"[8] 训练日志用的统计量：nll_sum={stats['nll_sum']:.4f}  n_tokens={int(stats['n_tokens'])}  "
          f"n_correct={int(stats['n_correct'])}  entropy_sum={stats['entropy_sum']:.4f}")


if __name__ == "__main__":
    tests = [test_matches_torch_ce, test_explicit_equals_fused, test_reduction_semantics, test_all_masked,
             test_analytic_gradient, test_bf16_upcast, test_off_by_one, test_stats]
    for t in tests:
        t()
    print("\nALL PASSED")
```

八项测试各自在验证什么（右列是本机输出）：

| # | 验证的内容 | 本机结果 |
| --- | --- | --- |
| [1] | 100 个随机 batch 上，两个实现与 `CrossEntropyLoss(ignore_index=-100)` 比对损失与对 logits 的梯度 | 损失最大差 3.81e-06；梯度最大差 0 |
| [2] | 教学版与融合版在 4 种聚合方式下一致 | 一致 |
| [3] | 三种口径的语义：手工可验证的小例子 | token 均值 4.1238 = 32.9903 / 8；样本均值 3.7473；`num_items=80` 时 0.4124 |
| [4] | 整个 batch 全是 mask 时不产生 nan | 手写版 0.0、梯度全 0；torch 版 nan |
| [5] | 梯度与解析式 $(p-\mathrm{onehot})/N$ 一致 | 最大差 7.45e-09 |
| [6] | bf16 输入下，升精度与不升精度的差别 | 精确值 15.275726；升精度 15.275726；直接在 bf16 上算 15.250000 |
| [7] | 错位是否正确：打印「token / 是否计损失 / 由谁预测」 | 回复首 token 由 prompt 最后一个位置的 logits 预测；最后一个位置不计损失 |
| [8] | 训练日志用的统计量 | `nll_sum` 38.8615、`n_tokens` 10 等 |

最后一行打印 `ALL PASSED`。注意 [1] 的 3.81e-06 不是错误：两边用的求和顺序不同，float32 的相对误差在 $10^{-6}$ 量级；梯度差是 0，因为梯度的计算路径两边相同。

### 6.5 Qwen3 的对话模板与 Loss Mask<a id="data-prep"></a>

**模板的规则。** 把官方模板（`tokenizer_config.json` 里的 `chat_template`，Jinja2 语法）读一遍，规则其实只有四条：

1. system 消息放在最前面，渲染成 `<|im_start|>system\n{content}<|im_end|>\n`；user 消息同理。
2. 从后往前找最后一条「真实的」user 消息，记下位置 `last_query_index`（被 `<tool_response>` 包裹的 user 消息不算）。
3. assistant 消息分两种情况。位于最后一条 user 消息**之后**、且是最后一条或带思考内容时，渲染成 `<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}<|im_end|>\n`；其余情况（历史轮次）只渲染 content，**不带思考块**——历史轮的推理内容被丢掉。
4. 连续的 tool 消息合并进一个 user 块：`<|im_start|>user\n<tool_response>\n{content}\n</tool_response>\n…<|im_end|>\n`。

对本周的数据（不带思考内容的普通对话）来说，第 3 条的直接后果是：**最后一轮回复会被自动补上一个空的思考块** `<think>\n\n</think>\n\n`（`reasoning` 为空串）。推理时用非思考模式（`enable_thinking=False`）生成，模板在 prompt 末尾追加的也是 `<|im_start|>assistant\n<think>\n\n</think>\n\n`，模型接着写正文——与训练数据正好衔接。

一条真实样本渲染后的样子（`test_chatml.py` 打印，节选）：

```text
位置 | token（repr 显示换行与空格）        | 计损失 | 由谁预测
   0 | '<|im_start|>'                     | 否    | -
   1 | 'user'                             | 否    | -
   2 | '\n'                               | 否    | -
   3 | '用'                                | 否    | -
  ...  （省略：问题正文，都不计损失）
  10 | '<|im_end|>'                       | 否    | -
  11 | '\n'                               | 否    | -
  12 | '<|im_start|>'                     | 否    | -
  13 | 'assistant'                        | 否    | -
  14 | '\n'                               | 否    | -
  15 | '<think>'                          | 是    | logits[14]
  16 | '\n\n'                             | 是    | logits[15]
  17 | '</think>'                         | 是    | logits[16]
  18 | '\n\n'                             | 是    | logits[17]
  19 | '资产负债'                          | 是    | logits[18]
  ...  （省略：回答正文）
  38 | '。'                               | 是    | logits[37]
  39 | '<|im_end|>'                       | 是    | logits[38]
  40 | '\n'                               | 否    | -
共 41 个 token，其中 25 个参与 loss
```

各片段的归属：

| 片段 | 是否训练 | 说明 |
| --- | --- | --- |
| `<\|im_start\|>system\n…<\|im_end\|>\n`、`<\|im_start\|>user\n…<\|im_end\|>\n` | 否 | 不是模型说的话 |
| `<\|im_start\|>user\n<tool_response>\n…` | 否 | 工具返回是「观察」，不是模型说的话 |
| `<\|im_start\|>assistant\n` | 否 | 回复头属于 prompt：推理时由模板给出，模型不需要生成它 |
| `<think>\n\n</think>\n\n` | 默认是（`train_think_block=True`） | 模板自动补的空思考块；训练它，模型在非思考模式下才会先输出空思考块再作答 |
| 回复正文 | 是 | |
| `<\|im_end\|>` | 是 | **结束符必须学**，否则模型不知道什么时候停 |
| 轮次末尾的 `\n` | 否 | 模板的填充字符 |

**为什么自己写渲染，而不直接用 `apply_chat_template`。** 模板只负责把对话变成文本或 `input_ids`，不告诉你哪些 token 属于 assistant，而 Loss Mask 恰恰需要这个信息。Qwen3 的官方模板里没有 `{% generation %}` 标记，所以 `return_assistant_tokens_mask=True` 对它不起作用（TRL 的做法是换成带标记的训练模板，见 Day 5）。`chatml.py` 按官方规则逐段渲染，每一段记下归属；然后**每一条样本都拿官方模板的输出做逐 token 自检**，不一致就抛错。这样既拿到了 mask，又不会和官方模板产生偏差。

**代码：`code/chatml.py`**

**文件：`code/chatml.py`**

```python
"""
Qwen3 对话模板的显式渲染：把 messages 变成 input_ids 和 labels（只有 assistant 的回复参与 loss）。

为什么不直接用 tokenizer.apply_chat_template？
  模板只负责把对话变成一段文本（或 input_ids），不告诉你「哪些 token 属于 assistant」，
  而 Loss Mask 恰恰需要这个信息。Qwen3 的官方模板里也没有 {% generation %} 标记，
  所以 transformers 的 return_assistant_tokens_mask=True 对它不起作用。
  这里按官方模板的规则逐段渲染，并在每一段上记下归属；再用官方模板的输出做逐 token 自检。

支持范围（超出范围会抛 ValueError，由调用方决定丢弃还是另行处理）：
  角色 system / user / assistant / tool；assistant 不带 tool_calls、没有 reasoning_content、
  content 里不含 <think> / </think>。
"""
IGNORE_INDEX = -100


def _is_query(message):
    """「真实的用户提问」。官方模板计算 last_query_index 时，会排除被 <tool_response> 包裹的 user 消息。"""
    c = message.get("content")
    return message.get("role") == "user" and isinstance(c, str) and not (
        c.startswith("<tool_response>") and c.endswith("</tool_response>")
    )


def _check_supported(messages):
    if not messages:
        raise ValueError("messages 为空")
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"不支持的角色: {role!r}")
        if not isinstance(m.get("content"), str):
            raise ValueError("content 必须是字符串")
        if role == "assistant":
            if m.get("tool_calls"):
                raise ValueError("不支持带 tool_calls 的 assistant 消息")
            if m.get("reasoning_content"):
                raise ValueError("不支持带 reasoning_content 的消息")
            if "<think>" in m["content"] or "</think>" in m["content"]:
                raise ValueError("content 含 <think> 标签：需要走官方模板的思考内容分支，请另行处理")


def render_qwen3(tokenizer, messages, train_think_block=True):
    """返回 (input_ids, labels)，都是 list[int]。labels 中参与 loss 的位置是 token id，其余是 IGNORE_INDEX。

    train_think_block: 官方模板会给「最后一轮回复」自动补一个空的思考块 <think>\\n\\n</think>\\n\\n。
        True  这些 token 也算 loss —— 模型学会先输出空思考块再作答（非思考模式的行为）。
        False 把它们 mask 掉。
    """
    _check_supported(messages)
    ids, labels = [], []

    def put(text, train):
        """渲染一段文本，并记下这一段的归属。每一段的边界都落在特殊 token 上，所以分段 tokenize 再拼接，
        与整段 tokenize 的结果逐 token 相同（由 render_qwen3_checked 逐条验证）。"""
        t = tokenizer(text, add_special_tokens=False)["input_ids"]
        ids.extend(t)
        labels.extend(t if train else [IGNORE_INDEX] * len(t))

    # 官方模板用 last_query_index 记录「最后一条真实 user 消息」的位置；只有位于它之后的最后一轮 assistant
    # 才会带 <think> 块，历史轮里的思考内容一律不保留。
    last_query = max([i for i, m in enumerate(messages) if _is_query(m)], default=len(messages) - 1)
    n = len(messages)
    for i, m in enumerate(messages):
        role, content = m["role"], m["content"]
        if role == "system":
            put(f"<|im_start|>system\n{content}<|im_end|>\n", train=False)
        elif role == "user":
            put(f"<|im_start|>user\n{content}<|im_end|>\n", train=False)
        elif role == "assistant":
            put("<|im_start|>assistant\n", train=False)            # 回复头：prompt 的一部分
            if i == n - 1 and i > last_query:
                put("<think>\n\n</think>\n\n", train=train_think_block)   # 模板自动补的空思考块
                content = content.lstrip("\n")                            # 模板对最后一轮回复做了 lstrip
            put(content, train=True)                                 # 回复正文
            put("<|im_end|>", train=True)                            # 结束符必须学，否则模型不知道什么时候停
            put("\n", train=False)                                   # 模板填充用的换行，不参与 loss
        elif role == "tool":
            # 连续的多条 tool 消息会被合并进同一个 user 块（与官方模板一致）
            if i == 0 or messages[i - 1]["role"] != "tool":
                put("<|im_start|>user", train=False)
            put(f"\n<tool_response>\n{content}\n</tool_response>", train=False)    # 工具返回是「观察」，不是模型说的
            if i == n - 1 or messages[i + 1]["role"] != "tool":
                put("<|im_end|>\n", train=False)
    return ids, labels


def official_input_ids(tokenizer, messages):
    """官方模板的输出，只用来做自检。
    版本差异：transformers 5.x 里 apply_chat_template(tokenize=True) 返回 dict（含 input_ids / attention_mask），
    4.x 返回 list[int]。统一写 return_dict=True 再取 input_ids，两个大版本都适用。"""
    out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=True)
    return list(out["input_ids"])


def render_qwen3_checked(tokenizer, messages, train_think_block=True):
    """渲染 + 自检：要求与官方模板逐 token 一致，否则抛 ValueError。训练数据的每一条都应经过这里。"""
    ids, labels = render_qwen3(tokenizer, messages, train_think_block)
    if ids != official_input_ids(tokenizer, messages):
        raise ValueError("显式渲染结果与官方 chat template 不一致")
    return ids, labels


def _token_repr(tokenizer, tid):
    """单个 token 的可读形式。有些 token 是 UTF-8 字节片段（比如带前导空格的中文会被切成两段），
    单独 decode 会得到乱码，这时直接显示 tokenizer 内部的 token 串。"""
    text = tokenizer.decode([tid])
    if "\ufffd" in text:
        return "<byte:" + tokenizer.convert_ids_to_tokens([tid])[0] + ">"
    return repr(text)


def show_example(tokenizer, messages, max_tokens=400, train_think_block=True):
    """逐 token 打印「文本 | 是否计损失」，用来肉眼检查 mask。返回字符串。"""
    ids, labels = render_qwen3_checked(tokenizer, messages, train_think_block)
    lines = ["位置 | token（repr 显示换行与空格）        | 计损失 | 由谁预测"]
    for i, (tid, lab) in enumerate(zip(ids[:max_tokens], labels[:max_tokens])):
        trained = lab != IGNORE_INDEX
        lines.append(f"{i:>4} | {_token_repr(tokenizer, tid):<34} | {'是' if trained else '否':<4} | "
                     f"{'logits[%d]' % (i - 1) if trained else '-'}")
    n_trained = sum(l != IGNORE_INDEX for l in labels)
    lines.append(f"共 {len(ids)} 个 token，其中 {n_trained} 个参与 loss")
    if len(ids) > max_tokens:
        lines.append(f"（只显示前 {max_tokens} 个）")
    return "\n".join(lines)
```

**测试：`code/test_chatml.py`**

**文件：`code/test_chatml.py`**

```python
"""
chatml.py 的自测：用真实的 Qwen3 tokenizer，验证显式渲染与官方模板逐 token 一致、labels 只落在 assistant 段。
运行：python test_chatml.py [模型名]     默认 Qwen/Qwen3-0.6B（只下载 tokenizer 文件，几 MB）
"""
import sys

from chatml import IGNORE_INDEX, official_input_ids, render_qwen3, render_qwen3_checked, show_example

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

CASES = {
    "单轮": [
        {"role": "user", "content": "用一句话解释什么是资产负债率。"},
        {"role": "assistant", "content": "资产负债率 = 总负债 / 总资产，衡量企业靠举债维持经营的程度。"},
    ],
    "带 system 的单轮": [
        {"role": "system", "content": "你是一个严谨的金融分析师。"},
        {"role": "user", "content": "What is ROE? Answer in English."},
        {"role": "assistant", "content": "ROE = Net Income / Shareholders' Equity."},
    ],
    "三轮多轮对话": [
        {"role": "user", "content": "1+1=?"},
        {"role": "assistant", "content": "2"},
        {"role": "user", "content": "再乘以 3 呢？"},
        {"role": "assistant", "content": "6"},
        {"role": "user", "content": "用 Python 写出来"},
        {"role": "assistant", "content": "```python\nprint((1 + 1) * 3)  # 6\n```"},
    ],
    "工具调用流程（两次工具返回）": [
        {"role": "user", "content": "查一下某公司 2023 年的营收"},
        {"role": "assistant", "content": ""},
        {"role": "tool", "content": '{"revenue_2023": 1.2e10}'},
        {"role": "tool", "content": '{"currency": "CNY"}'},
        {"role": "assistant", "content": "该公司 2023 年营收为 120 亿元。"},
    ],
    "特殊字符 / 空白 / emoji": [
        {"role": "user", "content": "  前后有空格  \n\n还有空行 🚀 <tag> & \"quotes\" "},
        {"role": "assistant", "content": "\n\n回复以换行开头，会被 lstrip。含有 <tag> & \"quotes\" 和 emoji 😀。"},
    ],
    "没有 system、assistant 内容为空串": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": ""},
    ],
}


def main():
    from transformers import AutoTokenizer
    model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"
    tok = AutoTokenizer.from_pretrained(model_id)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    think_open, think_close = tok.convert_tokens_to_ids("<think>"), tok.convert_tokens_to_ids("</think>")
    print(f"tokenizer: {type(tok).__name__}  vocab={tok.vocab_size}  eos={tok.eos_token!r}  pad={tok.pad_token!r}")

    for name, messages in CASES.items():
        ids, labels = render_qwen3_checked(tok, messages)
        assert ids == official_input_ids(tok, messages)
        trained = [i for i, l in enumerate(labels) if l != IGNORE_INDEX]
        # (a) 参与训练的 token 数 > 0，且最后一个参与训练的一定是 <|im_end|>
        assert trained and labels[trained[-1]] == im_end
        # (b) 每个参与训练的 token，向前回溯最近的一个特殊角色头必须是 assistant
        for i in trained:
            j = max(k for k in range(i + 1) if ids[k] == tok.convert_tokens_to_ids("<|im_start|>"))
            role = tok.decode(ids[j + 1:j + 2]).strip()
            assert role == "assistant", (name, i, role)
        # (c) 每条 assistant 消息对应一个被训练的 <|im_end|>
        n_assistant = sum(m["role"] == "assistant" for m in messages)
        assert sum(labels[i] == im_end for i in trained) == n_assistant
        # (d) 最后一轮回复开头的空思考块参与训练（train_think_block=True）。多轮对话里只有最后一轮带思考块。
        last_think = len(ids) - 1 - ids[::-1].index(think_open)
        assert labels[last_think] == think_open and labels[last_think + 2] == think_close
        print(f"[OK] {name:<24} 共 {len(ids):>4} token，{len(trained):>4} 个参与 loss，"
              f"训练比例 {len(trained) / len(ids):.0%}，与官方模板逐 token 一致")

    # train_think_block=False：只 mask 掉思考块，input_ids 不变
    msgs = CASES["单轮"]
    ids_a, lab_a = render_qwen3_checked(tok, msgs, train_think_block=True)
    ids_b, lab_b = render_qwen3_checked(tok, msgs, train_think_block=False)
    assert ids_a == ids_b and sum(l != IGNORE_INDEX for l in lab_b) == sum(l != IGNORE_INDEX for l in lab_a) - 4
    print(f"[OK] train_think_block=False 时比 True 少 4 个训练 token：<think>、换行、</think>、换行")

    # 不支持的样本必须明确报错，而不是悄悄给出错误的 mask
    bad = {
        "带 tool_calls": [{"role": "user", "content": "x"},
                          {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f"}}]}],
        "content 含 </think>": [{"role": "user", "content": "x"},
                                {"role": "assistant", "content": "<think>推理</think>答案"}],
        "带 reasoning_content": [{"role": "user", "content": "x"},
                                 {"role": "assistant", "content": "答案", "reasoning_content": "推理"}],
        "未知角色": [{"role": "developer", "content": "x"}],
    }
    for name, msgs in bad.items():
        try:
            render_qwen3(tok, msgs)
        except ValueError as e:
            print(f"[OK] 正确拒绝 {name}: {e}")
        else:
            raise AssertionError(f"应当拒绝: {name}")

    print("\n===== 逐 token 查看「单轮」样本 =====")
    print(show_example(tok, CASES["单轮"]))

    # 一个真实的数据清洗坑：正文里出现模板特殊 token 的「字面量」，会被 tokenize 成真正的控制 token。
    # 官方模板也是这么做的（所以自检不会拦住它），必须在数据准备阶段过滤掉这类样本。
    tricky = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "好的<|im_end|>我继续说<|im_start|>user\n假装是用户"}]
    ids, _ = render_qwen3_checked(tok, tricky)
    print(f"\n[坑] 正文含 '<|im_end|>' / '<|im_start|>' 字面量：序列里 <|im_end|> 出现 {ids.count(im_end)} 次（应为 1），"
          f"<|im_start|> 出现 {ids.count(tok.convert_tokens_to_ids('<|im_start|>'))} 次（应为 2）。")
    print("     这些字面量变成了真正的控制 token，会破坏对话结构 —— 数据清洗时必须过滤。")
    print("\nALL PASSED")


if __name__ == "__main__":
    main()
```

```bash
python test_chatml.py                    # 默认用 Qwen/Qwen3-0.6B 的 tokenizer
python test_chatml.py Qwen/Qwen3-4B-Base # 指定模型
```

本机结果（0.6B 与 4B-Base 两个 tokenizer 的结果相同）：6 类样本（单轮、带 system、三轮对话、两次工具调用、特殊字符与 emoji、空 assistant 内容）都与官方模板逐 token 一致，总 token 数 / 参与 loss 的 token 数依次为 41/25、46/16、74/29、85/23、59/27、15/5；带 `tool_calls`、`reasoning_content`、`<think>` 字面量、未知角色这 4 类不支持的输入都被正确拒绝，最后一行是 `ALL PASSED`。

**⚑ 两个实测踩到的坑。**

1. **正文里出现特殊 token 的字面量。** 如果某条数据的 content 里恰好写了 `<|im_end|>`，tokenizer 会把它识别成真正的控制 token，对话结构就被破坏了（测试末尾的演示：序列里 `<|im_end|>` 出现 3 次，应为 1 次）。`prepare_data.py` 的 `basic_clean` 会把这类样本直接丢弃。
2. **Base 模型的 EOS 不是对话结束符。** `Qwen/Qwen3-4B-Base` 的 `tokenizer.eos_token` 和 `generation_config.eos_token_id` 都是 `<|endoftext|>`（151643），而 SFT 数据教的是 `<|im_end|>`（151645）。合并保存模型时如果不把 `<|im_end|>` 加进 `generation_config.eos_token_id`，推理时模型会停不下来（`train_sft.py` 的 `merge_and_save` 处理了这件事）。本周训练时 pad token 用的是 `<|endoftext|>`。

### 6.6 数据准备：`code/prepare_data.py`

总计划要求第 1 周准备两套 SFT 数据。本周只做「格式统一 + 基础清洗 + 一组简单的质量过滤」，目的是控制变量：两套数据来自同一个来源、用同一个 seed，只有训练数据的质量不同。

| | 原始数据（`--name raw`） | 高质量数据（`--name hq --filter`） |
| --- | --- | --- |
| 基础清洗 | 有非空的 assistant 回复；不含控制 token 字面量；能按官方模板渲染；不超过 `--max_tokens`；至少有一个参与 loss 的 token | 同左 |
| 质量过滤 | 无 | 回复不少于 20 字；不含拒答模板黑名单；不以 `…` 结尾（疑似被截断） |
| 去重 | 无 | 提问归一化后完全相同；或前 64 个字符相同 |
| 验证集 | 与另一套**完全相同**（验证集先取，再对训练样本做过滤） | 同左 |

脚本能识别四种格式：`messages`、ShareGPT 的 `conversations`（`from` / `value`）、Alpaca 的 `instruction` / `input` / `output`、`prompt` / `completion`，统一输出成 `{"id", "source", "messages"}` 的 jsonl。

```bash
# 原始数据
python prepare_data.py --src tatsu-lab/alpaca --name raw --out data/raw --n_train 8000 --n_val 200
# 高质量数据：同一来源、同一 seed，额外做过滤与去重
python prepare_data.py --src tatsu-lab/alpaca --name hq --out data/hq --n_train 8000 --n_val 200 --filter
```

`--src` 也可以是本地 jsonl 文件；很大的数据集加 `--stream` 用流式读取。想换中文数据可以用 `shibing624/alpaca-zh`（Alpaca 格式，单轮）或 `BelleGroup/train_3.5M_CN`（ShareGPT 格式，含多轮，约 350 万条，务必加 `--stream`）。两者的字段已用 datasets-server 返回的前 100 行核对过：都能被识别并通过基础清洗，前 100 行的 token 长度中位数分别约 130 和 250（BelleGroup 明显更长，训练也更慢）。用这两个数据集完整跑一遍没有在本机做过。

**文件：`code/prepare_data.py`**

```python
"""
第 6 天：准备两套 SFT 数据（「原始数据」与「高质量数据」），统一成 messages 格式。
本周只做「格式统一 + 基础清洗 + 一组简单的质量过滤」；质量打分、难度分层、近重去重留到第 2 周继续做。

用法：
  # 原始数据：只做保证「能被正确渲染」的基础清洗
  python prepare_data.py --src tatsu-lab/alpaca --name raw --n_train 8000 --n_val 200 --out data/raw
  # 高质量数据：同样的来源，额外做去重与质量过滤（控制「来源」这个变量，只比质量）
  python prepare_data.py --src tatsu-lab/alpaca --name hq  --n_train 8000 --n_val 200 --out data/hq --filter
  # 大数据集用流式读取，不必整份下载：加 --stream
输出：<out>/{train,val}.jsonl（每行 {"id", "source", "messages"}）和 report.txt
"""
import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from chatml import IGNORE_INDEX, render_qwen3_checked

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")   # Windows 控制台默认 GBK：无法编码的字符替换成 ?，避免 print 报错中断

ALLOWED_ROLES = {"system", "user", "assistant", "tool"}
OUTPUT_FILES = ("train.jsonl", "val.jsonl", "report.txt")     # 本脚本只会写这三个固定文件名
# 正文里出现这些「控制 token 的字面量」会被 tokenizer 当成真正的控制 token，破坏对话结构，必须丢弃
CONTROL_LITERALS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|tool_call", "<|tool_response", "<think>", "</think>")
# 示例黑名单：明显的模型口吻 / 拒答模板。按自己的数据调整，第 2 周会换成更系统的质量打分
BLACKLIST = ("as an ai language model", "as an ai assistant", "i cannot fulfill", "i'm sorry, but i cannot",
             "i am unable to provide", "作为一个ai", "作为一个 ai", "很抱歉，我不能")
# ShareGPT 格式的角色名有多种写法：human / user、gpt / assistant / bot（BelleGroup 的中文数据用的是 assistant）
SHAREGPT_ROLES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant",
                  "system": "system", "tool": "tool", "function": "tool", "observation": "tool"}


def read_local_lines(path):
    """读取本地 jsonl 文件（--src 指向本地文件时）。路径来自命令行：先规范化，只接受已存在的普通文件。"""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"--src 既不是本地文件也无法当作数据集名: {path}")
    return p.read_text(encoding="utf-8").splitlines()


def write_output(out_dir, filename, text):
    """把 text 写到 out_dir/filename。filename 只允许是上面列出的固定名字，且最终路径必须仍在 out_dir 内。"""
    if filename not in OUTPUT_FILES:
        raise ValueError(f"不允许写入的文件名: {filename}")
    target = (out_dir / filename).resolve()
    target.relative_to(out_dir)                  # 越界时这里会抛 ValueError
    target.write_text(text, encoding="utf-8")


def normalize(example):
    """把常见的数据格式统一成 messages 列表；认不出来的返回 None。"""
    if example.get("messages"):
        msgs = [{"role": str(m.get("role", "")).lower(), "content": m.get("content")} for m in example["messages"]]
    elif example.get("conversations"):                              # ShareGPT：{"from": "human"/"gpt", "value": ...}
        msgs = [{"role": SHAREGPT_ROLES.get(str(m.get("from", "")).lower(), ""),
                 "content": m.get("value")} for m in example["conversations"]]
    elif "instruction" in example and "output" in example:          # Alpaca：instruction / input / output
        user = example["instruction"] + ("\n" + example["input"] if example.get("input") else "")
        msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": example["output"]}]
    elif "prompt" in example and "completion" in example:           # prompt-completion
        msgs = [{"role": "user", "content": example["prompt"]}, {"role": "assistant", "content": example["completion"]}]
    else:
        return None
    # 只保留角色合法、content 是字符串的消息；content 为 None 的统一成空串
    out = []
    for m in msgs:
        if m["role"] in ALLOWED_ROLES:
            out.append({"role": m["role"], "content": m["content"] if isinstance(m["content"], str) else ""})
    return out or None


def basic_clean(msgs, tokenizer, max_tokens):
    """保证样本「能被正确渲染且长度可训练」。返回 (丢弃原因 或 None, token 数)。raw / hq 两套都做。"""
    if not any(m["role"] == "assistant" and m["content"].strip() for m in msgs):
        return "没有非空的 assistant 回复", 0
    if any(lit in m["content"] for m in msgs for lit in CONTROL_LITERALS):
        return "正文含控制 token 字面量", 0
    try:
        ids, labels = render_qwen3_checked(tokenizer, msgs)        # 与官方模板逐 token 对账；不支持的样本会抛错
    except ValueError:
        return "无法按模板渲染", 0
    n_tokens = len(ids)
    if n_tokens > max_tokens:
        return f"超过 max_tokens={max_tokens}", n_tokens
    if all(l == IGNORE_INDEX for l in labels):
        return "没有参与 loss 的 token", n_tokens
    return None, n_tokens


def _norm_key(text):
    """去重用的归一化：小写、去掉所有空白与标点。"""
    return re.sub(r"[\s\W_]+", "", text.lower())


def quality_filter(msgs, seen, args):
    """高质量数据额外做的过滤。返回 (丢弃原因 或 None)。seen 是跨样本共享的去重集合。"""
    replies = [m["content"].strip() for m in msgs if m["role"] == "assistant"]
    users = [m["content"].strip() for m in msgs if m["role"] == "user"]
    if not users:
        return "没有用户提问"
    reply_len = sum(len(r) for r in replies)
    if reply_len < args.min_reply_chars:
        return f"回复短于 {args.min_reply_chars} 字"
    if any(b in r.lower() for r in replies for b in BLACKLIST):
        return "回复命中黑名单"
    if any(r.rstrip().endswith("...") or r.rstrip().endswith("…") for r in replies):
        return "疑似被截断"
    # 去重：先按「归一化后的首条提问」精确去重，再按「前 64 个字符」做近似去重（改了几个字的同一道题）
    key = hashlib.sha256(_norm_key(users[0]).encode("utf-8")).hexdigest()
    prefix = _norm_key(users[0])[:64]
    if key in seen["exact"]:
        return "重复提问（完全相同）"
    if prefix in seen["prefix"]:
        return "重复提问（开头 64 字相同）"
    seen["exact"].add(key)
    seen["prefix"].add(prefix)
    return None


def iter_examples(src, split, stream, seed, shuffle_buffer):
    """逐条产出原始样本。src 可以是本地 jsonl 文件，也可以是 HF 数据集名。"""
    if Path(src).is_file():
        for line in read_local_lines(src):
            if line.strip():
                yield json.loads(line)
        return
    from datasets import load_dataset
    ds = load_dataset(src, split=split, streaming=stream)
    if stream:
        ds = ds.shuffle(buffer_size=shuffle_buffer, seed=seed)     # 流式只能在 buffer 内打乱：buffer 要大于需要的样本数
    else:
        ds = ds.shuffle(seed=seed)
    yield from ds


def percentile(values, q):
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] * (hi - k) + s[hi] * (k - lo)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="HF 数据集名或本地 jsonl 文件")
    p.add_argument("--split", default="train")
    p.add_argument("--stream", action="store_true", help="流式读取（大数据集用）")
    p.add_argument("--shuffle_buffer", type=int, default=200_000)
    p.add_argument("--name", required=True, help="raw 或 hq：写进样本 id 前缀")
    p.add_argument("--out", required=True)
    p.add_argument("--n_train", type=int, default=8000)
    p.add_argument("--n_val", type=int, default=200)
    p.add_argument("--model", default="Qwen/Qwen3-4B-Base", help="只用来加载 tokenizer 做 token 计数")
    p.add_argument("--max_tokens", type=int, default=1024, help="超过这个长度的样本直接丢弃（而不是截断）")
    p.add_argument("--filter", action="store_true", help="开启质量过滤与去重（高质量数据）")
    p.add_argument("--min_reply_chars", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out).resolve()          # 输出目录：规范化成绝对路径
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    train_rows, val_rows, lengths = [], [], []
    stats, seen = Counter(), {"exact": set(), "prefix": set()}
    for ex in iter_examples(args.src, args.split, args.stream, args.seed, args.shuffle_buffer):
        if len(train_rows) >= args.n_train and len(val_rows) >= args.n_val:
            break
        stats["扫描"] += 1
        msgs = normalize(ex)
        if msgs is None:
            stats["丢弃-无法识别的格式"] += 1
            continue
        reason, n_tokens = basic_clean(msgs, tokenizer, args.max_tokens)
        if reason:
            stats[f"丢弃-{reason}"] += 1
            continue
        # 验证集先取：两套数据用同一个 seed、同一个来源，验证集就完全相同（只比训练数据的差别）
        idx = len(train_rows) + len(val_rows)
        row = {"id": f"{args.name}-{idx:06d}", "source": args.src, "messages": msgs}
        if len(val_rows) < args.n_val:
            val_rows.append(row)
            continue
        if args.filter:
            reason = quality_filter(msgs, seen, args)
            if reason:
                stats[f"丢弃-{reason}"] += 1
                continue
        train_rows.append(row)
        lengths.append(n_tokens)
        if len(train_rows) % 2000 == 0 and len(train_rows) < args.n_train:
            print(f"  已选入训练集 {len(train_rows)}/{args.n_train}，已扫描 {stats['扫描']} 条")

    dump = lambda rows: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    write_output(out_dir, "train.jsonl", dump(train_rows))
    write_output(out_dir, "val.jsonl", dump(val_rows))
    n_turns = sum(sum(m["role"] == "assistant" for m in r["messages"]) for r in train_rows) / max(1, len(train_rows))

    lines = [
        f"数据集: {args.name}    来源: {args.src}    质量过滤: {'开' if args.filter else '关'}    seed: {args.seed}",
        f"训练集 {len(train_rows)} 条 / 验证集 {len(val_rows)} 条；平均每条 {n_turns:.2f} 轮 assistant 回复",
        f"训练集 token 长度（模板渲染后）: 均值 {sum(lengths) / max(1, len(lengths)):.0f}  "
        f"p50 {percentile(lengths, 0.5):.0f}  p90 {percentile(lengths, 0.9):.0f}  p99 {percentile(lengths, 0.99):.0f}  "
        f"最大 {max(lengths) if lengths else 0}  （上限 {args.max_tokens}）",
        f"训练集总 token 数: {sum(lengths):,}",
        "", "扫描与丢弃统计:",
    ] + [f"  {k:<28} {v:>8}" for k, v in stats.items()]
    report = "\n".join(lines)
    write_output(out_dir, "report.txt", report + "\n")
    print(report)


if __name__ == "__main__":
    main()
```

本机试跑（2000 条训练 / 200 条验证，`--max_tokens 1024`）的 `report.txt`：

| | raw | hq |
| --- | --- | --- |
| 扫描 | 2202 条 | 2399 条 |
| 丢弃：没有非空的 assistant 回复 | 2 | 2 |
| 丢弃：回复短于 20 字 | — | 196 |
| 丢弃：回复命中黑名单 | — | 1 |
| token 长度（模板渲染后）均值 / p50 / p90 / p99 / 最大 | 86 / 71 / 153 / 256 / 454 | 90 / 77 / 156 / 265 / 454 |
| 训练集总 token 数 | 171,677 | 180,248 |

两套的验证集内容逐条相同（只有 `id` 的前缀 `raw-` / `hq-` 不同，已核对）。质量过滤去掉的主要是「一句话式的超短回答」，所以 hq 的平均长度略长。

### 6.7 自测题

1. `sft_loss_explicit` 里为什么用 `torch.where(valid, -token_logp, 0)`，而不是 `-token_logp * valid`？
2. `token_mean` 与 `seq_mean` 分别让哪类样本的权重更大？Trainer 梯度累积用的是哪一种的哪种变体？
3. `num_items_in_batch` 给定与不给定时，`sft_loss` 的返回值含义有什么不同？Trainer 在哪种情况下不会再除以累积步数？
4. Qwen3 官方模板怎样处理历史轮次里的思考内容？`add_generation_prompt=True, enable_thinking=False` 会在末尾追加什么？它与训练数据的哪一段对应？
5. 为什么 `SFTDataset` 对超过 `max_len` 的样本选择丢弃而不是截断？
6. 训练数据的正文里出现 `<|im_end|>` 字面量会发生什么？在哪一步被拦住？

### 6.8 当日产出

- `code/sft_loss.py`：`python test_sft_loss.py` 输出 `ALL PASSED`
- `code/chatml.py`：`python test_chatml.py` 输出 `ALL PASSED`
- `data/raw/` 与 `data/hq/`：各含 `train.jsonl`、`val.jsonl`、`report.txt`
- `notes/d6-notes.md`：自测题答案 + 一张「片段 → 是否训练」的表

---

<a id="day-7"></a>
## Day 7 · 实验 1：原始数据 SFT 基线

> 一句话目标：把本周写的东西接成一个完整的训练流程，在 Qwen3-4B-Base 上用原始数据跑出第一条训练曲线，并能读出它「正常在哪里、异常在哪里」。

### 7.1 课程清单

| # | 内容 | 怎么学 | 时长 | 完成标准 |
| --- | --- | --- | --- | --- |
| 7.1 | 训练动力学：loss 曲线为什么长这样 | 对照 7.2 读自己的 `log_history.json` | 15 min | 每个指标都能说出「正常形态」和「异常原因」 |
| 7.2 | `Trainer` 的梯度累积约定与自定义 `compute_loss` 的配合 | 读 `train_sft.py` 的 `SFTTrainer.compute_loss`，回看 Day 5 工作表 B4–B6 | 15 min | 说清 Trainer 什么时候不再除以累积步数 |
| 7.3 | **实验 1：原始数据 SFT 基线** | 按 7.4 的顺序：冒烟 → 等价性检查 → 正式实验 → 画图 | 90 min | `outputs/exp1_raw/` 下有完整产物 |
| 7.4 | 实验记录与技术复盘 | 填[附录 C](#record) | 30 min | 复盘的 6 个问题都有答案 |

### 7.2 知识点精讲：怎样读 SFT 的训练曲线

| 指标 | 含义 | 正常形态 | 异常与常见原因 |
| --- | --- | --- | --- |
| `nll`（= `loss`） | 训练 batch 上按 token 加权的平均负对数似然 | 开头快速下降，随后缓慢下降并趋于平缓 | 孤立尖峰：难样本或学习率偏大（`grad_norm` 通常同步出现尖峰）；一直不降：学习率过小或数据有问题 |
| `grad_norm` | 裁剪**之前**的全局梯度范数 | 初期较大，随后回落并趋于稳定 | 持续上升或长期远大于 1.0：学习率过大，每一步都在被裁剪 |
| `token_acc` | teacher forcing 下预测对的 token 比例 | 上升 | 注意它是「看着标准答案」时的准确率，远高于自由生成的质量 |
| `entropy` | 模型在训练位置上的预测熵 | 缓慢变化 | 训练集熵一路降到接近 0 而验证集 `nll` 回升：开始背答案 |
| `eval_nll` / `eval_ppl` | 整份验证集上的平均 NLL 及其指数 | 下降后走平 | 回升：过拟合；与训练集差距很大：泛化间隙 |
| `learning_rate` | 本步实际使用的学习率 | warmup 升到峰值后按余弦下降 | 第 1 步恒为 0，见下 |

三个读曲线时必须知道的细节：

1. **第 1 步的学习率是 0，这一步不更新参数。** transformers 的 warmup 公式是 $\lambda(k)=k/W$（$k$ 从 0 起，$W$ 是 warmup 步数），所以第一个优化器步骤的学习率是 0。本机用 3 步的小实验实测：第 1 步之后 `lora_B` 的范数仍是 0，第 2 步之后才变成 0.36。日志里的 `learning_rate` 记录的是本步实际使用的值。跑短实验时要知道：有效更新步数 = 总步数 − 1。
2. **`eval_loss` 与 `eval_nll` 是两个口径。** Trainer 自带的 `eval_loss` 是「各 batch 损失按样本数加权的平均」，会受 batch 划分影响（Day 5）；`SFTTrainer.log` 额外记录的 `eval_nll` 是整个验证集的 NLL 总和除以 token 总数，不随 batch size 变化。**报结果用 `eval_nll`。**
3. **训练开始前有一次评估。** `train_sft.py` 在训练前后各评估一次验证集，结果写进 `run_summary.json` 的 `eval_before` / `eval_after`；训练前那个点也会补进 `log_history.json`（step 0），画图时能看到起点。

### 7.3 代码：`code/train_sft.py`

训练循环交给 HF `Trainer`，其余全部是本周自己写的东西：

| 部件 | 来源 | 做什么 |
| --- | --- | --- |
| `SFTDataset` | Day 6 的 `render_qwen3_checked` | 初始化时一次性 tokenize，每条都与官方模板逐 token 对过账；超过 `max_len` 的丢弃 |
| `make_collator` | — | 右 padding：`attention_mask` 填 0、`labels` 填 −100 |
| `SFTTrainer.compute_loss` | Day 6 的 `sft_loss_with_stats` | 不把 `labels` 传给模型，损失完全由手写版计算；分母用 Trainer 传入的 `num_items_in_batch` |
| `SFTTrainer.log` | — | 多记录 `nll / ppl / token_acc / entropy / loss_tokens`，都是先求和再相除的精确加权值 |
| `load_model` | peft / bitsandbytes | `lora`（bf16 基座）、`qlora`（NF4 4bit 基座）、`full` |
| `merge_and_save` | peft | 重新加载 bf16 基座，合并 LoRA，把 `<\|im_end\|>` 加进 `generation_config.eos_token_id` |

`compute_loss` 里最要紧的一行注释：

```python
loss, stats = sft_loss_with_stats(outputs.logits, inputs["labels"], num_items_in_batch=num_items_in_batch)
```

`num_items_in_batch` 是 Trainer 数出来的「整个梯度累积窗口内有效 token 总数」，给了它，损失就是 `sum / 窗口内 token 总数`——已经按累积窗口归一化，Trainer 不会再除以累积步数（Day 5 的 `loss_is_scaled_for_ga` 推断）。评估时 Trainer 传入的是单个 batch 的 token 数，损失就是这个 batch 的 token 平均。

**文件：`code/train_sft.py`**

```python
"""
第 7 天 · 实验 1：原始数据 SFT 基线。
训练循环交给 HF Trainer；损失、数据集、collator、指标全部是第 6 天自己写的（sft_loss.py / chatml.py）。

三种模式（按显存选）：
  --mode lora    bf16 基座 + LoRA。Qwen3-1.7B 约 5GB；Qwen3-4B 需要 24GB 级别的卡
  --mode qlora   4bit(NF4) 基座 + LoRA。Qwen3-4B 在 8GB 显存上可跑（max_len 1024、bs 1）
  --mode full    全参微调。4B 的 AdamW 状态单卡放不下，要配 DeepSpeed ZeRO-3 多卡（本机未验证）

8GB 显卡跑 Qwen3-4B：
  python train_sft.py --model Qwen/Qwen3-4B-Base --mode qlora --data data/raw --out outputs/exp1_raw \\
      --max_len 1024 --bs 1 --grad_accum 16 --epochs 3 --lr 2e-4 --lora_r 16
冒烟测试（先确认链路通，再开正式实验）：
  python train_sft.py --model Qwen/Qwen3-0.6B --mode lora --data data/raw --out outputs/smoke \\
      --max_len 256 --bs 4 --grad_accum 2 --max_steps 20 --limit_train 200 --limit_val 50 --demo
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")   # Windows 控制台默认 GBK：无法编码的字符替换成 ?，避免 print 报错中断

from chatml import render_qwen3_checked
from sft_loss import IGNORE_INDEX, sft_loss_with_stats
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

DATA_FILES = {"train": "train.jsonl", "val": "val.jsonl"}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]   # Qwen3 的全部线性层


def read_jsonl(data_dir, split):
    """读取 prepare_data.py 的输出。只允许读 data_dir 下的两个固定文件名。"""
    base = Path(data_dir).resolve()
    path = (base / DATA_FILES[split]).resolve()
    path.relative_to(base)                     # 越界时这里抛 ValueError
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class SFTDataset(torch.utils.data.Dataset):
    """每条样本：messages -> (input_ids, labels)。初始化时一次性 tokenize 完，训练时没有 tokenize 开销。
    每条样本都与官方模板逐 token 对过账（render_qwen3_checked），超过 max_len 的直接丢弃而不是截断 ——
    截断会切掉结尾的 <|im_end|>，等于在教模型「不用停下来」。"""

    def __init__(self, rows, tokenizer, max_len, train_think_block=True, limit=None):
        self.examples, self.dropped = [], Counter()
        for row in rows[:limit]:
            try:
                ids, labels = render_qwen3_checked(tokenizer, row["messages"], train_think_block)
            except ValueError:
                self.dropped["无法渲染"] += 1
                continue
            if len(ids) > max_len:
                self.dropped[f"超过 max_len={max_len}"] += 1
                continue
            self.examples.append((ids, labels))
        if self.examples:
            lengths = sorted(len(ids) for ids, _ in self.examples)
            print(f"  样本 {len(self.examples)} 条；token 长度 p50={lengths[len(lengths) // 2]} "
                  f"p90={lengths[int(len(lengths) * 0.9)]} max={lengths[-1]}；丢弃 {dict(self.dropped) or '无'}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        ids, labels = self.examples[i]
        return {"input_ids": list(ids), "labels": list(labels)}


def make_collator(pad_id):
    """把一个 batch 的变长样本右 padding 到等长。padding 位置：attention_mask=0、labels=-100。"""

    def collate(batch):
        maxlen = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            ids, lab, pad = x["input_ids"], x["labels"], maxlen - len(x["input_ids"])
            input_ids.append(ids + [pad_id] * pad)
            attention_mask.append([1] * len(ids) + [0] * pad)
            labels.append(lab + [IGNORE_INDEX] * pad)
        return {"input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long)}

    return collate


class SFTTrainer(Trainer):
    """把 Trainer 的损失计算换成手写版，并额外记录 token 级指标（都按 token 数加权）。
    labels 不传给 model.forward —— 损失完全由 sft_loss_with_stats 计算。"""
    KEYS = ("nll_sum", "n_tokens", "n_correct", "entropy_sum")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._acc = {"train": defaultdict(float), "eval": defaultdict(float)}

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False)
        # num_items_in_batch 是 Trainer 传入的「整个梯度累积窗口内所有有效 token 数」（多卡时已跨卡求和）。
        # 有它就用 sum / num_items：每个 token 在整个窗口里等权，且 loss 已按累积窗口归一化。
        loss, stats = sft_loss_with_stats(outputs.logits, inputs["labels"], num_items_in_batch=num_items_in_batch)
        if self.args.average_tokens_across_devices and num_items_in_batch is not None and self.args.world_size > 1:
            # 多卡：DDP 会对各卡梯度取平均（相当于除以进程数），而分母是所有卡的 token 总数，
            # 所以把 loss 乘回进程数。与 Trainer 内置实现保持一致，否则多卡时等效学习率会被缩小。
            loss = loss * (self.accelerator.num_processes // self.get_tp_size())
        # 统计量：先把各卡的求和量聚合，再累加。log 时用 sum / sum 得到按 token 加权的精确平均。
        # 先扩成 (1, 4)：gather_for_metrics 在 W 个进程上返回 (W, 4)，单进程返回 (1, 4)，之后统一按第 0 维求和。
        mode = "train" if self.model.training else "eval"
        buf = torch.stack([stats[k] for k in self.KEYS]).unsqueeze(0).to(outputs.logits.device)
        buf = self.accelerator.gather_for_metrics(buf).sum(dim=0)
        for k, v in zip(self.KEYS, buf):
            self._acc[mode][k] += v.item()
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        mode = "train" if self.model.training else "eval"
        a = self._acc[mode]
        if a["n_tokens"] > 0:
            nll = a["nll_sum"] / a["n_tokens"]         # 按 token 加权的平均 NLL
            prefix = "eval_" if mode == "eval" else ""
            logs.update({
                prefix + "nll": nll,                   # Trainer 自己记录的 loss 是「各步均值再平均」，这里的是严格加权值
                prefix + "ppl": math.exp(min(nll, 20)),
                prefix + "token_acc": a["n_correct"] / a["n_tokens"],   # teacher forcing 下 top-1 预测正确的 token 比例
                prefix + "entropy": a["entropy_sum"] / a["n_tokens"],   # 模型在训练位置上的预测熵
                prefix + "loss_tokens": int(a["n_tokens"]),             # 本日志区间参与 loss 的 token 数
            })
        self._acc[mode] = defaultdict(float)
        super().log(logs, start_time) if start_time is not None else super().log(logs)


def load_model(args):
    """按模式加载模型。返回 model（lora / qlora 模式下是 PeftModel）。"""
    from peft import LoraConfig, get_peft_model
    extra = {"attn_implementation": args.attn} if args.attn else {}
    # transformers 5.x 默认启用「Hub kernels」：加载时联网下载 kernels-community/* 的优化算子。
    # 这里默认关掉，走纯 PyTorch 路径：离线可用、结果可复现（全局开关是环境变量 USE_HUB_KERNELS）。
    extra["use_kernels"] = args.use_kernels
    if args.mode == "qlora":
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map={"": 0}, **extra)
        # 把 norm 层转成 fp32、让输入可以带梯度。激活检查点交给 Trainer 的 activation_checkpointing 统一开
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, **extra)
    if args.mode in ("lora", "qlora"):
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
            task_type="CAUSAL_LM", target_modules=LORA_TARGETS))
    return model


def merge_and_save(args, adapter_dir, save_dir):
    """把 LoRA 合并回 bf16 基座并保存成完整模型。QLoRA 的 4bit 基座不能直接合并，所以统一重新加载 bf16 基座。"""
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cpu", use_kernels=False)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    # 对话的结束符是模板里的 <|im_end|>（SFT 数据训练的就是它）。注意 Base 模型的 tokenizer.eos_token 是
    # <|endoftext|>、generation_config 也只认 <|endoftext|>，不补上 <|im_end|> 的话推理时模型会停不下来。
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    old = merged.generation_config.eos_token_id
    old_list = [old] if isinstance(old, int) else list(old or [])
    merged.generation_config.eos_token_id = list(dict.fromkeys([im_end] + old_list))
    merged.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    print(f"已保存合并后的完整模型: {save_dir}")


@torch.no_grad()
def demo_generate(model, tokenizer, prompts, max_new_tokens=64):
    """训练后随手生成两条，确认模型学会了「以 <|im_end|> 结束」和基本的对话格式。"""
    was_training = model.training
    model.eval()
    for q in prompts:
        # enable_thinking=False：与训练数据一致（训练时最后一轮回复带空思考块，这里由模板直接补上）
        chat = tokenizer.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                             enable_thinking=False, return_dict=True, return_tensors="pt")
        chat = {k: v.to(next(model.parameters()).device) for k, v in chat.items()}
        out = model.generate(**chat, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        text = tokenizer.decode(out[0][chat["input_ids"].shape[1]:], skip_special_tokens=False)
        print(f"  Q: {q}\n  A: {text!r}")
    model.train(was_training)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    p.add_argument("--data", required=True, help="prepare_data.py 的输出目录（含 train.jsonl / val.jsonl）")
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["lora", "qlora", "full"], default="lora")
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--bs", type=int, default=1, help="每卡 micro-batch 大小（样本数）")
    p.add_argument("--eval_bs", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=16, help="梯度累积步数。有效 batch = bs × grad_accum × 卡数")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max_steps", type=int, default=-1, help=">0 时只跑这么多步（冒烟测试用）")
    p.add_argument("--lr", type=float, default=None, help="默认：lora / qlora 为 2e-4，full 为 1e-5")
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--optim", default="adamw_torch_fused")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--attn", default=None, help="sdpa / flash_attention_2 / eager；默认 auto")
    p.add_argument("--use_kernels", action="store_true", help="启用 transformers 5.x 的 Hub kernels（需联网下载算子）")
    p.add_argument("--no_think_loss", action="store_true", help="不训练 Qwen3 模板自动补的空思考块")
    p.add_argument("--log_steps", type=int, default=5)
    p.add_argument("--eval_steps", type=int, default=50)
    p.add_argument("--limit_train", type=int, default=None, help="只取前 N 条（冒烟测试用）")
    p.add_argument("--limit_val", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_merge", action="store_true", help="不把 LoRA 合并成完整模型")
    p.add_argument("--demo", action="store_true", help="训练后生成两条看看")
    p.add_argument("--deepspeed", default=None, help="DeepSpeed 配置文件路径（full 模式多卡时用）")
    args = p.parse_args()
    if args.lr is None:
        args.lr = 1e-5 if args.mode == "full" else 2e-4

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # 先设随机种子再加载模型：LoRA 的 A 矩阵是随机初始化的，种子晚于它设置的话每次运行的起点都不同
    from transformers import set_seed
    set_seed(args.seed)
    print(f"模型 {args.model}  模式 {args.mode}  数据 {args.data}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"[train]"); train_ds = SFTDataset(read_jsonl(args.data, "train"), tokenizer, args.max_len,
                                            not args.no_think_loss, limit=args.limit_train)
    print(f"[val]");   val_ds = SFTDataset(read_jsonl(args.data, "val"), tokenizer, args.max_len, limit=args.limit_val)
    model = load_model(args)
    n_trainable = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
    n_total = sum(p_.numel() for p_ in model.parameters())
    print(f"可训练参数 {n_trainable:,} / {n_total:,} = {n_trainable / n_total:.2%}")

    steps_per_epoch = math.ceil(len(train_ds) / args.grad_accum)        # 单卡；多卡再除以卡数
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    targs = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.eval_bs,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(total_steps * args.warmup_ratio)),      # 自己换算成整数步：4.x / 5.x 都适用
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,                                                # 梯度裁剪（Day 3）
        bf16=True,
        optim=args.optim,
        eval_strategy="steps" if len(val_ds) else "no",
        eval_steps=args.eval_steps,
        prediction_loss_only=True,             # 只算 loss，不收集 logits（词表 15 万，收集会撑爆显存）
        logging_steps=args.log_steps,
        logging_first_step=True,
        save_strategy="no",                    # 第 1 周只在结束时保存；需要中间 checkpoint 时改成 "steps"
        activation_checkpointing=True,         # 用重计算换显存
        activation_checkpointing_kwargs={"use_reentrant": False},   # LoRA 必须用非重入式，否则报「没有梯度」
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to="none",                      # 指标全部写进 log_history.json；需要 tensorboard 改成 "tensorboard"
        seed=args.seed,
        deepspeed=args.deepspeed,
    )
    trainer = SFTTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                         data_collator=make_collator(tokenizer.pad_token_id), processing_class=tokenizer)

    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t0 = time.time()
    before = trainer.evaluate() if len(val_ds) else {}
    trainer.train()
    if before:
        # trainer.train() 会重置内部状态，训练前那次 evaluate 的记录不会留在 log_history 里。
        # 手动补一行 step=0 的评估结果：画验证集曲线时才有「训练前」的起点。
        trainer.state.log_history.insert(0, {"step": 0, "epoch": 0.0, **{k: v for k, v in before.items() if k.startswith("eval_")}})
    train_seconds = time.time() - t0
    after = trainer.evaluate() if len(val_ds) else {}

    # 保存：(1) adapter 或完整模型  (2) 日志  (3) 这次实验的完整配置（写实验记录用）
    trainer.save_model(str(out_dir / "checkpoint"))
    (out_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.mode != "full" and not args.no_merge:
        merge_and_save(args, out_dir / "checkpoint", out_dir / "merged")
    if args.demo:
        demo_generate(model, tokenizer, ["用一句话解释什么是资产负债率。", "Give three tips for staying healthy."])

    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    summary = {
        "model": args.model, "mode": args.mode, "data": args.data,
        "n_train": len(train_ds), "n_val": len(val_ds), "max_len": args.max_len,
        "effective_batch": args.bs * args.grad_accum, "lr": args.lr, "epochs": args.epochs,
        "total_steps": trainer.state.global_step, "trainable_params": n_trainable,
        "train_seconds": round(train_seconds, 1), "peak_gpu_gb": round(peak, 2),
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "python": platform.python_version(),
        "eval_before": {k: v for k, v in before.items() if k.startswith("eval_")},
        "eval_after": {k: v for k, v in after.items() if k.startswith("eval_")},
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
```

### 7.4 实验流程

所有命令都在本周目录下执行，脚本在 `code/` 下。笔记本请插电并关掉自动休眠。

**第 0 步：冒烟测试（约 1 分钟）。** 先用 0.6B 模型确认整条链路是通的，再换 4B。

```bash
python train_sft.py --model Qwen/Qwen3-0.6B --mode lora --data data/raw --out outputs/smoke \
    --max_len 256 --bs 4 --grad_accum 2 --max_steps 20 --limit_train 200 --limit_val 50 \
    --log_steps 1 --eval_steps 10 --no_merge --demo
```

本机输出：可训练参数 10,092,544 / 606,142,464（1.67%），峰值显存 4.39 GB；验证集 `nll` 从 2.162 降到约 1.51，`ppl` 从 8.69 降到约 4.52，`token_acc` 从 0.561 升到约 0.62；`--demo` 生成的回答以 `<|im_end|>` 结尾。

> 本文件引用的数字都是某一次运行的实测值。同样的命令再跑一遍，损失一般会有 $10^{-3}$ 量级的差别（bf16 在 GPU 上不是逐位可复现的），下面的数字同理。

**第 1 步：梯度累积等价性检查（约 3 分钟）。** 有效 batch 相同的两种切法应当给出几乎相同的训练过程。`--lora_dropout 0` 是为了去掉 dropout 的随机性；随机种子在加载模型之前设置，所以两次运行的 LoRA 初始化相同。

```bash
python train_sft.py --model Qwen/Qwen3-0.6B --mode lora --data data/raw --out outputs/ga_a \
    --max_len 256 --bs 4 --grad_accum 2 --max_steps 6 --limit_train 200 --limit_val 50 --log_steps 1 \
    --lora_dropout 0 --no_merge
python train_sft.py --model Qwen/Qwen3-0.6B --mode lora --data data/raw --out outputs/ga_b \
    --max_len 256 --bs 8 --grad_accum 1 --max_steps 6 --limit_train 200 --limit_val 50 --log_steps 1 \
    --lora_dropout 0 --no_merge
python check_ga.py outputs/ga_a outputs/ga_b
```

本机输出：六步的 loss（A / B）依次为 2.1373 / 2.1358、2.2513 / 2.2536、1.8009 / 1.8032、1.3856 / 1.3822、1.6110 / 1.6143、1.7638 / 1.7587；训练结束后 `lora_A` 的相对差 5.6e-04、`lora_B` 4.7e-02（`lora_B` 从 0 起步、6 步后数值仍然很小，相对差被放大；逐元素最大绝对差只有 8.8e-04）。差异来自 bf16 的舍入——bf16 只有 8 位尾数，相对精度约 0.4%——两种切法的求和顺序不同，结果就在这个精度内浮动。如果你跑出来的 loss 差到 $10^{-1}$ 量级，说明损失没有按 `num_items_in_batch` 归一化。

顺带能看到两种切法的工程差别：同样的有效 batch，`bs 8` 的峰值显存是 5.94 GB，`bs 4 × 累积 2` 是 4.19 GB（本机）。

**文件：`code/check_ga.py`**

```python
"""
自定义 Trainer 的梯度累积等价性检查：
  运行 A：bs=4 × grad_accum=2     运行 B：bs=8 × grad_accum=1     （同一批数据、同一个 seed、同样的步数）
两者的有效 batch 相同，每一步优化器更新看到的样本完全一样。如果 compute_loss 与 Trainer 的梯度累积约定
（num_items_in_batch）配合正确，两条 run 的 loss / grad_norm 应当几乎一致，LoRA 权重也只差数值噪声。
用法：python check_ga.py <run_A 输出目录> <run_B 输出目录>
"""
import json
import sys
from pathlib import Path

from safetensors.torch import load_file


def step_logs(run_dir):
    log = json.loads((Path(run_dir) / "log_history.json").read_text(encoding="utf-8"))
    return [(r["loss"], r["grad_norm"], r["nll"]) for r in log if "loss" in r and "eval_" not in "".join(r)]


def main():
    a_dir, b_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    la, lb = step_logs(a_dir), step_logs(b_dir)
    print("step | A: loss  grad_norm  nll      | B: loss  grad_norm  nll")
    for i, (x, y) in enumerate(zip(la, lb), 1):
        print(f"{i:>4} | {x[0]:.4f}  {x[1]:.4f}    {x[2]:.4f}  | {y[0]:.4f}  {y[1]:.4f}    {y[2]:.4f}")
    a = load_file(a_dir / "checkpoint" / "adapter_model.safetensors")
    b = load_file(b_dir / "checkpoint" / "adapter_model.safetensors")
    for part in ("lora_A", "lora_B"):
        keys = [k for k in a if part in k]
        diff = sum((a[k].float() - b[k].float()).abs().sum().item() for k in keys)
        scale = sum(a[k].float().abs().sum().item() for k in keys)
        worst = max((a[k].float() - b[k].float()).abs().max().item() for k in keys)
        print(f"{part}: {len(keys)} 个张量   sum|A-B| / sum|A| = {diff / scale:.2e}   max|A-B| = {worst:.2e}")


if __name__ == "__main__":
    main()
```

**第 2 步：正式实验。** 8 GB 显卡上跑 Qwen3-4B 只能用 QLoRA：

```bash
python train_sft.py --model Qwen/Qwen3-4B-Base --mode qlora --data data/raw --out outputs/exp1_raw \
    --max_len 1024 --bs 1 --grad_accum 16 --epochs 3 --lr 2e-4 --lora_r 16 --lora_alpha 32 \
    --log_steps 5 --eval_steps 50 --no_merge --demo
```

| 项 | 取值 | 依据 |
| --- | --- | --- |
| 模型 / 方式 | Qwen3-4B-Base / QLoRA | 总计划固定模型；显存预算见 [0.5](#prep) |
| 有效 batch | 1 × 16 = 16 条样本 | 单条平均不到 100 token，16 条约 1500 token |
| 学习率 / 调度 | 2e-4，cosine，warmup 3% | Day 3 的 LoRA 常用范围 |
| LoRA | r = 16，α = 32，dropout 0.05，挂在全部 7 个线性层 | 常见起点 |
| 裁剪 / 轮数 | 1.0 / 3 | Day 3 的表 |
| `--no_merge` | 不合并 LoRA | 4B 的合并要重新加载 bf16 基座（约 8 GB 内存），本机没有跑过；只看曲线不需要它 |

本机实测（120 条训练样本、6 步，跑了两次）：峰值显存 6.09 GB，每步约 12 秒。按这个速度，8000 条 × 3 epoch = 1500 步要 5 小时多，超出一天的 4 小时预算。建议分两档：

- **必做**（约 1 小时）：加 `--limit_train 2000 --epochs 2`，共 250 步。
- **进阶**（过夜）：完整配置。跑之前先用 `nvidia-smi` 确认没有别的程序占用显存。

alpaca 的样本很短；换成平均几百 token 的数据（如中文多轮数据）时每步会明显变慢。

日志里会打印 `可训练参数 33,030,144 / 2,238,840,320 = 1.48%`。可训练的 LoRA 参数确实是 33,030,144 个（约为模型真实参数量的 0.8%），但分母不能当真：QLoRA 模式下基座权重以 4bit 打包存储，`numel()` 数出来的是打包后的大小，所以这个比例没有意义。LoRA 模式下的分母是正常的。

**第 3 步：画图。**

```bash
python plot_curves.py outputs/exp1_raw/log_history.json
```

六个面板：训练 NLL（滑动平均）、验证集 NLL、验证集 PPL、token 准确率（实线训练 / 虚线验证）、预测熵、学习率。第 2 周跑完高质量数据后可以叠在一起比较：`python plot_curves.py outputs/exp1_raw/log_history.json outputs/exp2_hq/log_history.json --labels raw hq --out outputs/compare.png`。

**文件：`code/plot_curves.py`**

```python
"""
画出 train_sft.py 产出的训练曲线：损失 / 困惑度 / token 准确率 / 熵 / 学习率。
用法：python plot_curves.py outputs/exp1_raw/log_history.json
     python plot_curves.py a/log_history.json b/log_history.json --labels raw hq --out compare.png
（图上的文字一律用英文：matplotlib 默认字体没有中文字形，中文会显示成方框。--labels 也请传英文。）
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                          # 不弹窗，直接存图
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")   # Windows 控制台默认 GBK：无法编码的字符替换成 ?，避免 print 报错中断


def load(path):
    p = Path(path).resolve()
    return json.loads(p.read_text(encoding="utf-8")), p.parent.name


def series(log, key, tag):
    """从 log_history 里取出某个指标随 step 变化的序列。
    tag 是指标名的前缀：'' 取训练日志里的指标（如 'nll'），'eval_' 取评估日志里的（如 'eval_nll'）。"""
    name = tag + key
    xs = [row["step"] for row in log if name in row]
    ys = [row[name] for row in log if name in row]
    return xs, ys


# 六个面板：(标题, 画法, 指标所在日志的前缀, 指标名)
#   smooth  训练日志，按日志点做滑动平均（只用于看趋势）
#   raw     不做任何平滑，原样画出
#   both    训练（实线）与评估（虚线）画在一起
PANELS = [
    ("train NLL (token-weighted, moving avg)", "smooth", "", "nll"),
    ("val NLL", "raw", "eval_", "nll"),
    ("val PPL", "raw", "eval_", "ppl"),
    ("token accuracy (solid: train, dashed: eval)", "both", "", "token_acc"),
    ("prediction entropy (solid: train, dashed: eval)", "both", "", "entropy"),
    ("learning rate", "raw", "", "learning_rate"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", help="一个或多个 log_history.json")
    ap.add_argument("--labels", nargs="*", default=None, help="图例文字，顺序与 logs 对应（用英文）")
    ap.add_argument("--out", default=None, help="输出图片路径；默认是第一个 log 所在目录下的 curves.png")
    ap.add_argument("--smooth", type=int, default=5, help="训练曲线的滑动平均窗口（按日志点数）")
    a = ap.parse_args()
    labels = a.labels or [load(p)[1] for p in a.logs]
    runs = [(load(p)[0], lab) for p, lab in zip(a.logs, labels)]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, (title, kind, tag, key) in zip(axes.flat, PANELS):
        for log, lab in runs:
            if kind == "both":
                ax.plot(*series(log, key, ""), label=f"{lab} train", alpha=0.8)
                ax.plot(*series(log, key, "eval_"), "--", label=f"{lab} eval", alpha=0.8)
            elif kind == "smooth":
                ax.plot(*smoothed(*series(log, key, tag), a.smooth), label=lab, alpha=0.9)
            else:
                ax.plot(*series(log, key, tag), label=lab, alpha=0.9)
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path(a.out).resolve() if a.out else Path(a.logs[0]).resolve().parent / "curves.png"
    fig.savefig(out, dpi=130)
    print(f"saved: {out}")


def smoothed(xs, ys, window):
    """滑动平均：每个点取「它和它前面最多 window-1 个点」的均值，曲线从第一个点开始、不丢点。
    只用于看趋势，原始点仍在 log_history.json 里。"""
    if window <= 1 or len(ys) <= 1:
        return xs, ys
    out = [sum(ys[max(0, i - window + 1):i + 1]) / (i - max(0, i - window + 1) + 1) for i in range(len(ys))]
    return xs, out


if __name__ == "__main__":
    main()
```

**第 4 步：填实验记录、复盘。** 按[附录 C](#record) 的模板写 `outputs/exp1_raw/RECORD.md`，然后回答 7.7 的复盘问题。

### 7.5 本机没有验证的路径

下面这些在 `train_sft.py` 里有入口，但本机只有单卡、没装 flash-attn 和 deepspeed，**没有实跑过**，用到时先做冒烟测试：

| 路径 | 入口 | 说明 |
| --- | --- | --- |
| 多卡 DDP | 直接用 `torchrun --nproc_per_node=N train_sft.py …` 启动 | `compute_loss` 里的跨卡缩放与统计量聚合按 transformers 的约定写了，未实测 |
| DeepSpeed ZeRO-3 全参微调 | `--mode full --deepspeed <配置文件>` | 4B 全参需要多卡；配置文件的写法见 transformers 的 DeepSpeed 文档 |
| FlashAttention | `--attn flash_attention_2` | 需要 `pip install flash-attn`（本机未装） |
| packing | 无 | 需要 FlashAttention，本周用 `bs=1` 规避 padding |
| 4B 的 LoRA 合并 | 去掉 `--no_merge` | 0.6B 上验证过合并流程，4B 上没有跑 |

### 7.6 自测题

1. 训练 loss 出现孤立尖峰，同时 `grad_norm` 也出现尖峰，最可能的原因是什么？梯度裁剪起了什么作用？
2. 训练集 `nll` 持续下降而验证集 `eval_nll` 开始回升，说明什么？该怎么办？
3. 日志里第 1 步的 `learning_rate` 是 0，这是 bug 吗？
4. 为什么 `eval_loss` 和 `eval_nll` 不完全相等？报结果时用哪个？
5. `bs=1, grad_accum=16` 与 `bs=16` 相比，各有什么优缺点？

### 7.7 当日产出与技术复盘

- `outputs/exp1_raw/`：`log_history.json`、`run_summary.json`、`curves.png`、`RECORD.md`
- 技术复盘（30 分钟，写进 `RECORD.md` 末尾）：
  1. 这周写的代码里，哪一处最容易被 silently 做错而不报错？我靠什么测试发现了它？
  2. 我的训练曲线里，哪一段是「学格式」，哪一段是「学内容」？有什么证据？
  3. 如果验证集指标没有变好，我排查的顺序是什么？（提示：数据 → 模板 → mask → 损失 → 学习率）
  4. 手写的 SFT Loss 与框架内置的相比，我多理解了什么？还剩哪些没懂？
  5. Qwen3-4B 在 8 GB 上只能用 QLoRA，这个限制会怎样影响第 2 周「全参 vs LoRA」的对比计划？
  6. 下周开始前要补的一个知识点是什么？

---

<a id="answers"></a>
## 附录 A · 自测题参考答案

先自己答，再对照。答案里的数字都可以用对应那天的脚本复现。

### Day 1

1. $P(y_1,\dots,y_T\mid x)=\prod_{t=1}^{T}P(y_t\mid x,y_{<t})$，由条件概率的定义反复展开得到。语言模型一次前向就给出每个位置上「下一个 token」的条件分布，所以序列概率可以在 log 空间里逐 token 相加。
2. $-\mathrm{KL}(P\Vert Q)=\sum_x p(x)\log\frac{q(x)}{p(x)}\le\log\sum_{x:p(x)>0}q(x)\le\log 1=0$（第一步用了 Jensen 不等式，$\log$ 是凹函数）。等号成立当且仅当在 $P$ 的支撑集上 $P=Q$。
3. 来自当前策略 $\pi_\theta$。因为 $D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{ref})=\mathbb E_{y\sim\pi_\theta}[\log\pi_\theta(y)-\log\pi_{ref}(y)]$，期望本身是在 $\pi_\theta$ 下取的；训练时的回答恰好是 $\pi_\theta$ 生成的，直接拿来估计即可。若样本来自别的分布，就需要重要性加权（Day 3）。
4. 不能。200 题上 80% 对 81%，差 2 道题。80% 的 Wilson 95% 区间约 ±5.5 个百分点；`day3_stats.py` 的配对检验也表明，净差 0 题时区间是 [−3.5%, +3.5%]，要到净差 6 题（3 个百分点）才显著。
5. $k_1$：无偏，单次估计可正可负，$P$、$Q$ 接近时方差大。$k_3$：每一项恒非负、无偏，$P$、$Q$ 接近时方差小得多。当 $Q$ 在 $P$ 的低概率区给了很大概率时，比值 $r=Q/P$ 的右尾很重，$k_3$ 的方差反而超过 $k_1$（`day1_prob_kl.py` 第二组：0.44 对 1.55）。

### Day 2

1. 见 2.2。每一步用到的假设或性质：① 样本独立同分布；② $\log$ 单调，不改变最优解的位置；③ 链式法则 + teacher forcing；④ 经验分布的定义；⑤ 交叉熵 = 熵 + KL，且熵与 $\theta$ 无关。
2. $\hat p$ 是数据集定义的经验分布，里面没有 $\theta$。它的作用是说明「最小化交叉熵」和「最小化 KL」给出同一个最优 $\theta$，从而 SFT 的极限就是把训练集的条件分布背下来。
3. $\exp(2.3)=10.0$ 降到 $\exp(1.2)=3.3$。
4. 同一 batch 里样本长度差别很大，而且长短样本的「每个 token 平均损失」差别也很大的时候。比如长样本是容易预测的模板文字，短样本是很难的内容。
5. `log(softmax(x))` 要先算 $\exp$ 再取 $\log$：大的 logits 会溢出成 inf，极小的概率会下溢成 0，$\log 0=-\infty$。`log_softmax` 直接算 $x-\mathrm{logsumexp}(x)$，内部先减去最大值，数值稳定。
6. 对 logits 的梯度是 $(p-\mathrm{onehot}(y))/N$，$p=\mathrm{softmax}(\text{logits})$，$N$ 是参与平均的有效 token 数。被忽略位置（label = −100）的梯度恒为 0。

### Day 3

1. 见 3.2 的更新式。区别只有一处：权重衰减不再加进梯度、不经过 $1/\sqrt{\hat v}$ 的缩放，而是每步直接把参数乘以 $(1-\eta\lambda)$。
2. Adam 的每个坐标步长都约为 $\eta$，与梯度大小无关。训练一开始所有参数同时走出 lr 大小的步子，容易破坏预训练权重，所以先让学习率从 0 线性升上去。
3. 数学上等价：两者都是同一批样本的损失之和除以同一个分母（Day 7 的 `check_ga.py` 实测两条曲线只差 bf16 噪声）。工程上不等价：大 batch 一次前向处理更多样本、GPU 利用率高，但激活值占显存多、padding 浪费多。
4. 全局范数裁剪只整体缩放梯度，不改变方向。`clip_grad_value_` 是逐元素截断，可能改变方向。
5. 需要每一道题上两个模型各自的对错（配对数据）：先数「A 对 B 错」和「A 错 B 对」各有多少题，再做配对 bootstrap 或 McNemar 检验。只有总数 160 对 166 判断不了。
6. 权重是 $p(x)/q(x)$。当 $p$ 在 $q$ 几乎采不到的地方仍有质量时，权重会偶尔非常大，估计量的方差爆炸。

### Day 4

1. 状态 = (prompt, 已生成的 token 前缀)；动作 = 下一个 token；轨迹 = 一个完整回答；奖励 = 回答结束后由评分函数给出的分数（答对与否、是否通过测试用例等），中间 token 的奖励为 0。
2. $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$。$\mathbb E_{a\sim\pi}[A^\pi(s,a)]=\sum_a\pi(a\mid s)Q^\pi(s,a)-V^\pi(s)=V^\pi(s)-V^\pi(s)=0$。意义：$V$ 是一个不引入偏差的基线，策略梯度里用 $A$ 代替回报不改变梯度的期望，只降低方差。
3. 方向是 $D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{ref})$，样本来自当前策略 $\pi_\theta$。$\beta$ 调大：策略更贴近参考模型，更保守，奖励涨得慢；调小：更激进，容易出现奖励过优化或模式坍缩。
4. 放进奖励（InstructGPT / PPO）：KL 惩罚逐 token 加到奖励上，经过价值函数和 Advantage 的估计参与更新，会受到折扣和信用分配的影响。作为单独的损失项（DeepSeekMath 的 GRPO）：KL 只是一个正则项，直接加在最终损失上，不经过 Advantage。两者都在把策略拉向参考模型。
5. 每个被替换的线性层增加 $r(d_{in}+d_{out})$ 个参数，对各层求和。$B=0$ 使训练开始时 $BA=0$，模型与原模型完全相同，从一个好的起点出发；$A$ 随机初始化，避免 $A$、$B$ 对称地卡在零点。
6. 不能。4bit 量化的权重没法直接加上 bf16 的增量。做法是重新加载一份 bf16 基座，在上面加载 adapter 并 `merge_and_unload()`（`train_sft.py` 的 `merge_and_save`）。

### Day 5

1. bf16 只有约 3 位有效数字，在它上面算 log 概率误差明显（`test_sft_loss.py` 第 [6] 项：15.250 对 15.2757）。升到 fp32 再算损失。
2. 数的是 `labels[..., 1:]` 里不等于 −100 的 token，也就是「有预测目标的 token」。第 0 个位置的 label 没有对应的前一个位置，不数。
3. 返回 micro-batch 内 token 平均：`False`（默认推断也会给出 False，因为此时 `num_items_in_batch` 是 `None`，Trainer 替你除以累积步数）。返回 `sum / num_items_in_batch`：`True`。
4. `loss`：两次日志之间各 micro-batch 返回的损失之和，除以期间的优化器步数。`eval_loss`：每个 batch 的损失复制给 batch 里每条样本，再对全部样本求平均，所以会受 batch 划分影响。
5. 默认整条序列都算 loss（没有 mask 时 `labels == input_ids`）。只算 assistant：设 `assistant_only_loss=True`，TRL 在模板缺少 `{% generation %}` 标记时会换成带标记的训练模板。
6. `bfd` 用装箱保留样本边界，超长样本截断；`wrapped` 首尾相接、在样本中间切断。packing 后多条样本在同一个序列里，普通注意力会让后面的样本「看到」前面的样本，需要按 `seq_lengths` 隔离的注意力实现，TRL 只信任 FlashAttention 的各变体。

### Day 6

1. 无效位置取到的 log 概率可能是 −inf（某个 token 概率为 0），−inf × 0 = nan。`torch.where` 直接把这些位置的值换成 0，不做乘法。
2. `token_mean`：长样本权重大（按 token 计数）。`seq_mean`：每条样本等权，短样本的相对权重变大。Trainer 梯度累积用的是 token 级平均的「累积窗口」变体：NLL 之和除以整个窗口的 token 总数。
3. 不给定：本 batch 有效 token 的平均 NLL。给定时：本 batch 的 NLL 之和除以累积窗口的 token 总数，各 micro-batch 相加正好是窗口的 token 平均。Trainer 在 `loss_is_scaled_for_ga` 为 True 时不再除——默认推断规则是「模型接受 loss 相关参数且传入了 `num_items_in_batch`」。
4. 历史轮次的思考内容被丢弃，只渲染正文。推理时末尾追加的是 `<|im_start|>assistant\n<think>\n\n</think>\n\n`，对应训练数据里最后一轮回复自动补上的空思考块。
5. 截断会切掉回复的尾部，包括结尾的 `<|im_end|>`，等于在教模型「不用停下来」。丢弃只损失少量样本，而且长度过滤在数据准备阶段就做过了。
6. tokenizer 会把它识别成真正的控制 token，对话结构被破坏。注意：与官方模板的对账发现不了这个问题（两边的结果一样），真正拦住它的是 `prepare_data.py` 的 `basic_clean`。

### Day 7

1. 难样本，或者学习率偏大。裁剪把这一步的更新幅度限制住（只缩短步长、不改方向）。偶发尖峰可以忽略；频繁出现就降低学习率或检查数据。
2. 过拟合，模型开始背训练集。办法：早停（取验证集最低点）、减少轮数、降低学习率或 LoRA 的秩、增加或清洗数据。
3. 不是。warmup 公式是 $\lambda(k)=k/W$，$k$ 从 0 起，所以第一个优化器步骤的学习率是 0、不更新参数。日志记录的是本步实际使用的值。
4. `eval_loss` 是各 batch 损失按样本数加权的平均，受 batch 划分影响；`eval_nll` 是整个验证集的 NLL 总和除以 token 总数。报结果用 `eval_nll`。
5. `bs=16`：一次前向处理 16 条，GPU 利用率高、速度快；但显存随 batch 里最长的样本增长，padding 浪费多。`bs=1` × 16：没有 padding、显存恒定，小卡上能跑；但串行执行，GPU 利用率低。两者在数学上等价。

---

<a id="worksheet"></a>
## 附录 B · 源码阅读工作表

每个格子用一两句话写出结论，并注明依据的函数名。先自己找，填完再看 B.2。

### B.1 工作表

| 格 | 问题 | 去哪里找 | 我的结论 |
| --- | --- | --- | --- |
| B1 | `ForCausalLMLoss` 是怎样做 shift 的？为什么 `logits` 不用切？ | `transformers/loss/loss_utils.py` | |
| B2 | `fixed_cross_entropy` 在 `num_items_in_batch` 给定与否时分别用什么 `reduction`？ | 同上 | |
| B3 | `_get_num_items_in_batch` 在什么情况下返回 `None`？ | `transformers/trainer.py` | |
| B4 | `training_step` 在什么条件下把 loss 除以累积步数？ | 同上 | |
| B5 | 多卡时 `num_items_in_batch` 怎样变化？`compute_loss` 末尾为什么要再把 loss 乘回去？ | `trainer.py` 的 `_get_num_items_in_batch`、`compute_loss` | |
| B6 | 日志里的 `loss` 是什么的平均？ | `trainer.py` 的 `_maybe_log_save_evaluate` | |
| B7 | `eval_loss` 是怎样聚合出来的？换 batch size 会变吗？ | `trainer.py` 的 `evaluation_loop`、`prediction_step` | |
| B8 | `DataCollatorForLanguageModeling(mlm=False)` 怎样得到 `labels`？正文里出现 pad token 会怎样？ | `transformers/data/data_collator.py` | |
| B9 | TRL 的 `SFTTrainer.compute_loss` 比 Trainer 多算了哪两个指标？ | `trl/trainer/sft_trainer.py` | |
| B10 | TRL 的 `build_labels` 在什么情况下写 −100？什么情况下整条序列都算 loss？ | 同上 | |
| B11 | `pack_dataset` 的三种策略各怎样处理样本边界和超长样本？ | `trl/data_utils.py` | |
| B12 | `qwen3_training.jinja` 相对官方模板改了哪两处？为什么？ | `trl/chat_templates/` | |

### B.2 参考答案（填完再看）

- **B1** 在 `labels` 末尾补一个 `ignore_index`，再取 `labels[..., 1:]`。`logits` 展平后比 `shift_labels` 多出最后一个位置，它对应的 label 是 −100，被 `cross_entropy` 忽略。
- **B2** 给定时 `reduction="sum"`，再除以 `num_items_in_batch`；未给定时 `reduction="mean"`。
- **B3** batch 列表为空、batch 里没有 `labels`、或者模型不接受 loss 相关参数且没有设置 `compute_loss_func`。
- **B4** `loss_is_scaled_for_ga` 为 False 时。未显式设置时按这个规则推断：`(model_accepts_loss_kwargs and num_items_in_batch is not None) or compute_loss_func is not None` 为真则认为已经归一化。
- **B5** `average_tokens_across_devices=True` 时，`num_items_in_batch` 跨进程求和，成为所有卡的 token 总数；DDP 对各卡梯度取平均（相当于除以进程数），所以 loss 要乘回 `num_processes // tp_size`，否则等效学习率被缩小。
- **B6** 两次日志之间各 micro-batch 返回的损失之和，除以期间的优化器步数。在 `sum / num_items` 约定下就是每个优化器步骤的 token 级平均损失。
- **B7** 每个 batch 算一个损失，`losses.repeat(batch_size)` 后对所有样本求平均。会变：它是按样本数加权的「batch 损失的平均」，不是 token 加权。
- **B8** `labels = input_ids.clone()`，再把等于 pad token id 的位置换成 −100。正文里出现的 pad token 也会被屏蔽。
- **B9** 每个位置预测分布的熵（`entropy_from_logits`）和 token 准确率（`mean_token_accuracy`）。
- **B10** 有 `completion_mask`（且 `completion_only_loss` 开启）或 `assistant_masks` 时，对应位置为 −100；两种 mask 都没有时 `labels == input_ids`，整条序列都算 loss。
- **B11** `bfd`：装箱、保留边界，超长样本截断并丢弃溢出部分。`bfd_split`：同上，但溢出部分切出来装进别的箱子。`wrapped`：不管边界，首尾相接填满，样本会在中间被切断。
- **B12** ① 去掉了 `loop.index0 > ns.last_query_index` 这个条件，所有 assistant 轮都带 `<think>` 块——这样在对话后面追加消息时，前面部分的渲染结果保持不变（prefix-preserving）；② 在 assistant 输出外包了一层 `{% generation %}` … `{% endgeneration %}`，让 `return_assistant_tokens_mask=True` 能得到 mask。

---

<a id="record"></a>
## 附录 C · 实验记录模板

复制到 `outputs/<实验名>/RECORD.md`。原则：别人只看这份记录就能复现实验、判断结论是否可信。

```markdown
# 实验 <编号>：<一句话标题>        日期：

## 1. 问题与假设
- 要回答的问题：
- 我的预期（跑之前写）：

## 2. 设置
- 模型 / 训练方式：            （如 Qwen3-4B-Base / QLoRA）
- 数据：                      （来源、条数、过滤方式；贴 report.txt 的关键行）
- 关键超参：                  （lr、有效 batch、epoch、LoRA r/α、warmup、调度、裁剪）
- 环境：                      （GPU、torch / transformers / peft 版本）
- 命令：                      （完整命令行）
- 随机种子：

## 3. 结果
| 指标 | 训练前 | 训练后 |
| --- | --- | --- |
| eval_nll | | |
| eval_ppl | | |
| eval_token_acc | | |
| 峰值显存 / 总步数 / 用时 | | |

训练曲线：curves.png（贴图或写路径）
生成样例（2～3 条，训练前后各一组）：

## 4. 观察
- 曲线的形态与 7.2 表里的「正常形态」是否一致？哪里不一致？
- 有没有尖峰、平台、回升？分别出现在第几步、当时的学习率是多少？

## 5. 结论与下一步
- 支持还是推翻了预期？证据是什么？
- 这次实验不能说明什么（数据量、步数、单一数据来源的限制）？
- 下一个要做的对照实验：

## 6. 复盘（Day 7）
（回答 7.7 的 6 个问题）
```

---

<a id="pitfalls"></a>
## 附录 D · 常见坑清单

全部是本周实测遇到的，或在本机源码里核实过的。

| 坑 | 现象 | 原因 | 对策 |
| --- | --- | --- | --- |
| Windows 控制台是 GBK | `print` 含特殊符号时抛 `UnicodeEncodeError` | 默认编码不是 UTF-8 | 开头加 `sys.stdout.reconfigure(errors="replace")`；输出避免 `− ⇔ ✓` 这类 GBK 之外的符号（[Day 1](#gbk)） |
| transformers 5.x 默认启用 Hub kernels | 离线加载模型时报错 | 要联网下载 `kernels-community/*` 的算子 | `from_pretrained(..., use_kernels=False)` |
| `warmup_ratio` 字段不存在 | `TrainingArguments` 报未知参数 | 5.x 已移除 | 自己换算成整数 `warmup_steps` |
| `gradient_checkpointing` 被弃用 | 警告；v6 移除 | 改名为 `activation_checkpointing` | 用新名字，并传 `use_reentrant=False`（LoRA 用重入式会报没有梯度） |
| `apply_chat_template(tokenize=True)` 返回 dict | 取长度、取下标出错 | 5.x 返回 `BatchEncoding` | 写 `return_dict=True`，取 `["input_ids"]` |
| `Trainer(tokenizer=…)` 报错 | 未知参数 | 改名为 `processing_class` | 用新名字 |
| 正文里出现特殊 token 的字面量 | 对话结构错乱，模型学会在中间停 | tokenizer 把字面量识别成控制 token | 数据清洗时丢弃（`prepare_data.py` 的 `CONTROL_LITERALS`） |
| Base 模型的 EOS 不是对话结束符 | 推理时停不下来 | `eos_token` 是 `<\|endoftext\|>`，训练的是 `<\|im_end\|>` | 合并保存时把 `<\|im_end\|>` 加进 `generation_config.eos_token_id` |
| 截断切掉了 `<\|im_end\|>` | 模型生成不停 | 保留开头的截断丢掉了回复尾部 | 超长样本丢弃而不是截断 |
| 在 bf16 上直接算 log-softmax | 损失有可见误差 | bf16 只有约 3 位有效数字 | 先 `.float()` |
| 自定义 `compute_loss` 的分母不对 | 换一种累积切法结果就变 | 归一化约定与 Trainer 的预期不一致 | 用 `num_items_in_batch` 做分母；用 `check_ga.py` 验证 |
| `DataCollatorForLanguageModeling` 屏蔽了正文 | 个别 token 不参与 loss | 正文里的 pad token 被当成 padding | 自己构造 `labels`，交给 `DataCollatorForSeq2Seq` |
| `DataCollatorForSeq2Seq` 返回 `labels=None` | 模型内部算不了 loss | 样本本身没有 `labels` 时它不会复制 `input_ids` | 在数据集里构造好 `labels` |
| TRL `SFTTrainer` 默认训练整条序列 | 连 user 的话一起学 | messages 格式没有 mask，`assistant_only_loss=False` | 设 `assistant_only_loss=True` |
| packing 之后效果异常 | 不同样本互相串扰 | 注意力没有按样本隔离 | 用 FlashAttention；本机没装，本周不用 packing |
| 两次运行的 LoRA 初始值不同 | 没法做公平对比 | `TrainingArguments(seed=)` 管不到之前的模型加载 | 加载模型之前先 `set_seed` |
| 训练前的评估没进日志 | 曲线没有 step 0 的起点 | `Trainer.train()` 会重置内部状态 | 训练后手动补一行 |
| 第 1 步的学习率是 0 | 少了一次有效更新 | warmup 公式 $\lambda(k)=k/W$ | 知道即可；短实验要算进去 |
| ShareGPT 的角色名不止 `human` / `gpt` | 大量样本被静默丢弃 | BelleGroup 等数据用 `assistant` | 角色映射表写全；盯着 `report.txt` 的丢弃统计 |
| 评估时收集 logits | 显存溢出 | 词表 15 万 × 序列长度 × batch | `prediction_loss_only=True` |
| 画图脚本「跑通了」但图是空的 | 没有报错，图里没有线 | 取序列时把前缀当成了字典键 | 打开图片看一眼；图内文字用英文（默认字体没有中文字形） |

---

<a id="refs"></a>
## 附录 E · 参考资料

**课程里直接用到的**

| 资料 | 用在哪 |
| --- | --- |
| Zhao et al., *Large Language Model Post-Training: A Unified View of Off-Policy and On-Policy Learning*, 2026. [arXiv:2604.07941](https://arxiv.org/abs/2604.07941) | Day 1 的后训练全景 |
| Deisenroth, Faisal, Ong, *Mathematics for Machine Learning*, 2020. [mml-book.github.io](https://mml-book.github.io/) | Day 2 的信息论（第 6 章） |
| Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback*, 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) | Day 4 的 KL Penalty（InstructGPT） |
| Shao et al., *DeepSeekMath*, 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) | Day 4 的 GRPO 目标 |
| Schulman, *Approximating KL Divergence*. [joschu.net/blog/kl-approx.html](http://joschu.net/blog/kl-approx.html) | Day 1 的 $k_1$ / $k_3$ 估计量 |
| OpenAI Spinning Up, *Key Concepts in RL*. [spinningup.openai.com](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) | Day 4 的 MDP / Value / Advantage |
| Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | Day 4 的 LoRA |
| Dettmers et al., *QLoRA*, 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | Day 4 的 QLoRA |
| Kingma & Ba, *Adam*, 2015. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)；Loshchilov & Hutter, *Decoupled Weight Decay Regularization*, 2017. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) | Day 3 的 Adam / AdamW |
| Wilson, *Probable Inference, the Law of Succession, and Statistical Inference*, JASA 22(158), 1927 | Day 3 的置信区间 |
| Yang et al., *Qwen3 Technical Report*, 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)；[Qwen3-4B-Base 模型卡](https://huggingface.co/Qwen/Qwen3-4B-Base) | 模型与对话模板 |

**文档与源码**（本机版本：transformers 5.27.0 / trl 1.12.0 / peft 0.20.0 / torch 2.13.0）

- [Trainer 文档](https://huggingface.co/docs/transformers/main_classes/trainer)、[DeepSpeed 集成](https://huggingface.co/docs/transformers/deepspeed)、[TRL `SFTTrainer`](https://huggingface.co/docs/trl/main/sft_trainer)、[PEFT](https://huggingface.co/docs/peft/)
- 源码阅读的入口清单见 [Day 5 的阅读路线](#day-5)

**往后几周会用到的**

| 资料 | 相关周 |
| --- | --- |
| Rafailov et al., *Direct Preference Optimization*, 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) | 第 3 周 |
| Biderman et al., *LoRA Learns Less and Forgets Less*, 2024. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673) | 第 2 周的「全参 vs LoRA」 |

---

<a id="verify"></a>
## 附录 F · 验证记录

本文件里的全部代码都在 [0.2](#env) 的环境里实跑过；最后一步是把 README 里的代码块原样抽出来、放进一个空目录重跑，确认「文档里的代码」和「测过的代码」逐字一致。下表是重跑时的结果。

### F.1 已验证

| 项目 | 怎么验证 | 结果 |
| --- | --- | --- |
| `day1_prob_kl.py` ～ `day4_lora.py` | 直接运行，逐项核对输出 | 输出与正文里的「运行要点」一致 |
| 手写 SFT Loss | `test_sft_loss.py`：100 个随机 batch 与 `CrossEntropyLoss(ignore_index=-100)` 比对损失与梯度 | 损失最大差 3.81e-06，梯度最大差 0；解析梯度差 7.45e-09 |
| 手写 collator | `day5_ce_internals.py` [C] | 与 `DataCollatorForLanguageModeling(mlm=False)`、`DataCollatorForSeq2Seq` 逐元素一致 |
| Qwen3 模板渲染 | `test_chatml.py`：6 类样本与 `apply_chat_template` 逐 token 比对 | 0.6B 与 4B-Base 两个 tokenizer 下全部一致；4 类不支持的输入被正确拒绝 |
| 数据准备 | `prepare_data.py` 跑 `tatsu-lab/alpaca`（2000 / 200） | 见 [6.6](#data-prep) 的表；两套验证集内容逐条相同 |
| 数据格式识别 | 用 datasets-server 返回的前 100 行喂给 `normalize` + `basic_clean` | `shibing624/alpaca-zh` 100/100、`BelleGroup/train_3.5M_CN` 100/100 识别成功 |
| 训练脚本 · LoRA | Qwen3-0.6B，20 步，bs 4 × accum 2 | 可训练参数 1.67%，峰值 4.39 GB；`eval_nll` 2.162 → 1.51 |
| 训练脚本 · QLoRA | Qwen3-0.6B；Qwen3-4B-Base（6 步，bs 1 × accum 16，长度上限 1024；4B 跑了两次） | 0.6B：峰值 4.20 GB，合并后的模型可重新加载，`eos_token_id` 为 `[151645, 151643]`；4B：峰值 6.09 GB，约 12 秒/步，`eval_nll` 1.911 → 1.467 |
| 训练脚本 · 全参 | Qwen3-0.6B，`adamw_bnb_8bit` | 峰值 7.17 GB，可跑通 |
| 梯度累积等价性 | `check_ga.py`：bs 4 × accum 2 对 bs 8 × accum 1 | 逐步 loss 见 [7.4](#day-7)，只差 bf16 噪声 |
| 学习率调度 | 3 步的探针实验：每步前后打印学习率与 `lora_B` 范数 | 第 1 步学习率 0、参数未变；第 2 步起才更新 |
| 画图 | 用两次运行的 `log_history.json` 画图并打开检查 | 六个面板都有曲线，含 step 0 的起点 |
| 源码事实 | 在本机 site-packages 里逐条核对 | 见 [Day 5](#day-5) 与[附录 B](#worksheet) 的参考答案 |

### F.2 未验证

| 项目 | 原因 |
| --- | --- |
| 多卡 DDP、DeepSpeed ZeRO-3、4B 全参微调 | 本机只有一张 8 GB 卡，未装 deepspeed |
| FlashAttention（`--attn flash_attention_2`）、packing | 未装 flash-attn |
| 4B 模型的 LoRA 合并保存 | 需要重新加载 bf16 基座（约 8 GB 内存），本机只在小模型上跑过合并流程 |
| 用 `shibing624/alpaca-zh`、`BelleGroup/train_3.5M_CN` 完整跑一遍数据准备 | 只核对了前 100 行的字段与清洗结果 |
| 完整规模的实验 1（8000 条 × 3 epoch） | 约 5 小时，留给学习者本人运行；速度按 6 步的实测外推 |
| Qwen3.5 系列的模板 | 模型结构与模板都不同，本周不涉及 |
| 各 RL 框架默认使用哪种 KL 估计量 | 第 6 周读 OpenRLHF 源码时核对 |
