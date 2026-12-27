# 2026 大模型后训练（Post-Training）拔尖学习计划

> 目标：不要把学习目标设定为「掌握 SFT、DPO、PPO、GRPO 等算法」，而是设定为——**具备独立设计、实现、训练、评估和优化一个工业级大模型后训练系统的能力**。
> 最终定位：高级大模型后训练算法工程师。独立完成 7B–32B 模型后训练方案设计，掌握从 SFT 到 RL 的完整训练链路，能深入修改训练框架和算法实现，能处理 Agentic RL、多轮工具调用和长轨迹优化，并建立可复现、可量化的评测体系。
> 节奏假设：12 周，每天 3～4 小时。时间充足可将部分阶段扩展到两周，不要压缩核心实验。
> 路线前提：已有 Qwen、金融 Agent、SFT、DPO、GRPO 和分布式训练经验，**不从零补基础概念**，采用「理论补强 + 源码阅读 + 算法复现 + 完整项目」的路线。
> 组织方式：按周设计。六个阶段、12 周，每周一个主题（第 N 周 · 主题），每周都包含理论学习、源码学习、动手实验、建议日程和本周产出。

真正有竞争力的后训练算法工程师，需要同时具备四种能力：

1. **算法能力**：理解训练目标、优化目标、损失函数及其数学原理。
2. **工程能力**：能够使用 PyTorch、DeepSpeed、Megatron、verl、OpenRLHF 等框架搭建训练系统。
3. **数据能力**：能够构建高质量 SFT、偏好、奖励模型和强化学习数据。
4. **实验能力**：能够设计消融实验、分析训练异常、定位模型能力退化，并证明优化有效。

**目标能力**

- 独立完成 7B–32B 模型后训练方案设计
- 掌握从 SFT 到 RL 的完整训练链路
- 能够深入修改训练框架和算法实现
- 能够处理 Agentic RL、多轮工具调用和长轨迹优化
- 能够建立可复现、可量化的模型评测体系

---

## 一、先明确 2026 年后训练的技术方向

后训练已经不只是传统的 RLHF 三阶段流程。

**传统后训练**

```text
预训练模型
    ↓
SFT
    ↓
Reward Model
    ↓
PPO
    ↓
对齐模型
```

**现在更值得投入的是多阶段、可迭代的训练体系**

```text
Base Model（预训练基础模型）
    ↓
SFT / CPT / Continued Alignment（指令跟随、领域知识、推理能力注入）
    ↓
Preference Optimization（DPO / IPO / KTO / Reward Modeling）
    ↓
Reasoning RL（PPO / GRPO / DAPO / REINFORCE++ / GSPO）
    ↓
Agentic RL（多轮交互、工具调用、环境反馈、长轨迹优化）
    ↓
Distillation / Evaluation / Iteration（OPD、在线蒸馏、评测、数据回流、持续迭代）
```

注意：各训练阶段**不是严格串行流程**，可以交替、组合和反复迭代。

**值得重视的技术趋势**

| 技术方向 | 重要程度 | 学习目标 |
| --- | --- | --- |
| SFT 数据工程 | 必须掌握 | 数据质量、难度分布、数据配比 |
| Preference Learning | 必须掌握 | DPO、RM、偏好数据构建 |
| RLVR | 核心重点 | 可验证奖励、推理能力强化 |
| Advanced RL | 核心重点 | GRPO、DAPO、GSPO 等 |
| Agentic RL | 核心重点 | 多轮交互、工具调用、环境反馈 |
| On-policy Distillation | 重点 | OPD、自蒸馏、教师学生协同 |
| 多模态后训练 | 进阶 | VLM、语音模型对齐 |
| 后训练 Scaling | 进阶 | 数据、采样、算力与训练预算分配 |

> **核心提醒**：Rollout、Reward、Policy Optimization、Evaluation 四个环节要一起研究。不能只研究 GRPO 的损失函数，而忽视模型生成什么样的数据、奖励是否可信，以及训练后的模型是否真正具备泛化能力。
>
> 2026 年的研究已经开始从 Off-policy 和 On-policy 两种数据生成机制重新组织后训练方法，也越来越重视 Rollout 的生成、过滤、控制和复用。

---

## 二、12 周拔尖学习路线

路线划分为六个阶段，每个阶段两周，每个阶段都包含**理论、源码、动手实验和阶段交付物**。下面先给出逐周总览，再按「第 N 周 · 主题」逐周展开。

### 逐周总览

| 周次 | 主题 | 所属阶段 | 核心落点 |
| --- | --- | --- | --- |
| 第 1 周 | 数学基础与 SFT 原理 | 阶段一 | 数学基础、交叉熵与 KL、SFT 训练方式、手写 SFT Loss |
| 第 2 周 | SFT 数据工程与项目实战 | 阶段一 | 数据配比与遗忘、Full Fine-tuning vs LoRA、SFT 项目交付 |
| 第 3 周 | 偏好建模与 DPO 推导 | 阶段二 | Bradley-Terry、Reward Model、DPO 公式、偏好数据构建 |
| 第 4 周 | DPO 实战与三模型对比 | 阶段二 | 简化版 DPOTrainer、Base / SFT / SFT + DPO 对比 |
| 第 5 周 | 策略梯度与手写 PPO | 阶段三 | GAE、PPO Clip、KL Penalty、手写 REINFORCE 与 PPO |
| 第 6 周 | 手写 GRPO 与 PPO 对比 | 阶段三 | Group Relative Advantage、手写 GRPO、PPO vs GRPO |
| 第 7 周 | RLVR 与高级 RL 算法 | 阶段四 | Verifier、DAPO 动态采样、RLVR 基线 |
| 第 8 周 | GSPO 与消融实验 | 阶段四 | GSPO / RLOO / PRIME / CISPO、Group Size / Reward / KL、消融实验 |
| 第 9 周 | Agentic RL 基础与环境 | 阶段五 | 轨迹、多轮 RL、Tool-use RL、金融 Agent 环境与奖励函数 |
| 第 10 周 | 金融 Agent RL 训练 | 阶段五 | Credit Assignment、异步 Rollout、Experience Replay |
| 第 11 周 | 蒸馏（OPD）与 Scaling | 阶段六 | OPD 实现与实验、后训练 Scaling |
| 第 12 周 | 毕业项目与验收 | 阶段六 | 8 个系统模块、可回流的完整链路、技术文档与验收 |

### 如何使用每周安排

- **每周结构固定**：理论学习 → 源码学习 → 动手实验 → 建议日程 → 本周产出。每两周为一个阶段，阶段第 2 周的「本周产出」就是阶段交付物。
- **每天怎么分配**：仍按第四节的 4 小时模块执行（理论 60 分钟 / 源码 60 分钟 / 代码实践 90 分钟 / 实验总结 30 分钟）。「建议日程」只规定每天的主线任务和当日产出，理论读完之后，时间自然向动手实验倾斜。
- **每周最低产出**：除各周列出的具体产出外，每周必须完成第四节的五项最低产出（算法原理总结、源码阅读与代码注释、独立实验、实验记录、技术复盘）。
- **弹性**：日程可以按实际进度调整。时间充足时，可把任何一周展开为两周；**不要压缩核心实验**。
- **开课前准备（不计入 12 周）**：训练环境（GPU、DeepSpeed、OpenRLHF、verl、TRL）、Qwen3-4B 或同级开源模型权重、实验记录工具（W&B / TensorBoard）和第四节的实验记录模板。

---

## 阶段一：后训练数学基础与 SFT

> 目标：从会调用训练框架，进阶到理解训练目标和底层实现。

### 第 1 周 · 数学基础与 SFT 原理

> 本周目标：补齐后训练所需的数学基础，理解 SFT 的训练目标，并能脱离框架手写带 Loss Mask 的 SFT Loss。

**理论学习**

1. 后训练全景：第一节的技术方向（传统后训练与多阶段迭代体系、技术趋势表）。先建立「Rollout、Reward、Policy Optimization、Evaluation 四个环节要一起研究」的整体认识。
2. 必须补齐的数学基础：

| 知识点 | 具体内容 |
| --- | --- |
| 概率论 | 条件概率、期望、方差、KL 散度 |
| 信息论 | Cross Entropy、Entropy、信息增益 |
| 优化理论 | SGD、AdamW、梯度裁剪、学习率调度 |
| 统计学 | 分布、采样、置信区间、假设检验 |
| 强化学习基础 | MDP、Policy、Value、Advantage |

3. 重点理解的公式。要求能从最大似然估计推导出交叉熵，并说清 KL 散度在后续 Reference Model、KL Penalty 中扮演的角色。

交叉熵（SFT 目标）：

$$
\mathcal{L}_{SFT} = -\sum_t \log \pi_\theta(y_t \mid x, y_{<t})
$$

KL 散度：

$$
D_{KL}(P \Vert Q) = \sum_x P(x)\log\frac{P(x)}{Q(x)}
$$

4. SFT 训练方式：Full Fine-tuning、LoRA、QLoRA
5. 指令数据与模板：Instruction Tuning、Chat Template
6. 序列处理：Packing、Padding、Loss Mask、Dynamic Batching、Sequence Length

**源码学习**

- PyTorch 的 `CrossEntropyLoss`（重点看 `ignore_index`、`reduction` 和 log-softmax 的数值稳定性）
- Transformers 的 `Trainer` 和 `DataCollator`（重点看 label 如何构造、padding 位置如何被掩掉）
- Hugging Face TRL 的 `SFTTrainer`（第一遍：Chat Template 的应用、Completion-only Loss Mask、Packing 的实现）

**动手实验**

本阶段以 Qwen3-4B 或同级开源模型为例，两周沿用同一模型，超参尽量保持一致。

1. 手写 SFT Loss：从 logits → log-softmax → 按 label 取 log 概率 → 对 prompt 与 padding 位置做 Loss Mask → 求平均；与 `CrossEntropyLoss(ignore_index=-100)` 逐 batch 比对，确认数值一致。
2. 准备两套数据：「原始数据」和「高质量数据」，下周做对比。
3. 实验 1：使用原始数据进行 SFT，跑通基线，记录训练 Loss 和验证集表现。

**建议日程**

| 天 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 后训练全景；概率论（条件概率、期望、方差、KL 散度） | 全景笔记 |
| 第 2 天 | 信息论；从最大似然推导交叉熵 | 公式推导笔记 |
| 第 3 天 | 优化理论（SGD、AdamW、梯度裁剪、学习率调度）；统计学 | 优化与采样笔记 |
| 第 4 天 | 强化学习基础（MDP、Policy、Value、Advantage）；SFT 训练方式 | 概念卡 |
| 第 5 天 | 源码：`CrossEntropyLoss`、`Trainer`、`DataCollator`、`SFTTrainer` | 源码注释 |
| 第 6 天 | 手写 SFT Loss 并比对；整理两套数据 | 手写 Loss 脚本、两套数据集 |
| 第 7 天 | 实验 1：原始数据 SFT 基线；实验记录与周复盘 | 训练曲线、实验记录 |

**本周产出**

- [ ] 1 份算法原理总结：交叉熵、KL 散度、AdamW
- [ ] 手写 SFT Loss（含 Loss Mask），与 `CrossEntropyLoss` 比对一致
- [ ] 两套 SFT 数据（原始数据 / 高质量数据）
- [ ] 实验 1：原始数据 SFT 的训练曲线与验证集结果

### 第 2 周 · SFT 数据工程与项目实战

> 本周目标：掌握 SFT 数据工程和多轮 / 长 CoT 训练，完成数据质量、训练方式、数据配比三组对比，交付完整的 SFT 训练项目。

**理论学习**

1. 多轮对话训练和长 CoT 训练：多轮样本如何组织、哪些 token 参与 Loss
2. 数据工程：数据去重、质量过滤、难度分层
3. 数据配比与 Catastrophic Forgetting（灾难性遗忘）：在实验中观察数据配比、LoRA / Full Fine-tuning、训练轮次对遗忘的影响，并确定如何评测遗忘

**源码学习**

- LLaMA-Factory 的 SFT 训练流程（数据集注册、Chat Template、训练参数、多轮数据的处理）
- TRL `SFTTrainer`（第二遍：Packing、多轮对话样本的 Loss Mask、Sequence Length 截断）
- 带着问题读源码：Packing 时样本之间是否会互相可见，框架如何处理？Dynamic Batching 和 Sequence Length 分别由哪些参数控制？

**动手实验**

4. 实验 2：使用高质量数据进行 SFT，与实验 1 对比
5. 实验 3：对比 Full Fine-tuning 和 LoRA（同数据、同轮次，记录显存、吞吐和验证集表现）
6. 实验 4：对比不同数据配比（至少 2～3 组）
7. 实验 5：分析训练 Loss 和验证集表现，并加测一组通用指令题，观察灾难性遗忘

**建议日程**

| 天 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 理论：多轮对话与长 CoT 训练；源码：LLaMA-Factory SFT 流程 | 源码注释 |
| 第 2 天 | 理论：数据去重、质量过滤、难度分层；动手：完成高质量数据集 | 数据处理脚本、高质量数据集 |
| 第 3 天 | 实验 2：高质量数据 SFT，与实验 1 对比 | 实验记录 |
| 第 4 天 | 实验 3：Full Fine-tuning vs LoRA | 实验记录 |
| 第 5 天 | 理论：数据配比与灾难性遗忘；实验 4：不同数据配比 | 实验记录 |
| 第 6 天 | 实验 5：汇总分析训练 Loss 与验证集表现，补齐评测脚本 | 对比图表、评测脚本 |
| 第 7 天 | 撰写实验报告，整理项目；周复盘 | SFT 项目、实验报告 |

**本周产出（阶段交付物）**

一个完整的 SFT 训练项目，包含数据处理、训练脚本、评测脚本、训练曲线和实验报告。

- [ ] 数据处理脚本（含去重、质量过滤、难度分层）
- [ ] 训练脚本（Full Fine-tuning 与 LoRA）
- [ ] 评测脚本（验证集 + 通用能力抽测）
- [ ] 实验 2～5 的训练曲线与对比表
- [ ] 实验报告

---

## 阶段二：偏好学习与奖励模型

> 目标：真正理解为什么模型能够从人类偏好中学习。

### 第 3 周 · 偏好建模与 DPO 推导

> 本周目标：打通「Bradley-Terry → Reward Model → DPO」的推导链条，弄清偏好算法体系的优先级，并亲手构建一套偏好数据。

**理论学习**

1. 算法体系。本周主攻 Bradley-Terry、Reward Model、DPO；其余四种先弄清各自改动了什么，下周选做：

| 算法 | 必须理解的核心 |
| --- | --- |
| Bradley-Terry | 偏好概率建模 |
| Reward Model | 奖励函数学习 |
| PPO-RLHF | 基于奖励模型的策略优化 |
| DPO | 直接偏好优化 |
| IPO | 偏好优化中的目标约束 |
| KTO | 基于单样本反馈的偏好学习 |
| ORPO | SFT 与偏好优化结合 |
| SimPO | 无显式参考模型的偏好优化 |

优先级：**DPO ＞ Reward Model ＞ IPO / KTO / ORPO / SimPO**。

2. 必须理解的 DPO 公式。要求独立完成推导：RLHF 目标 → 最优策略的闭式解 → 用策略比表示奖励 → 代入 Bradley-Terry 得到 DPO 损失。

$$
\mathcal{L}_{DPO} =
-\mathbb{E}\left[
\log \sigma\left(
\beta\log\frac{\pi_\theta(y_w \mid x)}{\pi_{ref}(y_w \mid x)}
-\beta\log\frac{\pi_\theta(y_l \mid x)}{\pi_{ref}(y_l \mid x)}
\right)
\right]
$$

3. 重点搞清楚的问题（本周结束时逐条写出自己的答案）：

- 为什么 DPO 不需要单独训练 Reward Model？
- 为什么需要 Reference Model？
- Beta 参数控制什么？
- Chosen 和 Rejected 数据如何构造？
- DPO 与 PPO 的本质区别是什么？
- 为什么 DPO 可能导致模型过度偏向训练偏好？

4. 论文：InstructGPT（SFT、RM、PPO 三阶段体系）、Direct Preference Optimization（DPO 数学原理）

**源码学习**

- TRL `DPOTrainer`（Loss、β、Reference Log Probability 的预计算与实时计算两种方式）
- Reward Model 的 Pairwise Loss
- Reference Log Probability 计算
- Preference Dataset 的预处理
- OpenRLHF DPO 训练流程（第一遍：数据流与模型放置）

**动手实验**

构建一套偏好数据：

```text
Prompt
  ├── Chosen Response
  └── Rejected Response
```

- 偏好数据构建建议：用第 2 周的 SFT 模型对同一 Prompt 采样多个回答，通过规则、LLM Judge 或人工标注确定 Chosen / Rejected，并记录标注依据。
- 手写 Bradley-Terry Pairwise Loss，训练一个 Reward Model（可用 SFT 模型加价值头实现），记录验证集上的偏好准确率。
- 手写 DPO Loss 与 Log Probability（先固定策略），在同一 batch 上与 TRL `DPOTrainer` 的 Loss 比对一致。

**建议日程**

| 天 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 理论：Bradley-Terry 与 Reward Model；论文 InstructGPT | 推导笔记 |
| 第 2 天 | 理论：DPO 推导；论文 DPO | DPO 推导笔记 |
| 第 3 天 | 理论：六个重点问题；IPO / KTO / ORPO / SimPO 对比 | 问题答案、算法对比表 |
| 第 4 天 | 源码：`DPOTrainer`、Pairwise Loss、Reference Log Probability、数据预处理 | 源码注释 |
| 第 5 天 | 动手：构建偏好数据集 | 偏好数据集 |
| 第 6 天 | 动手：训练 Reward Model；手写 DPO Loss 并比对 | 训练曲线、比对结果 |
| 第 7 天 | 整理笔记；周复盘 | 算法原理总结、实验记录 |

**本周产出**

- [ ] 1 份算法原理总结：Bradley-Terry → Reward Model → DPO 推导
- [ ] 六个重点问题的书面回答
- [ ] 偏好数据集（Prompt / Chosen / Rejected）
- [ ] Reward Model 及验证集偏好准确率
- [ ] 手写 DPO Loss、Log Probability 的比对结果

### 第 4 周 · DPO 实战与三模型对比

> 本周目标：跑通 DPO 训练，交付自己实现的简化版 `DPOTrainer`，并用三组模型的对比量化 DPO 带来的变化。

**理论学习**

1. DPO 训练动力学：β 如何控制策略偏离 Reference 的程度；为什么 DPO 可能过度偏向训练偏好（长度偏好、概率偏移）；Chosen / Rejected 数据质量如何影响结果。用实验现象印证第 3 周六个问题的答案。
2. IPO / KTO / ORPO / SimPO 分别解决 DPO 的什么问题（选 1～2 种做扩展实验）。
3. 论文：InstructGPT、DPO 中未读完的部分收尾。

**源码学习**

- OpenRLHF DPO 训练流程（第二遍：Actor / Reference 的放置、Log Probability 的分布式计算）
- 用自己的简化版实现对照 TRL `DPOTrainer`，逐项复核 Loss、Log Probability、Reference Model、训练循环

**动手实验**

分别训练并对比三组模型：

1. Base Model
2. SFT Model
3. SFT + DPO Model

对比维度：准确性、指令遵循、回答质量和长度偏好上的变化。

- 先用 TRL 或 OpenRLHF 跑通 DPO 训练，得到「SFT + DPO Model」
- 实现简化版 `DPOTrainer`，用它复跑同一配置，确认与框架结果一致
- 建立评测脚本，完成三模型对比
- 扩展实验（选做）：调整 β，观察回答质量与长度偏好的变化；换用 IPO / KTO / SimPO / ORPO 中的一种

**建议日程**

| 天 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 用 TRL / OpenRLHF 跑通 DPO 训练 | 训练曲线 |
| 第 2 天 | 理论：DPO 训练动力学；设计三模型评测方案 | 评测方案 |
| 第 3 天 | 实现简化版 `DPOTrainer`（Loss、Log Probability、Reference Model、训练循环） | 代码 |
| 第 4 天 | 用简化版复跑并与框架结果比对；源码：OpenRLHF DPO 流程 | 比对结果、源码注释 |
| 第 5 天 | 三模型对比评测（Base / SFT / SFT + DPO） | 对比结果表 |
| 第 6 天 | 扩展实验（选做）：β 敏感性 / 其他偏好算法 | 实验记录 |
| 第 7 天 | 实验报告；周复盘 | 实验报告 |

**本周产出（阶段交付物）**

自己实现一个简化版 `DPOTrainer`，至少独立实现 Loss、Log Probability、Reference Model 和训练循环。

- [ ] 简化版 `DPOTrainer` 源码
- [ ] Base / SFT / SFT + DPO 三模型在准确性、指令遵循、回答质量、长度偏好上的对比表
- [ ] 实验报告

---

## 阶段三：RLHF、PPO 与 GRPO

> 这是整个学习计划最重要的基础阶段之一。

### 第 5 周 · 策略梯度与手写 PPO

> 本周目标：彻底搞懂强化学习核心理论，从零手写 REINFORCE 和 PPO，确认每一步梯度和张量维度正确。

**理论学习**

强化学习核心理论，按下面的顺序彻底搞懂：

- Policy Gradient、REINFORCE
- Actor-Critic、GAE
- PPO Clip、KL Penalty
- Advantage Estimation
- On-policy 与 Off-policy

推导路径：MDP → 策略梯度定理 → REINFORCE → 引入 baseline 降低方差 → Actor-Critic → GAE → PPO Clip → KL Penalty。

Policy Gradient：

$$
\nabla_\theta J(\theta) =
\mathbb{E}\left[\nabla_\theta\log\pi_\theta(a \mid s) A(s,a)\right]
$$

PPO 的 Clipped Objective：

$$
L^{CLIP} =
\mathbb{E}\left[
\min\left(r_t A_t,\ \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon) A_t\right)
\right]
$$

**源码学习**

- OpenRLHF 的 PPO 训练链路：Actor、Critic、Reference Model、Reward Model 如何协同，经验（Experience）如何从生成端流向训练端
- TRL：用于快速验证手写实现的数值

**动手实验**

至少独立实现以下三个算法，本周完成前两个：

1. REINFORCE
2. PPO
3. GRPO（第 6 周）

不要一开始就直接使用 OpenRLHF。先用小模型或简单环境完成最小实现，确认每一步梯度和张量维度正确。

- REINFORCE：小模型 + 简单任务（例如让模型学会稳定输出指定格式），实现 ∇log π · A，验证梯度方向正确
- PPO：加入 Critic 与 GAE，实现 Importance Ratio、Clip、Value Loss、KL Penalty；在相同任务上对比 REINFORCE 与 PPO 的稳定性（Reward、KL、Entropy 曲线）

**建议日程**

| 天 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 理论：MDP、策略梯度定理、REINFORCE | 推导笔记 |
| 第 2 天 | 手写 REINFORCE（小模型 + 简单任务） | 代码、梯度检查 |
| 第 3 天 | 理论：baseline、Actor-Critic、GAE | GAE 手算示例 |
| 第 4 天 | 理论：PPO Clip、KL Penalty、Importance Sampling、On-policy 与 Off-policy | 推导笔记 |
| 第 5 天 | 手写 PPO（Ratio / Clip / Value Loss / KL Penalty） | 代码 |
| 第 6 天 | 手写 PPO 调试，与 REINFORCE 对比；源码：OpenRLHF PPO 链路 | 对比曲线、源码注释 |
| 第 7 天 | 整理；周复盘 | 算法原理总结、实验记录 |

**本周产出**

- [ ] 1 份算法原理总结：策略梯度 → GAE → PPO Clip / KL Penalty
- [ ] 手写 REINFORCE（含梯度检查与张量维度说明）
- [ ] 手写 PPO（含 Critic、GAE、Clip、KL Penalty）
- [ ] REINFORCE 与 PPO 的稳定性对比曲线

### 第 6 周 · 手写 GRPO 与 PPO 对比

> 本周目标：理解 GRPO 与 PPO 的区别，手写 GRPO，并在框架中完成 PPO 与 GRPO 的训练复现和对比。

**理论学习**

1. 重点掌握 PPO 与 GRPO：

| 比较项 | PPO | GRPO |
| --- | --- | --- |
| Critic | 通常需要 | 不需要独立 Critic |
| Advantage | GAE 等估计 | Group Relative |
| 显存成本 | 较高 | 通常较低 |
| 数据采样 | On-policy | On-policy |
| 典型场景 | RLHF | RLVR、推理强化 |

GRPO 的核心 Advantage：

$$
A_i = \frac{R_i - \operatorname{mean}(R)}{\operatorname{std}(R) + \epsilon}
$$

不能只记公式，还要理解：

- Group Sampling
- Token-level Policy Loss
- Importance Sampling 与 Policy Ratio
- Clip
- KL Regularization 与 Reference Policy
- Reward Normalization

2. 论文：DeepSeekMath（GRPO）

**源码学习**

- **OpenRLHF** 的 GRPO 实现（组采样、Reward Normalization、Token-level Policy Loss、KL 估计）：作为主线，保留已有工程经验
- **verl**：对比不同训练架构，重点看 Rollout、Actor、Reference、Critic、Reward、训练调度
- **TRL** `GRPOTrainer`：快速验证算法细节

**动手实验**

3. 手写 GRPO：复用第 5 周的代码，去掉 Critic，改用 Group Relative Advantage

框架实践：

- 用 OpenRLHF 完成 PPO 训练复现
- 用 OpenRLHF 完成 GRPO 训练复现
- 对比实验：两种算法在同一数据集、同一模型、相近预算下的显存占用、训练吞吐、Reward、KL、Entropy 与最终评测
- 用 verl 跑通同一任务，对比训练架构差异

**建议日程**

| 天 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 理论：GRPO 原理（论文 DeepSeekMath）；PPO vs GRPO 对比 | 推导笔记 |
| 第 2 天 | 手写 GRPO；TRL `GRPOTrainer` 数值验证 | 代码 |
| 第 3 天 | 源码：OpenRLHF GRPO 实现 | 源码注释 |
| 第 4 天 | OpenRLHF：PPO 训练复现 | 实验记录 |
| 第 5 天 | OpenRLHF：GRPO 训练复现 | 实验记录 |
| 第 6 天 | 同数据集、同模型对比实验；verl 架构对比 | 对比图表、架构笔记 |
| 第 7 天 | 实验报告；周复盘 | 对比实验报告 |

**本周产出（阶段交付物）**

完成 PPO 和 GRPO 的训练复现，并输出两种算法在同一数据集、同一模型上的对比实验。

- [ ] 手写 GRPO
- [ ] OpenRLHF 上 PPO、GRPO 的复现实验记录
- [ ] PPO vs GRPO 对比实验报告
- [ ] verl 与 OpenRLHF 的架构对比笔记

---

## 阶段四：高级 RL 与 RLVR

> 这是从普通后训练工程师向高级算法工程师进阶的关键阶段。

### 第 7 周 · RLVR 与高级 RL 算法

> 本周目标：吃透 RLVR 的训练思路和 Verifier 体系，理解高级 RL 算法各自解决的问题，跑出 RLVR 基线并用 DAPO 思路做出第一项改进。

**理论学习**

1. RLVR（Reinforcement Learning with Verifiable Rewards）。这是建议重点投入的方向，核心训练思路：

```text
输入数学/代码/逻辑问题
          ↓
       模型采样
          ↓
      多个候选答案
          ↓
      Verifier 验证
          ↓
      计算 Reward
          ↓
    Policy Optimization
          ↓
       模型更新
```

重点掌握：

- Rule-based Reward、Code Execution Reward、Unit Test Reward
- Mathematical Verifier
- Outcome Reward 与 Process Reward
- Reward Hacking、Reward Sparsity

2. 重点研究高级 RL 算法。本周主攻优先级最高的三个（GSPO、RLOO、PRIME、CISPO 放在第 8 周）：

| 算法 | 研究重点 | 优先级 |
| --- | --- | --- |
| Dr.GRPO | 去除局部标准差归一化的影响 | 高 |
| DAPO | 动态采样、Clip-Higher、长度控制等 | 最高 |
| REINFORCE++ | 无 Critic 的策略优化 | 高 |

不要把所有算法当作互相独立的新算法，要理解它们分别在解决什么问题：

- Advantage 估计不稳定
- 长序列训练偏差
- 采样效率不足
- Reward 方差过大
- Policy 更新过度
- 训练和推理模型概率不一致

3. 论文：DeepSeek-R1（推理模型强化学习）、DAPO（大规模 RL 训练优化）

**源码学习**

- OpenRLHF 中 DAPO 相关实现：动态采样、Clip-Higher、长度控制
- Dr.GRPO、REINFORCE++ 的实现对照（以所用框架版本实际支持的为准）
- Verifier 的工程实现：答案抽取与等价判断、代码执行沙箱、单元测试调用

**动手实验**

选择 GSM8K、数学推理或代码执行任务（第 7～8 周沿用同一任务）：

1. 使用 GRPO 训练（RLVR 基线，可复用第 6 周的 GRPO 配置）
2. 使用 DAPO 思路改进动态采样

- 搭建可验证数据集：问题 + 标准答案 / 测试用例
- 实现 Verifier：Rule-based、Code Execution、Unit Test，并人工抽查一批样本，确认 Verifier 本身判得对
- 复现 DAPO 的动态采样与 Clip-Higher，对比基线

**建议日程**

| 天 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 理论：RLVR 训练思路与 Verifier 体系；论文 DeepSeek-R1 | 笔记 |
| 第 2 天 | 理论：高级 RL 算法要解决的六类问题；Dr.GRPO、REINFORCE++ 原理 | 算法对比表 |
| 第 3 天 | 理论：DAPO（论文）；源码：动态采样、Clip-Higher、长度控制 | 源码注释 |
| 第 4 天 | 动手：可验证数据集 + Verifier（数学 / 代码执行 / 单元测试） | Verifier、数据集 |
| 第 5 天 | 实验 1：GRPO 训练（RLVR 基线） | 基线曲线 |
| 第 6 天 | 实验 2：DAPO 思路改进动态采样 | 对比曲线 |
| 第 7 天 | 实验记录；周复盘 | 算法原理总结、实验记录 |

**本周产出**

- [ ] 1 份算法原理总结：RLVR 与 Dr.GRPO / DAPO / REINFORCE++
- [ ] 可验证数据集与 Verifier（Rule-based / Code Execution / Unit Test）
- [ ] 实验 1：RLVR 基线
- [ ] 实验 2：DAPO 思路改进的对比结果

### 第 8 周 · GSPO 与消融实验

> 本周目标：补齐其余高级 RL 算法，完成超参分析和消融实验，在独立测试集上证明一项算法改进有效。

**理论学习**

1. 其余高级 RL 算法：

| 算法 | 研究重点 | 优先级 |
| --- | --- | --- |
| GSPO | 序列级重要性采样与优化 | 高 |
| RLOO | Leave-One-Out Advantage | 中高 |
| PRIME | 过程奖励与隐式奖励建模 | 中高 |
| CISPO | 策略优化及重要性权重裁剪 | 中 |

2. 把 7 个算法放在一起，做一张「算法 → 解决的问题 → 改动点」对照表，对应第 7 周的六类问题。
3. 论文：GSPO（序列级策略优化）、PRIME（过程奖励建模）

**源码学习**

- 对照阅读所用框架中 GSPO、RLOO、CISPO 等算法的实现（以所用框架版本实际支持的为准），重点看它们在 Advantage 计算和 Importance Ratio 上的差异

**动手实验**

3. 调整 Group Size、Reward、KL
4. 分析不同训练阶段的准确率和熵（留意 Reward Hacking 与熵的异常变化）
5. 至少完成一组 Ablation Study（消融实验）

- 选做：把 GRPO 的 Advantage 换成 RLOO（Leave-One-Out），对比效果
- 独立测试集验证：训练 Reward 上升不等于能力提升，所有改进都要在独立测试集上复测

**建议日程**

| 天 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 理论：GSPO（论文）、CISPO；序列级 vs Token 级重要性采样 | 推导笔记 |
| 第 2 天 | 理论：RLOO、PRIME（论文）；源码对照 | 算法对照表、源码注释 |
| 第 3 天 | 实验 3：Group Size、Reward 设计、KL 系数调参 | 实验记录 |
| 第 4 天 | 实验 4：不同训练阶段的准确率与熵分析 | 分析图表 |
| 第 5 天 | 实验 5：Ablation Study（选做：RLOO Advantage） | 消融表 |
| 第 6 天 | 独立测试集评测，整理「改进有效」的证据链 | 评测结果 |
| 第 7 天 | 项目报告；周复盘 | RLVR 项目报告 |

**本周产出（阶段交付物）**

完成一个 RLVR 训练项目，并证明某项算法改进在**独立测试集**上有效，而不只是训练 Reward 上升。

- [ ] 7 个高级 RL 算法的对照表
- [ ] 实验 3～5 的实验记录与消融表
- [ ] 独立测试集评测结果
- [ ] RLVR 项目报告

---

## 阶段五：Agentic RL

> 这是与现有金融 Agent 项目结合度最高、最值得建立差异化竞争力的方向。

### 第 9 周 · Agentic RL 基础与环境

> 本周目标：理解 Agentic RL 与传统 RLVR 的区别，搭建金融 Agent 的多轮工具交互环境和第一版奖励函数，采集基线轨迹。

**理论学习**

传统 RLVR 通常是 `Prompt → Response → Reward`，而 Agentic RL 是闭环交互：

```text
User Query
    ↓
Agent Planning
    ↓
Tool Calling
    ↓
Environment Feedback
    ↓
Observation
    ↓
Agent Reasoning
    ↓
Next Tool Calling
    ↓
Final Answer
    ↓
Trajectory Reward
```

1. 必须掌握的技术。本周主攻前五项，后三项放在第 10 周：

| 模块 | 具体知识 |
| --- | --- |
| Agent Trajectory | 状态、动作、观察、轨迹 |
| Multi-turn RL | 多轮策略优化 |
| Tool-use RL | 工具选择、参数生成、调用成功率 |
| Environment | 环境模拟、状态转移 |
| Reward Design | 任务完成度、过程质量、成本 |
| Credit Assignment | 多步动作的奖励归因 |
| Async Rollout | 异步采样与训练 |
| Experience Replay | 轨迹缓存和复用 |

2. 高级研究方向。本周关注前两条，后三条放在第 10 周：

- Multi-turn GRPO、Agent-DPO
- Tool-use Reinforcement Learning
- Asynchronous RL、Partial Rollout
- Long-horizon Credit Assignment
- Multi-agent RL、Self-evolving Environment

3. 核心认知：**Agent 的奖励不应该仅仅依赖最终答案是否正确**，还需要考虑工具使用是否正确、过程是否有效、调用成本以及任务是否真正完成。

**源码学习**

- OpenRLHF 的多轮 Agent 执行与工具调用实现（当前训练文档已涵盖多种策略优化算法、多轮 Agent 执行和异步 Rollout）

**动手实验：金融 Agent 强化学习（第一部分）**

直接使用已有的金融场景。例如用户提出：

> 分析某上市公司最近三年的营业收入、净利润变化，并结合资产负债率判断经营风险。

Agent 需要完成：

1. 识别查询意图
2. 规划任务步骤
3. 调用财报查询工具
4. 提取财务指标
5. 计算同比变化
6. 判断风险
7. 生成最终分析报告

奖励函数设计：

$$
R = w_1 R_{\text{accuracy}} + w_2 R_{\text{tool}} + w_3 R_{\text{completion}} - w_4 C_{\text{cost}}
$$

其中：

- $R_{\text{accuracy}}$（Accuracy）：最终结果是否准确
- $R_{\text{tool}}$（Tool）：工具选择和参数是否正确
- $R_{\text{completion}}$（Completion）：是否完成全部子任务
- $C_{\text{cost}}$（Cost）：工具调用和推理成本

本周任务：

- 搭建环境：金融工具（如财报查询工具）、任务模拟器、Observation 的格式
- 实现奖励函数第一版，重点写清 $R_{\text{tool}}$、$R_{\text{completion}}$、$C_{\text{cost}}$ 的计算方式
- 定义轨迹数据结构：状态、动作、观察，以及 Observation 部分的 Loss Mask
- 用现有金融 Agent 模型或第 2～4 周训练的模型跑通多轮工具调用，采集基线轨迹

**建议日程**

| 天 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 理论：Agentic RL 与 RLVR 的区别；Agent Trajectory（状态、动作、观察、轨迹） | 笔记 |
| 第 2 天 | 理论：Multi-turn RL、Multi-turn GRPO、Agent-DPO | 笔记 |
| 第 3 天 | 理论：Tool-use RL、Environment、Reward Design；源码：OpenRLHF 多轮 Agent 执行 | 源码注释 |
| 第 4 天 | 动手：金融工具与任务模拟器 | 环境 v1 |
| 第 5 天 | 动手：奖励函数 v1（Accuracy / Tool / Completion / Cost） | 奖励函数 |
| 第 6 天 | 动手：采集基线轨迹，统计工具调用成功率、任务完成率、平均步数与成本 | 基线报告 |
| 第 7 天 | 实验记录；周复盘 | 算法原理总结、实验记录 |

**本周产出**

- [ ] 1 份算法原理总结：Agentic RL 的轨迹、多轮 RL 与奖励设计
- [ ] 可运行的金融 Agent 环境（工具 + 任务模拟器）
- [ ] 奖励函数 v1
- [ ] 基线轨迹与统计（工具调用成功率、任务完成率）

### 第 10 周 · 金融 Agent RL 训练

> 本周目标：用策略优化算法训练金融 Agent，掌握奖励归因与异步 Rollout，交付真正能进行多轮工具交互的 Agent RL 训练系统。

**理论学习**

1. 必须掌握的技术（续）：

| 模块 | 具体知识 |
| --- | --- |
| Credit Assignment | 多步动作的奖励归因 |
| Async Rollout | 异步采样与训练 |
| Experience Replay | 轨迹缓存和复用 |

2. 高级研究方向（续）：

- Asynchronous RL、Partial Rollout
- Long-horizon Credit Assignment
- Multi-agent RL、Self-evolving Environment

3. 论文：Agentic RL 相关研究（多轮工具交互和轨迹优化）；Generate, Filter, Control, Replay（Rollout 生命周期）

**源码学习**

- OpenRLHF 的异步 Rollout 与训练调度实现
- 生成端（vLLM）与训练端的数据流转：轨迹如何被生成、过滤、控制和复用

**动手实验：金融 Agent 强化学习（第二部分）**

通过 GRPO 或其他策略优化算法优化 Agent。

- Multi-turn GRPO 训练 Agent，观察 Reward、工具调用成功率、任务完成率随训练的变化
- 调整奖励权重 $w_1 \sim w_4$，分析 Agent 行为变化（工具选择是否正确、是否绕过工具直接作答、成本是否下降）
- Credit Assignment：对比轨迹级奖励与按步归因两种做法
- 异步 Rollout 与轨迹缓存复用（Experience Replay、Partial Rollout）
- 用独立任务集评测：准确率、工具成功率、任务完成率

**建议日程**

| 天 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 理论：Credit Assignment、Long-horizon Credit Assignment | 笔记 |
| 第 2 天 | 理论：Async Rollout、Partial Rollout、Experience Replay；论文 Generate, Filter, Control, Replay | 笔记 |
| 第 3 天 | 动手：Multi-turn GRPO 训练 Agent（第一版） | 训练曲线 |
| 第 4 天 | 动手：奖励权重 $w_1 \sim w_4$ 调整与行为分析 | 实验记录 |
| 第 5 天 | 动手：Credit Assignment 方案对比 | 实验记录 |
| 第 6 天 | 源码与动手：异步 Rollout、轨迹缓存与复用 | 系统图 |
| 第 7 天 | 独立任务集评测；实验报告；周复盘 | 实验报告 |

**本周产出（阶段交付物）**

构建一个真正能够进行多轮工具交互的 Agent RL 训练系统，而不是简单地给单轮问答增加一个工具调用标签。

- [ ] Agent RL 训练系统（环境 + 奖励 + Rollout + 训练）
- [ ] 奖励权重与 Credit Assignment 的对比实验
- [ ] 独立任务集评测结果（准确率、工具成功率、任务完成率）
- [ ] 实验报告

---

## 阶段六：蒸馏、Scaling 与完整项目

> 这一阶段要从算法使用者进阶到训练方案设计者。

### 第 11 周 · 蒸馏（OPD）与 Scaling

> 本周目标：理解各类蒸馏方法尤其是 On-policy Distillation，亲手实现 OPD 并完成对比实验，建立后训练 Scaling 的分析框架。

**理论学习**

1. 模型蒸馏

重点研究：

- Response Distillation、Logit Distillation、Feature Distillation
- Sequence-level Distillation
- On-policy Distillation（OPD）
- Self-Distillation、RL-to-SFT Distillation

特别注意：传统蒸馏通常依赖教师生成的数据，而 **OPD 会让学生在自身生成的轨迹上学习教师的指导信号**。

2. 后训练 Scaling

| 维度 | 研究内容 |
| --- | --- |
| Data Scaling | 数据规模、质量、难度 |
| Compute Scaling | 训练预算、采样预算 |
| Rollout Scaling | 每个 Prompt 的采样数量 |
| Model Scaling | 不同参数规模的迁移 |
| Reward Scaling | 奖励质量与稳定性 |
| Inference Scaling | 测试时计算与多次尝试 |

3. 论文：On-Policy Distillation（在线策略蒸馏）；Understanding the Synergy between SFT, RLVR, and OPD in LLM Post-Training

**源码学习**

- OPD 实现参考：学生采样 → 教师逐 token Log Probability → 逐 token KL 的计算；可对照 TRL 的 `GKDTrainer`（在学生自采样序列上做蒸馏）

**动手实验**

- 实现 OPD：以较强的模型为教师（如第 7～10 周 RL 训练后的模型）、SFT 模型为学生，在学生自己采样的轨迹上最小化与教师的 KL
- 对比实验（同一任务、相近预算）：教师数据 SFT（Off-policy 蒸馏）vs OPD vs GRPO，比较收敛速度、最终评测与采样成本
- Scaling 小实验：从六个维度中选 1～2 个（如 Rollout Scaling：每个 Prompt 的采样数量；Compute Scaling：训练 / 采样预算）做趋势实验并画图

**建议日程**

| 天 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 理论：Response / Logit / Feature Distillation、Sequence-level Distillation | 笔记 |
| 第 2 天 | 理论：OPD、Self-Distillation、RL-to-SFT Distillation；论文 On-Policy Distillation | 笔记 |
| 第 3 天 | 动手：实现 OPD（学生采样 → 教师 Log Probability → 逐 token KL） | 代码 |
| 第 4 天 | 动手：OPD vs 教师数据 SFT | 实验记录 |
| 第 5 天 | 理论：后训练 Scaling 六个维度；论文 SFT、RLVR、OPD 的 Synergy | 笔记 |
| 第 6 天 | 动手：Scaling 小实验（Rollout / Compute Scaling） | 趋势图 |
| 第 7 天 | 整理；周复盘 | 算法原理总结、Scaling 分析 |

**本周产出**

- [ ] 1 份算法原理总结：蒸馏方法与 OPD
- [ ] OPD 实现代码
- [ ] 教师数据 SFT vs OPD vs GRPO 对比实验
- [ ] 后训练 Scaling 趋势分析

### 第 12 周 · 毕业项目与验收

> 本周目标：把前 11 周的产出整合成金融领域后训练一体化平台，跑通可回流的完整链路，完成技术文档并对照验收表自评。

**理论学习**

1. 回到第一节的多阶段迭代体系：各训练阶段不是严格串行流程，可以交替、组合和反复迭代。结合前 11 周的实验体会重新理解。
2. 训练方案设计：为一个 7B–32B 模型设计后训练方案时，如何确定阶段顺序、数据构成与算力预算分配。
3. 重读 Large Language Model Post-Training: A Unified View of Off-Policy and On-Policy Learning，用统一视角复盘整个计划。

**源码学习**

- 回读 OpenRLHF / verl 中与自己平台对应的模块（Rollout、Actor、Reference、Critic、Reward、训练调度），对照自己的实现找差距

**动手实验：完整训练项目（毕业项目）**

做一个**金融领域大模型后训练一体化平台**，包含以下 8 个系统模块：

1. **数据工程**：SFT、Preference、RL 数据构建
2. **模型训练**：SFT、DPO、GRPO
3. **奖励系统**：Rule-based Reward、Reward Model
4. **Agent 环境**：金融工具、任务模拟器
5. **Rollout 系统**：vLLM、异步采样
6. **评测系统**：准确率、工具成功率、任务完成率
7. **实验平台**：WandB、TensorBoard、Checkpoint
8. **蒸馏系统**：Teacher-Student、OPD

前 11 周的产出就是各模块的原型（数据工程来自第 1～4 周，奖励系统来自第 3、7～10 周，Agent 环境来自第 9～10 周，蒸馏系统来自第 11 周），本周的任务是把它们整合成一条可运行的链路。

最终形成一条完整、可回流的链路：

```text
Base Model
    ↓
SFT
    ↓
DPO
    ↓
GRPO / DAPO
    ↓
Agentic RL
    ↓
OPD / Distillation
    ↓
Evaluation
    ↓
Data Feedback
    └────────→ 下一轮训练
```

**建议日程**

| 天 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 源码：回读框架对应模块，确定平台架构；整合数据工程、模型训练、奖励系统、Agent 环境 | 架构图、模块接口对齐 |
| 第 2 天 | 整合模块：Rollout 系统（vLLM、异步采样）、蒸馏系统 | 模块接口对齐 |
| 第 3 天 | 整合模块：评测系统、实验平台（WandB / TensorBoard / Checkpoint） | 评测与实验管理 |
| 第 4 天 | 跑通完整链路：Base Model → SFT → DPO → GRPO / DAPO → Agentic RL → OPD → Evaluation | 端到端运行记录 |
| 第 5 天 | 端到端对比：各阶段模型在评测系统上的表现；Data Feedback 回流演示 | 对比结果 |
| 第 6 天 | 撰写技术架构文档与实验报告，整理源码 | 文档、源码 |
| 第 7 天 | 对照第五节 15 项验收表逐项自评；总复盘 | 毕业项目、验收表 |

**本周产出（阶段交付物）**

一个可以运行、复现、对比和评测的完整后训练项目，附带技术架构文档、实验报告和源码。

- [ ] 8 个系统模块整合完毕，完整链路可运行
- [ ] 各阶段模型的端到端对比结果
- [ ] 技术架构文档
- [ ] 实验报告
- [ ] 源码
- [ ] 15 项验收表自评

---

## 三、源码与论文阅读清单

拔尖不能只看教程。建议建立自己的论文和源码阅读库。下表把每份资料安排到对应周次，与逐周计划中的「理论学习」「源码学习」配套。

### 1. 必读论文

| 论文 / 技术 | 重点研究内容 | 安排周次 |
| --- | --- | --- |
| InstructGPT（Training language models to follow instructions with human feedback） | RLHF 经典训练体系；SFT、RM、PPO | 第 3～4 周 |
| Direct Preference Optimization | DPO 数学原理 | 第 3～4 周 |
| DeepSeekMath | GRPO | 第 6 周 |
| DeepSeek-R1 | 推理模型强化学习 | 第 7 周 |
| DAPO | 大规模 RL 训练优化 | 第 7 周 |
| GSPO | 序列级策略优化 | 第 8 周 |
| PRIME | 过程奖励建模 | 第 8 周 |
| On-Policy Distillation | 在线策略蒸馏 | 第 11 周 |
| Agentic RL 相关研究 | 多轮工具交互和轨迹优化 | 第 9～10 周 |

### 2. 必读技术资料

| 项目 | 主攻方向 | 阅读重点 | 安排周次 |
| --- | --- | --- | --- |
| **OpenRLHF** | 训练工程与算法实现 | SFT、DPO、PPO、GRPO、DAPO、多轮 Agent、异步训练。当前训练文档已涵盖多种策略优化算法、多轮 Agent 执行和异步 Rollout，适合作为研究 Agentic RL 的主要工程入口 | 第 4～10 周（主线） |
| **verl** | 分布式 RL 训练架构 | Rollout、Actor、Reference、Critic、Reward、训练调度 | 第 6 周（架构对比）、第 7～8 周（算法实现对照） |
| **Hugging Face TRL** | 算法实现与实验验证 | `SFTTrainer`、`DPOTrainer`、`RewardTrainer`、`GRPOTrainer` | 第 1～4 周（SFT / DPO / RM）、第 5～6 周（RL） |
| **DeepSpeed** | 分布式训练和显存优化 | ZeRO、梯度累积、通信优化、混合精度 | 第 1～2 周（SFT 项目）、第 5～6 周（PPO / GRPO 复现） |

### 3. 三篇值得额外研究的前沿资料

- **Large Language Model Post-Training: A Unified View of Off-Policy and On-Policy Learning**（第 1 周通读，第 12 周复盘重读）：建立整个后训练领域的统一认知
- **Generate, Filter, Control, Replay**（第 10 周）：深入研究 Rollout 生命周期
- **Understanding the Synergy between SFT, RLVR, and OPD in LLM Post-Training**（第 11 周）：理解 SFT、RLVR 和蒸馏之间的协同关系

---

## 四、每天具体怎么学习

不建议把大量时间花在看视频和阅读论文上。建议采用下面的时间分配和产出节奏。各周的「建议日程」只规定每天的主线任务，每天内部仍按下面的模块分配时间。

### 每日 4 小时学习安排

| 模块 | 时长 | 具体内容 |
| --- | --- | --- |
| 理论学习 | 60 分钟 | 算法原理、数学推导、论文阅读 |
| 源码研究 | 60 分钟 | 阅读 Trainer、Loss、Rollout 实现 |
| 代码实践 | 90 分钟 | 手写算法、训练模型、调试实验 |
| 实验总结 | 30 分钟 | 记录问题、指标、实验结论 |

### 每周最低产出

每周（第 1～12 周）都要满足，各周「本周产出」列出的具体交付物在此基础上叠加：

- 1 个算法原理总结
- 1 次源码阅读与代码注释
- 1 个独立实验
- 1 份实验记录
- 1 次技术复盘

### 实验记录规范

最重要的是建立实验记录。不要只保存最终模型，真正有价值的是能够解释：**为什么这个实验有效，为什么另一个实验失败**。

| 实验参数 | 记录内容 |
| --- | --- |
| Base Model | 模型及版本 |
| Dataset | 数据规模和构成 |
| Algorithm | SFT / DPO / GRPO |
| Learning Rate | 学习率 |
| Batch Size | 训练批次 |
| Rollout Size | 采样数量 |
| Reward | 奖励分布 |
| KL | 策略偏移程度 |
| Entropy | 策略熵 |
| Evaluation | 独立测试结果 |

---

## 五、最终能力验收标准

> 拔尖验收表：共 15 项，目标全部勾上。每项后标注了对应周次，便于在学习过程中逐项对照。

### 理论能力

- [ ] 能够推导 SFT、DPO、PPO、GRPO 的核心 Loss（第 1、3、5、6 周）
- [ ] 能够解释 KL、Advantage、Importance Sampling（第 1、5、6 周）
- [ ] 能够分析不同 RL 算法的偏差与方差（第 7～8 周）

### 算法实现

- [ ] 独立实现 DPO、PPO、GRPO（第 4、5、6 周）
- [ ] 能够修改 Advantage Estimator 和 Reward Function（第 7～10 周）
- [ ] 能够实现自定义 RLVR 训练任务（第 7 周）

### 训练工程

- [ ] 能够独立搭建分布式后训练环境（第 1～2、5～6 周）
- [ ] 能够实现 Rollout、Trainer、Reward 的协同（第 6、9～10 周）
- [ ] 能够定位训练不稳定、显存和吞吐问题（第 5～8 周）

### 前沿研究

- [ ] 能够复现 DAPO 或同类先进方法（第 7～8 周）
- [ ] 能够实现多轮 Agentic RL（第 9～10 周）
- [ ] 能够设计 OPD 或自蒸馏实验（第 11 周）

### 研究能力

- [ ] 能够设计完整消融实验（第 2、8 周）
- [ ] 能够分析训练指标与模型能力之间的关系（第 2、4、8、10 周）
- [ ] 能够形成可复现的技术报告（每周，第 12 周汇总）
