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
- **专项加餐（不占 12 周主线）**：第六节「专项 A · 大模型架构」拆解 GLM-5.4、GLM-5.3、Kimi K3.1-Pro、DeepSeek V4.1 Flash、Qwen4-35B-A3B 五款模型。可作为平行模块按弹性时间嵌入（建议在第 1 周之后、第 7 周之前完成主体，最迟不晚于第 10 周 Agentic RL 联调）。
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

---

## 专项 A · 大模型架构

> 专项定位：后训练工程师不能只把模型当成 `model(input_ids).logits` 的黑盒。**注意力结构决定 KV Cache 与长轨迹 Rollout 成本，MoE 结构决定专家并行与 RL 训练稳定性，线性注意力 / 稀疏注意力决定 Packing、Loss Mask 和 Prefix Cache 能否直接用，MTP / 投机解码头决定采样吞吐。**
> 学习方式：与 12 周主线平行，采用「读官方模型卡 + 精读 `config.json` + 对照 Transformers / vLLM 源码 + 缩小版随机初始化模型复现」。**不要求下载 TB 级完整权重**，五个模型中只有 Qwen4-35B-A3B 适合在高端单机（H100 80GB / H200 141GB，或量化 + 表卸载方案）上做真实推理与微调冒烟实验。
> 阅读顺序：总览表 → 共性模块 → GLM-5.3（先打标准基线）→ GLM-5.4（看同基座如何改 Loop）→ Kimi K3.1-Pro → DeepSeek V4.1 Flash → Qwen4-35B-A3B（最后落到可上手实验的模型）。

### 1. 五模型横向总览

以下参数均整理自 2026 年 12 月公开官方文档、模型卡与 `config.json`（快照版本以各仓库最新 commit 为准，读代码前先核对本地拉取的 `config.json`）。

| 维度 | GLM-5.4 | GLM-5.3 | Kimi K3.1-Pro | DeepSeek V4.1 Flash | Qwen4-35B-A3B |
| --- | --- | --- | --- | --- | --- |
| 一句话架构 | 在 GLM-5 基座上把中间 28 层改成循环两轮的 **Loop Transformer** | 标准 **MLA + DSA 稀疏注意力 + 细粒度 MoE**，GLM-5 系列后训练基座 | **KDA 线性注意力 + Gated DSA** 混合注意力 + **LatentMoE** | **Causal Encoder-Decoder（CED）** 非对称架构 + CSA2 + Engram 记忆 | **Gated DeltaNet + QSA** 混合注意力 + 细粒度 MoE + **PLE** 表 |
| 权重开放 | 否（仅 API） | 是（`zai-org/GLM-5.3`） | 是（`moonshotai/Kimi-K3.1-Pro`） | 是（`deepseek-ai/DeepSeek-V4.1-Flash`，MIT） | 是（`Qwen/Qwen4-35B-A3B`，Apache-2.0） |
| 总参数 / 激活参数 | 约 750B MoE（未单独公布激活参数） | 约 750B / 约 40B | 2.8T / 104B（激活约 3.7%） | 552B 主干 + 约 196B Engram；Prefill 激活约 8B，Decode 激活约 16B | 35B 主干 / 约 3～3.8B 激活；另有 20.5B PLE 表 + 可选约 2B MTP，整包权重约 56～57.5B |
| 层数与排布 | 逻辑 78 层：Prelude L1–26 + Loop L27–54（跑两遍）+ Coda L55–78 | 78 层（前 3 层 Dense MLP，后 75 层 MoE）+ 1 层 MTP | 93 层（第 1 层 Dense，第 2–93 层 LatentMoE） | 40 层 = 20 层 Causal Encoder + 20 层 Decoder（另有 3 层 DSpark 草稿头） | 40 层 = 10 组 ×（3 层 Gated DeltaNet + 1 层 QSA），PLE 挂在第 2 解码层 |
| 注意力机制 | 基座为 MLA + DSA；Pass 2 无 Indexer，用 **Two-Bank Sparse MLA**（Pass 1 稀疏前缀 + 128 token 滑窗）做一次 Softmax | MLA（`kv_lora_rank=512`、`q_lora_rank=2048`）+ DSA Indexer（32 头 × 128 维，`index_topk=2048`） | 69 层 **KDA**（门控 Delta 线性注意力）+ 24 层 **Gated DSA**（Gated MLA + 稀疏索引，每 4 层 1 次 + 末层；替换 K3 的全注意力 Gated MLA） | MLA 系 **CSA2**（跨层 KV 共享 + 稀疏索引 Full / Reindex / Reuse 三种模式）+ 128 token SWA | 30 层 **Gated DeltaNet**（32 V 头 / 16 QK 头，头维 128）+ 10 层 **QSA**（16 Q / 2 KV 头，头维 256；MQA Indexer） |
| 稀疏索引预算 | `top-k = 2048`；Pass 2 直接复用 Pass 1 的索引 | `index_topk=2048`，`index_topk_freq=4`（每 4 层共享一次索引），`index_skip_topk_offset` 直通最近位置 | Indexer 32 头 × 128 维，`index_topk=2048` | Indexer 32 头 × 128 维，`index_topk=512`；先按 8 token 成块粗选（`candidate_topk_blocks=2048`）再精排 | 历史按 4 token 成组求均值（4 头 query + 1 共享 key 的 MQA Indexer），最多选 512 组 ≈ 2,048 token 预算 |
| MoE 配置 | 沿用 GLM-5 系 MoE（Loop 层权重两轮共享） | 256 路由专家选 8 + 1 共享；专家中间维 2048；sigmoid + `noaux_tc`，`routed_scaling_factor=2.5` | **LatentMoE**：896 路由选 16 + 2 共享；专家先在 3,584 维潜空间计算（隐宽 7,168），专家中间维 3,072；SiTU-GLU 激活 | 384 路由专家选 6 + 1 共享；`sqrtsoftplus` 打分 + `noaux_tc`，`routed_scaling_factor=1.5` | 256 路由专家选 8 + 1 共享；专家中间维 512（细粒度） |
| 残差 / 隐藏流 | **Damp Gate** 门控渐进写回：`x_1 = x_0 + β_1(h_1 - x_0)`，`β` 由 RMSNorm + Linear + Sigmoid 产生，逐 token 独立 | 标准单残差流，`hidden_size=6144` | 8 组 Block Attention Residual（块级注意力残差分组）；隐宽 7,168，注意力头 96 | **Single-Pass mHC**：4 条并行残差流（`hc_mult=4`，Sinkhorn 约束混合矩阵），隐宽 5,120 | **4 支路门控残差**（Gated Residual，瓶颈秩 256）：4 份 2,048 维隐藏流分别演化、门控混合 |
| 记忆 / 查表参数 | 无独立 n-gram 表；靠循环增加有效深度 | 无 | 无 n-gram 表；KDA 维护固定大小递归状态 | **Engram**：第 1、14 层各挂一张约 3.84 亿行的 n-gram 哈希表（最长 4-gram），合计约 196B 参数，可放 CPU / SSD 稀疏读取 | **PLE（Per-Layer Embedding）**：1,000 万基础 n-gram 词表的二元 / 三元组嵌入表（20.5B 参数），每 token 查 16 行（8 bigram + 8 trigram）+ 短卷积，支持 SSD 懒加载 |
| 位置编码与上下文 | 1M 上下文，最大输出 128K | RoPE `rope_theta=8,000,000`，1M 上下文，最大输出 128K | 1M 上下文（1,048,576）；KDA 层靠递归状态，稀疏注意力层用 NoPE / 门控 MLA 设计 | YaRN（factor=16，原始 64K → 1M）；`sliding_window=128` | 1M 原生上下文；`reasoning_effort` 支持 off / low / high / xhigh |
| 视觉与投机解码 | 原生多模态（投影 24 层 ViT 特征入文本流）；文本参数与 GLM-5.3 一致 | 纯文本旗舰（注：GLM-5.3-Flash 才是 KDA + 稀疏 MLA 的原生多模态 320B-A18B，别混淆） | MoonViT-V2（401M）；DSpark 5 层 MLA 草稿头 | DeepSeek-ViT（32 层，3×3 pixel-unshuffle）；DSpark 3 层草稿（每次预测块大小 5，Markov rank 256） | 27 层 ViT（patch 16，2×2 合并，视频 2 fps 相邻帧配对注意力）；可选 1 层混合 MTP（约 2B） |
| 权重量化与体积 | 闭源 API | BF16 约 1.4 TiB（另有官方/社区 FP8、MXFP4 版） | 原生 **MXFP4 权重 / MXFP8 激活（QAT）**，权重约 1.56 TB | BF16/FP8 原版 + 低比特量化（Engram 常单独保 4-bit 放 SSD） | BF16 主干需单张 H200（141GB）级，FP8 可上 H100 80GB；PLE 可卸载到 SSD |

> 注意「名字里的参数量 ≠ 磁盘/显存占用」：Qwen4-35B-A3B 整包含 20.5B 的 PLE 表，Kimi K3.1-Pro 是 2.8T 总参的 MXFP4 权重，DeepSeek V4.1 Flash 的 196B Engram 表和 MoE 主干要分开算显存与 SSD/内存驻留策略。

### 2. 先补齐的 7 个架构共性模块

这五个模型大量复用同一批底层组件，先把这 7 块吃透，读五个模型时只需看「排列组合与增量改动」：

1. **MLA（Multi-head Latent Attention）**：KV 压成低秩潜向量（如 `kv_lora_rank=512` + 64 维 RoPE 支路）缓存，推理时用矩阵吸收避免展开全部头维度。对照 GQA/MQA 算一遍每 token KV Cache 字节数（bf16 下 `(kv_lora_rank + qk_rope_head_dim) × 2 bytes × 层数`）。
2. **稀疏注意力与 Indexer（DSA / Gated DSA / QSA / CSA2）**：共同套路是「轻量 Indexer 给全历史打分 → 选 Top-K（或 Top-Block）→ 只在选中的 token 上算主注意力」，让长上下文的注意力开销接近与长度解耦。重点分清三种省钱手段：
   - 选得准：Indexer 的 head 数、维度、RoPE 方式（如 `indexer_rope_interleave`）与训练信号（Indexer KL 蒸馏）。
   - 复用多：跨层复用 Top-K（GLM-5.3 的 `index_topk_freq=4`）、跨解码步复用、跨循环轮次复用（GLM-5.4 Pass 2）、跨层复用 KV（DeepSeek `kv_source_layer_ids`）。
   - 粗精排：块级粗筛再 token 级精排（DeepSeek V4.1 Flash 的候选块机制、Qwen4 QSA 的 4-token 分组）。
3. **线性注意力 / Delta Rule（KDA、Gated DeltaNet）**：不保存全量历史 KV，而是维护固定大小的递归状态矩阵 $S_t = \alpha_t S_{t-1} + \Delta(\text{delta rule 更新})$。要弄清：为什么它有 O(1) 解码状态但会损失精确检索能力 → 为什么必须按 3:1 或 69:24 混入全局/稀疏注意力层 → 为什么 Packing、Prefix Caching、CP 并行和投机解码验证在混合架构上比纯 Transformer 麻烦。
4. **MoE 路由与负载均衡**：`sigmoid` 与 `sqrtsoftplus` 打分、`noaux_tc`（无辅助损失、靠可学习 bias 选 Top-K 而不干扰主 Loss）为什么成为主流；共享专家与路由专家分工；`routed_scaling_factor` 的作用；LatentMoE（先降维到 3,584 再进专家）如何同时省专家参数和 EP 通信量；路由器保持 FP32/BF16 不量化、量化时排除 `mlp.gate` 的原因。
5. **多流残差与门控写回（mHC / Gated Residual / Damp Gate）**：从标准 `x = x + f(x)` 扩展到 4 条残差流混合（Sinkhorn 双随机约束或低秩门控），以及 GLM-5.4 把循环输出按比例 `β` 写回残差流，解决的核心问题都是**残差尺度与激活分布稳定**。直接决定训练时 Loss 是否发散、后训练 SFT 能否稳住预训练分布。
6. **n-gram 查表记忆（PLE / Engram）**：把局部短语、固定搭配等「记忆型」负载从 FFN/注意力里卸载到稀疏嵌入查表。算力开销几乎为零，但参数体积巨大、访存模式变成稀疏 Gather——因此天然适合放内存/SSD 按需读取，也带来「部署显存 ≠ 模型名字参数量」和「微调时表参数要不要冻结」的新问题。
7. **MTP / 投机解码头（MTP、DSpark）**：在主模型旁挂轻量草稿层，一次草拟多个 token 再由主模型并行验证。GLM-5.3 有 1 层 MTP，DeepSeek 用 DSpark（3 层、块大小 5、带低秩 Markov 先验），Kimi K3.1-Pro 用 5 层 DSpark 草稿并复用目标层 hidden states，Qwen4 可选 1 层混合 MTP。对后训练的意义：**Rollout 采样吞吐直接决定 RL 效率**，而 RL 更新后草稿头分布漂移、接受率下降，需要同步训练草稿头。

### 3. 逐模型精读

#### 3.1 GLM-5.3：后训练基座的标准范式（建议第一个读）

- **定位**：同族 GLM-5.2 的纯后训练升级版（基座未换），理解它的架构是理解 GLM-5.4 的前提。GLM-5.4 的底座和它同构，先把它读透。
- **核心 `config.json` 字段速查**（`model_type: glm_moe_dsa`）：

| 模块 | 字段与值 | 要读懂的点 |
| --- | --- | --- |
| 骨架 | `num_hidden_layers: 78`、`hidden_size: 6144`、`vocab_size: 154880`、`max_position_embeddings: 1048576` | 词表、RoPE `rope_theta=8,000,000` |
| MoE | `n_routed_experts: 256`、`num_experts_per_tok: 8`、`n_shared_experts: 1`、`moe_intermediate_size: 2048`、`first_k_dense_replace: 3`、`scoring_func: "sigmoid"`、`topk_method: "noaux_tc"`、`routed_scaling_factor: 2.5`、`moe_router_dtype: "float32"` | 前 3 层 Dense 打地基；router 用 FP32 防精度丢失导致误路由 |
| MLA | `q_lora_rank: 2048`、`kv_lora_rank: 512`、`num_attention_heads: 64`、`qk_nope_head_dim: 192`、`qk_rope_head_dim: 64`、`v_head_dim: 256` | 权重名 `q_a_proj → q_a_layernorm → q_b_proj` 和 `kv_a_proj_with_mqa → kv_a_layernorm → kv_b_proj` 一一对应 |
| DSA | `index_n_heads: 32`、`index_head_dim: 128`、`index_topk: 2048`、`index_topk_freq: 4`、`index_skip_topk_offset: 3` | `index_topk_freq` / 每 4 层 1 个带 Indexer 的层：相邻层共享稀疏索引以摊薄成本；开头几个位置直通保底局部依赖 |
| MTP | `num_nextn_predict_layers: 1` | 第 78 层（`model.layers.78`）含 `eh_proj`、`enorm`、`hnorm`、`shared_head.norm` |

- **源码学习**：
  - 官方模型卡 `zai-org/GLM-5.3` 与 Transformers 中的 `glm_moe_dsa`（`GlmMoeDsaForCausalLM`）建模文件。
  - vLLM / SGLang 中对应的 MLA + sparse indexer 前向实现，重点看 top-k indices 如何在相邻层间传递与复用。
- **动手实验（不需要下载权重）**：
  - 拉取 `config.json`，写脚本计算：总参数量、每 token 激活参数量（分 MoE 专家、共享专家、注意力、Dense 层、Embedding 拆开算）、1M 上下文下 MLA KV Cache（含 Indexer key cache）的理论显存。与模型卡/社区数据核对误差在 5% 以内。
  - 用 `AutoConfig` 把层数改成 8、`n_routed_experts` 改成 32，随机初始化一个小号 `GlmMoeDsaForCausalLM`，前向跑通并打印 MLA `q_a/q_b`、`kv_a/kv_b` 和 Indexer 输出的张量形状。

#### 3.2 GLM-5.4：Loop Transformer（重点看「不改基座、后训练改造架构」）

- **定位**：智谱首个 Loop Transformer 旗舰。核心思路是**不从零预训练权重共享网络，而是拿已完成预训练的 GLM-5 基座，用进一步训练把中间 28 层改造成循环块**。这与本计划主线（后训练提升能力）直接相关：能力提升部分从「堆参数 / 拉长输出 token」转移到「单次前向内的循环隐深度」。
- **架构数据流（官方披露的层次划分）**：

```text
Input Embedding（文本 Embedding + 投影后的 24 层 ViT 视觉特征）
    ↓
Prelude：L1–L26（26 层，不循环）
    │  L1–2 缩放系数 ×2；L3–26 按 [无 Indexer ×3, 带 Indexer ×1] 排布（缩放 ×6）
    ↓
Loop Pass 1：L27–L54（28 层，缩放 ×7）
    │  DSA 块：带 Indexer 层算 Top-K=2048，其余 4 层一组复用 Prelude/前序索引
    ↓
Damp Gate 1：x1 = x0 + β1 · (h1 - x0)      （β1 = σ(Linear(RMSNorm(x0, h1)))，逐 token 门控）
    │  产出状态 x1（第一轮侧重温和建立全局上下文状态）
    ↓
Loop Pass 2：L27–L54（与 Pass 1 共享全部权重，缩放 ×28）
    │  无 Indexer：直接复用 Pass 1 的 Top-K 稀疏索引（不多花检索开销）
    │  Two-Bank Sparse MLA：对「Pass 1 稀疏前缀 KV」+「Pass 2 自生成的 128-token 滑窗 KV」做一次 Softmax
    ↓
Damp Gate 2：x2 = x1 + β2 · (h2 - x1)      （第二轮放开门控充分写回精炼结果）
    ↓
Coda：L55–L78（24 层，不循环，按 DSA 块排布，缩放 ×6）
    ↓
Final RMSNorm → LM Head（1M 上下文 / 最大输出 128K）
```

- **三项关键工程取舍（务必能讲清为什么这么做）**：
  1. **门控渐进更新（Damp Gate）**：朴素地把每轮输出覆盖残差流会让激活范数随轮数膨胀、偏离后续层熟悉的分布。独立逐 token 门控让第一轮小步写回稳尺度、第二轮大步写回做精炼；难预测的 token 首轮步长更大。
  2. **KV Cache 全局共享 + 滑窗独立（Two-Bank）**：如果为第二轮保留一整份 KV，1M 上下文显存翻倍；改为「复用 Pass 1 稀疏 KV + 只存 Pass 2 的 128 token 滑窗 KV」，多一轮循环的额外 KV 显存只是一个窗口。
  3. **复用稀疏索引**：Pass 2 不重算 Indexer，检索开销零增加。官方 30B 同参数消融显示，整体训练计算量只增加约 10%，数学/长文本指标提升且输出 token 长度缩短 10%～14%（部分隐式推理被压进了循环隐深度，而非外显 CoT）。

- **与后训练的关系**：
  - 它证明了**架构改造可以作为后训练阶段的一种手段**（Continued Training / Post-training 把非共享层变成共享循环层）。思考：改造时原始中间层权重怎么初始化到共享层？Damp Gate 初始偏置怎么设才能让初始行为接近原模型？
  - 对 RL Rollout 的影响：同样输出 token 预算下算力增加（78 层物理执行相当于 106 层深度），但推理链更短；采样时需要关注「马拉松式思考」与 `max_tokens` 截断风险。
- **源码与资料**：官方 GLM-5.4 模型介绍页（`docs.bigmodel.cn/cn/guide/models/glm-5.4`，含 Loop 结构图）；论文/资料对照 Universal Transformer（2018）、循环深度语言模型（Looped / Recurrent Depth Transformers）。
- **动手实验**：用 PyTorch 手写一个最小 `MiniLoopBlock`（随机初始化 Transformer 层 × 共享 ×2 + Damp Gate + 简化版索引复用），验证：① 不加 Damp Gate 直接覆盖时，隐藏态 L2 范数随循环轮数的变化；② 加 Damp Gate 后范数与输出 logits KL 的变化；③ Two-Bank KV 相比全量保存两遍 KV 的显存字节数差。

#### 3.3 Kimi K3.1-Pro：混合线性注意力 + LatentMoE + 量化感知训练

- **定位**：K3 的后训练大升级版——**底座架构基本不变，能力提升主要来自数百个下游领域的大规模联合强化学习**。它和 GLM-5.3 → 5.4 形成绝妙对照：一个改架构，一个死磕后训练 RL。架构上的最大改动是把 K3 的 24 层全注意力 Gated MLA 换成了 **Gated DSA**。
- **核心规格表**（对照官方 Model Card 与 `config.json`）：

| 模块 | 参数值 | 设计意图与后训练关注点 |
| --- | --- | --- |
| 规模 | 总参 2.8T、激活 104B；93 层，隐藏维 7,168，词表 163,840 | 权重以 MXFP4 存储约 1.56 TB，原生权重 BF16 约 5.6 TB；2.8T 总量决定 EP 通信规模 |
| 注意力配比 | 69 层 KDA + 24 层 Gated DSA（每第 4 层 + 最后一层） | 75% 层是 O(1) 递归状态的线性注意力，负责吞吐；1/4 层保留稀疏全局注意力兜底精确检索 |
| KDA 层 | 96 头、头维 128、短卷积核宽 4 | Kimi Delta Attention：带遗忘门的门控 DeltaNet 变体；无传统 KV Cache，维护固定大小状态矩阵 |
| Gated DSA 层 | 96 头，MLA `q_lora_rank=1536`、`kv_lora_rank=512`（+64 RoPE 维），带输出门控（Sigmoid Gate）；Indexer 32 头 × 128 维，Top-K = 2,048 | 每层缓存 576 维 latent KV（512 压缩 KV + 64 RoPE）+ Indexer key；长上下文注意力只读 Top-2,048 token，全局打分交给轻量 Indexer |
| LatentMoE | 第 2–93 层为 MoE（第 1 层 Dense）；隐藏维先压到 `latent_moe_dim=3584` 再进专家；896 路由专家选 16 + 2 共享，专家中间维 3,072；激活函数 SiTU-GLU | 路由和专家计算都在一半宽度的潜空间完成，降低 EP All-to-All 通信量与专家权重体积 |
| 量化与草稿 | 权重 MXFP4（32 个元素共享一个 E8M0 scale）、激活 MXFP8，QAT 训练得到；注意力/router/共享专家/Embedding/LM Head 保持 BF16；DSpark 5 层 MLA 草稿头（`block_size` 级并行草拟） | 训练时就适应 MXFP4 量化，避免后训练量化掉点；**后训练提示**：如果你再对 MXFP4 checkpoint 做 SFT/RL，要弄清框架反量化路径和 master weight 精度 |

- **与后训练的关系**：
  - **RL 在超大 MoE 上的路由稳定性**：896 选 16 的极端稀疏度下，RL 的 on-policy 分布漂移比 SFT 大得多——路由 Top-K 一旦因微小 logit 变化翻转，重要性采样比率 $\pi_\theta/\pi_{\text{old}}$ 会在 token 级剧烈跳动（这也是第 8 周 GSPO 序列级重要性采样在 MoE RL 上特别重要的原因）。
  - **混合线性注意力的 RL Rollout 与训练不一致**：vLLM 采样时 KDA 层走递归状态缓存，训练端算 logprob 时走 chunk-wise 并行前向，两种 kernel 数值误差叠加稀疏注意力，会放大 token 级重要性比偏差（与第 7～8 周「训练和推理模型概率不一致」直接呼应）。
  - 模型卡要求多轮对话保留完整 `reasoning_content` 与工具调用历史（强制保留式思考），做 Agentic RL 轨迹构造和 Loss Mask 时必须遵守其 Chat Template。
- **源码学习**：官方模型卡（Hugging Face / ModelScope `moonshotai/Kimi-K3.1-Pro`）；vLLM 中 KDA（Gated DeltaNet 系算子）与 DSA 混合层的实现；SGLang 对 LatentMoE 和 MXFP4 grouped GEMM 的支持。AMD 官方技术博客（`Kimi K3.1 Pro on AMD Instinct GPUs`）对 KDA / 稀疏 MLA / LatentMoE / DSpark 的张量规格拆解非常清晰，可作辅助读物。
- **动手实验**：
  - 读 `config.json` 列出 93 层的 `layer_types` 排布，验证 69 KDA + 24 Gated DSA 的位置规律，并计算 1M 上下文下单层 KDA（固定状态）vs 单层 Gated DSA（latent KV + index cache + 滑窗）各自占多少字节，解释为什么 69+24 的配比能同时压低显存和保住长文召回。
  - 用 PyTorch 写一个 50 行的简化 DeltaNet 递推（`S_t = decay * S_{t-1} + β_t (v_t - S_{t-1} k_t) k_t^T`），对比「逐 token 递推」和「分块矩阵并行前向」的数值误差（fp32 vs bf16），亲身体会 Rollout 与 Training 前向模式不一致的来源。

#### 3.4 DeepSeek V4.1 Flash：Causal Encoder-Decoder + CSA2 + Engram

- **定位**：2026 年 9 月首发、10 月（1017）与 12 月（1214）连续后训练迭代的非对称架构旗舰。它把输入侧（Prefill）和生成侧（Decode）拆开设计：**Prefill 每 token 只激活约 8B，Decode 激活约 16B**。因为 Agent 场景「读上下文远多于写答案」，压低输入激活和 KV Cache 直接砍 Agent 运行成本。
- **核心架构拆解**：

| 模块 | 规格与配置 | 为什么这样设计 |
| --- | --- | --- |
| CED 主干 | 40 层 = 20 层 Causal Encoder + 20 层 Decoder；`hidden_size=5120`，64 个 Q 头，`head_dim=512`（超宽 Q 投影），`qk_rope_head_dim=64` | Decoder 的全局 KV 直接来自 Encoder 末端状态，而不是每层各自重算完整 KV；Prefill 走轻量编码路径（约 8B 激活），Decode 走完整解码路径（约 16B 激活） |
| MoE | 384 路由专家选 6 + 1 共享；`scoring_func: "sqrtsoftplus"`，`topk_method: "noaux_tc"`，`norm_topk_prob: true`，`routed_scaling_factor: 1.5`；`swiglu_limit: 10.0` | 极细粒度专家 + sqrtsoftplus 平滑打分；SwiGLU 限幅（±10）与极小 `rms_norm_eps`（`1e-20`）服务于大规模数值稳定性 |
| CSA2 注意力 | MLA 式压缩稀疏注意力（Compressed Sparse Attention 2）+ 128 token SWA；`compress_ratios` 控制各层 KV 压缩比（0 表示不压缩的锚点层）；`kv_source_layer_ids: [2, 8, 14, 20]` 跨层供给 KV；`index_source_layer_ids` 8 个层负责索引 | 三种层角色省算力：**Full**（生成 KV 与索引）、**Reindex**（复用来源层 KV、重选 Top-K）、**Reuse**（KV 和 Top-K 都复用）；Indexer 选 Top-512（先按 8 token 块粗选 2,048 候选块再精排）。成长中的全局 KV Cache 约 3.125 KiB/token（bf16 口径），相对上代 HBM 占用降至约 1/4 |
| Engram 条件记忆 | `engram_layer_ids: [1, 14]`，两张各约 3.84 亿行的表（共约 196B 参数）；最长 4-gram 哈希键（`engram_max_ngram_size=4`），`engram_n_heads=8`、`head_dim=256` | 把 2～4 个 token 组成的短语直接哈希查表取向量融合进隐藏态。总参数大但每 token 只读极少数行，推理时可放主机内存 / SSD 做稀疏 IO |
| 残差结构 | Single-Pass mHC：`hc_mult=4`（4 条残差流），`hc_sinkhorn_iters=20`、`hc_eps=1e-6` | 一次前向路径内完成 4 流输入混合与残差更新，Sinkhorn 行列归一化把混合矩阵约束为近似双随机矩阵，防止多流尺度漂移 |
| 位置编码 | YaRN：`factor=16`、`beta_fast=32`、`beta_slow=1`，从原始 65,536 外推到 1,048,576；`compress_rope_theta=160000` | 压缩 KV 通道用独立更大的 RoPE base 适配长距离，SWA 局部通道与压缩通道解耦 |
| 多模态与 DSpark | DeepSeek-ViT（32 层、hidden 1024、patch 14、3×3 pixel-unshuffle）+ 两层 Aligner；3 层 DSpark 草稿头（`num_nextn_predict_layers=3`，`dspark_block_size=5`，`dspark_markov_rank=256`，草稿头自带轻量 MoE：128 专家选 3） | 单图最多约 1,024 图像 token；DSpark 取主干第 37–39 层 hidden states 草拟 5 个 token，一次并行验证 |
| 后训练与版本演进 | 官方披露原代使用后训练 SFT、RL 与在线策略蒸馏（OPD）；1017 版强调自反馈 RL 缩短任务时间与输出长度；1214 版强化**并行工具调用**（并行读取多个文件、减少串行等待）与 Computer Use / 长程 Agent 能力 | 架构（低 Prefill 成本 + 极低 KV Cache）和后训练目标（更少交互轮次、并行工具调用）是一起设计的：第 9～10 周 Agentic RL 的「成本 $C_{\text{cost}}$」在模型层就被优化了 |

- **源码学习**：
  - HF `deepseek-ai/DeepSeek-V4.1-Flash` 的 `config.json`（注意区分原版与社区裁剪专家版：原版是 384 专家，`expert_remap.json` 是裁剪部署版才有的映射文件）。
  - Transformers / vLLM 对 `deepseek_v41`（CSA2、Engram、mHC、DSpark）的支持实现；分布式训练侧可参考 MindSpore HyperParallel 官方博客对 CSA2（CP/TP 下共享 KV 与离散 Top-K 重算一致性）和 Engram（CPU 常驻 FP32 表 + 稀疏查表去重搬运 + SparseAdam 优化器）的拆解——这两篇把训练侧工程难点写得非常透。
- **动手实验**：
  - 用 YaRN 公式手算 `factor=16, beta_fast=32, beta_slow=1` 对各频率维度的缩放系数，理解为什么高频（局部位置）几乎不动、低频（全局位置）做插值。
  - 写一个小脚本模拟 CSA2 的 Full / Reindex / Reuse 三种层在随机 Top-K 索引下的 KV Cache 总占用和读取次数，对比「每层独立 KV」省了多少显存。
  - 仿真 Engram 稀疏查表：构造 1 万行嵌入表，对一批文本算 2/3/4-gram 哈希并查表，统计「平均每 token 激活字节数」与「整表体积」的比值，解释为什么 Engram 适合放 SSD 而不适合按常规稠密层做张量并行切分。

#### 3.5 Qwen4-35B-A3B：唯一适合单机上手实测的混合架构 MoE

- **定位**：2026 年 12 月 4 日 Apache-2.0 开源，把 Qwen3.8-Flash-Next 的架构预览变成了带 day-0 全生态支持（Transformers、vLLM、SGLang、llama.cpp、MLX、**TRL**）的生产模型。它是本专项里**最适合拿来做真实前向、LoRA、GRPO 冒烟实验的底座**，但要注意官方命名「35B-A3B」只指主干。
- **核心架构拆解**（对照官方 README 与 `config.json`）：

| 模块 | 配置与数值 | 源码 / 实验观察点 |
| --- | --- | --- |
| 参数账本 | 35B 主干（每 token 激活约 3～3.8B）+ **20.5B PLE 表**（挂在第 2 解码层）+ 可选约 2B 单层混合 MTP 头 → 整包权重约 56～57.5B | 下载前看磁盘空间；部署时 PLE 支持 SSD 懒加载（mmap / lazy mode），不占常驻显存 |
| 40 层排布 | 10 组重复单元，每组 = 3 层 Gated DeltaNet + 1 层 QSA（每层后接 MoE） | 层号 3、7、11、…、39（按 0 起或 1 起口径在代码里核对）是全注意力稀疏层，其余是线性注意力 |
| Gated DeltaNet | 32 个 V 头、16 个 QK 头（GQA 式头配比）、头维 128；门控 + Delta Rule 更新递归状态 | 固定大小循环状态：无随序列增长的 KV Cache，但严格依赖上下文状态连续性 |
| QSA（Qwen Sparse Attention） | 16 Q 头 / 2 KV 头，头维 256；Indexer 为 4 个 query 头 + 1 个共享 key 头的 MQA：把历史按 **4 token 成组对 key 求平均**，最多选 **512 组**，展开成最多 **2,048 token**（外加未凑满一组的最新几个 token） | 与 DSA 的区别：DSA 是 token 级打分选 Top-K，QSA 先做 4-token 块平均做块级检索再在块内细读——索引成本更低 |
| MoE 与残差 | 256 路由专家选 8 + 1 共享，专家中间维仅 **512**（极细粒度）；**4 支路门控残差**：每 token 以 4 份 2,048 维隐藏流起步，每个注意力/MoE 前用学习门控（瓶颈秩 256）混合成单输入，处理后按流门控回流 | 和 mHC 对比读：都是多流残差，Qwen4 用低秩瓶颈门控混合，DeepSeek 用 Sinkhorn 双随机约束 |
| 位置与上下文 | 原生 1M（1,048,576）上下文；词表 248,320（padded）；`reasoning_effort` 四档：`off` / `low` / `high`（默认）/ `xhigh` | `off/low` 不一定省 token（简单档可能触发重试反而更长），做 RL 评测时要实测 |
| 视觉与 MTP | 27 层 ViT，patch 16×16、空间 2×2 合并成一个视觉 token；视频 2 fps 采样、相邻两帧配对做全注意力；可选 1 层混合 MTP（2B）草稿器 | 官方在 Apple Silicon + Q4 下实测 3 个草稿 token 提速约 22% |
| 后训练生态 | 官方模型页与生态配方直接给出 **TRL `AsyncGRPOTrainer` + LoRA** 示例；支持 `reasoning_effort` 通过 chat template 切换 | 社区反馈提示：这类混合架构 + PLE 做 GRPO 时容易过拟合（如路由/查表分布偏移），要用独立验证集和 KL 约束盯紧 |

- **与其他四个模型的关系**：它是「线性注意力 + 块级稀疏注意力 + 多流门控残差 + n-gram 记忆表 + MoE」五种技术的集大成者，看懂它之后回头看 Kimi K3.1-Pro（线性注意力 + token 级稀疏注意力 + LatentMoE）会觉得非常亲切。
- **源码学习**：
  - HF `Qwen/Qwen4-35B-A3B` 官方 README、HF Blog `Welcome Qwen 4` 与 `config.json`。
  - Transformers 中 Qwen4 建模源码（`modeling_qwen4*.py`）：重点看 Gated DeltaNet 的 `recurrent_state` 如何初始化/传递、QSA Indexer 的 `topk` 分组索引如何映射回原始 token 位置、4 支路门控残差的 `hidden_states` 张量形状（`[B, S, 4, D]` 还是合并维度）、PLE 的查表行索引生成。
  - TRL 官方 Qwen4 GRPO/LoRA 示例与 vLLM `qwen4` 启动参数（例如 `--speculative-config` 中 MTP 的 `index_share_for_mtp_iteration`）。
- **动手实验（本专项的重头实测，按硬件条件二选一）**：
  - **条件 A（有 H100 80GB / H200 141GB 或多卡资源）**：
    1. 用官方 FP8 / BF16 模型在 vLLM 或 Transformers 跑通推理，检查 `output_hidden_states` 确认残差流结构，统计开启/关闭 MTP 的吞吐差异与草稿接受率。
    2. 跑官方 TRL LoRA SFT 小样本（几百条即可）与一个最小 GRPO 步：重点验证三件事——① Packing 开关打开/关闭时，Gated DeltaNet 层是否正确重置了序列间 recurrent state（否则会跨样本串状态！）；② 观察训练初期 router 负载、KL、Entropy 曲线与 GRPO 过拟合现象；③ 尝试冻结 PLE 表 vs 解冻 PLE 表对显存和收敛的影响。
  - **条件 B（只有消费级显卡 / Mac）**：
    1. 拉取官方 `config.json`，按比例缩小（如 `num_hidden_layers=8`、保持 3:1 比例、`hidden_size` 与专家中间维缩小、PLE 表 vocab 缩小到 10 万），用随机初始化权重在 CPU/单卡跑通 `AutoModelForCausalLM`（或多模态类）前向，核对 QSA Top-K 索引范围、Gated DeltaNet 状态形状和 4 流残差维度。
    2. 如果有 32GB 以上统一内存 Mac，可用 GGUF + llama.cpp 的 PLE SSD 懒加载模式实测 Q4 推理速度与 PLE 磁盘 IO 占用。

### 4. 把五个模型串起来：四条核心技术路线对比

学完不要停留在「五张孤立的配置表」，要能回答下面四组路线之争：

| 问题 | 路线 A | 路线 B | 路线 C / 折中 | 后训练视角怎么选 |
| --- | --- | --- | --- | --- |
| 百万上下文怎么省钱 | **全 MLA/稀疏注意力压 KV**：GLM-5.3（MLA + DSA，Token 级 Top-2,048） | **线性注意力扛大头**：Kimi K3.1-Pro（69 KDA + 24 DSA）、Qwen4（3:1 DeltaNet + QSA） | **跨层共享 + 块检索 + 非对称输入输出**：DeepSeek V4.1 Flash（CED + CSA2） | 长轨迹 Rollout 并发数受 KV Cache 与状态缓存限制；线性注意力模型做 Prefix Caching、多轮续写和训练端重算时要格外小心 |
| 不堆激活参数怎么变聪明 | **加有效深度（循环）**：GLM-5.4（28 层共享跑两遍） | **加稀疏容量（MoE）**：Kimi 2.8T/104B、GLM 750B/40B、DeepSeek 552B | **加查表记忆（PLE/Engram）**：Qwen4（20.5B PLE）、DeepSeek（196B Engram） | 记忆型知识用查表/专家，推理链深度用循环或外显 CoT；RL 对 MoE 路由抖动敏感，对循环模型则体现为单 token 延迟与 token 效率的权衡 |
| 隐状态怎么传得更稳 | **多流残差 + 门控混合**：Qwen4（4 流低秩门控） | **多流残差 + Sinkhorn**：DeepSeek mHC、Kimi 块级注意力残差 | **单残差 + 跨轮 Damp Gate**：GLM-5.4 | 做 SFT 初始化检查（从 Base 转 SFT 的第一百步 Loss）和 LoRA 注入位置时，多流残差意味着 `o_proj`/`down_proj` 输出维度与挂载点要核对源码，不能照搬标准 LLaMA 层经验 |
| 推理加速组件与 RL 的关系 | **MTP 头随主模型附带**：GLM-5.3（1 层 MTP）、Qwen4（独立可选 2B MTP） | **DSpark 深度草稿头**：DeepSeek（3 层）、Kimi K3.1-Pro（5 层） | **API 内部协同优化**：GLM-5.4（循环 + 索引复用 + 算子融合） | RL 的 Rollout 端如果开投机解码，必须确认验证阶段的分布与主模型严格一致；每次大更新后草稿头接受率会下降，必要时要同步蒸馏/更新草稿头 |

### 5. 建议日程（10 个学习日，弹性嵌入 12 周主线）

每天仍按 4 小时模块分配（理论/资料 60 分钟、源码与 config 60 分钟、代码实验 90 分钟、记录复盘 30 分钟）。可集中两周完成，也可拆成 4 周、每周穿插 2～3 天完成。

| 学习日 | 主线任务 | 当日产出 |
| --- | --- | --- |
| 第 1 天 | 读横向总览表；补齐 MLA、MoE 路由（`noaux_tc` / sigmoid）两个共性模块；拉取 GLM-5.3 `config.json` | MLA vs GQA 的 KV Cache 计算表 |
| 第 2 天 | 精读 GLM-5.3：Transformer `glm_moe_dsa` 源码 + vLLM sparse indexer 实现；跑 8 层缩小版随机初始化模型 | GLM-5.3 参数与显存核算脚本、张量形状笔记 |
| 第 3 天 | 精读 GLM-5.4 官方技术页：Loop 层次图、Damp Gate、Two-Bank KV、索引复用；对照 5.3 找差异 | GLM-5.3 → 5.4 架构 diff 表 |
| 第 4 天 | 手写 `MiniLoopBlock`（共享层 ×2 + Damp Gate + 简化双路 KV）；跑残差范数与 KV 显存对比实验 | Loop 复现代码、对比曲线 |
| 第 5 天 | 精读 Kimi K3.1-Pro：模型卡 `config.json` + KDA / Gated DSA / LatentMoE 资料；算 1M 上下文缓存账 | K3.1 注意力层配比与缓存分析笔记 |
| 第 6 天 | 手写简化 DeltaNet（逐 token 递推 vs 分块并行），测 bf16/fp32 数值差；思考 MoE 路由对 RL 重要性采样的影响 | 线性注意力数值误差实验记录 |
| 第 7 天 | 精读 DeepSeek V4.1 Flash：CED 数据流、CSA2 三种模式、Engram、mHC、DSpark；对照 1017 / 1214 版本说明 | DeepSeek V4.1 架构卡片、YaRN 计算核对 |
| 第 8 天 | 精读 Qwen4-35B-A3B：官方 README + `config.json` + Transformers Qwen4 建模源码（DeltaNet 状态、QSA 分组索引、4 流残差、PLE） | Qwen4 源码阅读注释与数据流图 |
| 第 9 天 | Qwen4 实测日：按硬件条件执行「真实模型 LoRA/GRPO 冒烟 + Packing 状态隔离检查」或「缩小版 config 随机初始化前向 + GGUF/SSD 调研」 | 实验记录（显存、吞吐、Loss、异常） |
| 第 10 天 | 汇总五条技术路线对比表（补全自己的判断和实验证据）；完成架构与后训练关联总结；专项复盘 | 五模型对比终稿、专项总结报告 |

### 6. 专项产出与验收

- [ ] 一份自己核对过的五模型架构对照表（修正官方没写清或社区以讹传讹的参数，标注信息来源与快照日期）
- [ ] 五份模型架构卡片：每份包含「层次数据流图 + 关键 `config.json` 字段 → 张量形状 → 对 SFT / RL / Agentic RL 的具体影响」
- [ ] 核心参数与显存核算脚本（总参 / 激活参拆分、1M 上下文 KV Cache / 递归状态 / 稀疏索引缓存计算）
- [ ] 最小可运行复现代码三件套：`MiniLoopBlock`（含 Damp Gate 与索引复用）、简化 DeltaNet（递推 vs 并行前向误差对比）、稀疏 Indexer Top-K 选择与跨层复用模拟
- [ ] Qwen4-35B-A3B 专项实验报告：缩小版前向验证，或真实权重的 LoRA/GRPO 冒烟（必须包含 Packing 下线性注意力状态是否串样本的检查结论）

### 7. 资料与源码入口

| 模型 / 主题 | 入口 | 用途 |
| --- | --- | --- |
| GLM-5.4 官方文档 | https://docs.bigmodel.cn/cn/guide/models/glm-5.4 | Loop 结构图、Damp Gate / Two-Bank KV / 索引复用官方说明（权重未开源，以此为准） |
| GLM-5.3 模型卡与权重 | https://huggingface.co/zai-org/GLM-5.3 ；https://docs.bigmodel.cn/cn/guide/models/text/glm-5.3 | `config.json`、权重索引、`glm_moe_dsa` 参数核对（注意不要和 GLM-5.3-Flash 的 320B-A18B 线性注意力混合架构混淆） |
| Kimi K3.1-Pro 模型卡与权重 | https://huggingface.co/moonshotai/Kimi-K3.1-Pro （国内镜像：https://modelscope.cn/models/moonshotai/Kimi-K3.1-Pro ） | 官方架构参数表、MXFP4 QAT 说明、Chat Template 与 `reasoning_effort` 约定 |
| Kimi K3.1-Pro 推理实现参考 | https://www.amd.com/en/developer/resources/technical-articles/2026/kimi-k3-1-pro-on-amd-instinct-gpus.html | KDA、稀疏 MLA、LatentMoE、MXFP4 专家 GEMM、DSpark 草稿头的工程级拆解 |
| DeepSeek V4.1 Flash 模型卡 | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash | `config.json`（40 层 CED、384 专家、CSA2、Engram、mHC、DSpark） |
| DeepSeek V4.1 训练并行参考 | https://www.mindspore.cn/technology-blogs/zh/2026-11-17-2 | CSA2 跨层共享在 TP/CP/重计算下的处理、Engram 稀疏表存储与优化器、Single-Pass mHC |
| Qwen4-35B-A3B 模型卡与权重 | https://huggingface.co/Qwen/Qwen4-35B-A3B ；官方发布博客 https://huggingface.co/blog/qwen4 | `config.json`、PLE 卸载说明、MTP 配置、推理与微调（TRL GRPO）官方示例 |
| 第三方架构图对照（辅助） | https://sebastianraschka.com/llm-architecture-gallery/ | 各模型层次排布可视化速查（辅助理解，数值一律以官方 `config.json` 复核） |
