# 从固定示范到学生自身轨迹：理解 SFT 与 On-Policy Distillation

> 关键词：SFT、Knowledge Distillation、Sequence-level KD、On-Policy Distillation、GKD、OPSD、Distribution Mismatch、Forward KL、Reverse KL、Rollout

本文从一个常见的简化理解开始：把 On-Policy Distillation（OPD）概括成“把 SFT 的独热标签换成 Teacher 的软标签”。这个说法只解释了监督信号，没有解释训练数据从哪里来。

对自回归模型来说，真正需要同时看的有两件事：

1. **Prefix 由谁产生**：固定数据、Teacher，还是 Student 当前策略；
2. **Target 是什么**：单个正确 Token、Teacher 的完整词表分布，还是任务 Reward。

OPD 的关键变化首先发生在第一项：Student 先生成自己的回答，Teacher 再沿着 Student 实际走过的 Prefix 提供 Token-level 分布。它训练的正是 Student 推理时容易访问到的状态，而不是一条提前准备好的标准轨迹。

> **先说结论：** OPD 可以理解成“Teacher 信号 + Student 状态分布”。Teacher 决定每个状态应该往哪里修，Student Rollout 决定哪些状态值得被修。前者提供稠密监督，后者缩小训练与推理之间的状态分布偏移。

---

## 一、先把几个概念拆开

### 1. Teacher、Student、Prefix 与 Rollout

- **Teacher Model**：提供监督信号的模型，通常参数冻结且能力更强。
- **Student Model**：接受训练并最终部署的模型。
- **Prefix**：当前 Token 之前已经存在的文本，例如 $x+A+B$。
- **Policy**：模型在给定 Prompt 和 Prefix 后输出的下一 Token 概率分布。
- **Rollout**：Student 从 Prompt 开始自回归采样，直到 EOS 或最大长度所形成的一条完整轨迹。
- **Logits**：LM Head 输出、Softmax 之前的全词表分数。
- **Hard Target**：只指定一个目标 Token，相当于独热标签。
- **Soft Target**：保留 Teacher 在整个词表上的概率分布。

给定 Prompt $x$ 和 Prefix $y_{<t}$，Student Policy 写成：

$$
\pi_\theta(\cdot\mid x,y_{<t}).
$$

$\theta$ 是 Student 的可训练参数，$\mathcal V$ 是词表，Policy 会为每个 $v\in\mathcal V$ 分配一个下一 Token 概率。

### 2. 几种训练方法到底差在哪里

| 方法 | Prefix 来源 | Target 来源 | Target 粒度 |
| --- | --- | --- | --- |
| SFT | 固定数据答案 | 数据集 | 单个 Token |
| Supervised Token-level KD | 固定数据答案 | Teacher | 完整词表分布 |
| Sequence-level KD | Teacher 生成答案 | Teacher 生成序列 | 单个 Token |
| On-Policy Distillation | Student 当前策略生成答案 | Teacher | 完整词表分布 |
| RL | Student 当前策略生成答案 | Reward / Advantage | 序列级或过程级标量 |

这里有两个容易混淆的地方。

第一，经典 Sequence-level KD 是让 Teacher 先生成一条完整回答，再把这条回答当作硬标签训练 Student。它的 Loss 形式与 SFT 一样，但示范答案来自 Teacher。

第二，DPO 是偏好优化方法，训练数据通常是 `chosen/rejected` Pair。它不属于上面按 Teacher Logits 进行分类的 Knowledge Distillation。

可以用下面这个记法快速区分：

$$
\boxed{\text{训练轨迹由谁产生}+\text{每个状态用什么信号监督}}
$$

只比较 Loss 名字，很容易把不同方法看成同一件事。

---

## 二、SFT 的固定轨迹与 Train-Inference Mismatch

### 1. SFT 在哪些状态上训练

假设一条训练数据是：

```text
Prompt: x
Response: A B C
```

Teacher Forcing 会构造三个训练状态：

$$
s_1=x,\qquad
s_2=x+A,\qquad
s_3=x+A+B.
$$

Student 分别学习：

$$
\pi_\theta(A\mid x),\qquad
\pi_\theta(B\mid x,A),\qquad
\pi_\theta(C\mid x,A,B).
$$

SFT Loss 为：

$$
\mathcal L_{\mathrm{SFT}}
=
-\sum_{t=1}^{T}
\log\pi_\theta(y_t^*\mid x,y_{<t}^*).
$$

$y^*$ 是固定示范答案。这个目标非常直接：在示范路径经过的每个 Prefix 上，提高目标 Token 的概率。

### 2. 推理时的 Prefix 不再由数据集保证

推理时，模型必须读取自己刚生成的 Token：

$$
\hat y_t\sim\pi_\theta(\cdot\mid x,\hat y_{<t}).
$$

一旦模型在早期生成了与示范不同的 Token，后面的状态可能变成：

$$
x+A+\hat B,
\qquad \hat B\neq B.
$$

这个 Prefix 在固定 SFT 数据中可能从未出现。模型接下来仍要继续生成，但训练时没有直接学习过“走到这里应该如何恢复”。前面的小偏差还可能继续改变后续 Prefix，形成误差累积。

这就是自回归模型常说的 **Train-Inference Distribution Mismatch**，也常被放在 Exposure Bias 的讨论中：

$$
d_{\mathrm{train}}(s)\neq d_{\pi_\theta}(s).
$$

$d_{\mathrm{train}}$ 表示固定数据覆盖的状态分布，$d_{\pi_\theta}$ 表示 Student 自己生成时实际访问的状态分布。

这里需要控制一下结论强度。SFT 并不会因此失效，大规模、高覆盖的数据仍然可以训练出很强的模型。这个问题说明的是：**固定示范主要教会模型如何沿正确路径前进，对 Student 自己容易进入的偏移状态覆盖较弱。**

### 3. 软标签没有自动解决状态分布偏移

Supervised Token-level KD 会在固定 Prefix 上匹配 Teacher 分布：

$$
D_{\mathrm{KL}}
\left(
\pi_T(\cdot\mid x,y_{<t}^*)
\Vert
\pi_\theta(\cdot\mid x,y_{<t}^*)
\right).
$$

相比独热标签，Teacher 的 Soft Target 会保留更多信息。例如 Teacher 可能同时认为“因此”“所以”“由此可得”都合理，而 SFT 数据只留下其中一个。

但是，只要 Prefix 仍来自固定数据，训练状态仍然由 $d_{\mathrm{train}}$ 决定。Soft Target 丰富了每个状态上的监督，却没有改变“训练会访问哪些状态”。

---

## 三、OPD 到底改变了什么

### 1. Student 先生成自己的轨迹

对于 Prompt $x$，先从当前 Student 采样：

$$
\hat y
\sim
\operatorname{sg}
\left(
\pi_\theta(\cdot\mid x)
\right).
$$

$\operatorname{sg}$ 表示 Stop Gradient：采样结果作为训练数据使用，但梯度不穿过离散采样过程。

假设 Student 生成：

$$
\hat y=(\hat y_1,\hat y_2,\ldots,\hat y_T).
$$

那么训练状态就是：

$$
(x,\hat y_{<1}),
(x,\hat y_{<2}),
\ldots,
(x,\hat y_{<T}).
$$

这些 Prefix 来自 Student 当前或近当前策略，因此更接近它真正推理时会访问的状态。

### 2. Teacher 沿 Student Prefix 给出分布

在第 $t$ 个位置，Teacher 和 Student 读取同一个 Student Prefix：

$$
P_t(v)
=
\pi_T(v\mid x,\hat y_{<t}),
$$

$$
Q_t(v)
=
\pi_\theta(v\mid x,\hat y_{<t}).
$$

$P_t$ 和 $Q_t$ 都是长度为 $|\mathcal V|$ 的完整词表分布。Teacher 不需要接受 Student 已经采样出的 $\hat y_t$ 作为唯一正确标签，而是告诉 Student：站在当前 Prefix 上，接下来哪些 Token 更合理。

### 3. 一个统一的 OPD 目标

使用通用分布差异 $D(P_t,Q_t)$，OPD 可以写成：

$$
\mathcal L_{\mathrm{OPD}}(\theta)
=
\mathbb E_{x\sim\mathcal D_X}
\mathbb E_{\hat y\sim\operatorname{sg}(\pi_\theta)}
\left[
\frac{
\sum_{t=1}^{|\hat y|}
m_tD(P_t,Q_t)
}{
\sum_t m_t
}
\right].
$$

逐项解释：

- $\mathcal D_X$：Prompt 数据集；
- $\hat y$：Student Rollout；
- $m_t$：Response Mask，决定第 $t$ 个位置是否参与训练；
- $D(P_t,Q_t)$：Teacher 与 Student 在当前 Prefix 上的 Token-level 蒸馏 Loss；
- 两层期望：先对不同 Prompt 求平均，再对 Student 可能生成的不同轨迹求平均。

这个公式看起来比 SFT 长，主线其实只有三步：

```text
Student 产生实际会访问的 Prefix
    -> Teacher 在这些 Prefix 上给出下一 Token 分布
    -> Student 重新 Forward 并拟合 Teacher
```

### 4. “On-policy”说的是数据，不是梯度估计

这里我认为最需要分清的是：On-policy 描述训练状态的来源，不代表必须使用策略梯度。

在 OPD 中，On-policy 表示：

> 训练 Prefix 来自 Student 当前或近当前策略。

它不表示：

- 必须使用 PPO、GRPO 或 Policy Gradient；
- Teacher 参与 Student 的采样；
- 梯度需要穿过 Rollout；
- 采样出的 Token 本身一定是正确答案。

OPD 通常把 Student Rollout 当作固定数据，在训练阶段对 Student Logits 做普通反向传播。因此，它具有 On-policy 的状态分布，但梯度形式仍然是分布匹配。

### 5. Teacher 为什么一定要看 Student Prefix

如果 Teacher 只在自己的正确轨迹上给标签，Student 仍然主要学习 Teacher 会访问的状态。让 Teacher 看 Student Prefix，监督才能落到 Student 的实际问题上：

- 错误发生前，Teacher 提供更合理的候选 Token；
- 错误发生后，Teacher 尝试给出恢复方向；
- Student 反复进入某类状态时，这类状态会反复得到监督。

当然，这建立在 Teacher 能理解 Student Prefix 的前提下。若 Prefix 已经严重损坏、上下文矛盾或超出 Teacher 能力范围，Teacher 分布也可能失去可信度，需要过滤轨迹或降低权重。

---

## 四、Forward KL、Reverse KL 与 JSD 怎么选

下面统一记：

$$
P(v)=\text{Teacher Probability},
\qquad
Q(v)=\text{Student Probability}.
$$

OPD 规定了训练状态来自 Student，没有规定必须使用哪一个 Divergence。不同方向的 KL 会给 Student 不同的分布压力。

### 1. Forward KL：Teacher 认可的模式尽量都覆盖

Forward KL 为：

$$
D_{\mathrm{KL}}(P\Vert Q)
=
\sum_{v\in\mathcal V}
P(v)\log\frac{P(v)}{Q(v)}.
$$

展开：

$$
D_{\mathrm{KL}}(P\Vert Q)
=
\sum_vP(v)\log P(v)
-
\sum_vP(v)\log Q(v).
$$

第一项与 Student 参数无关，真正产生梯度的是 Soft Cross Entropy：

$$
\mathcal L_{\mathrm{FWD}}
=
-\sum_vP(v)\log Q(v).
$$

设 Student Logit 为 $z_k$，则：

$$
\frac{\partial\mathcal L_{\mathrm{FWD}}}{\partial z_k}
=
Q(k)-P(k).
$$

这个梯度非常直观：

- $Q(k)<P(k)$：提高 Token $k$ 的 Logit；
- $Q(k)>P(k)$：降低 Token $k$ 的 Logit。

因此，Teacher 认为合理、但 Student 尚未覆盖的 Token，都会得到明确的提升信号。Forward KL 常被称为 **Mode-covering**。

严格来说，Softmax 输出通常大于零，所以工程中不会真的出现概率为零导致的无穷大；但是当 $Q(v)$ 极小时，$\log Q(v)$ 仍可能产生很大的 Loss 和梯度压力。

### 2. Reverse KL：集中到 Teacher 的高概率区域

Reverse KL 为：

$$
D_{\mathrm{KL}}(Q\Vert P)
=
\sum_vQ(v)\log\frac{Q(v)}{P(v)}.
$$

对 Student Logit $z_k$ 求导：

$$
\frac{\partial D_{\mathrm{KL}}(Q\Vert P)}{\partial z_k}
=
Q(k)
\left[
\log\frac{Q(k)}{P(k)}
-
D_{\mathrm{KL}}(Q\Vert P)
\right].
$$

最外层有一个 $Q(k)$。Student 本来几乎不选择的 Token，梯度也会很小；Student 已经给出较高概率、但 Teacher 不认可的 Token，会受到更强惩罚。

因此 Reverse KL 更倾向于从 Teacher 的多个可行模式中集中选择一部分，常被称为 **Mode-seeking**。它可能提高生成集中度，也可能降低多样性。

### 3. JSD：在两种压力之间留出缓冲

先定义混合分布：

$$
M_\beta
=
\beta P+(1-\beta)Q,
\qquad 0<\beta<1.
$$

广义 Jensen-Shannon Divergence 为：

$$
D_{\mathrm{JSD}(\beta)}(P\Vert Q)
=
\beta D_{\mathrm{KL}}(P\Vert M_\beta)
+
(1-\beta)D_{\mathrm{KL}}(Q\Vert M_\beta).
$$

它让 Teacher 和 Student 分别靠近混合分布，而不是让二者直接相除。其上界为：

$$
D_{\mathrm{JSD}(\beta)}(P\Vert Q)
\le
-\beta\log\beta
-(1-\beta)\log(1-\beta).
$$

当 $\beta=\frac12$ 时：

$$
D_{\mathrm{JSD}}\le\log2.
$$

有界并不意味着训练一定更好，但它能降低极端 Token 对单个 Batch 的支配程度。GKD 论文将 JSD 作为 Forward KL 与 Reverse KL 之间的可调选择。

### 4. Divergence 的选择原则

| Divergence | 主要行为 | 适合关注 | 主要风险 |
| --- | --- | --- | --- |
| Forward KL | 覆盖 Teacher 的高概率 Token | 知识迁移、保持多种合理表达 | Student 容量不足时负担较大 |
| Reverse KL | 聚焦 Teacher 的少数高概率模式 | 生成质量、集中度 | 多样性下降、Mode Collapse |
| JSD | 在覆盖与聚焦间折中 | 数值稳定、容量差距较大 | 多一个需要实验确定的 $\beta$ |

所以，不能只根据“OPD”这个名字判断 KL 方向。原始 GKD 框架允许使用 Forward KL、Reverse KL 或 JSD；后续 OPSD 工作则在其具体实验中采用了带 Pointwise Clipping 的 Forward KL。

---

## 五、OPD、GKD 与 OPSD 的边界

### 1. GKD 是一个更大的统一框架

Generalized Knowledge Distillation（GKD）同时允许：

1. 混合固定数据与 Student Rollout；
2. 自由选择 Teacher/Student 之间的 Divergence。

它的目标可以写成：

$$
\begin{aligned}
\mathcal L_{\mathrm{GKD}}
=
&(1-\lambda)
\mathbb E_{(x,y)\sim\mathcal D}
\left[
D(\pi_T,\pi_\theta)(y\mid x)
\right]\\
&+
\lambda
\mathbb E_{x\sim\mathcal D_X}
\mathbb E_{\hat y\sim\operatorname{sg}(\pi_\theta)}
\left[
D(\pi_T,\pi_\theta)(\hat y\mid x)
\right].
\end{aligned}
$$

$\lambda$ 是 Student Data Fraction：

- $\lambda=0$：完全使用固定数据；
- $0<\lambda<1$：固定数据与 Student Rollout 混合；
- $\lambda=1$：纯 On-policy Distillation。

因此，可以把 OPD 看成 GKD 中 Student Data Fraction 为 $1$ 的重要实例。

### 2. OPSD：同一个模型，用不同上下文扮演两种角色

On-Policy Self-Distillation（OPSD）继续去掉了独立大 Teacher。

Student 只看到问题：

$$
p_S(\cdot\mid x).
$$

Teacher 使用同一组模型参数，但额外看到经过验证的参考解答 $y^*$：

$$
p_T(\cdot\mid x,y^*).
$$

Student 先生成 $\hat y$，随后两种角色都读取 Student Prefix：

$$
p_S(\cdot\mid x,\hat y_{<t}),
$$

$$
p_T(\cdot\mid x,y^*,\hat y_{<t}).
$$

Teacher 借助 Privileged Information 对 Student 自己走过的轨迹进行解释和纠偏。

这里的 “Self” 指 Teacher 和 Student 来自同一模型，不表示两个分支都参与梯度更新。在一次训练 Step 内，Teacher 输出被 Stop Gradient，梯度只经过 Student Logits。由于二者共享参数，Student 更新后，下一 Step 的 Teacher 也会随之变化，所以它也不是一个全程固定的 Teacher Checkpoint。

### 3. 名称关系

| 名称 | Prefix | Teacher | 典型特点 |
| --- | --- | --- | --- |
| Supervised KD | 固定数据 | 独立 Teacher | 固定状态上的软标签 |
| Sequence-level KD | Teacher 序列 | 独立 Teacher | 把 Teacher 输出当硬标签 SFT |
| GKD | 固定数据与 Student 数据可混合 | 独立 Teacher | 统一数据比例与 Divergence |
| OPD | Student Rollout | 独立 Teacher | 在 Student 访问状态上蒸馏 |
| OPSD | Student Rollout | 同模型的特权上下文角色 | 无独立大 Teacher |

---

## 六、从公式落到训练系统

### 1. 完整数据流

```text
Prompt Batch
  -> Student Rollout
  -> Student Response / Prefixes
  -> Teacher Forward
  -> Teacher Full-vocab Distribution
  -> Student Training Forward
  -> Token-level Divergence
  -> Mask / Reduction
  -> Backward / Optimizer Step
  -> Weight Sync
  -> 下一批 Rollout
```

Rollout Worker、Teacher Worker 和 Trainer 可以部署在同一组 GPU，也可以拆分。拆分后吞吐更高，但会引入模型版本、通信和调度问题。

### 2. 为什么 Rollout 不反传，训练时还要重新 Forward

Rollout 通常运行在推理模式下：

- 使用 KV Cache；
- 不保存 Autograd Graph；
- 可能运行在 vLLM、SGLang 等独立推理引擎；
- 采样 Token 是离散操作；
- 长序列若保留完整计算图，显存成本很高。

因此，Rollout 只负责产生 Prefix。训练阶段需要使用这些 `input_ids` 重新执行 Student Forward，得到带梯度的 Student Logits，再计算 Distillation Loss。

这和 RL 系统中“生成轨迹”和“重算 Log Probability”分离的原因很接近：生成阶段追求吞吐，训练阶段追求可求导和参数一致性。

### 3. Tensor Shape

设：

- $B$：Batch Size；
- $T$：拼接 Prompt 与 Response 后的长度；
- $V$：Vocabulary Size。

| Tensor | Shape | 含义 |
| --- | --- | --- |
| `input_ids` | `[B, T]` | Prompt 与 Student Response |
| `attention_mask` | `[B, T]` | 过滤 Padding |
| `response_mask` | `[B, T-1]` | 只让目标 Response 位置参与 Loss |
| `teacher_logits` | `[B, T-1, V]` | Teacher 下一 Token Logits |
| `student_logits` | `[B, T-1, V]` | Student 下一 Token Logits |
| `token_divergence` | `[B, T-1]` | 每个位置的 KL / JSD |
| `loss` | `[]` | Mask 后归一化得到的标量 |

CausalLM 需要做一位 Shift：

```python
predict_logits = logits[:, :-1, :]
target_positions = input_ids[:, 1:]
```

第 $t$ 个 Logit 预测的是第 $t+1$ 个 Token。Prompt Token 通常只作为上下文，不计入 OPD Loss；Response Token、EOS 是否计入，需要由 `response_mask` 明确约定。

### 4. Full-vocab Logits 为什么昂贵

仅一份 BF16 Logits 的显存约为：

$$
M_{\mathrm{logits}}
=
B\times T\times V\times2\text{ Bytes}.
$$

例如：

$$
B=4,\qquad T=2048,\qquad V=150000.
$$

则一份 Logits 约为：

$$
4\times2048\times150000\times2
\approx2.29\text{ GiB}.
$$

Teacher 和 Student 同时保留完整 Logits 就超过 $4.5$ GiB，这还没有计算 Student Autograd Activations、Optimizer States 和中间 Softmax Tensor。

常见优化包括：

- Teacher 使用 `no_grad`，不保留反向图；
- 按 Token 或词表分块计算 KL；
- 在 Vocabulary Parallel 分片上计算局部和，再 All-Reduce 标量；
- Teacher 与 Student 分阶段执行，及时释放中间张量；
- 只保留 Top-k Teacher Logits，并为其余词表增加聚合桶。

Top-k Distillation 会改变原始 Full-vocab Divergence，因此属于近似，需要单独验证效果。

### 5. Rollout Freshness 与 Weight Sync

Student 每更新一次，Policy 就发生变化。如果 Rollout 使用很旧的模型版本：

$$
\hat y\sim\pi_{\theta_{\mathrm{old}}},
\qquad
\text{Loss 使用 }\pi_{\theta_{\mathrm{current}}},
$$

训练状态就不再严格 On-policy。

工程上至少应该记录：

- `policy_version`：生成轨迹时的模型版本；
- `rollout_age`：轨迹距离当前 Step 多久；
- `weight_sync_latency`：训练权重同步到 Rollout Engine 的耗时；
- `old_current_kl`：旧策略与当前策略在同一 Prefix 上的 KL。

允许少量 Policy Lag 可以提高流水线吞吐，但需要设置最大滞后阈值。超过阈值的 Rollout 应丢弃或降低权重。

### 6. Tokenizer 与 Template 一致性

Full-vocab KL 要求 Teacher 和 Student 的词表维度一一对应。因此最简单、最可靠的条件是：

- Tokenizer 相同；
- Vocabulary 相同；
- Chat Template 相同；
- BOS、EOS、PAD、Stop Token 语义相同；
- Prompt 与 Response 边界一致；
- 截断位置一致。

如果 Teacher 和 Student 使用不同 Tokenizer，两个词表上的概率无法直接逐项做 KL。此时需要词表映射、字符级对齐或退回 Sequence-level KD，工程复杂度和近似误差都会明显增加。

### 7. 常见失败模式与评测

| 失败模式 | 直接表现 | 优先检查 |
| --- | --- | --- |
| Mask / Shift 错位 | Loss 正常下降但生成无提升 | Response 边界与一位 Shift |
| Teacher Prefix 不一致 | KL 异常或监督含义错误 | 两侧实际输入 Token |
| Rollout 过旧 | 训练震荡、收益不稳定 | Policy Version Lag |
| Teacher 在错误 Prefix 上失稳 | Student 学到错误恢复方式 | Teacher 置信度与轨迹过滤 |
| 极端 Token 主导 Loss | 梯度尖峰、NaN | Per-token KL 与 Clipping |
| Full-vocab OOM | 长序列无法训练 | Chunked KL 与词表分片 |
| 熵快速坍缩 | 任务分数短期上升、泛化下降 | Divergence、Temperature、Entropy |

评测不能只看 Distillation Loss。至少需要同时观察：

- 任务指标：Accuracy、Pass@k、Reward 或业务成功率；
- 分布指标：Teacher/Student KL、Student Entropy；
- 生成指标：长度、重复率、格式合法率；
- 泛化指标：未见任务与未见 Prompt；
- 遗忘指标：通用 Benchmark 或原能力回归；
- 系统指标：Tokens/s、单 Step 时间、显存峰值与 Weight Sync 时间。

---

## 七、从分布视角理解 SFT、RL 与 OPD

### 1. 三种方法分别在改什么

| 方法 | 训练状态 | 更新信号 | 直观理解 |
| --- | --- | --- | --- |
| SFT | 固定示范 Prefix | 正确 Token | 把模型拉向外部示范路径 |
| RL | Student Rollout | Reward / Advantage | 把概率质量移向高 Reward 轨迹 |
| OPD | Student Rollout | Teacher Token Distribution | 在 Student 访问区域内匹配 Teacher |

更完整的序列分布推导可以参考[在分布视角下理解语言模型后训练](distributional-view.md)。这里最重要的区别仍然是：

$$
\boxed{\text{状态分布决定在哪里训练，监督信号决定往哪个方向训练}}
$$

### 2. OPD 为什么有时更容易保留原能力

OPD 的 Prefix 来自 Student 当前分布，直接梯度主要落在 Student 经常访问的区域。这可能让更新更贴近原模型已有的生成方式，减少固定外部数据带来的大幅分布拉动。

但“On-policy 一定减少遗忘”并不是定理。遗忘还会受到以下因素影响：

- Teacher 与 Student 差距；
- Divergence 方向；
- 学习率和训练步数；
- 是否混入通用数据；
- Teacher 是否在非目标能力上提供了错误信号；
- Student Rollout 是否覆盖原有能力。

因此，更准确的表述是：On-policy 状态分布提供了一种隐式的局部性，可能帮助保留已有行为，但仍需要回归评测确认。

### 3. Student 为什么可能超过 Teacher

Teacher 自己生成答案的成绩，不等于它在任意 Student Prefix 上提供局部分布监督的价值。Student 可能超过 Teacher，常见解释包括：

- Teacher 在 Student 真正会犯错的状态上提供了更针对性的纠偏；
- Soft Target 保留了多个合理下一 Token，而不是复制 Teacher 的一条贪心轨迹；
- Student 原有能力、参数化方式和归纳偏置仍然保留；
- 多轮 Rollout 聚合了 Teacher 在大量局部状态上的知识；
- 评测只覆盖某个任务区域，Student 可能在该区域形成更合适的分布。

这些都是可能机制，不代表 OPD 必然突破 Teacher 上限。Teacher 信号存在系统性偏差时，Student 也会继承甚至放大偏差。

### 4. OPD 没有真正解决长程 Credit Assignment

OPD 为每个 Token 提供稠密分布信号，确实比单个 Outcome Reward 更密集。但是 Teacher 在某个 Prefix 上给出的下一 Token 分布，只表示局部偏好，不等价于“这个 Token 对最终任务成功贡献了多少”。

所以：

- RL 的 Outcome Reward 信号稀疏、方差高，但直接对应任务目标；
- OPD 的 Token-level 信号稠密、优化稳定，但带有 Teacher Bias；
- Process Reward 尝试在中间步骤上提供更接近任务结果的监督；
- OPD 与 RL 可以组合，让 Teacher Distribution 负责局部引导，Reward 负责最终目标。

这里我主要是觉得，可以把它理解成一个信号三角：

$$
\boxed{
\text{信号密度}
\quad
\text{目标偏差}
\quad
\text{Credit Assignment}
}
$$

很难用一种监督同时把三项全部做到最好。

---

## 总结

1. SFT、KD 与 OPD 不能只按 Loss 区分，还要看 Prefix 和 Target 分别由谁产生；
2. 固定 SFT/KD 主要训练外部数据覆盖的状态，Student 推理时可能进入未被直接监督的 Prefix；
3. OPD 使用 Student Rollout 定义训练状态，再由 Teacher 提供完整词表分布；
4. On-policy 描述的是数据来源，不等同于 Policy Gradient，也不要求梯度穿过采样；
5. Forward KL、Reverse KL 与 JSD 都可以用于 OPD，它们分别偏向 Mode-covering、Mode-seeking 和折中；
6. GKD 统一了固定数据、Student 数据比例与 Divergence，OPSD 则让同一模型在特权上下文下充当 Teacher；
7. 工程上最关键的是 Rollout Freshness、Teacher/Student 输入一致性、Full-vocab Logits 成本和可信评测。

> **一句话总结：OPD 的价值不只在于 Teacher 给了软标签，更在于这些标签落在 Student 自己走过的路上。**

---

## 参考资料

1. [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
2. [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)
3. [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)
4. [Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://arxiv.org/abs/2601.18734)
5. [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://arxiv.org/abs/1011.0686)
6. [SFT, RL, and On-Policy Distillation Through a Distributional Lens](https://nrehiew.github.io/blog/sft_rl_opd/)

## 自测问题

1. 为什么 Soft Target 更丰富，却不一定解决 Train-Inference Distribution Mismatch？
2. OPD 中的 On-policy 具体描述哪一个分布？
3. 为什么 Student Rollout 阶段通常不保留计算图？
4. Forward KL 与 Reverse KL 对 Student 分布的压力有什么区别？
5. GKD 中的 $\lambda$ 控制什么，$\lambda=1$ 对应什么？
6. OPSD 的 Teacher 与 Student 为什么既是同一个模型，又不能让 Teacher 分支参与梯度？
7. 为什么 Token-level 稠密监督仍不能完全替代长程 Credit Assignment？
