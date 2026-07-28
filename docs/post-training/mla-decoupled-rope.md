# 为什么 MLA 用不了传统 RoPE：从 KV Cache、矩阵吸收到解耦位置通道

我最开始看到“MLA 与传统 RoPE 不兼容”时，第一反应是：RoPE 只是对 Q/K 做旋转，MLA 只是把 K/V 压到低维，两个操作为什么会冲突？

真正把公式展开以后，我发现问题并不发生在“能不能旋转”这一层。传统 RoPE 当然可以放进 MLA，Attention 也仍然能算。代价在 Decode：每个历史位置都有自己的旋转矩阵，原本可以一次完成的 Key 矩阵吸收失去了跨位置复用，推理系统只能缓存完整 Key，或者在每一步重新恢复全部历史 Key。

所以这篇笔记沿着一条我认为最容易理解的主线展开：

```text
KV Cache 为什么昂贵
  -> MLA 为什么要缓存 latent
  -> latent 为什么还需要矩阵吸收
  -> 传统 RoPE 如何让 absorbed query 依赖历史位置
  -> 解耦 RoPE 如何保住内容压缩与位置信息
```

## 0. 先把词和公式读法统一

### 0.1 Attention 在做什么

- **Token**：模型处理文本的基本单位。
- **隐藏状态 $\mathbf h_t$**：第 $t$ 个 Token 进入当前 Attention 层时的向量表示。
- **Attention**：当前 Token 先判断每个历史位置有多重要，再按这个重要程度读取并汇总历史信息。
- **Query / Key / Value，简称 Q/K/V**：Query 表示“当前要找什么”，Key 表示“历史位置能否匹配”，Value 表示“匹配后读取什么内容”。
- **Attention Score**：Query 与 Key 的点积，分数越高，当前 Token 越应该关注该历史位置。
- **Softmax**：把一组 Score 变成和为 1 的权重。
- **Mask**：把不允许关注的位置分数压到极小，例如自回归模型不能看到未来 Token。
- **Head**：一套独立的 Q/K/V 投影。`per-head` 就是“每个 Head 各有一份”。

### 0.2 本文几种 Attention

- **MHA，Multi-Head Attention**：每个 Query Head 都有独立 K/V。
- **MQA，Multi-Query Attention**：多个 Query Head 共用一组 K/V。
- **GQA，Grouped-Query Attention**：多个 Query Head 分组，每组共用一组 K/V。
- **MLA，Multi-head Latent Attention**：不直接缓存完整 K/V，而是缓存一份 K/V 共享的压缩向量。
- **KV Cache**：推理时保存历史 Token 的 K/V 或其压缩表示，避免下一步重复计算。
- **RoPE，Rotary Position Embedding**：在 Q/K 上执行位置相关的旋转，让点积带上相对位置信息。
- **NoPE**：不施加位置编码。本文的 Content/NoPE 通道负责内容匹配，Position/RoPE 通道负责位置匹配。

### 0.3 推理与压缩术语

- **自回归生成**：模型每次只生成一个 Token，下一个 Token 依赖前面已经出现的内容。
- **Prompt**：开始生成前，用户提供给模型的输入 Token 序列。
- **Sequence**：按先后顺序排列的一串 Token；**Batch**：一次并行处理的多条 Sequence。
- **Layer**：模型中重复堆叠的一层计算模块，Attention 是其中的核心部分。
- **Prefill**：一次并行处理完整 Prompt，并写入第一批 KV Cache。
- **Decode**：之后每次只生成一个新 Token，并读取全部历史 Cache。
- **Projection**：线性投影，也就是用矩阵把一个向量映射到另一个维度。
- **Down Projection**：从高维压到低维；**Up Projection**：从低维恢复到较高维。
- **Low-rank / 低秩压缩**：用较小的中间维度保存主要信息。
- **latent**：低秩压缩后的中间向量。本文的 KV latent 记为 $\mathbf c^{KV}$。
- **矩阵吸收**：利用等价变形，把原本对每个历史 K/V 执行的固定矩阵，移到当前 Query 或聚合结果一侧，只计算一次。
- **naive MLA**：先恢复完整 K/V，再按普通 Attention 计算。
- **absorbed MLA**：不恢复历史 K/V，直接在 latent 空间计算的高效路径。

### 0.4 公式怎么读

- **标量**是一个数，**向量**是一维数组，**矩阵**是二维数组。
- 粗体小写字母，如 $\mathbf q$：向量；大写 $W,R$：矩阵。
- $t$：当前 Query 的位置；$j$：某个历史 Key 的位置；$i$：第几个 Head。
- 上标 $C,R,KV$ 是 Content、RoPE、Key/Value 的标签，不是乘方。
- $W^{D}$、$W^{U}$ 中的 $D/U$ 分别表示 Down/Up Projection。
- $T$ 写在向量或矩阵右上角时表示转置，例如 $\mathbf q^T\mathbf k$ 是点积。
- $\sum_j$ 表示对所有历史位置 $j$ 求和；$[\mathbf a;\mathbf b]$ 表示把两个向量按最后一维拼接。
- $W\in\mathbb R^{a\times b}$ 表示 $W$ 接收 $b$ 维向量，输出 $a$ 维向量。
- **Tensor / 张量**：多维数组；**Shape** 就是各维度的大小，例如 `[B, S, H, d]`。

> **先说我的结论：**
>
> MLA 并非数学上“不能计算传统 RoPE”。真正的问题是：传统 RoPE 会让 Content Key 的上投影与每个历史位置绑定，同一个 Query 无法只做一次矩阵吸收后扫描全部 KV latent。强行保留传统做法，要么缓存完整的 per-head Key，要么每个 Decode Step 重建全部历史 Key。解耦 RoPE 将内容和位置拆成两条通道：内容通道继续压缩和吸收，较小的位置通道单独使用 RoPE，最后将两个 Score 相加。

---

## 一、问题从 KV Cache 开始

### 1. Prefill 和 Decode 在算什么

自回归生成分为两个阶段：

- **Prefill**：Prompt 中所有 Token 一次并行前向，计算每层的 K/V；
- **Decode**：每次只新增一个 Token，但新 Query 要和全部历史 Key 做 Attention。

历史 Token 的 K/V 只依赖当时的隐藏状态和固定参数，后续不会变化。因此不需要每一步重新计算，而是直接缓存，这就是 KV Cache。

先把公式里的字母拆开：

| 字母 | 含义 |
| --- | --- |
| $B$ | Batch Size，一次并行推理多少条序列 |
| $L$ | Layer 数，模型有多少层 Attention |
| $S$ | 已缓存的 Sequence Length，每条序列有多少个历史 Token |
| $H$ | Attention Head 数 |
| $d_k,d_v$ | 每个 Head 的 Key、Value 维度 |
| $p$ | 每个缓存元素占多少 Bytes，例如 BF16 为 2 Bytes |
| $M_{\mathrm{MHA}}$ | 整个 MHA KV Cache 占用的 Bytes |

标准 MHA 的 KV Cache 为：

$$
M_{\mathrm{MHA}}
=
B\times L\times S\times H\times(d_k+d_v)\times p
$$

就是：

1. $B\times L\times S$：一共有多少个“序列-层-历史位置”；
2. 再乘 $H$：每个位置有多少组 K/V；
3. 再乘 $(d_k+d_v)$：每组 K/V 有多少个元素；
4. 最后乘 $p$：从元素数换算成 Bytes。

每多生成一个 Token，每层都要新增 $H\times(d_k+d_v)$ 个元素。上下文、Batch、层数变大时，Cache 会线性增长；Decode 又需要不断读取整段历史 Cache。显存容量决定“能放多少 Cache”，显存带宽决定“每秒能读多少 Cache”，两者都可能成为瓶颈。

### 2. MHA、MQA、GQA 与 MLA 的区别

下面的 $G$ 是 GQA 的 K/V 分组数；$d_c$ 是 MLA 的 KV latent 维度；$d_R$ 是位置 Key 维度。

| 方法           | 每 Token、每层缓存             | 如何减少 Cache                  | 核心特点                        |
| ------------ | ------------------------ | --------------------------- | --------------------------- |
| MHA          | $H\times(d_k+d_v)$       | 不压缩                         | 每个 Query Head 有独立 K/V       |
| MQA          | $d_k+d_v$                | 全部 Head 共享一组 K/V            | Cache 最小，但 K/V 共享最强         |
| GQA          | $G\times(d_k+d_v)$，$G<H$ | 每组 Query Head 共享 K/V        | 在 MHA 与 MQA 之间折中            |
| Absorbed MLA | $d_c+d_R$                | K/V 联合压成 latent，再单独缓存位置 Key | 可从共享 latent 恢复不同 Head 的内容表示 |

MQA/GQA 主要减少 K/V Head 数；MLA 改变缓存对象：不缓存每个 Head 的完整 K/V，而缓存一个联合低秩表示。

---

## 二、MLA 如何压缩 KV Cache

### 1. 统一符号

| 符号                    | Shape   | 含义                                           |
| --------------------- | ------- | -------------------------------------------- |
| $d$                   | 标量      | 模型隐藏维度                                       |
| $d_c$                 | 标量      | KV latent 的维度，下标小写 $c$ 表示 compressed         |
| $d_q$                 | 标量      | Query latent 的维度                             |
| $d_C$                 | 标量      | 每个 Head 的 Content Q/K 维度，上标大写 $C$ 表示 Content |
| $d_V$                 | 标量      | 每个 Head 的 Value 维度                           |
| $d_R$                 | 标量      | RoPE 位置通道维度                                  |
| $\mathbf h_t$         | $[d]$   | 第 $t$ 个 Token 的层输入                           |
| $\mathbf c_t^{KV}$    | $[d_c]$ | K/V 共享的低秩 latent                             |
| $\mathbf q_{t,i}^{C}$ | $[d_C]$ | 第 $i$ 个 Head 的内容 Query                       |
| $\mathbf k_{t,i}^{C}$ | $[d_C]$ | 第 $i$ 个 Head 的内容 Key                         |
| $\mathbf v_{t,i}$     | $[d_V]$ | 第 $i$ 个 Head 的 Value                         |
| $\mathbf q_{t,i}^{R}$ | $[d_R]$ | 第 $i$ 个 Head 的位置 Query                       |
| $\mathbf k_t^{R}$     | $[d_R]$ | Head 共享的位置 Key                               |

注意区分 $d_c$ 和 $d_C$：前者是压缩空间维度，后者是每个 Head 的内容空间维度。

对应矩阵：

$$
W^{DKV}\in\mathbb R^{d_c\times d},
\quad
W_i^{UK}\in\mathbb R^{d_C\times d_c},
\quad
W_i^{UV}\in\mathbb R^{d_V\times d_c}.
$$

矩阵名字直接按动作读：

- $W^{DKV}$：把 $d$ 维隐藏状态 Down Projection 到 $d_c$ 维 KV latent；
- $W_i^{UK}$：把 $d_c$ 维 latent Up Projection 为第 $i$ 个 Head 的 $d_C$ 维 Content Key；
- $W_i^{UV}$：把 $d_c$ 维 latent Up Projection 为第 $i$ 个 Head 的 $d_V$ 维 Value；
- 没有下标 $i$ 的 $W^{DKV}$ 由所有 Head 共用，带下标 $i$ 的两个上投影按 Head 独立。

### 2. K/V 联合低秩压缩

MLA 先把隐藏状态压缩为一个较小向量：

$$
\mathbf c_t^{KV}=W^{DKV}\mathbf h_t
$$

Shape 顺着矩阵乘法走：

$$
[d_c,d]\times[d]\rightarrow[d_c].
$$

再由每个 Head 独立的上投影恢复 Content Key 和 Value：

$$
\mathbf k_{t,i}^{C}=W_i^{UK}\mathbf c_t^{KV},
\qquad
\mathbf v_{t,i}=W_i^{UV}\mathbf c_t^{KV}
$$

对应 Shape：

$$
[d_C,d_c]\times[d_c]\rightarrow[d_C],
\qquad
[d_V,d_c]\times[d_c]\rightarrow[d_V].
$$

直观理解：

- $\mathbf c_t^{KV}$ 是该 Token 在本层留给未来 Token 的压缩信息；
- $W_i^{UK}$ 负责从同一份信息中读取第 $i$ 个 Head 需要的 Key；
- $W_i^{UV}$ 负责读取第 $i$ 个 Head 需要的 Value；
- 不同 Head 的上投影不同，所以“共享 latent”不等于“所有 Head 拿到相同 K/V”。

这里的 Low-rank 是一个信息瓶颈：$d_c$ 比完整 K/V 小，模型必须把后续真正有用的信息压进这 $d_c$ 维。它与 LoRA（Low-Rank Adaptation，低秩适配）形式相似，但目的不同：LoRA 用低秩增量更新权重，MLA 用低维 latent 压缩推理状态。

### 3. Query 侧压缩不是本文主矛盾

Query 也可以先做低秩投影：

$$
\mathbf c_t^Q=W^{DQ}\mathbf h_t,
\qquad
\mathbf q_{t,i}=W_i^{UQ}\mathbf c_t^Q.
$$

其中：

$$
W^{DQ}\in\mathbb R^{d_q\times d},
\qquad
W_i^{UQ}\in\mathbb R^{(d_C+d_R)\times d_q}.
$$

$\mathbf c_t^Q\in\mathbb R^{d_q}$ 是 Query latent，$\mathbf q_{t,i}$ 是第 $i$ 个 Head 的完整 Query，后面会切成 $d_C$ 维内容部分和 $d_R$ 维位置部分。

但 Query 只属于当前计算，不进入历史 Cache。Query 压缩影响参数量和当前步骤的中间张量，KV 压缩才直接决定历史 Cache 大小。后文为简化推导，直接从 $\mathbf q_{t,i}$ 开始。

---

## 三、矩阵吸收为什么关键

只把 K/V 压到 latent 还不够。若每次 Decode 都先把全部历史 latent 恢复成完整 K/V，再做普通 Attention，缓存虽然小了，重建计算和内存访问仍然很重。

我认为 MLA 最关键的一步其实是矩阵吸收：**历史只保存 latent，当前 Query 先完成一次等价变换，随后直接扫描全部历史 latent。** 这样压缩才真正转化成 Decode 阶段的容量和带宽收益。

### 1. Key 上投影吸收到 Query

先不考虑位置编码。定义：

- $s_{t,j,i}^{C}$：第 $i$ 个 Head 中，当前位置 $t$ 对历史位置 $j$ 的 Content Score，是一个标量；
- $\mathbf q_{t,i}^{C},\mathbf k_{j,i}^{C}\in\mathbb R^{d_C}$；
- $\mathbf q^T\mathbf k$：两个等长向量的点积。

Content Score 为：

$$
\begin{aligned}
s_{t,j,i}^{C}
&=(\mathbf q_{t,i}^{C})^T\mathbf k_{j,i}^{C}\\
&=(\mathbf q_{t,i}^{C})^TW_i^{UK}\mathbf c_j^{KV}\\
&=((W_i^{UK})^T\mathbf q_{t,i}^{C})^T\mathbf c_j^{KV}.
\end{aligned}
$$

定义：

$$
\widehat{\mathbf q}_{t,i}^{C}
=(W_i^{UK})^T\mathbf q_{t,i}^{C}
\in\mathbb R^{d_c}.
$$

帽子 $\widehat{\mathbf q}$ 只表示“吸收过 $W_i^{UK}$ 的 Query”。它的 Shape 变化是：

$$
[d_c,d_C]\times[d_C]\rightarrow[d_c].
$$

于是：

$$
s_{t,j,i}^{C}
=(\widehat{\mathbf q}_{t,i}^{C})^T\mathbf c_j^{KV}.
$$

这一步只用了矩阵乘法结合律，也就是可以改变括号位置，但没有交换矩阵顺序。关键是 $\widehat{\mathbf q}_{t,i}^{C}$ 与历史位置 $j$ 无关：

1. 当前 Query 只变换一次；
2. 变换后的 Query 直接与所有 $\mathbf c_j^{KV}$ 点积；
3. 历史 Content Key 不需要恢复和缓存。

> **矩阵吸收：把原本施加在每个历史 Key 上的固定投影，等价地移到当前 Query 一侧，只计算一次。**

### 2. Value 上投影移到加权求和之后

设：

- $a_{t,j,i}$：Softmax 后，Head $i$ 从位置 $t$ 分给历史位置 $j$ 的权重，满足 $\sum_j a_{t,j,i}=1$；
- $\mathbf o_{t,i}\in\mathbb R^{d_V}$：该 Head 读取完所有历史 Value 后的输出；
- $\sum_j$：把所有历史位置的 Value 按权重相加。

于是：

$$
\begin{aligned}
\mathbf o_{t,i}
&=\sum_j a_{t,j,i}\mathbf v_{j,i}\\
&=\sum_j a_{t,j,i}W_i^{UV}\mathbf c_j^{KV}\\
&=W_i^{UV}
\left(
\sum_j a_{t,j,i}\mathbf c_j^{KV}
\right).
\end{aligned}
$$

因为线性投影满足“先逐个投影再求和 = 先求和再投影”，所以可以先在 $d_c$ 维 latent 空间聚合历史信息，再执行一次 $W_i^{UV}$，不用为每个历史 Token 恢复 Value。

若该 Head 的 Output Projection 为 $W_i^O\in\mathbb R^{d\times d_V}$，它负责把 $d_V$ 维 Head 输出映射回 $d$ 维模型空间。最终还可写成：

$$
W_i^O\mathbf o_{t,i}
=
(W_i^OW_i^{UV})
\left(
\sum_j a_{t,j,i}\mathbf c_j^{KV}
\right).
$$

也就是可以预先把 $W_i^O$ 和 $W_i^{UV}$ 乘成一个矩阵，推理时少做一次独立投影，这里简称“融合”。

### 3. Naive MLA 与 Absorbed MLA

| 对比 | Naive MLA | Absorbed MLA |
| --- | --- | --- |
| 历史缓存 | 重建后的完整 per-head K/V | KV latent，外加位置 Key |
| Score 空间 | Head 的完整 Key 空间 | latent 内容空间 + 小位置空间 |
| 是否恢复全部历史 K/V | 是 | 否 |
| 用途 | 结构清晰，用于核对结果 | 高效 Decode |

所以“模型用了 MLA”与“推理时真正使用 latent cache”是两件事。具体实现仍要看底层计算分支和缓存分支。

---

## 四、传统 RoPE 的数学原理

### 1. RoPE 本质上是分组二维旋转

RoPE 把 Q/K 的维度两两分组。先看一组二维向量：

- $m$：第几组二维维度；
- $\theta_m$：这一组的旋转频率；
- $t\theta_m$：位置 $t$ 对应的旋转角度；
- $R(t\theta_m)$：把这一组二维向量旋转 $t\theta_m$ 的矩阵；
- $\cos,\sin$：分别决定旋转后保留原方向和转向另一维的比例。

第 $m$ 组在位置 $t$ 的旋转为：

$$
R(t\theta_m)
=
\begin{bmatrix}
\cos(t\theta_m) & -\sin(t\theta_m)\\
\sin(t\theta_m) & \cos(t\theta_m)
\end{bmatrix}
\in\mathbb R^{2\times2}.
$$

把所有二维旋转组合起来，得到完整旋转矩阵 $R_t$。每一组只旋转自己的两维，不与其他组混合：

$$
\widetilde{\mathbf q}_t=R_t\mathbf q_t,
\qquad
\widetilde{\mathbf k}_j=R_j\mathbf k_j.
$$

波浪号 $\widetilde{\mathbf q},\widetilde{\mathbf k}$ 表示“已经施加 RoPE 的向量”；$R_t,R_j$ 分别使用 Query 位置 $t$ 和 Key 位置 $j$。

RoPE 只作用于 Q/K，因为位置关系要影响“看谁”的 Attention Score；Value 承载被读取的内容，不需要直接旋转。

### 2. 为什么点积只依赖相对位置

旋转矩阵是正交矩阵，意思是它只改变方向，不改变向量长度，而且转置就是逆变换：

$$
R_t^T=R_{-t},
\qquad
R_t^TR_j=R_{j-t}.
$$

第一式表示“旋转 $t$ 再反向旋转 $t$”会回到原向量；第二式表示“先按 $j$ 旋转，再抵消 $t$ 的旋转”，最终只剩相对位移 $j-t$。

因此：

$$
\begin{aligned}
\widetilde{\mathbf q}_t^T\widetilde{\mathbf k}_j
&=(R_t\mathbf q_t)^T(R_j\mathbf k_j)\\
&=\mathbf q_t^TR_t^TR_j\mathbf k_j\\
&=\mathbf q_t^TR_{j-t}\mathbf k_j.
\end{aligned}
$$

Q/K 各自编码绝对位置 $t,j$，点积中留下的是相对距离 $j-t$。这就是 RoPE 的核心。

标准 MHA 中的路径是：

- $W^Q,W^K,W^V$：分别从隐藏状态生成 Q/K/V 的投影矩阵；
- `RoPE(t)`：按位置 $t$ 旋转；
- 箭头 `->`：表示数据依次经过这些计算。

```text
h_t
├─ W^Q -> q_t -> RoPE(t) -> q_t^R
├─ W^K -> k_t -> RoPE(t) -> k_t^R -> K Cache
└─ W^V -> v_t                         -> V Cache
```

这里缓存完整、已经旋转过的 Key 很自然，因为 MHA 原本就要缓存完整 per-head Key。

---

## 五、传统 RoPE 在哪里破坏 MLA


### 1. 把传统 RoPE 直接放在 Content Key 上

MLA 的 Content Key 为：

$$
\mathbf k_{j,i}^{C}=W_i^{UK}\mathbf c_j^{KV}.
$$

这里 $R_t,R_j\in\mathbb R^{d_C\times d_C}$，分别在 $d_C$ 维 Content 空间中按位置 $t,j$ 旋转；$s_{t,j,i}$ 是旋转后得到的完整 Attention Score。

若像标准 MHA 一样，对完整 Content Query/Key 施加 RoPE：

$$
\begin{aligned}
s_{t,j,i}
&=(R_t\mathbf q_{t,i}^{C})^T
  (R_jW_i^{UK}\mathbf c_j^{KV})\\
&=(\mathbf q_{t,i}^{C})^T
  R_t^TR_jW_i^{UK}\mathbf c_j^{KV}\\
&=\left(
  (W_i^{UK})^TR_j^TR_t\mathbf q_{t,i}^{C}
  \right)^T
  \mathbf c_j^{KV}.
\end{aligned}
$$

第一行右半部分 $R_jW_i^{UK}\mathbf c_j^{KV}$ 要从右往左读：先把 latent 恢复为 Content Key，再按历史位置 $j$ 旋转。最后一行则把这些矩阵转到 Query 一侧。

看最后一行。若还想与 latent $\mathbf c_j^{KV}$ 点积，吸收到 Query 侧的向量必须是：

$$
\widehat{\mathbf q}_{t,j,i}
=(W_i^{UK})^TR_j^TR_t\mathbf q_{t,i}^{C}
$$

它多了下标 $j$。

### 2. 真正的冲突：Absorbed Query 依赖历史位置

无 RoPE 时：

$$
\widehat{\mathbf q}_{t,i}^{C}
=(W_i^{UK})^T\mathbf q_{t,i}^{C}.
$$

当前 Query 变换一次，就能扫描全部历史 latent。

传统 RoPE 下：

$$
\widehat{\mathbf q}_{t,j,i}
=(W_i^{UK})^TR_j^TR_t\mathbf q_{t,i}^{C}.
$$

每个历史位置 $j$ 都有不同的 $R_j$，因此同一个 Query 面对每个历史 Token 都需要不同变换。原来的一次矩阵乘法，变成了随历史长度增长的一组位置相关变换。

问题不在结合律。上面的等式完全满足结合律。问题是：**被吸收的算子不再是固定权重，而包含依赖历史位置的 $R_j$。**

也不能简单写成“让 RoPE 穿过 $W_i^{UK}$”。这里：

$$
R_j\in\mathbb R^{d_C\times d_C},
\qquad
W_i^{UK}\in\mathbb R^{d_C\times d_c}.
$$

若希望在 latent 空间找到另一个旋转 $\bar R_j\in\mathbb R^{d_c\times d_c}$，需要：

$$
R_jW_i^{UK}=W_i^{UK}\bar R_j.
$$

横线 $\bar{\phantom R}$ 在这里只表示“假设存在的 latent 空间旋转”。上式要求：先恢复 Key 再旋转，必须始终等价于先旋转 latent 再恢复 Key。$W_i^{UK}$ 通常是行列维度不同的矩形矩阵，训练时也没有加入上述结构约束，因此一般找不到统一的 $\bar R_j$。

### 3. 强行保留传统 RoPE 的代价

| 方案         | Cache                       | Decode 计算             | 结果              |
| ---------- | --------------------------- | --------------------- | --------------- |
| 缓存完整旋转 Key | 至少增加 $H\times d_C$ 个 Key 元素 | 当前 Query 可直接读 Cache   | 丢掉大部分 Key 压缩收益  |
| 每步重建历史 Key | 仍可只存 latent                 | 每一步对全部历史 Token 上投影并旋转 | 计算量和带宽随历史长度显著增加 |
| 解耦 RoPE    | $d_c+d_R$                   | 内容吸收 + 小位置点积          | 保留 MLA 的主要收益    |

所以“MLA 用不了传统 RoPE”的准确含义是：

> **传统 RoPE 可以算，但无法直接保留“只缓存 latent，并用一个 absorbed query 扫描全部历史”的高效路径。**

---

## 六、解耦 RoPE 如何解决

我的理解是，解耦 RoPE 做了一次职责拆分：让内容通道继续承担低秩压缩与矩阵吸收，再单独留出一个较小的位置通道执行 RoPE。

### 1. Content / NoPE 通道

内容通道不施加 RoPE：

$$
\mathbf q_{t,i}^{C}\in\mathbb R^{d_C},
\qquad
\mathbf k_{j,i}^{C}
=W_i^{UK}\mathbf c_j^{KV}.
$$

因此仍可吸收：

$$
(\mathbf q_{t,i}^{C})^T\mathbf k_{j,i}^{C}
=
\left((W_i^{UK})^T\mathbf q_{t,i}^{C}\right)^T
\mathbf c_j^{KV}.
$$

这条通道负责内容相关性，例如“当前 Token 应该关注哪段语义信息”。

### 2. Position / RoPE 通道

另开一个较小的位置子空间。DeepSeek MLA 的位置 Query 从 Query latent $\mathbf c_t^Q$ 产生，位置 Key 直接从隐藏状态 $\mathbf h_j$ 产生。先定义两个投影：

$$
W_i^{QR}\in\mathbb R^{d_R\times d_q},
\qquad
W^{KR}\in\mathbb R^{d_R\times d}.
$$

$W_i^{QR}$ 为每个 Head 生成位置 Query；$W^{KR}$ 由所有 Head 共用，生成位置 Key。再施加 RoPE：

$$
\mathbf q_{t,i}^{R}
=R_tW_i^{QR}\mathbf c_t^Q,
\qquad
\mathbf k_j^{R}
=R_jW^{KR}\mathbf h_j.
$$

两式都从右往左读：Query latent 或隐藏状态先投影到 $d_R$ 维位置空间，再按 Token 位置旋转。Query 侧低秩压缩主要减少训练激活和参数开销，位置 Key 仍然需要按历史位置缓存。

位置 Key $\mathbf k_j^R$ 可以在 Head 间共享，所以 Cache 不带 $H$ 倍放大。每个 Head 有自己的位置 Query，但都与同一个位置 Key 比较。

### 3. 两条通道直接拼接

定义：

$$
\mathbf q_{t,i}
=
[\mathbf q_{t,i}^{C};\mathbf q_{t,i}^{R}],
\qquad
\mathbf k_{j,i}
=
[\mathbf k_{j,i}^{C};\mathbf k_j^{R}].
$$

拼接向量的点积天然分成两项：

$$
\begin{aligned}
\mathbf q_{t,i}^T\mathbf k_{j,i}
&=
(\mathbf q_{t,i}^{C})^T\mathbf k_{j,i}^{C}
+
(\mathbf q_{t,i}^{R})^T\mathbf k_j^{R}\\
&=
\left((W_i^{UK})^T\mathbf q_{t,i}^{C}\right)^T
\mathbf c_j^{KV}
+
(\mathbf q_{t,i}^{R})^T\mathbf k_j^{R}\\
&=
s_{t,j,i}^{C}+s_{t,j,i}^{R}.
\end{aligned}
$$

这里 $s_{t,j,i}^{C}$ 是 Content Score，$s_{t,j,i}^{R}$ 是 Position Score。两项先相加，再一起缩放、加 Mask、做 Softmax：

$$
a_{t,j,i}
=
\operatorname{softmax}_j
\left(
\frac{
s_{t,j,i}^{C}+s_{t,j,i}^{R}
}{
\sqrt{d_C+d_R}
}
\right).
$$

$\operatorname{softmax}_j$ 表示沿历史位置 $j$ 归一化；除以 $\sqrt{d_C+d_R}$ 是为了避免点积随总维度增大而数值过大。为突出主线，公式中省略了 Mask。

Content 通道保留矩阵吸收，Position 通道保留相对位置信息，两者互不破坏。

### 4. Decode 最终缓存什么

```text
每层、每个历史 Token
├─ c_j^KV  [d_c]   # 内容与 Value 的联合 latent
└─ k_j^R   [d_R]   # 已施加 RoPE 的共享位置 Key
```

因此：

$$
M_{\mathrm{MLA}}
=
B\times L\times S\times(d_c+d_R)\times p
$$

含义与前面的 MHA 公式一致，只是每个历史 Token 的缓存对象从 $H$ 组完整 K/V 变成了一份 $d_c$ 维 latent 和一份 $d_R$ 维位置 Key。

对比 MHA：

$$
\frac{M_{\mathrm{MLA}}}{M_{\mathrm{MHA}}}
=
\frac{d_c+d_R}{H\times(d_C+d_R+d_V)}.
$$

分子是 MLA 每 Token、每层缓存的元素数；分母是 MHA 对应的元素数。比值越小，Cache 压缩越明显。

举一个只用于理解公式的例子：

$$
H=16,\quad
d_C=128,\quad
d_R=64,\quad
d_V=128,\quad
d_c=512.
$$

则每 Token、每层：

$$
\text{MHA}=16\times(128+64+128)=5120
$$

$$
\text{MLA}=512+64=576.
$$

仅比较缓存元素数，约缩小 $8.9$ 倍。BF16 是每个元素 2 Bytes 的数值格式，$1\text{ KiB}=1024\text{ Bytes}$，所以上述两者分别约为 $10\text{ KiB}$ 与 $1.125\text{ KiB}$。真实模型的比例取决于具体维度和推理实现。

---

## 七、从公式对应到代码

### 1. Tensor Shape 全流程

代码里沿用以下字母：

- $B$：Batch Size；$T$：当前这次前向包含的 Token 数；$S$：历史 Cache 长度；
- $H$：Head 数；$d,d_c,d_C,d_R$ 与前文一致；
- Shape 里的 `T` 是一个维度名，写在矩阵右上角的 $T$ 才表示转置；
- Shape 中的 `1` 表示位置 Key 只有一组，由所有 Head 共享。

| Tensor | Shape | 含义 |
| --- | --- | --- |
| `x` | `[B, T, d]` | Attention 输入 |
| `q_nope` | `[B, T, H, d_C]` | 未施加 RoPE 的 Content Query |
| `q_pe` | `[B, T, H, d_R]` | 施加 RoPE 的 Position Query |
| `kv` | `[B, T, d_c]` | KV latent |
| `k_pe` | `[B, T, 1, d_R]` | Head 共享的位置 Key |
| `kv_cache` | `[B, S, d_c]` | 历史 KV latent |
| `pe_cache` | `[B, S, d_R]` | 历史位置 Key |
| `scores` | `[B, T, H, S]` | 内容分数与位置分数之和 |

### 2. DeepSeek-V3 官方代码在做什么

官方 `inference/model.py` 中的主线可以直接对应到前面的公式：

| 代码对象 | 数学对象 | 作用 |
| --- | --- | --- |
| `wq` 或 `wq_a -> wq_b` | Query 投影 | 直接生成 Query，或先降维再升维 |
| `q_nope` | $\mathbf q^C$ | 内容通道，不执行 RoPE |
| `q_pe` | $\mathbf q^R$ | 位置通道，执行 RoPE |
| `wkv_a` 输出的 `kv` | $\mathbf c^{KV}$ | K/V 联合 latent |
| `wkv_a` 输出的 `k_pe` | $\mathbf k^R$ | 共享位置 Key，执行 RoPE |
| `wkv_b` 的 Key 分块 | $W^{UK}$ | naive 时恢复 Key；absorbed 时变换 Query |
| `wkv_b` 的 Value 分块 | $W^{UV}$ | naive 时恢复 Value；absorbed 时在聚合后恢复 |
| `kv_cache` | 历史 $\mathbf c_j^{KV}$ | 内容 latent Cache |
| `pe_cache` | 历史 $\mathbf k_j^R$ | 位置 Key Cache |

官方实现有两条分支：

1. `naive`：先用 `wkv_b` 恢复 `k_nope` 和 `v`，缓存完整 `k_cache/v_cache`；
2. `absorbed`：用 `wkv_b` 的 Key 分块把 `q_nope` 变到 latent 维度，缓存 `kv_cache/pe_cache`，在 latent 聚合后再用 Value 分块恢复输出。

变量名里，`nope` 表示不使用位置编码，`pe` 表示 Position Embedding；后缀 `_a/_b` 分别对应低秩投影的前后两段。

代码使用 `torch.einsum` 表达张量乘法：

- 字符串中的每个字母代表一维：`b/t/h/s` 分别是 Batch、当前 Token、Head、历史位置，`k/c/r/v` 分别是 Content、latent、RoPE、Value 维度；
- 两个输入中相同的字母表示对应维度要对齐；
- 输入中出现、输出中消失的字母会被求和，这就是点积或加权聚合。

其核心计算可简化成：

```python
# q_nope: [B, T, H, d_C]
# W_uk:    [H, d_C, d_c]
# kv_cache:[B, S, d_c]
# q_pe:    [B, T, H, d_R]
# pe_cache:[B, S, d_R]
# W_uv:    [H, d_V, d_c]

q_abs = torch.einsum("bthk,hkc->bthc", q_nope, W_uk)

content_score = torch.einsum("bthc,bsc->bths", q_abs, kv_cache)
position_score = torch.einsum("bthr,bsr->bths", q_pe, pe_cache)

score = (content_score + position_score) / math.sqrt(d_C + d_R)
attn = score.softmax(dim=-1)

# 先在 latent 空间聚合，再恢复 Value
latent_out = torch.einsum("bths,bsc->bthc", attn, kv_cache)
value_out = torch.einsum("bthc,hvc->bthv", latent_out, W_uv)
```

`q_abs` 是吸收后的 Query，`attn` 是 Softmax 权重，`latent_out` 是加权后的 latent，`value_out` 是恢复到 $d_V$ 维后的 Head 输出。

### 3. 用最小代码验证矩阵吸收

下面只验证无 RoPE Content 通道中，naive 与 absorbed 的分数和输出等价：

- `randn`：生成指定 Shape 的随机张量；
- `manual_seed(0)`：固定随机数，保证每次运行结果一致；
- `math.sqrt`：开平方，用于 Attention Score 缩放；
- `softmax(dim=-1)`：沿最后一维，也就是历史位置维度归一化；
- `assert_close`：检查两条计算路径的结果在浮点误差内相等。

```python
import math
import torch

torch.manual_seed(0)

B, H, S = 2, 4, 7
d_c, d_C, d_V = 8, 6, 5

latent = torch.randn(B, S, d_c)
query = torch.randn(B, H, d_C)
W_uk = torch.randn(H, d_C, d_c)
W_uv = torch.randn(H, d_V, d_c)

# naive: 为历史 Token 恢复完整 K
key = torch.einsum("hkc,bsc->bhsk", W_uk, latent)
score_naive = torch.einsum("bhk,bhsk->bhs", query, key)

# absorbed: 把 K 上投影移到当前 Query
query_abs = torch.einsum("hkc,bhk->bhc", W_uk, query)
score_abs = torch.einsum("bhc,bsc->bhs", query_abs, latent)

torch.testing.assert_close(score_naive, score_abs)

attn = (score_naive / math.sqrt(d_C)).softmax(dim=-1)

# naive: 恢复全部历史 V 后加权
value = torch.einsum("hvc,bsc->bhsv", W_uv, latent)
out_naive = torch.einsum("bhs,bhsv->bhv", attn, value)

# absorbed: 先聚合 latent，再恢复一次 V
latent_out = torch.einsum("bhs,bsc->bhc", attn, latent)
out_abs = torch.einsum("hvc,bhc->bhv", W_uv, latent_out)

torch.testing.assert_close(out_naive, out_abs)
```

这段验证说明：矩阵吸收没有近似，也没有改变 Attention 结果；它只是改变计算顺序。真实实现还会加入数值稳定和硬件效率相关的步骤，但不改变本文的等价关系。

### 4. 三个常见维度错误

1. 把 `q_nope` 吸收到 latent 后，最后一维应从 $d_C$ 变为 $d_c$；
2. `k_pe` 在 Head 间共享，缓存通常没有 $H$ 这一维；
3. Softmax 前的缩放系数按完整 Q/K 维度 $d_C+d_R$ 计算，而不是只按 latent 维度 $d_c$。

---

## 八、常见误解

### 误解 1：MLA 就是对 K 和 V 分别做 LoRA

MLA 的 K/V 共享同一个 latent，目标是减少推理状态；LoRA 的目标是用低秩权重增量做参数高效微调。两者都出现低秩矩阵，但对象和用途不同。

### 误解 2：传统 RoPE 会让 MLA 完全无法计算

可以计算。只要恢复并缓存完整 Key，或每步重建全部历史 Key，Attention 仍然成立。失去的是 latent cache 和统一矩阵吸收带来的高效 Decode。

### 误解 3：冲突来自矩阵乘法不满足结合律

结合律始终成立。冲突来自 $R_j$ 依赖历史位置，使吸收后的 Query 也依赖 $j$。这是一项“无法对全部历史位置复用”的问题。

### 误解 4：把 RoPE 直接施加在 latent 上不就行了

这并不等价于在每个 Head 的完整 Content Key 上施加传统 RoPE。要等价，需要存在满足

$$
R_jW_i^{UK}=W_i^{UK}\bar R_j
$$

的 latent 旋转，而且要兼容所有 Head 的投影。一般学习得到的 $W_i^{UK}$ 不具备这种结构；同一 latent 还承担 Value 信息，直接旋转也会改变 Value 语义。

### 误解 5：解耦 RoPE 就是不要位置编码

不是。它把位置编码集中到独立的 $d_R$ 维通道。内容分数和位置分数共同进入同一个 Softmax。

### 误解 6：位置 Key 仍要按 Head 缓存

DeepSeek MLA 的位置 Key 在 Head 间共享，缓存大小是 $d_R$，不是 $H\times d_R$。Query 侧仍可为每个 Head 生成独立位置 Query。

### 误解 7：所有 MLA 实现都会缓存 latent

架构支持不代表推理实现一定启用。官方代码同时保留 naive 与 absorbed 分支：前者缓存完整 K/V，后者才缓存 `kv_cache + pe_cache`。

---

## 总结

1. MHA 每层每 Token 缓存 $H\times(d_k+d_v)$ 个元素，长上下文 Decode 的容量和带宽成本很高；
2. MLA 用 $\mathbf c^{KV}$ 联合表示 K/V，再通过 Key、Value 两侧的矩阵吸收，避免恢复全部历史 K/V；
3. 传统 RoPE 把位置相关的 $R_j$ 插入 Content Key 路径，使 absorbed query 依赖每个历史位置 $j$；
4. 解耦 RoPE 把内容与位置拆成两条通道，最终只缓存 $\mathbf c_j^{KV}$ 和共享的 $\mathbf k_j^R$。

> **一句话总结：我理解的核心矛盾，是传统 RoPE 让 absorbed query 带上了历史位置 $j$；解耦 RoPE 用一条很小的位置通道，把内容通道的一次吸收和跨位置复用保了下来。**

---

## 参考资料

### 一手资料

1. [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)
2. [DeepSeek-V2 官方仓库](https://github.com/deepseek-ai/DeepSeek-V2)
3. [DeepSeek-V3 官方 MLA 推理实现](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)

### 基础论文

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
3. [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)
4. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)

## 自测问题

1. 为什么只做 KV 低秩压缩，还不足以保证 Decode 高效？
2. 无 RoPE 时，$W_i^{UK}$ 为什么可以吸收到 Query 一侧？
3. 加入传统 RoPE 后，absorbed query 为什么多出历史位置下标 $j$？
4. 为什么不能笼统地说“RoPE 与低秩矩阵不满足结合律”？
5. 解耦 RoPE 中，Content/NoPE 与 Position/RoPE 通道分别缓存什么？
6. 官方代码的 naive 与 absorbed 分支，最本质的区别是什么？
