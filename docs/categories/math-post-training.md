---
hide:
  - toc
---

<div class="landing-page-marker" aria-hidden="true"></div>

# 从数学讲清 LLM

这个分类从模型结构、矩阵变换、概率分布与优化过程出发，重点回答 LLM 中的公式为什么成立，以及它们最终如何改变计算与生成行为。

[← 返回全部分类](index.md)

<div class="directory-list">
  <article class="directory-item">
    <div class="directory-item__meta">
      <time datetime="2026-07-28">2026.07.28</time>
      <span>模型结构</span>
    </div>
    <h2><a href="../../post-training/mla-decoupled-rope/">为什么 MLA 用不了传统 RoPE？</a></h2>
    <p>从 KV Cache、低秩压缩与矩阵吸收出发，推导传统 RoPE 为什么破坏高效 Decode，以及解耦 RoPE 如何保留位置能力。</p>
    <a href="../../post-training/mla-decoupled-rope/">阅读文章 →</a>
  </article>

  <article class="directory-item">
    <div class="directory-item__meta">
      <time datetime="2026-07-28">2026.07.28</time>
      <span>On-Policy Distillation</span>
    </div>
    <h2><a href="../../post-training/on-policy-distillation/">从固定示范到学生自身轨迹：理解 SFT 与 On-Policy Distillation</a></h2>
    <p>从 Prefix 来源与监督目标两个维度拆开 SFT、KD、GKD 与 OPSD，并补齐 KL 方向和训练系统实现。</p>
    <a href="../../post-training/on-policy-distillation/">阅读文章 →</a>
  </article>

  <article class="directory-item">
    <div class="directory-item__meta">
      <time datetime="2026-07-14">2026.07.14</time>
      <span>分布视角</span>
    </div>
    <h2><a href="../../post-training/distributional-view/">在分布视角下理解语言模型后训练</a></h2>
    <p>从“语言模型是一个序列分布”出发，将生成过程展开成自回归概率树，并在同一视角下理解 SFT、RL 与 OPD。</p>
    <a href="../../post-training/distributional-view/">阅读文章 →</a>
  </article>

  <article class="directory-item">
    <div class="directory-item__meta">
      <time datetime="2026-07-14">2026.07.14</time>
      <span>DPO</span>
    </div>
    <h2><a href="../../post-training/dpo-implicit-kl/">DPO 为什么只做偏好分类，却“自带” KL 约束？</a></h2>
    <p>从 KL-Regularized Reward Maximization 出发，推导最优策略、Reward 表达与 DPO Loss 之间的关系。</p>
    <a href="../../post-training/dpo-implicit-kl/">阅读文章 →</a>
  </article>
</div>
