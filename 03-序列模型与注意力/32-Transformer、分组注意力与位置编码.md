# Transformer、分组注意力与位置编码

> [学习目录](../README.md) · 手记 32

**第二批手稿**　05、06、12

## 从序列到注意力

Transformer 去掉 RNN 的逐位置隐藏状态依赖。已知输入的各位置可以并行计算，自回归推理的新 token 仍有先后依赖。CNN 需通过多层卷积扩大感受野，全局自注意力一层就能连接所有可见位置。

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V.
$$

Q 表示“找什么”，K 给出可以查询的特征，V 提供实际内容。自注意力的三者来自同一序列，有各自的投影。分数决定各位置权重。缩放推导见 [点积与维度](../01-线性代数/06-点积与内积.md)。

- 原始 Encoder–Decoder 中，编码器提取上下文特征，解码器自回归生成，并通过交叉注意力读编码器。
- BERT 代表纯 Encoder，双向注意力偏理解。GPT 代表纯 Decoder，因果注意力偏生成。T5 是 Encoder–Decoder 的 seq2seq 示例。
- **纠正**　手稿把 Gemma 与 T5 同列。[原始文本 Gemma](https://arxiv.org/html/2403.08295v1) 属于 decoder-only。具体衍生架构要分版本。
- 手稿说“万物都是 token”。ViT 对图像 patch 编码，视频可用时空 patch，VLA 可用 action token，也可采用连续动作头。

## MHA、GQA 和 MQA

多头注意力可在不同子空间学习不同关系。手稿举例某个头可能关注指代、另一个关注特定关系。**核对**　各头没有预设且固定的语义分工。

设输入形状为 $[B,S,D]$，每头维度 $d$。Q 投影并重排为 $[B,S,H_q,d]$，再 `transpose(1, 2)` 得 $[B,H_q,S,d]$，方便按头并行矩阵乘法。K、V 按 $H_{kv}$ 同样处理。各头输出沿末维拼接，此时仍按头分块，最后的 $W_O$ 做线性融合。

| 形式 | KV 头数 | 同长度同精度的 KV 存储 |
|---|---|---|
| MHA | $H_{kv}=H_q$ | 基准，每个查询头有自己的 KV 头 |
| GQA | $1<H_{kv}<H_q$ | 多个查询头共用一组 KV，降到基准的 $H_{kv}/H_q$ |
| MQA | $H_{kv}=1$ | 所有查询头共享一组，最省缓存，可能牺牲表达能力 |

简单 GQA 可用 `K.repeat_interleave(Hq // Hkv, dim=1)`，V 同理，要求头数整除。高效 CUDA 实现可由查询头索引对应 KV 头，避免实际复制。**核对**　FlashAttention 的具体支持与实现有关。参见 [GQA 论文](https://arxiv.org/abs/2305.13245)和 [缓存算例](../07-大模型训练与推理/33-vLLM%20推理加速与%20KV%20Cache.md)。

## 因果掩码与训练一致性

标准因果注意力只允许 $j\le i$。手稿上三角从对角线上方第一条开始，True 的位置写为负无穷，在 softmax 后概率为 0。这样教师强制训练也不会偷看未来答案。

```python
import torch

def causal_weights(scores):
    # 方阵 scores 形如 [B, H, S, S]，已除以 sqrt(d_k)
    s = scores.shape[-1]
    future = torch.triu(torch.ones(s, s, dtype=torch.bool,
                                   device=scores.device), diagonal=1)
    return scores.masked_fill(future, float("-inf")).softmax(dim=-1)
```

**补充**　这里的 True 是 `masked_fill` 要替换的位置。其他 API 对布尔 mask 的定义可能相反。带 KV Cache 的非方阵还需计入历史位置偏移。

## 为什么要编码顺序

并行计算本身不提供词序。原例“你打我”和“我打你”使用同一组词，顺序改变了意思。原记“没有位置编码就失去语序”，更精确地说，无位置特征、无掩码的自注意力对排列等变，因果掩码本身也携带部分顺序信息。

### 正余弦绝对位置

令 $p=0,1,\ldots$，$i=0,\ldots,d_{\rm model}/2-1$，$\omega_i=10000^{-2i/d_{\rm model}}$。

$$
PE(p,2i)=\sin(p\omega_i),\qquad PE(p,2i+1)=\cos(p\omega_i).
$$

输出在 $[-1,1]$，由公式生成，无需学习。原页提到唯一性和相对位置，可由多频率区分位置，并用加法公式理解固定偏移的线性关系。

$$
\sin(a+b)=\sin a\cos b+\cos a\sin b,\quad
\cos(a+b)=\cos a\cos b-\sin a\sin b.
$$

**纠正**　原记“每个位置当成一个词表”“未见过绝对高维数值，MLP 处理不了”。查表式可学习位置嵌入与固定 sin/cos 不同。固定公式可算更长位置，但模型未必适应超出训练范围的相位组合。单频周期性会破坏简单距离单调性，不能据此推断所有频率同时碰撞。

### ALiBi

在 softmax 前给各头加距离惩罚，不改 token embedding。下三角可见位置用 $-m_h|i-j|$，未来仍为 $-\infty$。原记 $q_i^Tk_j-m_h|i-j|$ 省略缩放。各头使用固定、通常按几何序列分布的不同正斜率。手稿取 $m=1,S=4$，得到下面的偏置矩阵。

$$
M=\begin{pmatrix}0&-\infty&-\infty&-\infty\\-1&0&-\infty&-\infty\\-2&-1&0&-\infty\\-3&-2&-1&0\end{pmatrix}.
$$

[ALiBi](https://arxiv.org/abs/2108.12409) 给近期位置更强先验，距离很远时权重可能趋近零。手稿用“第 1 段定义人名，第 100 段才指代它”说明远程信息仍可能关键。

### RoPE

把 Q、K 的维度按对分组。位置 $m,n$ 分别旋转 $m\theta,n\theta$，利用 $R_m^TR_n=R_{n-m}$，有 $(R_mq)^T(R_nk)=q^TR_{n-m}k$。奇偶维可拆开与 sin、cos 逐元素计算。**核对**　相对位置决定旋转部分，内积还取决于内容，不是仅由距离决定。

原页问“RoPE 为什么更好”。它把相对位置引入点积，允许内容与位置共同影响注意力，没有 ALiBi 固定线性衰减这一限制。原始 RoPE 长度外推仍可能退化。把位置或角度除以 2 是扩展约两倍上下文的插值直觉，需要验证或继续训练，不能“无损无限扩展”。参见 [RoFormer](https://arxiv.org/abs/2104.09864) 和 [位置插值](https://arxiv.org/abs/2306.15595)。

## LLaMA 风格改动

- 对照原始 Transformer 的 Post-LayerNorm，采用 Pre-RMSNorm。$\operatorname{RMSNorm}(x)=g\odot x/\sqrt{\frac1d\sum_i x_i^2+\epsilon}$，$g$ 为可学习缩放。LayerNorm 计算均值并中心化，再按方差归一化。RMSNorm 省去显式中心化，可能减少访存和计算，具体收益由内核决定。
- 残差和归一化有助于梯度传播与训练稳定。SwiGLU 用 `gate = SiLU(W1(x))`、`up = W2(x)`、`inter = gate * up`、`output = W3(inter)` 动态调节信息流。手稿“多个门控对比中困惑度最好”属于实验观察，不能据此保证任何设置都优于 ReLU 或 GELU。
- 用 RoPE 编码位置，常见实现的 Q、K、V、O 及前馈投影不带 bias。
- 原记“改进 BPE，OOV 拆成 byte-level，不产生 UNK”。[原始 LLaMA](https://arxiv.org/abs/2302.13971) 使用 SentencePiece BPE 并为未知字符回退到字节编码，不能把不同代的 tokenizer 完全等同。
