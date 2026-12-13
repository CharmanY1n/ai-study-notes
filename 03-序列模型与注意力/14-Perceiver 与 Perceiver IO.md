# Perceiver 与 Perceiver IO

> [学习目录](../README.md) · 手记 14

## 为什么引入固定大小的 latent 数组

原页目标是用同一套核心架构处理图像、视频、音频和点云。高维输入直接做全注意力容易产生 $O(N^2)$ 开销，不同模态原本常用不同架构或预处理。

| 模态 | 手稿中的方案 |
|---|---|
| 图像 | ViT 用 $16\times16$ patch，把 $224\times224$ 图像切成 $(224/16)^2=196$ 个图像 token |
| 视频 | ViViT 使用时空 patch |
| 音频 | AST 用 spectrogram（频谱图）加 patch |
| 点云 | 原记“PointNet 用最远点采样”，更准确地说是 [PointNet++ 的分层采样](https://arxiv.org/pdf/1706.02413) |

## 原图流程与复杂度

`输入 N×d_in → 输入交叉注意力 → L×d 潜变量 → 多层潜变量自注意力 → 潜变量 → 输出头`

1. **提取信息**。可学习的初始 latent 数组作为 $Q$，长度 $L$ 固定（手稿举例 $512\times d$）。输入作为 $K,V$ 的来源，形状 $N\times d_{\rm in}$。每个 latent 从整个输入加权收集信息。注意力主项为 $O(NLd)$。
2. **内部处理**。在 latent 上做多层 self-attention，每层主项 $O(L^2d)$。固定 $L$ 且 $L\ll N$ 时避免输入长度的平方开销。中间处理与模态关系较小。
3. **输出**。原 Perceiver 分类时对 latent 全局池化再接分类头。Perceiver IO 在输出侧再加一次 cross-attention。

**核对**　原页说“Q、K、V 尺寸不一样”。查询数和键数可以不同，投影后 Q、K 的每头点积维度须一致，K、V 的序列长度须一致。

## 编码和参数

- 傅里叶位置特征直接计算。对位置 $p$ 取 $[\sin(f_1p),\cos(f_1p),\sin(f_2p),\cos(f_2p),\ldots]$，$f_i$ 为不同频率。多维坐标逐维独立编码后拼接。
- 初始 latent 是 $L$ 个可学习向量，可用高斯随机数初始化。
- **纠正**　原记“cross-attention 和 self-attention 共享权重”。[原论文的权重共享](https://proceedings.mlr.press/v139/jaegle21a/jaegle21a.pdf)指迭代时对应模块之间复用参数，并非把交叉注意力和自注意力强行绑定成同一组参数。

## Perceiver IO 的输出查询

原记“原 Perceiver 只能做分类，不够通用”。准确地说，原有全局池化输出头适合分类，不便直接输出任意结构。[Perceiver IO](https://arxiv.org/abs/2107.14795) 引入 $M$ 个可学习或任务指定的查询（$M\times d$），以 latent 为 K、V 的来源，可按需求输出。例如 $M=1$ 做分类，$M$ 等于目标 token 数时做逐位置语言预测。

`任意结构输入 → 输入交叉注意力 → latent 自注意力处理 → 输出交叉注意力 → 任意结构输出`

**后续关联**　手稿列出 BLIP-2 的 Q-Former（旁注“Perceiver IO 的 encoder”）、Flamingo、DALL·E 2。[Q-Former](https://arxiv.org/pdf/2301.12597) 与之共享可学习查询的思路，有自己的结构和训练目标。Flamingo 使用 Perceiver Resampler。手稿未指定 DALL·E 2 对应模块，此处仅保留为关联阅读，不据此认定直接沿用。
