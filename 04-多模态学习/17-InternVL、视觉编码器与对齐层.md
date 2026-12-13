# InternVL、视觉编码器与对齐层

> [学习目录](../README.md) · 手记 17

## InternVL 如何处理高分辨率

视觉编码器使用 InternViT。先根据原图长宽比选择一个近似比例的 tile 网格，整体 resize，再按 $448\times448$ 切块，每个 tile 送入 InternViT。

**原例**　原图 $1100\times900$，假设选 $3\times2$ 网格，则调整为 $(3\times448)\times(2\times448)=1344\times896$，分为 6 块。原草图画成两列三行。**核对**　若按宽×高记，文字对应三列两行。选哪种比例依赖候选网格和块数限制，$1100/900\approx1.22$，并不必然选 1.5。

| 左上 | 中上 | 右上 |
|---|---|---|
| 左下 | 中下 | 右下 |

原记“Pixel shuffle”，即对 ViT 输出做空间重排和下采样，合并相邻 patch feature，再映射到 LLM 维度。**术语核对**　按 [InternVL 2.5 报告](https://arxiv.org/pdf/2412.05271)，这个方向为 pixel unshuffle，空间位置减少、通道增加，每块从 1024 个视觉 token 变为 256 个。

## 视觉编码器和图文训练

目标是把原图转成包含语义的 token。

- **ViT** 是架构。切固定大小的 patch，映射为 embedding，加位置编码，再输入 Transformer Encoder。
- **CLIP** 是图文对比预训练范式。对一个 batch 的 $N$ 对图文，图像和所有文本比较，文本也和所有图像比较。提高匹配对相似度，降低不匹配对相似度。原记 $L=\frac12\sum_i(L_i^{图\to文}+L_i^{文\to图})$。若单项为未平均的交叉熵，按样本平均还需除以 $N$。批内负样本数量随 batch 增长，常受益于较大的 batch。
- **零样本能力**来自大规模图文数据和图文共享语义空间。普通分类可把 car、red 编成 0、1 这样的类别编号。CLIP 用文本表征联系“车”的视觉特征和“红色”的视觉属性，接触过相关概念后可能组合出“红色的车”。**核对**　这是直觉例子，类别与属性本可共存，见过概念也不保证能组合泛化。
- **SigLIP** 把每个图文对是否匹配作为独立二分类，用 sigmoid loss。若每行恰有一个正例，$N^2$ 个配对中正例 $N$，负例 $N^2-N$。[原论文](https://arxiv.org/pdf/2303.15343)减少了对全局 softmax 归一化和大 batch 的依赖，batch 大小仍影响负样本数量。

## 对齐层解决什么问题

ViT 输出维数和 LLM 隐藏维数可能不同。视觉特征和语言 embedding 来自不同语义空间，均值、方差等统计量可能不同。视觉 token 多且相邻 patch 高度相关，直接塞进 LLM 既昂贵又难对齐。

| 路径 | 做法与取舍 |
|---|---|
| 线性投影或逐位置 MLP | 单层 Linear，或 Linear → GELU → Linear。后者引入非线性，二者都不主动减少 token 数。原页将两者合称 Linear Projector |
| [BLIP-2 的 Q-Former](https://arxiv.org/pdf/2301.12597) | 可学习 query 之间做双向 self-attention，再通过交叉注意力读取图像特征，交替处理。能压缩 token，结构较复杂 |
| [Flamingo 的 Perceiver Resampler](https://proceedings.neurips.cc/paper_files/paper/2022/file/960a172bc7fbf0177ccccbb411a7d800-Paper-Conference.pdf) | 先将视觉序列重采样成固定数量的 token，再让语言模型中间层的隐藏状态通过门控交叉注意力读取视觉信息 |
| 保留空间布局、合并 patch 再接 MLP | Qwen2.5-VL、InternVL 等。局部减少 token，兼容可变分辨率 |

**核对**　手稿中 Q-Former 的“$K=V$”指二者来源相同，投影后未必数值相等。Flamingo 的重采样器和层间交叉注意力是两处模块。原页倾向 MLP 的理由有三点，固定查询压缩可能丢细粒度信息，现代 LLM 上下文更长能容纳更多视觉 token，MLP 较易训练。这些属于选型权衡，需看任务和算力。

## 第二批补记 · 从检索对齐到生成对齐

把不同模态映射到同一语义空间，使匹配关系可比较。设 $(x_i,y_i)$ 为配对图文，$\tau>0$ 为温度。固定图像查询文本时，单向交叉熵为

$$
L_{i}^{I\to T}=-\log\frac{\exp(\operatorname{sim}(x_i,y_i)/\tau)}
{\sum_{j=1}^N\exp(\operatorname{sim}(x_i,y_j)/\tau)}.
$$

反向固定文本查询图像，按另一维归一化。两向损失取平均。搜索或推荐时可直接算 embedding 相似度。原记“CLIP 对齐效果强，不能生成”，指标准双塔本身没有文本生成解码器。

- **投影对齐**。LLaVA 的 vision encoder → MLP → LLM embedding，结构简单，效果依赖训练。早期版本也使用线性层。
- **Query-based**。BLIP-2 用可学习查询通过 Q-Former 读取视觉特征并压缩 token，数量和压缩强度要按任务取舍。
- **融合式对齐**。Flamingo 在 LLM 内部插入交叉注意力，适合生成，增加计算和延迟。
- **手稿中的分阶段设计**。CLIP 召回 → Q-Former 压缩 → 大模型生成。**核对**　这是可组合的设计例，不是每个模型都走这三步。对齐强弱也受数据质量、编码器和损失影响。

手稿另列三项训练技巧。随机丢弃部分模态，构造相似但应区分的困难样本，对 ASR 摘要或描述采用动态采样。**存疑**　最后一项中 ASR 附近的小字不清，未据此指定具体采样规则。
