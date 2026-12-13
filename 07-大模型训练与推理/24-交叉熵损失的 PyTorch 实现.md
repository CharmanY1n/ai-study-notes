# 交叉熵损失的 PyTorch 实现

> [学习目录](../README.md) · 手记 24

## 从 logits 到交叉熵

单个样本的未归一化得分为 $x$，真实类别下标为 $y$。交叉熵为
$\mathrm{CE}(x,y)=-\log\frac{e^{x_y}}{\sum_j e^{x_j}}$。
第 $i$ 个样本在第 $j$ 类的 logit 为 $z_{ij}$。Softmax 后的概率和对数概率分别为

$$
P(y=j\mid x_i)=\frac{e^{z_{ij}}}{\sum_k e^{z_{ik}}},\qquad
\log P(y=j\mid x_i)=z_{ij}-\log\sum_k e^{z_{ik}}.
$$

给定 $N$ 个样本、$C$ 个类别，批平均交叉熵为
$\mathrm{CE}=-\frac1N\sum_{i=1}^N\log P(y=y_i\mid x_i)$。
单样本若使用 one-hot 标签向量 $y$，则 $L=-\sum_{j=1}^C y_j\log p_j$。

## 手写实现

```python
import torch

def CE_loss(logits, targets):
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    rows = torch.arange(targets.shape[0], device=logits.device)
    return -log_probs[rows, targets].mean()
```

1. `logits` 形状为 `[batch_size, num_classes]`，尚未经过 softmax。
2. `targets` 形状为 `[batch_size]`，每个值是 $0$ 到 $C-1$ 的真实类别编号，使用 `torch.long`，与 logits 放在同一设备。
3. `logsumexp` 沿最后一维计算每个样本所有类别的 $\log\sum_{j=1}^C e^{z_{ij}}$，保留维度得到 $[N,1]$。
4. 从每个 logit 中减去对应行的 LogSumExp，得到对数概率矩阵，避免先取指数再取对数造成的数值问题。
5. `torch.arange` 产生 $0,\ldots,N-1$，即每个样本在 batch 中的索引。
6. `log_probs[rows, targets]` 用第一个索引选样本，第二个索引选其真实类别，逐对提取 $N$ 个对数概率，再求均值、取负。

**核对**　原页的核心公式正确。将手写函数名和变量名统一为 Python 下划线写法，并把原来行内的 `torch.arange(targets.shape[0])` 提出来指定设备。此实现针对非空批次、无类别权重、无忽略标签、无标签平滑的硬标签分类。

**补充 · 快速自测**　若三个类别的 logits 完全相等，每类概率为 $1/3$，任何真实类别的损失都是 $\log 3$。
