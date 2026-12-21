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
    if logits.ndim != 2 or logits.numel() == 0 or not logits.is_floating_point():
        raise ValueError("logits must be a nonempty floating [N, C] tensor")
    if targets.shape != (logits.size(0),) or targets.dtype != torch.long:
        raise ValueError("targets must be a torch.long vector of length N")
    if targets.device != logits.device:
        raise ValueError("logits and targets must be on the same device")
    if ((targets < 0) | (targets >= logits.size(1))).any():
        raise ValueError("class indices must be in [0, C)")
    z = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    z = z - z.amax(dim=-1, keepdim=True)
    log_probs = z - torch.logsumexp(z, dim=-1, keepdim=True)
    rows = torch.arange(targets.shape[0], device=logits.device)
    return -log_probs[rows, targets].mean()
```

1. `logits` 形状为 `[batch_size, num_classes]`，尚未经过 softmax。
2. `targets` 形状为 `[batch_size]`，每个值是 $0$ 到 $C-1$ 的真实类别编号，使用 `torch.long`，与 logits 放在同一设备。
3. FP16、BF16 输入先升到 FP32。令 $m_i=\max_j z_{ij}$，每行先减去 $m_i$，概率不变。再沿类别维度计算 $\log\sum_j e^{z_{ij}-m_i}$，保留形状 `[N,1]`。
4. 用平移后的得分减去该行的 LogSumExp。直接算 `logits - logsumexp(logits)` 时，即使函数内部做了稳定处理，写回大数时仍可能丢掉小数部分。两个 FP16 得分都为 4096 时，$4096+\log 2$ 会舍入到 4096，导致损失错误地变为零。
5. `torch.arange` 产生 $0,\ldots,N-1$，即每个样本在 batch 中的索引。
6. `log_probs[rows, targets]` 用第一个索引选样本，第二个索引选其真实类别，逐对提取 $N$ 个对数概率，再求均值、取负。

**容易忽略的两个反例**　若标签形状为 `[N, 1]`，与行索引 `[N]` 广播后会取出 `[N, N]` 个值。标签 `-1` 会索引最后一类。示例显式拒绝这两种输入。范围检查在 GPU 上可能触发同步，训练时可在数据加载阶段完成。

**核对**　原页的核心公式正确。将手写函数名和变量名统一为 Python 下划线写法，并把原来行内的 `torch.arange(targets.shape[0])` 提出来指定设备。此实现针对非空批次、无类别权重、无忽略标签、无标签平滑的硬标签分类。

**补充 · 快速自测**　若三个类别的 logits 完全相等，每类概率为 $1/3$，任何真实类别的损失都是 $\log 3$。

两类得分均为 4096、真实类别下标为 1 时，损失应接近 $\log 2$，梯度为 `[0.5, -0.5]`。可用 `torch.nn.functional.cross_entropy` 对照。
