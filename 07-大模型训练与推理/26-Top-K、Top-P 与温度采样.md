# Top-K、Top-P 与温度采样

> [学习目录](../README.md) · 手记 26

## 怎样选择候选集合

1. 用温度 $T$ 缩放 logits，$p_i\propto\exp(z_i/T)$。$T$ 越大分布越平，越小越集中。
2. Top-K 按得分保留前 $K$ 个。原写法取 `logits.topk(top_k).values[-1]` 为阈值，低于阈值的置为 $-\infty$，softmax 后概率为 0。**核对**　边界有同分时，阈值法可能保留超过 $K$ 个，下面按索引精确保留。
3. Top-P（核采样）将剩余候选按概率从高到低排列，保留累计概率**首次达到或超过** $p$ 的最短前缀，再归一化抽样。参见 [Nucleus Sampling 原论文](https://arxiv.org/pdf/1904.09751)。

> **原页红字与边界**　原记“累计概率 $>p$ 的最小集合，而非 $<p$ 的最大集合”。重点是要保留跨过阈值的那个 token。原条件 `(cumsum - probs) > top_p` 在恰好相等时会多保留一项。本文采用 $\ge p$ 的定义，若前一项已经达到 $p$，就屏蔽当前项。
>
> 例，概率为 $[0.5,0.3,0.2]$。$p=0.7$ 时应保留前两项，即便它们相加超过阈值。$p=0.8$ 时也只需前两项。

## 单条序列的实现

输入为一维浮点 logits，允许已有负无穷掩码，至少有一个有限候选。按手稿顺序先 Top-K 再 Top-P，后者的概率基于前者筛选后的分布。

```python
import torch

def sample_topk_topp(logits, top_k=0, top_p=1.0, temperature=1.0):
    if logits.ndim != 1 or not logits.is_floating_point():
        raise ValueError("expected a floating-point vector")
    if not torch.isfinite(logits).any() or torch.isnan(logits).any() or torch.isposinf(logits).any():
        raise ValueError("invalid logits")
    if not isinstance(top_k, int) or not 0 <= top_k <= logits.numel():
        raise ValueError("invalid top_k")
    if not 0 < top_p <= 1 or not 0 <= temperature < float("inf"):
        raise ValueError("invalid top_p or temperature")
    if temperature == 0:
        return logits.argmax().item()

    z = logits.double()
    z = (z - z.max()) / temperature
    if top_k > 0:
        values, indices = z.topk(top_k)
        z = torch.full_like(z, float("-inf")).scatter_(0, indices, values)

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(z, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumsum = torch.cumsum(probs, dim=-1)
        mask = torch.zeros_like(probs, dtype=torch.bool)
        mask[1:] = cumsum[:-1] >= top_p
        sorted_logits[mask] = float("-inf")
        z = torch.empty_like(z).scatter_(0, sorted_idx, sorted_logits)

    probs = torch.softmax(z, dim=-1)
    return torch.multinomial(probs, 1).item()
```

## 原稿中的采样步骤

为便于逐行比对，下面保留原来的分支和变量，统一了下划线与缩进。**这段原稿有索引赋值错误，运行时请使用上面的修正版。**

```text
def sample_topk_topp(logits, top_k=0, top_p=1.0, temperature=1.0):
    logits = logits / max(temperature, 1e-8)
    if top_k > 0:
        top_k_val = logits.topk(top_k).values[-1]
        logits[logits < top_k_val] = float('-inf')
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumsum = torch.cumsum(probs, dim=-1)
        mask = (cumsum - probs) > top_p
        sorted_idx[mask] = float('-inf')
        logits = torch.empty_like(logits).scatter_(0, sorted_idx, sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).item()
```

## 逐步核对

- 原记 `logits / max(temperature, 1e-8)` 用小常数防止除零。整理版对 $T=0$ 直接贪心，拒绝负温度，正温度先减最大值再缩放，使用双精度演示。
- `sorted_logits` 是降序值，`sorted_idx` 是这些值在原词表中的下标。排序的是分数，索引按相同置换排列。
- 先 softmax 得到概率，再用 `cumsum` 求累计概率。原记 `cumsum - probs` 表示该 token **之前**的累计概率，不包含当前 token。右移一位可避免减法舍入误差，首项始终保留。
- **关键纠错**　原代码写 `sorted_idx[mask] = float('-inf')`。索引是整数，写入负无穷会报错，还会破坏复原顺序。应改为 `sorted_logits[mask] = float('-inf')`。
- `scatter_` 按原下标把排好序的分数恢复到词表顺序。对其重新 softmax，`multinomial` 按概率采样一个 token，`item()` 返回编号。

## 第三批补记

**涉及页码**　25

### 七种解码相关思路

1. Greedy 每步选概率最高者。固定计算和打破平局规则时易复现，不保证整句概率最大。
2. Beam Search 保留 $K$ 条候选，按累计对数概率等分数筛选。原记“全局最优”需纠正，有限束宽可能提前剪掉最优路径。计算较重，偏常见回答，可能重复，可用长度惩罚或重复片段限制。开放生成常转用采样。
3. Top-K 固定候选数。首个 token 概率达 0.9 时可能带入很小概率项，分布平坦时又可能去掉合理选项。
4. Top-P 取累计概率达到 $p$ 的最小降序前缀后采样。手稿列 GPT、Claude 为例，默认参数依版本和接口而定。旁注说 MoE 不用 Top-P，原因是专家数可变会影响 GEMM 规模与调度。这里须区分专家路由与最终词表采样，MoE 模型仍可用 Top-P 生成文本。
5. Temperature 对 logits 除以 $T$ 后做 softmax。1 为原分布，趋向正无穷时有限候选上趋向均匀。0 走贪心分支，不能直接除以零。常与 Top-P 配合。
6. 投机解码让小模型先起草 $K$ 个 token，大模型并行验证。例中猜 3 个，第 1 个接受、第 2 个拒绝，可用本轮分布修正第 2 个，第 3 个需基于新前缀重算。若都接受，可一次大模型前向确认多个。**核对**　草稿通常仍逐个生成，随机采样需按接受概率和修正分布处理，直接替换为大模型最高分只适合相应贪心逻辑。
7. MTP 让主模型预测下一 token，额外轻量模块结合隐状态与后续输入预测更远位置。训练为主损失加加权辅助损失，共享主干使辅助任务也能改变表示，可能改善长程建模与起草接受率。推理可用这些模块起草，见[投机解码的限制](../07-大模型训练与推理/33-vLLM%20推理加速与%20KV%20Cache.md)。

**版本纠正**　手稿归于 DeepSeek-V3 的“同时预测、每个模块有自己的输出头”更接近独立多头方案。[V3 技术报告](https://arxiv.org/html/2412.19437v1) 使用顺序模块，共享 embedding 和输出头，模块有自己的投影和 Transformer 块。不能保证推理一定加速。
