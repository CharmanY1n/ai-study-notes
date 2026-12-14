# 手写 Dropout、ReLU 与 Softmax

> [学习目录](../README.md) · 手记 25

## Dropout

```python
import torch
from torch import nn

class Dropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        if not 0 <= p < 1:
            raise ValueError("p must be in [0, 1)")
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        u = torch.rand(x.shape, dtype=torch.float32, device=x.device)
        mask = (u >= self.p).to(x.dtype)
        return x * mask / (1 - self.p)
```

- `torch.rand_like(x)` 默认跟随输入精度。BF16 在 1 以下能表示的最大值是 0.99609375，若 p=0.999，直接用 BF16 抽样将无法保留任何元素。这里在输入设备上用 FP32 生成随机数，比较后再转换掩码类型。
- 原记 `mask = (torch.rand_like(x) > self.p).float()`。连续均匀模型下，大于 $p$ 的概率为 $1-p$。布尔值 True 转为 1，False 转为 0。
- 不缩放时，给定 $x$，保留后输出的条件期望为 $(1-p)x$。除以 $1-p$ 后，$\mathbb E[xm/(1-p)\mid x]=x$。推理时直接返回输入，使训练与测试时该层输出的期望一致。
- 原页建议 `assert 0 <= p < 1`。**核对**　此简版除以 $1-p$，必须排除 $p=1$。整理时改为显式异常，比较使用 `>=`，掩码转为输入类型以保留浮点精度。调用 `eval()` 切换为推理模式。

## ReLU

$\operatorname{ReLU}(x)=\max(0,x)$。

```python
def relu(x):
    return x * (x > 0).to(x.dtype)
```

和 Dropout 一样用掩码。这里逐元素与零比较，正值保留，其余为零。原记 `x * (x > 0).float()`。**核对**　对有限浮点输入成立，掩码取决于输入，不涉及随机采样。

负无穷乘零会得到 NaN。若输入可能含负无穷，用 `torch.relu(x)`。

## Softmax

对某一行令 $m=\max_jx_j$，则

$$
p_i=\frac{e^{x_i}}{\sum_j e^{x_j}}
=\frac{e^{x_i-m}}{\sum_j e^{x_j-m}}.
$$

```python
def softmax(x):
    z = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    max_x = z.max(dim=-1, keepdim=True).values
    exp_x = torch.exp(z - max_x)
    return exp_x / exp_x.sum(dim=-1, keepdim=True)
```

`max(dim=...)` 返回 `(values, indices)`，所以用 `.values` 取最大值张量。`keepdim=True` 让减法和除法可以广播。

**核对**　减去同一个数等于分子分母同乘 $e^{-m}$，结果不变。有限输入时最大的指数自变量为 0，每项至多为 1，但求和仍可能溢出。例如 65,536 项等分数的分母是 65,536，超过 FP16 最大有限值 65,504。以上实现对半精度输入用 FP32 计算并返回概率。若整行均为负无穷，会发生 $-\infty-(-\infty)$，应在掩码逻辑中另行处理。

## 第二批补记 · Sigmoid、Swish、SiLU 与 GELU

激活函数引入非线性，让多层网络能表示更复杂的关系。若只有仿射变换，反复叠加仍是仿射变换。

| 函数 | 表达式 | 性质和易错点 |
|---|---|---|
| Sigmoid | $\sigma(x)=1/(1+e^{-x})$ | $\sigma'(x)=\sigma(x)(1-\sigma(x))$，最大值 0.25，两端饱和，深层连乘易梯度消失。原记 $[0,1]$，有限实数输入的值域为 $(0,1)$ |
| ReLU | $\max(0,x)$ | $x>0$ 原样通过，$x\le0$ 输出 0，零点不可导。若一直处在负区间，可能出现 Dead ReLU |
| Swish | $x\sigma(\beta x)$ | $\beta$ 控制门控形状，可固定或学习。$\beta=1$ 即 SiLU |
| SiLU | $x/(1+e^{-x})$ | 处处光滑，非单调，负半轴保留部分负值和梯度。$x\approx-1.278$ 时取极小值约 $-0.278$，向负无穷趋近时从下方趋近 0 |
| GELU | $x\Phi(x)$ | $\Phi$ 为标准正态分布函数，同样平滑，允许负输出。与 Swish 的门函数不同 |

**核对**　原图在约 $-1.28$ 处标出波谷，正半轴逐渐接近 $y=x$。原记“平滑、容易收敛”是经验概括。负输入有非零输出不保证梯度永不消失，极小点导数也为 0。参见 [SwiGLU 如何用 SiLU 做门控](../03-序列模型与注意力/32-Transformer、分组注意力与位置编码.md)。
