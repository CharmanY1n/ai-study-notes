# DPO 推导与 GRPO 组内优势

> [学习目录](../README.md) · 手记 51

**第三批手稿**　17、18

## DPO 为什么能省去显式奖励模型

固定输入 $x$，最大化带 KL 惩罚的期望奖励，$\beta>0$。

$$
\max_\pi \mathbb E_{y\sim\pi(\cdot\mid x)} r(x,y)
-\beta D_{\rm KL}(\pi(\cdot\mid x)\Vert\pi_{\rm ref}(\cdot\mid x)).
$$

把目标改写成 $\beta\log Z(x)-\beta D_{\rm KL}(\pi\Vert\pi^*)$，非负的 KL 取零时最优，其中

$$
Z(x)=\sum_y\pi_{\rm ref}(y\mid x)e^{r(x,y)/\beta},\quad
\pi^*(y\mid x)=\frac{\pi_{\rm ref}(y\mid x)e^{r(x,y)/\beta}}{Z(x)}.
$$

反解得 $r(x,y)=\beta\log[\pi^*(y\mid x)/\pi_{\rm ref}(y\mid x)]+\beta\log Z(x)$。同一问题的两个回答相减，后一项抵消。代入 Bradley–Terry 模型 $P(y_w\succ y_l\mid x)=\sigma(r_w-r_l)$，用待学习策略替代最优策略，取负对数得到

$$
L=-\log\sigma\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\rm ref}(y_w\mid x)}
-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\rm ref}(y_l\mid x)}\right).
$$

**梯度直觉**　提高赢家、压低输家的相对对数概率。共享参数下两者绝对概率也可能同时下降。参考比率进入损失，标准 DPO 无需另加显式 KL 项。原记 $\beta=0.1$ 是例值，在上面的奖励目标里更大的 $\beta$ 表示更强的 KL 代价。

**条件与局限**　适合有大量离线偏好对、缺乏明确奖励、需要快速迭代的任务。通常只需策略与参考对数概率，能预计算后者。原记“上限不如 PPO、最好只能学会数据集”过于绝对。离线偏好未必由参考模型采集，策略变化时固定数据可能覆盖不足。Online DPO 可多轮采样和再标注。离线描述采集方式，off-policy 描述行为策略与训练策略的差异。

## GRPO 如何用组内奖励替代 Critic

同一 prompt 采样 $G$ 个完整回答 $o_i$，得奖励 $r_i$。结果监督下，可把组内标准化分配给该回答的各 token。

$$
\hat A_{i,t}=\frac{r_i-\bar r}{\operatorname{std}(r)+\varepsilon},\quad
\rho_{i,t}=\frac{\pi_\theta(o_{i,t}\mid x,o_{i,<t})}
{\pi_{\rm old}(o_{i,t}\mid x,o_{i,<t})}.
$$

经典形式最大化下式的期望，$D_{i,t}$ 表示相对参考策略的逐位置 KL 项或其估计。

$$
\frac1G\sum_{i=1}^G\frac1{|o_i|}\sum_{t=1}^{|o_i|}
\left[\min(\rho_{i,t}\hat A_{i,t},
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_{i,t})
-\beta D_{i,t}\right].
$$

- **纠正**　手稿在优势旁和目标内都写了除以回答长度。上式只在 token 汇总时除一次，防止长回答仅凭项多主导求和，长度偏差仍可能存在。
- $G$ 是同题回答数。优势正则鼓励，负则抑制。例 $[0,0,1,1]$ 用总体标准差并忽略极小量，得到 $[-1,-1,1,1]$。若全组同分，中心化后没有相对奖励信号。原记“不用对 reward”应理解为无需单独训练 Critic，仍需奖励。

**KL 估计自测**　固定同一上下文，令 $r=\pi_{\rm ref}(a)/\pi_\theta(a)$。K3 的单样本值为 $r-1-\ln r$，由 $\ln r\le r-1$ 可知它非负。$r=2$ 时约为 0.3069，$r=5$ 时约为 2.3906。若两分布具有相同支持集，且 $a$ 由当前策略采样，则 $\mathbb E[r]=1$，该式期望为 $D_{\rm KL}(\pi_\theta\Vert\pi_{\rm ref})$。直接用旧策略样本时需另查采样权重。

- 相比[PPO](../09-强化学习与模仿学习/50-PPO%20的%20GAE%20与价值目标.md)，省去价值网络但多次生成有成本，对 $G$、KL 系数敏感，约束太强限制探索。原记“需要 $G\ge64$”是经验设定，非必要条件。终局奖励稀疏、组内没有差异、难把总分分给具体 token 或采样昂贵时，可考虑带价值估计的方案。
- 原记数学推理、代码生成和大模型对齐偏向 GRPO。数学答案、测试用例等能提供可验证信号，适合在线采样。DPO 可利用已有偏好对。手稿“有可验证奖励时 GRPO 远胜 DPO”需要任务实验支持。

**相关路线**　RLAIF 用模型反馈降低人工成本，质量依赖裁判。KTO 可用单条好坏反馈。对齐可能损伤基座通用能力，需做回归评测。GRPO、RLAIF 与 KTO 各自改变了优化方法、反馈来源或标签形式，不宜统称 DPO 变体。

## 组大小与可用训练信号

只考虑二值结果奖励，每组 $G$ 次独立同分布采样，单次成功率为 $p$。全对或全错时，组内中心化后的结果奖励优势都为零。组内有两种结果的概率为 $1-p^G-(1-p)^G$。当 $p=0.5$ 时，每组 4 次为 87.5%，每组 8 次约为 99.22%。

扩大组会减少固定预算下可覆盖的不同请求数。真实日志应按难度记录全对、全错、混合三类组占比，并核查奖励差异来自答案质量还是评分噪声。此处只分析结果奖励项，其他损失项仍可能提供梯度。

[Spurious Rewards](https://arxiv.org/abs/2506.10947) 提醒我们，仅看涨分不足以判定奖励有效。可加入格式奖励对照和新编任务，详见 [第 71 篇](../07-大模型训练与推理/71-训练数据的合成、验证与蒸馏.md)。

核对资料　[DPO](https://arxiv.org/abs/2305.18290) · [DeepSeekMath 的 GRPO](https://arxiv.org/abs/2402.03300) · [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
