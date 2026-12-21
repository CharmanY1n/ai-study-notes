# PPO 的 GAE 与价值目标

> [学习目录](../README.md) · 手记 50

**第三批手稿**　15、16

## 把语言生成看作一条轨迹

在线（online）强调训练中反复与环境交互收集新数据。on-policy 强调数据与待优化策略的关系。PPO 用近期策略 $\pi_{\rm old}$ 采样，在同一批上更新有限轮后再采样。它通常归为 on-policy，不要求每次梯度更新都重新采样。

状态 $s_t$ 为问题与已生成的前缀，动作 $a_t$ 是下一个 token。Actor 输出动作概率，Critic 在每个位置预测状态价值 $V(s_t)$。原记“采取动作后未来能拿多少 reward”按给定动作理解是 $Q(s_t,a_t)$。优势衡量该动作比状态下的平均选择好多少。

## 从 TD 到 GAE

若只有最后一步 $T$ 得奖励 $R$，则 $G_t=\gamma^{T-t}R$，蒙特卡洛优势估计为 $G_t-V(s_t)$。MC 直接等完整回报，方差可能大。一步 TD 依赖当前价值估计，可能有偏。

$$
\delta_t=r_t+\gamma(1-d_t)V_{\rm old}(s_{t+1})-V_{\rm old}(s_t),\qquad
\hat A_t=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l}.
$$

$d_t$ 标记真正终止。$\delta_t>0$ 表示一步结果优于原估计，负值则相反。可倒序算 $\hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1}$。$\lambda=0$ 只看一步，$\lambda=1$ 且完整终止时中间价值抵消，回到 MC 减基线。若片段只是截断，末端通常还要 bootstrap。

## Actor 与 Critic 的损失

$$
\rho_t=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\rm old}(a_t\mid s_t)},\qquad
L_{\rm actor}=-\mathbb E_t\min\left(\rho_t\hat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right).
$$

比率大于 1 表示新策略给已采动作更高概率。在旧策略采到的状态上，概率比修正动作分布，无法单独消除状态分布的变化。过大的比率可能放大估计方差。裁剪会改变代理目标，限制沿有利方向继续更新的收益。**例**　$\hat A=2,\epsilon=0.2,\rho=1.5$ 时取 $\min(3,2.4)=2.4$。若 $\hat A=-2$，同样比率则取 $-3$。它按优势方向限制激励。 反过来，若 $\hat A=2,\rho=0.6$，取 $\min(1.2,1.6)=1.2$，对比率的导数仍为 2。概率比本身可以超出裁剪区间。

$$
\hat R_t=V_{\rm old}(s_t)+\hat A_t,\qquad
L_V=\mathbb E_t[(V_\phi(s_t)-\operatorname{stopgrad}(\hat R_t))^2].
$$

原页从 $(V(s_t)-G_t)^2$ 讲到 PPO 的固定目标。收集完数据即可用旧价值和 GAE 生成目标，在本轮内固定。$\lambda<1$ 时它不一定等于实际完整回报。

## 不稳定怎么办

手稿列了六项。尝试减小裁剪范围、对参考模型加 KL 惩罚、调低 $\lambda$ 让估计偏向一步 TD、标准化优势、降低学习率、裁剪价值预测的更新幅度。降低 $\lambda$ 也可能增大由 Critic 带来的偏差。旧策略负责采样比率，参考策略用于抑制长期漂移。

核对资料　[GAE](https://arxiv.org/abs/1506.02438) · [PPO](https://arxiv.org/abs/1707.06347) · [RLHF 四个角色](../07-大模型训练与推理/49-从预训练到奖励模型.md)
