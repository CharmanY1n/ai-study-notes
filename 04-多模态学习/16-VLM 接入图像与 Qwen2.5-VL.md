# VLM 接入图像与 Qwen2.5-VL

> [学习目录](../README.md) · 手记 16

## LLaVA 的典型路径

**图像 → ViT（如 CLIP 的视觉塔）→ 图像特征序列 → Projector / Adapter → 视觉 token embedding → 与文本 token 拼接 → LLM。**

1. ViT 把原图切成 patch，展平后映射到 ViT 输入维度，加位置编码，经 Transformer Encoder 得到图像特征序列。LLaVA 所用 CLIP ViT 的图像位置通常对应二维网格，使用学习到的绝对位置嵌入。
2. 对齐层把视觉特征投到 LLM 的 hidden size，并通过训练让语言模型能理解视觉语义。
3. 手稿列出直接拼接和 cross-attention 两种通用接法。[原始 LLaVA](https://arxiv.org/pdf/2304.08485) 用线性投影后拼接，其他 VLM 也可使用交叉注意力。
4. 先冻结视觉编码器和 LLM，只训练 projector 做图文对齐。再用图像问答、多轮对话等数据进行视觉指令微调，更新 projector 和 LLM。

> **核对**　原图同时写了“16×16”“14×14”和“256 个向量”。$224\times224$ 用边长 14 的 patch，网格为 $16\times16=256$。边长 16 则是 $14\times14=196$。均未计额外 CLS token。

## 从 Qwen-VL 到 Qwen2.5-VL

手稿关注中文、多语种、多图、长视频理解。[早期 Qwen-VL](https://arxiv.org/pdf/2308.12966) 用 Vision-Language Adapter，以可学习查询交叉注意图像特征，压缩到固定 256 个 token。[Qwen2.5-VL 技术报告](https://arxiv.org/pdf/2502.13923)采用 MLP 视觉语言合并层。

### 1. Native Dynamic Resolution

固定分辨率 resize 可能让大图丢细节、小图浪费 token，强制改变长宽比还会产生形变。动态分辨率尽量保持原始长宽比，允许不同数量的视觉 token。

原例 $800\times600$，patch 为 $14\times14$。原记“直接切为 $800/14\times600/14$，实际先 resize 到最近倍数”。**核对**　两个商不是整数。考虑后续 $2\times2$ 合并，通常按 28 对齐并受像素预算约束。例如取 $812\times588$ 得 $58\times42$ 个 patch，合并后 $29\times21=609$ 个 token。

### 2. Patch merge

视觉编码后将相邻 $2\times2$ patch 特征合并，经 RMSNorm 和多层 MLP 映射。视觉 token 数变为原来的 $1/4$。序列长度不固定，batch 处理要安排 attention mask 和 position IDs 等。

### 3. M-RoPE

位置编码拆为 temporal、height、width 三部分。

- 文本 token 三个位置编号同步，等效于普通一维 RoPE。
- 单张图同一时刻，时间编号相同，高和宽按行列编码。
- 视频可理解成多帧图像加时序，空间按行列编码。**核对**　手稿写“时间按帧编码”，2.5 版进一步对齐绝对时间，适应不同帧率。

## 训练阶段

原记“视觉编码器和 projector 先与 LLM 对齐 → 多模态预训练或全训 → 多模态后训练 SFT + RL”。**纠正**　按该版本报告，预训练包括视觉预训练、多模态预训练、长上下文预训练，后训练明确为 **SFT + DPO**，冻结 ViT。DPO 使用偏好数据直接优化，此处不宜笼统写成在线强化学习。
