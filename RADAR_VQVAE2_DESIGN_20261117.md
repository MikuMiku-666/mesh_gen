# 雷达点云 VQ-VAE-2 实现方案

初稿于 2026-11-17，2026-11-19 落地阶段 A 的训练、恢复和重建评测。阶段 B 的 latent flow / DDPM 属于后续工作。

## 1. 架构决定

采用 VQ-VAE-2 的两级量化结构：上层先量化，下层编码依赖量化后的上层，最终解码器同时读取两级码字。联合训练重建模型，冻结后训练两级连续潜变量的联合条件生成器。阶段 B 优先验证 latent flow matching，并保留 latent DDPM 对照；原论文的自回归先验仅作为备选。

> **2026-11-29 实现状态：** Stage A 当前训练的是 `latent_mode='continuous_vector'` 的**连续 XYZV AE**（`vector_dim` 瓶颈 + Doppler head），Stage 2 使用**专属 RF PTv2 + latent flow**。下文 §5–§7.6 的两级 VQ-VAE-2 是原始设计/对照线；§7.7 和 §8.4 已按连续 AE 更新。

单帧编码使用原生 PyTorch 实现的三级 Point Transformer V2（PTv2），包含分组向量注意力、相对位置编码和网格池化。从头训练。Top 查询读取第三级编码后的逐点特征，bottom 查询默认读取第一级。用 `--bottom-stage 2` 比较第二级。每级读出均位于该级降采样和局部注意力之后。量化后的 top 默认参与 bottom 编码，`--no-top-context` 提供并行量化对照。

第一版上下两级均逐帧编码、跨帧共享权重和码本。6 帧保留各自码字；跨帧生成关系由后续时序先验建模。暂不把整个片段压成单个上层码字，以便分别检查逐帧重建和时序生成。

## 2. 输入与现有接口

复用 `radar_diffusion/data_v5.py` 的 `RadarClipDataset`：

- 输入点集 `X: [B, F, K, 3]`，默认 `F=6`；`mask: [B,F,K]`。
- 沿用整段 32/64/128/256 点预算与逐帧非空标签；非空帧有效点数为预算 K，空帧为 0。
- 保留 30 帧 SMPL 共享条件、逐目标帧的局部窗、关节、表面和可见性条件。只有 6 帧真实点云进入编码与重建。
- XYZ 使用现有相对各帧已知 SMPL Th 的坐标与 train-only 缩放；输出按同一 Th 恢复世界坐标。不使用 GT 点云质心作为输入或进行额外对齐。
- 保留 `raw_points`、`raw_counts`、`source_rows`，分别审计原始 GT 到标准化目标、标准化目标到重建的误差。人工重复与真实坐标重合回波分开记录。
- 第一版仅重建 XYZ；速度等回波属性属于后续独立扩展。

本版目标与 V5 的预算标准化协议一致，不据此声称恢复了原始逐帧点数分布。长期训练启用 preload，使用独立输出根和完整数据配置身份。

## 3. 第一版尺寸

以下数值是待验证的初始配置，不是原论文参数或已验证最优值。

| 项目 | 初始值 |
|---|---:|
| 共享条件长度 / 目标帧数 | 30 / 6 |
| 查询读出及解码器宽度 / 注意力头数 | 192 / 6 |
| PTv2 宽度 / 分组 / 每级深度 / 邻居 | 96 / 6 / 2-2-2 / 16 |
| PTv2 网格边长，按米制坐标 | 6 / 8 / 10 cm，沿用 V6 起始设置 |
| Top / bottom 读取层 | 第 3 级 / 第 1 级（第 2 级对照） |
| 每帧上层 token 数 | 4 |
| 每帧下层 token 数 | 16 |
| 上层码本项数 / 维度 | 256 / 64 |
| 下层码本项数 / 维度 | 512 / 64 |
| EMA decay | 0.99 |
| 两级 commitment 系数 | 各 0.25，按实际特征尺度验证 |
| 解码器输出预算 | 32 / 64 / 128 / 256 |
| Folding 粗点数 | 32 |

每个非空帧存储 4 个上层索引和 16 个下层索引；六帧共 120 个索引。索引存储压缩不等于网络计算加速；先验、条件编码和解码的整体时间与显存需实测。

## 4. 编码和解码计算图

```text
X, mask → 单帧 PTv2 → S1 → S2 → S3

S3 → 4 个 top 查询 + 64 维投影 → Q_top → z_top         [B,F,4,64]
z_top, C → D_top → top_context                        [B,F,16,192]
S1（对照 S2）→ 16 个 bottom 查询 → H_bottom            [B,F,16,192]
fusion(H_bottom, top_context) + 64 维投影 → Q_bottom → z_bottom [B,F,16,64]

z_top, z_bottom, C, K, presence
   └─ 条件点集解码器 → X_hat, mask         [B,F,K,3], [B,F,K]
```

### 4.1 单帧 128 点的具体数据流

为说明接口，以下省略 batch 与帧轴，使用 128 个有效点：

1. PTv2 对 `X[128,3]` 逐帧提取特征。每次网格池化后执行该级局部注意力，得到 `S1`、`S2`、`S3`。每级保留池化后的坐标、特征和有效掩码，点数随帧和层级变化。网格边长按实际米制尺度计算，若在归一化坐标中池化，按同一 `xyz_scale` 换算。
2. 4 个上层查询直接读取 `S3` 的有效点特征，通过同级坐标位置编码保留空间信息，投影得到 `h_top[4,64]`。在上层码本 `B_top[256,64]` 中逐向量查最近邻，产生 `i_top[4]` 和 `z_top[4,64]`。
3. 16 个下层查询读取 `S1` 的有效点特征和同级坐标位置编码，得到 `H_bottom[16,192]`。对照组将这一读出来源改为 `S2`。上层条件解码器使用下层的 16 个槽位身份构造查询，读取 `z_top` 和可用条件，生成 `top_context[16,192]`。两路特征按槽位融合并投影，得到 `h_bottom[16,64]`。上下层查询均为模型参数，点特征按有效掩码读取，空间位置来自坐标。
4. 每个下层向量独立在下层码本 `B_bottom[512,64]` 中寻找最近邻，得到 `i_bottom[16]` 和 `z_bottom[16,64]`。这里的“独立”仅指逐向量查表，编码特征本身已包含集合和上层条件信息。

两级使用同一种量化规则，但各自在自己的码本中查找：

```text
i_top[j]    = argmin_k || h_top[j]    - B_top[k]    ||²
i_bottom[j] = argmin_k || h_bottom[j] - B_bottom[k] ||²
z_top       = B_top[i_top]
z_bottom    = B_bottom[i_bottom]
```

编码器输出连续特征；索引由量化器最近邻计算产生。上层索引范围是 0..255，下层是 0..511，它们不是同一个全局索引空间。上层第 17 项与下层第 17 项没有必须相同的含义；也不是用上层索引选择一张子码本。上层通过其量化特征参与下层编码。所有上层槽位共享一张上层码本，所有下层槽位共享一张下层码本，码字允许重复使用。

存储记录为两个保持槽位顺序的索引数组，例如 `top=[17,3,81,17]` 和含 16 项的 `bottom=[204,7,...]`，另记录预算、非空状态和必要条件/坐标信息。解码器还需要匹配的码本、网络权重与归一化版本，不能只凭裸索引恢复。

### 4.2 从索引到点坐标

解码开始时查表还原 `[4,64]` 和 `[16,64]` 的两组码字特征，分别投影至网络宽度并加入槽位标识。32 个带预算嵌入的查询通过交叉注意力读取两级码字和已编码的人体、雷达条件。每个查询生成一个粗坐标和一组局部特征。

32、64、128、256 点档分别从每个粗点展开 1、2、4、8 个细点。最低档每个粗点对应一个输出，使用 `(0, 0)` 种子预测一次 XYZ 偏移。更高档通过二维网格种子区分同组的细点。共享 MLP 读取局部特征、粗坐标和种子，预测相对粗坐标的 XYZ 偏移。粗点位置可移动、重叠或跨越人体区域，因此固定每组的展开数量仍允许某个真实空间区域内聚集更多点。

码本存储的是学习到的特征原型，查表得到特征而非完整训练点云。点云由学习到的解码器重建；相同索引在不同可用条件下可以得到不同结果。重建属于有损表示，不保证恢复原始测量的逐点精度。

将预测的标准化相对 XYZ 乘现有 `xyz_scale` 并加回该帧已知 SMPL Th 后恢复世界坐标。重建损失通过无序点集匹配与质量分布比较建立监督，不让第 j 个输出查询固定追踪 GT 的第 j 行。

`C` 只包含推理时可获得的人体和雷达条件。集合编码对有效点的行排列不敏感，不对输入点行添加顺序位置编码。槽位身份是网络接口，不解释为固定身体部位或电磁散射点。

`RadarFoldingDecoder` 接收码本查表后的两级特征、V5 的 `budget[B]` 和 `presence[B,F]`，返回归一化 XYZ 和有效点掩码。可选条件使用 `[B,F,G,C]` 的已编码张量及有效掩码。训练时传入 `output_size=batch['points'].shape[-2]`，与 V5 批次补齐后的形状对齐。所有档位共享同一套解码权重。

最终解码器的点云信息来自 `z_top` 和 `z_bottom`。`S1`、`S2`、`S3` 和 `H_bottom` 均在编码端使用。允许条件分支直达解码器，同时必须通过消融检查码字的贡献。

空帧使用固定 PAD 索引和全 false mask，不参与码本 EMA、commitment 或几何损失。需要正确处理全空 batch；验证模式下码本不更新。

## 5. 阶段 A：直接训练两级 VQ-VAE-2

联合训练两级编码、量化、上层条件解码、最终点集解码与模型自身的条件编码。梯度通过 straight-through 估计器传播，两级码本在优化器更新后分别通过 EMA 更新。多卡先合并各卡的命中数和特征向量和。首个有效批次和持续 100 次更新未使用的码字从有效向量重置，各卡同步重置结果。

不要求先训练一个独立连续 AE。若发生不稳定，可在同一任务初期采用有限长度的连续到量化输入 warmup；最终验收必须完整使用两级离散码字，并记录 warmup 配置。

第一版的训练目标如下。

```text
L = L_Chamfer
  + 0.10 * L_local_mass
  + 0.05 * L_centroid
  + β_top * L_commit_top
  + β_bottom * L_commit_bottom
```

- Chamfer 沿用现有带掩码的双向平方距离。只有非空帧参与重建和 commitment，V5 的档位和非空标签直接提供给 Decoder。
- `L_local_mass` 沿用 V5 的 `soft_local_counts`、`log1p` 和 Smooth L1。用同一组 SMPL 表面锚点及 unmatched 通道比较预测和 GT 的局部点数。半径为 15 cm、带宽为 8 cm，按 `xyz_scale` 换算。Decoder 直接输出 XYZ，这项损失权重与扩散时间无关。
- 质心损失沿用 V5 的有效点质心 MSE。验证时恢复到世界坐标。
- Sinkhorn 可在基线之后作为点集质量匹配对照。
- EMA 替代梯度形式的码本损失，避免同时用两种更新重复修改码本。多卡时先全局聚合命中数与向量和，再一致更新；死亡码重置也需各 rank 一致。

不得默认增加均匀性、排斥、去团块、孤立点删除或无监督位置抖动。第一版解码器保持确定性，以隔离编码与量化误差；生成多样性首先来自后续两级先验的码字采样。

## 6. 阶段 A 验收

所有比较固定相同序列划分、条件和预算标准化规则。重建使用 GT 码字、预算和非空标签，明确标记为重建诊断，不能作为自主生成成绩。

- 按序列宏统计世界坐标位置、F1、Chamfer 与尾部误差，以及 5/10/20cm 质量 TV 和邻域分布差异。
- 同时报告相对标准化 GT 的重建误差、标准化 GT 相对原始 GT 的预处理误差。不得将两者合并归因于码本。
- 分层报告动作、距离、预算与稀疏/密集条件，检查少量回波和边缘覆盖是否被压掉。
- 对比 bottom 读取 `S1` 和 `S2`，固定 top 读取 `S3`、骨干配置、码本容量、解码器和训练协议。逐预算报告各级池化后的有效点数，联合比较重建的局部质量 TV、邻域比例 W1 和双向尾部误差，判断 `S2` 增加的上下文能否补偿更粗的空间汇总。
- 两级分别报告量化误差、有效码字数、使用率、困惑度和死亡码。有效利用不要求码字等频。
- 固定条件，在兼容预算/近似条件的样本间交换或替换上层、下层码字，观察重建与描述子的变化；同时比较仅条件解码和正常两级解码。不能只用极端分布外随机码字判断利用率。
- 在有序片段上比较质心、覆盖和质量描述子的帧间变化，对照 GT 的变化统计；码字切换次数本身不作为质量标准，不默认增加平滑惩罚。
- 对照单级 VQ-AE，并可增加同容量连续瓶颈诊断，分别定位分层收益和量化损失。多项结果并列报告，不随意合成选模权重。

尚无合理的通用数值验收阈值。先测量预处理误差、现有模型误差和 VQ 重建误差，再明确可接受的质量与计算取舍。

## 7. 阶段 B：联合潜空间 flow / diffusion

2026-11-17 根据用户继续讨论扩散与 flow 的要求，将原先的自回归先验建议调整为以下连续潜空间方案。VQ-VAE-2 的重建结构保留；生成器不必沿用原论文的 PixelCNN。

### 7.1 生成变量：量化前连续特征

阶段 A 验收后冻结编码器、两级码本、解码器及其条件编码。对训练片段提取：

```text
h_top    : [B,6, 4,64]  # Q_top 前的特征
q_top     = Q_top(h_top)
h_bottom : [B,6,16,64]  # 读取真实样本和 q_top 后、Q_bottom 前的特征
q_bottom  = Q_bottom(h_bottom)
X_recon   = D(q_top, q_bottom, C, K, presence)
```

`h_bottom` 是下层查询读出与量化 top 条件融合后得到的 64 维向量。应在第一阶段提供明确的 `encode_prequant` 和 `decode_prequant` 接口。后者先分别量化两个输入，再调用最终解码器。由先验生成两级连续向量后，可以直接调用这一接口。

原始 LDM 对 VQ-regularized autoencoder 同样在量化前特征上训练连续生成模型，把量化吸收到解码器中；此处将这一接口适配到两级条件 VQ-VAE-2。这是项目方案，不是原论文已经完成的雷达实验。

两层分别使用训练集非空帧统计的逐通道均值与尺度标准化；尺度设置下限，统计冻结并保存。生成结束先反标准化，再按原始码本欧氏度量查最近邻，避免标准化改变码本匹配规则。

缓存不仅存索引，还必须保存或可确定性重算量化前特征。指纹包括 codec checkpoint、数据 split、坐标归一化、预算策略、条件配置、latent 取值位置和 latent 标准化统计；任何变更必须重建对应缓存。

### 7.2 第一版联合建模两级潜变量

将标准化后的 24 个上层与 96 个下层 token 组成 `[B,120,64]` 的连续张量 Z。Transformer 输入加入层级、物理帧位置和槽位嵌入，并通过交叉注意力读取 30 帧 SMPL 与逐帧几何、可见性条件，以及预算、非空标签。

模型同时预测两层所有潜变量的更新量，学习两层与六帧之间的联合关系。初始噪声可按有效 token 独立采样，生成结果的相关性由联合网络学习。每个片段共享一个生成时间 t，两级分别做尺度归一化与损失归一化，避免 96 个下层 token 的数量自动主导 24 个上层 token。

固定槽位顺序只是潜变量接口，不要求原始点的跨帧对应。阶段 A 中 bottom 编码依赖量化 top 的关系仍保留，阶段 B 学习这些配套特征的联合分布。

### 7.3 路线一：线性路径 flow matching，优先验证

记真实标准化连续潜变量为 Z_data，独立高斯噪声为 epsilon，时间从噪声端 t=0 指向数据端 t=1：

```text
Z_t      = (1-t) * epsilon + t * Z_data
u_target = Z_data - epsilon
L_flow   = masked_MSE(u_theta(Z_t, t, C, K, presence), u_target)
```

采样从高斯噪声开始，数值积分 `dZ/dt = u_theta(Z,t,C,K,presence)` 至数据端，再分层反标准化、量化和解码。第一版使用 Euler/Heun 对照并记录网络求值次数 NFE；不预设 flow 可以一步生成或一定比 DDPM 更快。

这里的 flow 速度场 u 与现有扩散的 v prediction 不是同一个训练目标，不能复用其目标公式、t 方向或采样更新式。

### 7.4 路线二：潜空间 DDPM，作为对照

在同样的连续 Z_data 上定义扩散：

```text
Z_t      = alpha_t * Z_data + sigma_t * epsilon
v_target = alpha_t * epsilon - sigma_t * Z_data
L_diff   = masked_MSE(v_theta(Z_t, t, C, K, presence), v_target)
```

`alpha_t=sqrt(alpha_bar_t)`，`sigma_t=sqrt(1-alpha_bar_t)`。采样采用与该参数化一致的 DDIM 或求解器，从高噪声端迭代到连续潜变量，再走相同的最终量化、解码路径。

可复用当前 v prediction 和采样器的数学形式，但网络输入输出从逐点 XYZ 改为每 token 64 维，时间与两层尺度需单独配置。现有 XYZ 去噪器权重不自动构成可用的 latent prior。

### 7.5 两条连续路线共同的采样链路

```text
C → 预测并采样 K、presence
epsilon [B,120,64]
   → 条件联合 latent flow / DDPM
   → h_top_hat、h_bottom_hat（反标准化后）
   → Q_top、Q_bottom
   → 冻结点集解码器 D(两级码字, C, K, presence)
   → 生成点云，按已知 Th 恢复世界坐标
```

动力学过程中保留连续张量，第一版只在末端查码本。逐步硬量化会改变训练定义的连续过程，需要另立实验。最终解码必须经过两级量化，因为阶段 A 的解码器在码本嵌入上训练。

先验条件分支可以从已有条件编码初始化，但训练时不得改变冻结 codec 的条件表示或码字定义。完整生成只能读取推理可用条件，不能使用 GT 潜变量、预算或非空标签。训练时 GT 预算可用于对应预算条件下的潜变量监督，同时单独训练自主预算、空帧预测；完整成绩使用自主预测。

空帧 latent 固定为 PAD 并从噪声、目标和损失中排除；按预测 presence 构造采样 mask。全空片段直接输出空点集。只有训练 split 拟合 latent 统计。

### 7.6 对照与限制

- 第一版比较同一冻结 codec 上的 latent flow 与 latent DDPM，匹配数据、条件、预算协议和 NFE，并分别报告训练预算与端到端时间。
- 记录连续 latent 误差、末端量化距离、两级码字利用、码本边界敏感性与最终点云分布。量化前误差小不保证码字选择相同；末端投影会改变连续生成分布，仍需点云层面评测。
- 对 GT 的量化前特征执行“标准化→反标准化→量化→解码”应恢复阶段 A 的重建基线，先排除接口和尺度错误。
- 可增加量化后嵌入作为连续生成目标的对照，但其目标支持集离散，末端拟合和量化误差需独立检查；不直接将整数编号当连续数值加噪。
- 若采用离散扩散，状态应是类别/PAD/MASK，使用类别转移与相应目标；这是第三种先验，不与本节 Gaussian DDPM 或连续 flow 的目标混用。
- 如后续采用先生成 top、再条件生成 bottom 的两段模型，应分别训练并评估完整链路；bottom 在 GT top 下训练、在生成 top 下采样的差异需显式检查。联合生成是第一版建议，不是已验证最优结论。

### 7.7 CFAR Top‑128 到实测点云的 Stage 2 条件流（2026-11-25）

> **2026-11-29 更新：** Stage 2 的 codec 已切换为 **continuous-vector XYZV AE**（`latent_mode='continuous_vector'` + `doppler_weight`），不再使用两级 VQ 码本，也不再执行 `encode_prequant`/末端量化。§7.1–7.6 中的 VQ 描述保留为 Stage A 的另一条线；本节的 `Z_gt` 是 `encode_latent` 的连续向量。

在 Stage B 的 SMPL 时序条件旁加入一份物理仿真点云。项目基线以 RF Genesis 的 128 格预算为参考。现有 FMCW 前端先运行 CFAR 或历史背景检测，再按通道总功率保留最强的至多 128 个 RD 格，最后用本机标定的 DBF 测角。在 bend001 的 904 个对齐帧上，评测采用 RF 增益 1e8、便携 CFAR、关闭 RDA，并从第 0 帧初始化背景。使用 Top‑128 时平均输出点数由 610.2 降到 121.1（GT 95.8），高速点逐帧比例由 32.30% 降到 0.68%（GT 0.84%）。Precision@10cm 由 0.413 升到 0.554，Recall 由 0.604 降到 0.435，10cm 网格质量 TV 由 0.869 升到 0.891。物理先验提供回波位置、速度和可见性线索，条件流可进一步修正漏检和局部点数占比。 [FMCW 前端和限额协议](RF_GENESIS_REVIEW_20261124.md#9-rf-genesis-物理前端)

**配对缓存。** 按序列、雷达、帧号与采集时间戳对应同一帧的 SMPL、仿真先验和真实雷达点云。存储 `rf_xyzv [T,128,4]` 与 `rf_valid [T,128]`，切片后供六帧 codec 使用。每帧保留实际有效点，缺位使用 padding 和掩码。点序无需对应，空先验帧仍可用 SMPL 条件建模。先验与 GT 的 XYZ 统一转换到 Stage A 的逐帧 Th 相对坐标与 `xyz_scale`，速度以 m/s 保存。缓存标识记录雷达位姿和轴约定、SMPL 与时间起点、仿真和检测配置、背景初始化帧以及 split。已有 904 帧报告存储了评测指标，训练缓存需要从同一配置重新导出 XYZV。

**源端和目标端。** Stage 2（阶段 B）对齐的是两个配对点云的 latent。先由**专属 RF PTv2 编码器**（`SimulatedPointEncoder`，输入 XYZV）读取物理点云并融合 SMPL 时序条件，投影出流的起点 `Z_rf`。训练目标 `Z_gt` 来自冻结**连续 XYZV AE** 对同帧实测点云执行 `encode_latent`，是 `vector_dim` 连续向量，不是两级量化前特征；不再查码本。物理编码器用 `source_mse` 对齐到 `Z_gt`；`frozen_ae` 是直接用 AE Encoder 编码 RF 的基线。流另外读取 RF token 与 SMPL 时序 token。集合编码与 latent 监督按帧配对。

```text
物理照射 → CFAR Top‑128 → 专属 RF PTv2（XYZV）+ SMPL 时序 → Z_rf
实测 GT → 冻结连续 XYZV AE Encoder → Z_gt（vector_dim 连续向量）

Z_t = (1 - t) * Z_rf + t * Z_gt
u_target = Z_gt - Z_rf

推理：Z_rf → 积分条件流 → 冻结连续 AE Decoder（budget/presence）→ 校正后的点云
```

**冻结范围。** Stage 2 开始时固定整套连续 XYZV AE，包括 Encoder、原有条件编码和 Decoder。Codec 始终处于 `eval()`，关闭参数梯度，从 Stage 2 优化器中排除；continuous-vector 模式没有码本，因此不存在码本 EMA 更新。使用 `encode_latent` 提取监督连续向量，使用 `decode_latent` 在积分完成后直接解码；不再执行 `encode_prequant` 或末端量化。Stage 2 的学习参数位于专属 RF 编码器、条件融合、流速度场和点数及空帧预测分支。验收时核对 codec 的参数，并用真实连续 latent、真实预算和空帧状态复现 Stage A 的重建成绩。 [现有 codec 接口](radar_diffusion/vqvae2.py)

输入的 128 格容量独立于输出点数。第一版沿用连续 AE 的 `32/64/128/256` 点数预算档与空帧接口，推理所需的预算和 presence 由条件分支自主预测。`doppler_weight` 开启时连续 Decoder 输出 XYZ + Doppler，速度指标可按 validation 口径验收；未开启时输出 XYZ，先验多普勒只参与条件编码。

**Stage A 形态与专属编码器。** Stage A 的连续 AE 使用 `latent_mode='continuous_vector'`：上层/下层 slot 读出拼接后经 `to_vector` 压成 `vector_dim` 连续瓶颈，`top_book/bottom_book=None`，Decoder 直接吃连续向量；`doppler_weight>0` 时带 Doppler head。Stage 2 额外训练一个 RF 专用 PTv2（`SimulatedPointEncoder`，输入 XYZV），用 `source_mse` 对齐到 `encode_latent`；`frozen_ae` 是同一冻结 AE Encoder 直接编码 RF 的基线。

Stage 2 选错输出档位时的 codec 鲁棒性，以及所选预算与目标 latent 的配对方式，见 §8.4。

**验收。** 单条 bend001 可用于核查时间戳、坐标和前向链路。正式训练和评测按序列或受试者划分，跨划分不复用重叠片段。使用同一留出 GT 比较物理 Top‑128、只用 SMPL 的 flow、SMPL 加同帧 RF 先验的 flow。两组 flow 固定 codec、数据、预算策略、种子与网络求值次数。并行记录 GT 连续 latent 重建，以判断 Stage A 本身的分布误差。采用完整有效 GT 报告逐帧 Precision、Recall、F1、Chamfer、点数误差、空帧率，以及固定世界网格上的 5/10/20cm 质量 TV 和邻域 W1。 [评测标准](EVALUATION_STANDARD.md)

## 8. 启动阶段 A

训练入口为 `radar_diffusion.train_vqvae2`，使用现有 V5 兼容的 geometry/visibility cache。第一次用新的输出目录，从服务器项目根目录启动单卡短测。

```bash
python -m radar_diffusion.train_vqvae2 \
  --cache data_cache/single_person_v4_visibility_training \
  --output runs/vqvae2_f6_c30_smoke --device cuda:0 \
  --steps 20 --batch-size 1 --validation-clips 8 --preload-data \
  --lr-schedule constant --warmup-steps 0
```

正式训练使用新的输出目录和 `--epochs`。以下 20 个 epoch 是启动预算，实际训练长度根据验证结果调整。

```bash
python -m radar_diffusion.train_vqvae2 \
  --cache data_cache/single_person_v4_visibility_training \
  --output runs/vqvae2_f6_c30 --device cuda:0 \
  --epochs 20 --batch-size 2 --preload-data
```

双卡可用 `torchrun --standalone --nproc_per_node=2 -m radar_diffusion.train_vqvae2`，指定 `--device cuda`，每卡各自 preload。双卡实验使用独立输出目录。恢复时在原输出目录指定 `--resume <输出目录>/last.pt`，`--epochs` 或 `--steps` 表示累计训练长度。检查点保存两级 EMA 状态、优化器、随机状态和数据消费位置，校验缓存指纹、模型、数据设置和卡数。

`best_reconstruction.pt` 按固定验证批的重建损失保存。`best_f1.pt` 是标准化 GT 上序列宏 F1@10cm 的候选。通过 `validation.jsonl` 联合查看局部质量、尾部误差和码本使用情况。离线评测可直接指定留出划分。

Stage 2 使用的 codec 必须是 continuous-vector XYZV AE；在 Stage A 命令中显式加 `--latent-mode continuous_vector --vector-dim 1024 --doppler-weight 0.02`（`vector_dim`/权重按实验配置），否则 `train_latent_flow` 会拒绝 VQ/continuous_tokens 检查点。

```bash
python -m radar_diffusion.evaluate_vqvae2 \
  --cache data_cache/single_person_v4_visibility_training \
  --checkpoint runs/vqvae2_f6_c30/best_reconstruction.pt \
  --split val --max-clips 128 --device cuda:0 \
  --output runs/vqvae2_f6_c30/reconstruction_val.json
```

工程检查覆盖四档 Folding、空帧、码本更新、量化前接口，以及微型缓存上的训练、恢复和评测。

```bash
python -m pytest -q tests/test_folding_decoder.py tests/test_vqvae2.py
```

服务器数据、权重和训练进程保持只读，由用户同步本地实现。capacity 队列运行时遵守现有 code hash 同步约束。需要测试时提供服务器命令；未经用户明确要求，不在本地训练或生成验证产物。权重、码字缓存、图册和日志放在 `.gitignore` 管理的位置。

### 8.1 整骨与头部区域 Query（whole9_v2，2026-11-23）

新实验启用 `--limb-region-queries` 后，默认使用 `whole9_v2`：左右上臂、前臂、大腿、小腿各一个整骨区域，再增加一个头部区域，共 9 个区域 Query，加 23 个自由 Query，总数保持 32。头部采用 SMPL 颈关节 12 到头关节 15 的骨段。骨段不再分半，不给手和脚单独设置区域。区域半径仍为 15 cm，区域损失权重仍为 0.25；分配依据是最近骨段和半径内的 GT 回波，不要求人体各部位均匀分配点数。点到骨段的距离包含端点邻域，因此靠近腕部的手部回波、靠近踝部的脚部回波可由前臂或小腿区域顺带监督；超出邻域的回波继续由全局重建和自由 Query 表达。

区域数量头继续预测各区域点数，单区域上限仍为 `budget // 32`，即各预算档 1/2/4/8 点。自由 Query 可补足整帧剩余点数，没有固定的输出点数比例。本版只调整骨段划分与 Query 数量，不同时调整点数上限或区域损失，以便区分实验效果。高密度区域的计数截断仍需单独检查。

根据用户确认，新区域实验继续默认 `batch_size=8`，非区域原版默认仍为 2；显式 `--batch-size` 可覆盖。与原版比较时需显式匹配 batch、学习率、训练预算和验证条件，不能把 b8 区域版与 b2 原版当作单变量对照。联合查看 F1、Chamfer、尾部误差与 GT 参照的多尺度质量分布。Query 比例接近 GT 点数占比仅是设计动机，不能代替验证。

`limb_region_layout` 写入配置和检查点 identity。旧的区域检查点没有该字段时，训练恢复和离线评测自动还原为 `split12_v1`（12 骨分半、24 区域＋8 自由），保留原骨段顺序、输出和 batch 设置。旧的非区域检查点继续按原版加载。布局变化不能通过 `--resume` 偷换；whole9_v2 实验必须使用新的输出目录，从头训练。未来命名建议包含 `whole9_free23`，避免与旧 `limb24_free8` 目录混淆。

同步后可在服务器执行现有回归命令：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_folding_decoder.py tests/test_vqvae2.py
```

回归覆盖整骨和头部端点、两种布局的梯度和空帧、旧检查点配置还原、默认及显式 batch，以及 32/64/128/256 档全部由自由 Query 补足的情形。本次修改仅在本地准备代码，不启动或停止服务器训练。

### 8.2 GT 粗点集合监督（2026-11-23）

新增 `--coarse-weight`，新实验默认 0.1，设为 0 可关闭。训练总损失额外加入 `coarse_weight * coarse_chamfer`。`coarse_chamfer` 是参与有效输出的粗中心与当前预算化 GT 全部有效点之间的双向平均平方最近邻距离之和，在现有 scaled、Th 相对坐标下计算，再对非空帧取均值。它直接约束 folding 之前的位置，不经过细点偏移；不做 FPS、不额外下采样或去重，不设置均匀性或排斥目标。

普通版只纳入至少有一个有效细点的粗中心。区域版纳入预测输出正数点的区域中心，以及实际参与输出的自由中心；不为预测零点的区域强制生成位置。原有 GT 区域中心/几何监督保留，因此数量头漏检的 GT 区域仍有局部训练信号。空帧与 padding 均不参与粗点集合损失。

训练和验证日志单列 `coarse_chamfer`（设权重 0 时跳过计算、日志记 0，应结合配置解读），`reconstruction` 和两项原有 best 选择规则保持不变。配置权重属于 manifest identity；缺少该字段的历史检查点恢复和评测按 0 处理，避免静默改变原目标。修改权重需新实验目录，不能在原目录直接 resume 偷换目标。0.1 是初始实验权重，并非论文已验证参数；最终仍比较完整输出的 GT 分布、覆盖和尾部误差。

当前继续保留 `whole9_v2` 的 9 区域＋23 自由、区域版 batch=8；未增加此前讨论的额外 8 个躯干锚点。粗点集合监督不提供槽位身份或跨帧对应，也不能单独保证时序稳定。

工具 `tools/analyze_vqvae2_coarse.py` 可对纯自由粗点权重执行只读 CPU 诊断。它通过 hook 读取粗坐标，兼容未同步新增模型代码的服务器版本；单线程、4 序列 LRU，JSON 输出到 stdout。报告包含固定验证片段的粗点/GT 距离、15cm GT 质量、细点偏移和分组质心偏移，以及片段内连续帧的同槽位位移、Hungarian 几何重匹配和可信部位切换。部位由最近 SMPL 骨段粗分（25cm 内，最邻近与次近部位距离差至少 2cm）；5cm 以上匹配收益另列，避免把近重合槽位的小幅排序差异当交换。它们仅为诊断，不是真实散射点身份标签，不进入选模。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_folding_decoder.py tests/test_vqvae2.py tests/test_vqvae2_coarse_diagnostics.py
```

### 8.3 学习率 warmup、cosine 与验证停滞降率（2026-11-24）

新实验默认 `--lr-schedule cosine --warmup-steps 1000 --min-lr 0.00002`，`--lr` 是峰值学习率，默认 0.0002。前 1000 次有效优化器更新线性升至峰值，然后按固定训练总时长做不重启的余弦衰减。学习率只随 `optimizer_steps` 前进，全空 batch 不推进；余弦时长取计划训练批次数，因此出现跳过更新时，最后一个数据批次不一定已经到达衰减终点。短 smoke 应显式关闭 warmup，或使用 constant 模式；cosine 要求总时长大于 warmup。

`--lr-plateau` 默认关闭，可独立或叠加启用。监控固定验证片段的 `losses.reconstruction`，不使用 test，也不把多个分布指标混成总分。warmup 结束后，连续 `--lr-plateau-patience 10` 次有效验证都没有达到相对改善阈值 `--lr-plateau-threshold 0.0001`（0.01%），就把学习率曲线乘以 `--lr-plateau-factor 0.5`。明显改善会重置等待计数；缺失和非有限指标不推进计数。patience 的单位是验证次数，不是 epoch；默认每 1000 批验证一次，10 次约对应 10000 批。

叠加模式由同一个策略计算 `max(min_lr, cosine_lr * plateau_scale)`，不会被下一步 cosine 更新覆盖。warmup 期间允许低于最终学习率下限，且不触发 plateau。三个选项示例：

```bash
# Warmup + cosine（新实验默认）
--lr 0.0002 --lr-schedule cosine --warmup-steps 1000 --min-lr 0.00002

# Warmup + cosine + 验证停滞降率
--lr 0.0002 --lr-schedule cosine --warmup-steps 1000 --min-lr 0.00002 \
  --lr-plateau --lr-plateau-patience 10 --lr-plateau-factor 0.5

# 只根据验证停滞降率
--lr 0.0002 --lr-schedule constant --warmup-steps 0 --min-lr 0.00002 --lr-plateau
```

这些参数需接在 `python -m radar_diffusion.train_vqvae2 ...` 后使用，不是独立 shell 命令。全部数值是初始实验设置，不代表已验证最优。进度条及 `train.jsonl` 记录实际使用的 `lr`；`validation.jsonl` 同时记录最近使用的 `lr`、下次更新的 `lr_next`、`lr_plateau_scale` 和 `lr_reduced_on_plateau`。

调度配置属于 manifest identity；检查点另保存曲线总时长、plateau 最佳值、等待次数和累计缩放，DDP 在验证后广播 rank 0 的调度状态。恢复不会重新 warmup 或重置 plateau。cosine 恢复要求保持原总训练时长，plateau 恢复还要求验证间隔一致；不允许在同一输出目录中静默修改策略。旧检查点没有调度字段时继续保持原固定学习率，要切换新策略应另开实验目录。同步代码不会让已经运行的进程自动采用新策略。

本地回归覆盖 warmup/余弦端点、plateau 阈值与等待次数、下限、组合模式、历史固定学习率兼容，以及中断后恢复与连续训练的权重和逐步学习率完全一致。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_vqvae2_lr.py tests/test_vqvae2.py tests/test_folding_decoder.py tests/test_vqvae2_coarse_diagnostics.py
```

### 8.4 Stage A 多档位训练与 Stage 2 误选档位（2026-11-25）

**待验证的问题。** 同一段实测 GT 除了按规则分配默认档位 `K*`，也可以按其他档位 `K` 重采样并加入 Stage A。例如 `K*=256` 的片段同时产生 `K=128` 和 `K=64` 的训练变体，分别模拟低估一档和两档。希望 Stage 2 选低时，解码器仍能用有限的点保留实测回波的位置、覆盖和局部点数比例。输出点数仍受所选档位限制，点数偏差和空间重建质量分别评估。

**Stage A 的做法。** 保留默认档位的训练样本，并按实验配比追加来自同一段原始 GT 的低档变体。每个样本直接从原始 GT 逐帧调用现有重采样逻辑。一个片段内的非空帧共用所选预算，空帧沿用原始空帧掩码。编码输入、重建目标、有效点掩码与 Decoder 的 `budget` 使用同一档位。对照组与增强组使用相同的片段划分和训练步数，记录各档位占比。该逻辑对 continuous-vector AE 与 VQ 均适用；Stage 2 的 flow 侧通过 codec checkpoint 的 `identity['data']['budget_aug']` 继承同一配置。 [数据管线](radar_diffusion/data_v5.py) [点数档位与重采样](radar_diffusion/count_tiers.py)

**实现（2026-11-25）。** `train_vqvae2` 新增 `--budget-aug 'from:to[:fraction],...'`。数据集层按稳定哈希选择低档变体。`tier` 仍记默认档，`budget`、重采样目标、`counts`/`mask` 与 Decoder 条件使用变体档。在线验证仍使用默认档。规范化配置进入 data manifest identity。`config.json` 的 `training_budget_counts` 记录各档样本量，`training_budget_variant_clips` 记录实际追加的变体数量。改变增强配置需新建输出目录。

```bash
python -m radar_diffusion.train_vqvae2 ... \
  --budget-aug '256:128:0.5,256:64:0.1,128:64:0.25,64:32:0.25' \
  --lr-schedule cosine --min-lr 0.000005 --no-lr-plateau
```

低档变体在建数据集时固定，和默认档样本一起进入全局 shuffle。选中两个变体的片段会在数据集中占三个索引，因此按相同步数比较时也要记录变体带来的片段权重变化。把上一段命令中的增强参数改为 `--budget-aug '256:128,256:64'`，即可为每个默认档为 256 的训练片段追加这两个变体。

20261124_012828 这轮开启 plateau 后在 160k 已降到 2e-5 下限，随后 120k 步指标基本走平；新 run 应关闭 plateau 并把 `min_lr` 降到 5e-6，避免把调度饱和误判为配方饱和。单变量比较时，对照组使用相同 schedule、相同步数且省略 `--budget-aug`。

**Stage 2 的配对。** 冻结增强后的整套连续 XYZV AE。让流读取所选预算 `K`，监督目标用同一档位 GT 经 `encode_latent` 产生的连续向量 `Z_gt(K)`（不是两级 prequant），解码也使用 `K`。档位预测分支仍以默认档位 `K*` 为标签，逐帧 presence 仍用真实空帧状态监督。若流产生的是 `Z_gt(256)` 一类的连续 latent，而 Decoder 收到 128 或 64，这属于跨档位解码。上述同档位增强不会直接训练这一组合，需用 `encode_latent` 和 `decode_latent` 单独评测。若这种错配在端到端评测中常见，再测试显式的跨档位重建训练。 [Codec 接口](radar_diffusion/vqvae2.py)

**实现（2026-11-29）。** `train_latent_flow` 从 Stage A codec checkpoint 的 `identity['data']['budget_aug']` 读取 Stage A 的多档位配置，只传给 **train split**；val 保持默认档。Stage 2 `identity` 记录 `budget_aug`，改变它需新建输出目录。专属 RF PTv2 由 `SimulatedPointEncoder` 实现（输入 XYZV），用 `source_mse` 对齐冻结连续 AE 的 `encode_latent`；`frozen_ae` 是直接用 AE Encoder 编码 RF 的基线。Stage 2 只接受 `latent_mode='continuous_vector'` 且 `doppler_weight>0` 的 codec。回归测试见 `tests/test_latent_flow.py`。

```bash
python -m radar_diffusion.prepare_latent_flow_rf \
  --cache "$cache" --data-root "$dataset_compact" --calibrations "$calibration.json" \
  --smpl-model "$SMPL_MODEL" --output "$rf_root" --split train val --gain 1e8

python -m radar_diffusion.train_latent_flow \
  --codec "$codec/last.pt" --cache "$cache" --rf-root "$rf_root" \
  --output "$stage2" --steps 20000 --source-encoder ptv2 --device cuda:0
```

```bash
python -m pytest -q tests/test_folding_decoder.py tests/test_vqvae2.py tests/test_latent_flow.py
```


**验收。** 在同一批留出片段上对比现有 codec 和多档位 codec，分别报告默认档位、`256→128`、`256→64`。每种误选情况用相同的解码预算，分别测同档位 latent、默认档 latent 和 Stage 2 自主预测三个条件；连续 AE 下前两者分别是 `encode_latent(K)` 和 `encode_latent(K*)`，都在连续空间，不查码本。使用原始 GT 作为参照，将同档位重采样本身的误差一并报告。记录点数误差、Precision、Recall、F1、Chamfer、覆盖，以及匹配 GT 网格分布的 5/10/20cm TV 和 W1，检查误选档时的改善和默认档的性能变化。 [评测标准](EVALUATION_STANDARD.md)

离线 codec 评测可用 `--budget-pair`。先在指定 split 中筛出默认档为源档的片段，再用固定 seed 选取同一批片段。报告顶层给出默认档重建，`budget_pair.target_latent` 给出目标档编码和解码，`budget_pair.nominal_latent` 给出默认档编码、目标档解码。三组均报告 `count_vs_raw`，均可在 Stage 2 接入前完成。连续 AE 下三组 latent 都是 `vector_dim` 连续向量，`encode_latent`/`decode_latent` 直接使用；端到端结果需要 Stage 2 自主预测。

```bash
python -m radar_diffusion.evaluate_vqvae2 --cache "$cache" --checkpoint "$checkpoint" \
  --split val --max-clips 0 --budget-pair 256:128 --output "$output_dir/codec_256_to_128.json"
```

测 256→64 时改用 `--budget-pair 256:64`，并使用单独的输出路径。比较两个 checkpoint 时固定 cache、split、训练重采样设置、评测 seed 和片段上限。

## 9. 依据

- Razavi et al., [Generating Diverse High-Fidelity Images with VQ-VAE-2](https://arxiv.org/html/1906.00446v1)，尤其是 §2.1、§3.1、§3.2：分层 codec、EMA 更新和两级条件先验。
- Wu et al., [Point Transformer V2](https://arxiv.org/abs/2210.05666)：局部注意力与网格池化。Lee et al., [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html)：可学习查询池化。本方案的层级读出和槽位数量是项目适配设计。
- Rombach et al., [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/html/2112.10752v2)，§3.1、§3.2、Appendix G：VQ 正则自编码器的量化前连续潜空间与末端量化接口。
- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/html/2210.02747v2)；Liu et al., [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/html/2209.03003v1)：连续概率路径与速度场回归。
- 项目 [评测标准](EVALUATION_STANDARD.md)、[V5 使用说明](TEMPORAL_V5_QUICKSTART.md) 和 [项目约定](AGENTS.md)。本文所有点云结构尺寸、损失组合和适配方案均为项目设计建议，不是原论文实验结论。
