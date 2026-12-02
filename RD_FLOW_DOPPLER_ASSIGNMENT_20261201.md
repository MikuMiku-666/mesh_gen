# Flow 点云回投与 RD 多普勒赋值

整理日期 2026-12-01。离线对照已接入评测入口，待在服务器验证。

## 目标

让 Flow 生成三维位置，从阶段一生成的 `RD_pred` 为每个点读取径向速度。当前 [RD 编码器](radar_diffusion/rd_flow_encoder.py) 把距离–多普勒概率图压成全局特征，[Flow 训练和验证入口](radar_diffusion/train_latent_flow.py) 随后通过 XYZV AE 解码，并从解码器的速度 logits 采样。这个链路可以利用 RD 的速度信息，但输出点没有显式保留与输入 RD 格的对应关系。

第一版把 RD 赋速作为后处理。它读取同帧的 Flow 世界坐标、阶段一预测概率和检出格，以及已有的 SMPL 表面位置与运动。输出沿用 Flow 的 XYZ 与点数，匹配成功的点从预测格读取离散速度。阶段一的误检和漏检仍会影响结果，速度赋值的收益需要单独验证。

## 数据和匹配

### 1. 将 XYZ 回投到距离轴

用每条序列的标定雷达原点 $\mathbf{o}$ 将世界坐标点 $\mathbf{x}_i$ 转成斜距 $R_i=\|\mathbf{x}_i-\mathbf{o}\|_2$。首版沿用 [现有 RD 回投](radar_diffusion/rd_init.py) 的最近整数格规则，令 $\hat r_i=\operatorname{round}(R_i/\Delta R)$。距离和速度的步长、零速列均与 [FMCW 参数](radar_diffusion/fmcw.py) 一致，超出 RD 网格的点记为无法匹配。

XYZ 只能确定距离行。一只手靠近雷达、另一只手远离雷达时，两只手可能在同一个距离行，对应两个符号相反的速度峰。用整行最大峰给每个点赋值，会把两只手都分配到同一个速度。

### 2. 为每个点找候选格

- 从冻结的 `RD_pred` 检出掩码选候选，保留每格概率 $p_{r,d}$。第一轮沿用已验证的检出阈值，在同距及相邻距离行内搜索，初始窗口取 $|r-\hat r_i|\le 1$。按验证结果决定是否需要扩大窗口。
- 以生成点为中心，从邻近 SMPL 表面锚点估计径向速度先验。先将锚点的世界速度投影到其雷达视线方向，再按锚点到生成点的距离加权。附近有两个不同运动方向时，保留多个候选速度及其权重。表面支持弱时降低该先验的权重，避免把多径或偏离表面的回波强制归到最近肢体。
- 每条候选边的分数同时考虑斜距偏差 $|R_i-r\Delta R|$、检出置信度和速度先验对该 Doppler bin 的支持。距离项以格宽归一化，速度项按速度分辨率或验证集上固定的容差归一化。所有权重在验证集冻结后再做测试集评估。

### 3. 整帧一对一分配

对同帧的点和候选 RD 格做最小代价二分匹配，允许选择一个带代价的未匹配选项。每个生成点最多分到一个格，每个格最多分给一个点，避免单个高速峰被多个点重复使用。该约束沿用 [实测点与检出格一对一的核验](RD_TO_3D_NEURAL_ANGLE_DESIGN_20261130.md#21-为什么-rd-格到真实三维点云在实际上严格是一对一的)。

对分到 $(r_j,d_j)$ 的生成点，直接写入

$$
v_i = (d_j-d_0)\,\Delta V,
$$

其中 $d_0$ 是零速列。保留原始 XYZ，同步输出来源格、置信度和速度有效标记。匹配失败的点保留其 XYZ，速度标为未知，供下游按掩码处理。未使用的预测格单独计数，尤其要报告高速格。源格在相邻距离行时，原 XYZ 回投所得的距离格与来源格可能不同，评测时记录该差异。

## 验证

用同一冻结检出器、同一 Flow checkpoint 和同一批片段，每个片段只生成一次最终 XYZ。对这份 XYZ 比较 AE 速度头、距离加 RD 置信度的一对一匹配、加入 SMPL 速度先验的一对一匹配。脚本同时记录预测 RD 对实测 RD 的结果。

| 指标 | 计算口径 |
|---|---|
| 速度赋值覆盖率 | 有效速度点占全部生成点的比例，同时报告未匹配点、未使用预测格和高速格使用率。 |
| 速度误差及符号 | 先按 XYZ 位置匹配实测点，再比较匹配且速度有效的点。报告径向速度 MAE、速度符号正确率和一格容差命中率，单独统计实测速度绝对值不低于 1 m/s 的点。 |
| 高速点带速度的空间覆盖 | 以全部实测高速点为分母，报告在 5 cm 内找到同号且速度相差不超过一格的生成点的比例。未匹配或速度未知算未覆盖。 |
| RD 和速度分布 | 对同帧比较 `RD_pred`、速度头输出点云回投的 RD、赋速后点云回投的 RD 与实测 RD。报告精确格 F1、高速格召回、速度 W1 和距离–速度联合分布差异。 |
| XYZ 一致性 | 两个赋速版本使用同一份 XYZ 与点掩码，空间 F1、Chamfer、局部点数分布和总点数应一致。 |

RD 评测时根据输出 XYZ 重新计算距离格，用已赋速度回投多普勒格。来源格的使用率与最终点云回投的命中率分别统计。速度直方图只能说明峰的数量和幅值是否保住，同帧的位置与速度联合指标才能识别把左右手速度互换的情况。整体评测遵循 [真实雷达分布标准](EVALUATION_STANDARD.md)。

### 评测入口

首版采用检出阈值 0.25 和正负 1 个距离格的搜索范围。代价由连续距离误差、检出概率和可用的 SMPL 软先验组成。径向速度使用雷达指向表面的单位射线投影，远离雷达为正。若替换为闲置格或两点互换的代价接近，且速度差相隔至少两个 Doppler bin，则将这些点标为速度未知。SMPL 运动无效的帧使用距离和 RD 置信度。

同步后先在固定 50% 验证集运行以下命令。

```bash
cd /mnt/data/lzy/workspace/mesh_gen
python -m pytest -q tests/test_rd_flow_velocity.py tests/test_rd_flow_encoder.py
CUDA_VISIBLE_DEVICES=0 python -m radar_diffusion.evaluate_latent_flow \
  --cache data_cache/single_person_smpl_holdout_20261129/training \
  --codec runs/stage2_xyzv_smpl_pooled_b32_holdout_20261129_ae/last.pt \
  --checkpoint runs/stage2_xyzv_rd_pred_xattn_b32_holdout_20261129_joint/last.pt \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --detector runs/rd_detector_f6_c30_b16_20261129/best_loss.pt \
  --split val --fraction .5 --compare-rd-velocity --device cuda:0 \
  --output runs/validation/rd_flow_velocity_assignment_val.json
```

报告的新增对照在 `rd_velocity_comparison.methods`，使用原始实测 XYZV。主指标读各方法的 `point_pooled.fast_joint_recall_5cm` 和 `point_pooled.generated_velocity_coverage`。前者的分母为所有实测高速点，后者的分母为所有生成点。报告同时保留逐序列指标、最近点速度误差、速度分布、RD 精确格指标和来源格的使用情况。参数在验证集确定后，用 `--split test --fraction 1` 和新的输出路径评估留出测试集。
