# XYZV 自主生成验证实验

本实验补充“在真实 XYZ 上预测 V”的逐点诊断，验证实际使用链路：`SMPL → 自主生成 XYZ → 生成 V`。不为生成点寻找最近 GT 速度标签，也不要求两份随机点云逐点对应。代码已实现，尚未运行服务器实验；不预先给出性能结论。

## 实验矩阵

固定同一批留出 SMPL 条件，每条件生成 4 份 XYZ，使用独立、可重现的条件/重复编号种子。同一份生成 XYZ 同时送给两种速度方法，保证速度方法比较时 XYZ 完全相同。另对同条件的真实 XYZ 做相同速度生成，隔离速度模型本身与生成 XYZ 分布变化的影响。

| 报告分组 | XYZ 来源 | V 来源 | 作用 |
|---|---|---|---|
| `real_xyz_diagnostic/geometric` | 实测 | 无限距离最近锚点几何投影 | 先验基线 |
| `real_xyz_diagnostic/learned` | 实测 | 已训练分支随机采样 | V 分布建模诊断 |
| `generated/geometric` | 扩散自主采样 | 同上几何基线 | 无需训练的完整 XYZV 基线 |
| `generated/learned` | 与上一行相同的自主 XYZ | 同上已训练分支 | 正式迁移链路 |

学习分支使用随机 V，不使用条件均值代替采样。此处真实 XYZ 诊断也比较分布，不是此前的逐点条件均值 MAE。几何方法复用 22D 条件中的表面锚点（通常 48 个）；区域编号是这些确定性面中心的索引，不等同于命名的人体解剖部位。15 cm 外统一列入 unmatched 区域，同时另按距离分桶。

## 服务器命令

同步代码，在服务器仓库根目录执行。先回归检查，再用独立路径小规模跑通：

```bash
python -m pytest -q tests/test_xyzv_metrics.py tests/test_velocity.py tests/test_geometric_velocity.py tests/test_evaluation_protocol.py

python -u -m radar_diffusion.evaluate_xyzv \
  --cache data_cache/single_person_v2_surface_velocity \
  --xyz-checkpoint runs/single_person_v3/best_generated.pt \
  --velocity-checkpoint runs/single_person_v3_velocity/best.pt \
  --velocity-positive away --csv-units-per-mps 1 \
  --split val --max-examples 8 --samples-per-condition 2 --sample-steps 10 \
  --seed 20261107 --cohort-seed 20261107 --device cuda:1 \
  --output runs/single_person_v3_velocity/xyzv_val_smoke.json

python -u -m radar_diffusion.evaluate_xyzv \
  --cache data_cache/single_person_v2_surface_velocity \
  --xyz-checkpoint runs/single_person_v3/best_generated.pt \
  --velocity-checkpoint runs/single_person_v3_velocity/best.pt \
  --velocity-positive away --csv-units-per-mps 1 \
  --split val --max-examples 128 --samples-per-condition 4 --sample-steps 50 \
  --seed 20261107 --cohort-seed 20261107 --device cuda:1 \
  --output runs/single_person_v3_velocity/xyzv_val_best.json
```

去掉 `--velocity-checkpoint` 可仅评估几何方案。比较 `best.pt` 与 `last.pt` 时，重复正式命令，仅改变速度权重及输出路径；其余配置、父 XYZ checkpoint 和缓存保持相同。扩展至 512 条件时所有候选一起重评，不能与 128 条件混比。每条件重复数和每个点数均由生成器自主决定；没有强制使用 GT N，没有 best-of-seeds 或生成后删点。确定方案后再将 split 改成 test，另存最终报告，不反复用 test 调参。

输出 JSON 不得已存在。包含完整逐条件/逐重复行、条件宏汇总、序列宏汇总、动作分组、协议指纹和缓存/权重摘要。速度方法间先比较相同输入 XYZ 的结果；`real_xyz_diagnostic` 与 `generated` 的差异是迁移诊断，不单独证明因果或收敛。只有比较设置、参考条件和协议指纹一致的报告才可直接比较；权重摘要另行核对。

## 指标如何解释

所有 V 先根据显式 `--csv-units-per-mps` 转成 m/s；符号保留 CSV 配置方向。必须与学习分支训练配置一致。单位、方向和时间对齐仍沿用采集假设，不能由低指标自动证明正确。

| 维度 | 字段 / 定义 | 用途 |
|---|---|---|
| 速度幅度与符号 | `velocity_w1_mps`、`abs_velocity_w1_mps` | 不同点数下比较经验分布，越小越接近 |
| 分位与方向质量 | 两侧 `abs_v_p50/p90/p95_mps`、正/负/近静止比例及 `sign_mass_tv` | 检查速度尾部、方向质量分配；不是逐点方向准确率 |
| 空间和速度的联合分布 | `xyzv_mass_tv_5cm/10cm/20cm` | 固定世界原点网格位置＋固定速度桶的归一化质量 TV |
| 雷达距离和速度 | `range_velocity_mass_tv_25cm` | 25 cm 斜距桶＋速度桶，避免全局直方图掩盖位置错误 |
| 人体区域和速度 | `region_velocity_mass_tv` 及每区域 W1/质量占比差 | 同一 SMPL 区域中的 V 分布与出点占比 |
| 远离人体的点 | ≤15 cm、15–30 cm、>30 cm 各桶 W1/质量占比差 | 检查此前没有几何速度的点，以及生成点分布是否外移 |
| 局部雷达距离 | 0–1、1–2、2–3、≥3 m 内各自的 W1/质量差 | 检查同一距离范围内的速度 |
| 有效性与点数 | V 覆盖率、两侧点数、空云标记 | 不让缺失 V 或不同 N 被归一化隐藏 |

速度桶的切点固定为 `[-2,-1,-0.5,-0.2,0.2,0.5,1,2] m/s`，两端开放，不裁剪大速度；桶边界采用 NumPy digitize 的默认左闭右开规则。独立的方向比例采用 `V < -0.2`、`|V| ≤ 0.2`、`V > 0.2`，与其 `sign_mass_tv` 一致。

联合 TV 对每份点云按有效 XYZV 总数单独归一化，再计算 `0.5*Σ|p_generated-p_GT|`；不偏好均匀点云，也不惩罚重复真实回波本身。缺失 V 从条件分布中排除，并单独报告覆盖率；单侧为空的 TV 为 1、双空为 null，缺少任一侧样本的 W1 为 null，汇总记录跳过数量。某区域一侧没有点时，W1 无法评分；必须联合看质量占比差和联合 TV，不能忽略缺失区域。

`xyz_generation` 复用现有自主 XYZ 协议，同时报告点数 MAE/W1、空帧、F1、尾部 Chamfer 和 GT 参照密度指标；不做独立居中或 ICP。若全局速度 W1 好但 XYZV 联合 TV 差，可能只是速度总量相似、位置关系不匹配，应进一步检查区域结果。离散网格存在边界和单帧随机采样误差，因此联合多个尺度和多次采样判断，不要求零误差。

## V6 下游增强对照协议

此部分是下一阶段可执行的实验设计，**当前未实现 V6 数据导入器或 51 帧增强打包，也没有启动 V6 训练**。已只读核对同级 `mm-smpl/SMPL_V6.md`：其标准输入为 51 帧 XYZV，当前使用三级编码器。不得用本次单帧报告或相邻独立采样帧冒充已完成的时序增强验证。

准备好连续序列导入后，固定以下组别，使用相同 V6 架构、初始化种子和真实划分。A 保留标准训练预算；B/C/D 匹配总更新数及按步数定义的学习率日程，其中 C/D 的真实数据曝光量、生成动作与混合策略完全相同。建议至少 3 个种子，报告每种子结果、均值和标准差。

| 组别 | 训练输入 | 要排除的混淆 |
|---|---|---|
| A | 仅真实 XYZV | 标准基线 |
| B | 真实 XYZV 重采样，匹配增强组的更新数 | 收益是否仅来自更多优化步骤 |
| C | 真实＋生成 XYZ＋几何 V | 无需学习速度的增强基线 |
| D | 真实＋与 C 相同的生成 XYZ＋学习 V | 相同动作、位置、XYZ、混合比例下测量速度分支价值 |

增强样本只能来自训练侧动作及允许的外部 SMPL；首先核对生成器、V 分支和 V6 的 train/val/test 序列/受试者清单交集，避免生成器已经见过 V6 留出数据。不能拿 V6 测试 SMPL 生成增强样本。生成/真实混合比例先在训练/验证阶段固定，例如 1:1，再保持 C/D 相同；记录每轮真实/生成样本曝光量。扩展动作的落点、朝向、速度和帧率须落在当前雷达条件覆盖范围内，并记录外部数据许可与来源。

连续 51 帧需要保留真实时间间隔、身份、SMPL 标签和点掩码；V 使用原采集单位/方向进入 V6，并验证其归一化处理一致。空间几何变换与径向 V 必须遵循同一雷达条件。除单帧联合分布外，还需额外检查连续序列的点数变化、区域速度分位轨迹及差分统计；当前逐点 V 随机残差不包含专门的时序相关模型。

模型与超参数只按真实验证集选择，最终在完全相同的真实留出测试集报告既有 V6 主指标、手臂/身体区域和逐动作结果，检查是否以其他动作退化换取平均提升。启动前还需核对 V6 当前训练引擎的内置 test 行为，确保测试指标没有参与选模；不把单次随机种子的提升当作稳定收益。

本地本次仅做静态代码检查；服务器权重、训练进程、数据和同级 V6 代码均未修改。

## 旧划分下的 SMPL Cross-attention 对照（2026-11-30）

Flow 通过 cross-attention 读取未池化的人体特征后，联合微调得到的点云几何小幅改善。一个可能的解释是，Flow 更容易利用已有 SMPL 条件中的局部结构。冻结 Decoder 阶段的 Flow 训练损失只有小幅波动，降低潜空间向量场预测难度仍是待验证的假设。

两组使用 `single_person_smpl_holdout_20261116` 旧划分、同一份 1024 维 XYZV AE、同一批 RF 仿真点云、XYZV PTv2 源编码器和 batch size 32。检查点中的 AE、缓存、模拟输入、训练种子与验证样本身份一致。验证集为同一组 32 个 clip、192 帧，来自 15 条序列。Pooled 基线将 AE 条件分支生成的 SMPL token 做均值池化。Cross-attention 版保留这一路池化条件，并让 Flow 在每次向量场预测时访问同一批未池化 token。两组均先冻结 AE 训练 30,000 步，再解冻 Decoder 联合微调。实现见 [Latent Flow 的 SMPL 条件](radar_diffusion/latent_flow.py)。

### 等预算验证结果

两组均取总计 50,000 步的验证记录，其中 20,000 步为联合微调。空间指标使用原始实测点云作为参照。高速指标使用 AE 规范点云及其速度，定义高速为 `|v| ≥ 1 m/s`。

| 指标 | Pooled | Cross-attention |
|---|---:|---:|
| F1@5cm ↑ | 0.3774 | 0.3875 |
| F1@10cm ↑ | 0.7077 | 0.7139 |
| Chamfer ↓ | 9.11 cm | 8.91 cm |
| 10cm 体素质量 TV ↓ | 0.7425 | 0.7336 |
| 每帧点数 MAE ↓ | 61.20 | 60.13 |
| 高速 GT 点的 5cm 空间覆盖率 ↑ | 49.9% | 52.8% |
| 已覆盖高速点的同向高速概率 ↑ | 26.6% | 24.8% |
| 绝对速度分布 W1 ↓ | 0.2255 m/s | 0.2254 m/s |

Cross-attention 覆盖了更多高速点的空间位置，已覆盖位置上的同向高速概率则有所下降。该版本独自续训至 60,000 步时，F1@10cm 为 0.7163，Chamfer 为 8.83 cm，高速点空间覆盖率为 54.3%。等预算比较以 50,000 步为准。

### Flow 预测难度的证据

下表是相同训练步数区间内 `train.jsonl` 的 `flow` 项均值。每档包含 100 条记录，按每 50 步记录一次。

| 总步数区间 | 阶段 | Pooled | Cross-attention |
|---|---|---:|---:|
| (5,000, 10,000] | Decoder 冻结 | 0.51465 | 0.51114 |
| (15,000, 20,000] | Decoder 冻结 | 0.21622 | 0.21654 |
| (25,000, 30,000] | Decoder 冻结 | 0.12505 | 0.12274 |
| (35,000, 40,000] | 联合微调 | 0.09511 | 0.09631 |
| (45,000, 50,000] | 联合微调 | 0.09878 | 0.09982 |

冻结阶段最后一档的 Flow loss 约低 1.8%，阶段结束时的 F1@10cm 从 0.5395 到 0.5422。联合微调最后一档的重建损失从 0.30477 降至 0.29941，Flow loss 略高。现有验证日志衡量的是解码后的生成点云，向量场本身的泛化误差需要在相同验证 clip、插值时间 `t` 和评价口径下直接测量。以上数字来自旧划分的一次等预算对照，额外的 cross-attention 参数也可能贡献了部分收益。

服务器原始记录位于 `runs/stage2_xyzv_flow_b32_20261128`、`runs/stage2_xyzv_joint_b32_20261128`、`runs/stage2_xyzv_smpl_xattn_flow_b32_20261129` 和 `runs/stage2_xyzv_smpl_xattn_joint_b32_20261129`，各目录下的 `train.jsonl` 和 `validation.jsonl` 分别保存训练和验证记录。
