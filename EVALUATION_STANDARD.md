# 真实雷达分布的评测标准

## 核心目标（用户确认，2026-11-03）

生成目标是给定人体动作、位置和雷达条件下，真实雷达回波点云的**非均匀分布**。原始数据本身有局部聚集、密集区、稀疏区和孤立回波；聚团本身不是错误。不能以人体表面均匀采样、点间距离更大或点云更分散作为默认质量标准。

应检查生成与GT之间聚集位置、尺度、点数占比、局部数量和覆盖的差异。不要仅凭存在团块就称为模式崩溃；不要默认使用排斥、去团块、按聚集程度删点或孤立点删除来美化结果。物理散射来源、遮挡和多径等解释需要额外证据。

## 指标与解释

| 维度 | 指标 | 标准 |
|---|---|---|
| 位置和范围 | 世界坐标质心、分位边界、斜距/高度分布 | 对照GT，不独立居中或ICP对齐 |
| 覆盖和接近程度 | Chamfer、Precision/Recall/F1、体素IoU | 对照实测点集；对N敏感，不单独代表全部质量 |
| 双向尾部误差 | `chamfer_top5pct_m`、`chamfer_top10pct_m`、`chamfer_top20pct_m` | 两个方向各自取最大的 5%、10% 或 20% 最近邻欧氏距离求均值，再将两方向均值等权平均。各方向取点数向上取整，单位为米，任一侧为空时记为 null |
| 密集区位置和相对点数占比 | `voxel_mass_tv_5cm/10cm/20cm` | 多尺度固定世界网格中，生成与GT的归一化质量TV，越小越相似 |
| 聚集尺度和密度分布 | kNN距离W1、`neighbor_fraction_w1_5cm/10cm/20cm` | 比较生成与GT描述分布；不最小化原始聚集程度 |
| 总点数 | NLL、MAE、W1、区间覆盖和空帧率 | 与归一化空间质量分开报告 |
| 人体局部区域 | 区域计数误差、占据一致性、unmatched统计 | 参照GT的同一分区，不要求各区域均匀分配 |

网格TV：在5/10/20cm的固定世界原点floor网格统计全部有效点，每个云分别除以自身N，计算 `0.5*sum(abs(p_generated-p_GT))`，范围[0,1]。匹配聚团GT时为0；移动聚团或不恰当的均匀化会增加差异。单纯复制整个点集不改变归一化质量，N差异单独评测。固定网格有边界效应，因此同时报告多个尺度。

邻域比例W1：计算每个查询点半径5/10/20cm内其他点占该云其余点数的比例，分母N−1，再比较生成与GT的经验W1。最多查询512个确定性点，搜索邻居时使用全点集；只排除查询行自身，不去重真实重合回波。比例本身只描述密度，不能认为越小越好；W1不单独定位聚团位置，应与网格TV共同判断。

单边空的网格TV为1，双空的几何TV不定义；任一云少于2点时邻域W1不定义。缺项以null和跳过数量报告，不当作零。空帧匹配继续单独报告。

## 集合级与参考带指标（set_level_v2，2026-11-09）

逐帧指标把每一帧生成与该帧唯一一次GT观测比较，无法区分模型误差与真实采集的随机差异。下列诊断保留原逐帧指标、主协议指纹和选模规则。实现见 `radar_diffusion/set_metrics.py`，在线验证和离线评测都输出 `generation_validation.set_level` 对应的集合诊断。

- **参考带**：在同动作、点数档、距离档的层内把真实帧两两伪配对（优先不同序列），模型侧只纳入配对覆盖的条件。比较两侧误差中位数，`band_ratio` 接近1表示与伪配对中位误差接近，大于1表示模型侧误差更大。F1、Precision、Recall 和 IoU 用 `1 - score` 转成误差后再求比值，Precision 和 Recall 的GT参考取两个配对方向。参考误差为零或有效配对不足时比值为 null，仍可看原始分数。
- **描述子**：点数(log1p)、质心、斜距分位、三轴跨度、RMS半径、占据体素数、kNN平均距离、5/10/20cm邻域占比、体素质量熵、斜距/离轴/方位/高度分位。只用于比较分布，不设"均匀"目标，不因聚团本身扣分。
- **池化空间与点数**：把所有帧的归一化体素质量、点数分布分别池化后比较（TV / W1），参照值为真实数据随机二分半集的中位数。两边样本量不同，半集参照只用于描述波动尺度。体素质量跳过空云，点数分布保留空云。
- **描述子集合差异**：报告 MMD 和 1-NN。等距近邻按同类比例计分。`mmd2_label_shuffle_tail_fraction` 是打乱标签后 MMD 不小于实测值的比例（含有限次修正），`one_nn_excess` 是实测同类近邻比例相对打乱标签基线的差。序列内帧和条件内重复采样有关联，这两项只作诊断，不能用于显著性或等价性判断。低于 1-NN 随机基线也可能由近似复刻或共同条件造成。
- **条件内离散度**：在有伪配对的条件上，将多次生成的条件内描述子方差取均值，再与 GT 伪配对描述子平方差均值的一半比较。`reference_variance_proxy` 包含动作幅度、位置和个体差异，每个真实条件只有一次观测，无法据此推断真实条件内方差或判定坍缩。应看各字段、覆盖的条件数及采样次数。

所有量均为描述性诊断，**不进入选模打分、不设综合权重、不跨 `set_level.version` 比较**。参考带只代表近似条件之间的差异，不能当作同一条件下的重复采集噪声；处于带内也不足以证明模型与GT等价。对比候选时固定同一 split、条件、采样步数、seed、重复次数和诊断设置。旧报告中的 `set_level_v1` 及其 `mmd2_p_value` 不用于现版解读；复用原有权重重评即可。

工具：`python tools/set_level_check.py` 用合成数据自检（iid / 平移 / 坍缩 / 过散四种已知情形）；`python tools/set_level_check.py --report <evaluate报告>...` 读取真实报告读数。

### 整帧点云 1-NNA-CD

离线评测用 `--one-nna-cd` 启用，需同时指定正数 `--sample-steps` 和 `--max-examples`。每次采样在世界坐标下混合等量 GT 和生成点云，使用 PointFlow 的双向平均平方最近点距离之和作为 Chamfer 距离，保留每帧全部点，排除查询帧自身，等距近邻按同类比例计分。报告 `generation_validation.one_nna_cd`（当前 `one_nna_cd_v2`）同时输出两套结果：

- `paired`：保留同条件的 GT-生成配对，`direction = lower_is_better`。0 表示每次生成都最接近自己的同条件 GT；数值越低说明配对越紧，**不能与 0.5 随机基线比较**，也不能单独用于模型排序。
- `unmatched`：从每条查询的候选集中排除同条件的配对帧，得到真正的两样本 1-NN。`direction = closer_to_chance_is_better`；0.5 为随机基线，明显高于 0.5 表示生成云彼此聚团/模式坍缩，低于 0.5 表示生成云之间的相似度低于 GT 云之间的相似度。

两套结果都按每次采样分别报告总体、GT 类、生成类准确率、随机基线、平局查询数、保留条件和空帧计数。任一侧为空时，两侧同时排除该条件；比较模型时核对保留条件与空帧计数一致，并同时查看空帧与点数表现。两者都只作描述性诊断，不进入选模；旧 `one_nna_cd_v1` 报告只有配对版，不能与新版的 `unmatched` 直接比较。每次采样需比较所有点云对，建议先在相同的小批条件上对照。

### 复现和交接

同步代码后，先在服务器运行合成回归。已有 V4 48/96 权重可直接使用对应的组合缓存做离线对照，示例使用两个训练目录中的 `best_generated.pt`。

```bash
cd /mnt/data/lzy/workspace/mesh_gen
python -m pytest -q tests/test_set_metrics.py tests/test_evaluation_protocol.py tests/test_metrics.py tests/test_reference_density.py
python tools/set_level_check.py

mkdir -p runs/validation/eval_v4_set_level_v2
for suffix in '' _s96; do
  python -m radar_diffusion.evaluate \
    --cache "data_cache/single_person_v4_visibility_training${suffix}" \
    --checkpoint "runs/single_person_v4_visibility${suffix}/best_generated.pt" \
    --split val --max-examples 128 --sample-steps 50 --samples-per-condition 2 \
    --seed 20261103 --cohort-seed 20261103 --device cuda:1 --one-nna-cd \
    --output "runs/validation/eval_v4_set_level_v2/v4${suffix}.json"
done
python tools/set_level_check.py --report runs/validation/eval_v4_set_level_v2/v4.json \
  runs/validation/eval_v4_set_level_v2/v4_s96.json
```

优先对照序列宏 F1、Chamfer 及其尾部、点数误差，以及 5/10/20cm GT 质量差异，再用参考带和集合指标定位原因。对照表只能说明该批固定验证条件上的差异。正式结论仍用留出测试或下游任务验证。

## 高速离体簇诊断

RD Angle 和 XYZV Flow 的离线评测可加 `--offbody-smpl-model assets/smpl/SMPL_NEUTRAL.pkl`，在报告的 `fast_offbody_clusters` 中输出全局和按动作的结果。评测读取所选帧的原始实测 XYZV，排除全零占位行。生成与 GT 共用对应帧的 SMPL 网格和雷达原点。SMPL 标注从训练缓存的 `source_root` 读取，可用 `--offbody-smpl-root` 指定迁移后的路径。标注文件须与缓存记录的 SHA256 一致。

- **簇出现率和分布**。对 `|v|≥2 m/s`、距最近网格顶点超过 25 cm 的点，以 12 cm 为连接距离构建空间连通分量，至少 5 点才计为一簇。分别报告 GT 和生成侧的出现帧率、每簇点数、簇点占全部高速点的比例，以及斜距、有符号径向速度的直方图和 W1。空帧参与出现率统计。
- **高速联合召回**。分别统计离体高速点、离体高速簇的成员点，以及距网格顶点不超过 25 cm 且距手臂骨段不超过 15 cm 的近臂高速点。对各组 GT 点，在生成点中查找同一个候选，要求空间距离不超过 5 cm、速度同号且误差不超过一个 Doppler 格。空间覆盖单独报告，无该组 GT 时召回为 null。
- **对照口径**。GT 的分布统计每个序列帧记录一次，生成分布和联合召回按每次采样统计。比较候选时核对 `condition_ids_sha256`，并使用一致的采样预算。该诊断描述几何离体及其生成表现，真实离体回波继续参与完整 GT 的评测。

RD Angle 离线运行示例，环境变量 `ANGLE_CKPT`、`DETECTOR_CKPT` 分别指向 Stage 2 权重及它实际配对的原始 Stage 1 权重。已有的 XYZV Flow 评测命令可加相同的模型参数启用该报告。

```bash
python3 -m radar_diffusion.evaluate_rd_angle \
  --cache data_cache/single_person_smpl_holdout_20261129_armfix_20261205/training \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --checkpoint "$ANGLE_CKPT" --detector "$DETECTOR_CKPT" \
  --offbody-smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --split val --validation-fraction 0.5 \
  --device cuda:0 --output runs/validation/rd_angle_fast_offbody.json
```

## 选模和旧结果

自动best继续按既有固定协议的序列宏F1@10cm选择，**它只是覆盖型候选冠军，不代表整体分布最优**。整体判断必须联合位置、数量、GT参照密度和覆盖，并说明取舍；不额外奖励均匀性。本次不改写已有best，也不随意给辅助指标设置综合权重。集合级指标目前只做影子报告（shadow）：只有当它们与下游任务排序一致并经过独立验证后，才考虑进入选模。

新增密度结果标记独立版本 `reference_distribution_standard.version = reference_matched_density_v1`，在线与离线共用实现。原F1、Chamfer、kNN定义和主选择协议指纹保持不变；旧报告缺少新增项表示未评估，不能当作0。比较新密度指标需要版本一致。旧权重可直接重评，无需重训或重建缓存。

单个GT只是一帧随机观测，不要求逐点复刻；需多次采样、固定条件组和序列宏统计。固定GT N实验仅作诊断，不能当作自主生成成绩。最终采用留出测试或下游效用验证，不依据test反复选模。
