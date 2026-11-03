# 密度条件 V3：运动先验与局部点数监督

V3 保留 V2 的可变点数 XYZ 扩散、全局点数分布和几何条件，并在 22D 表面速度条件上增加局部占据、正点数和可微密度监督。训练架构必须显式指定 `--architecture v3`；`auto` 遇到几何缓存仍选择 V2。

当前服务器已有 `data_cache/single_person_v2_surface_velocity`，其 `geometry.surface_dim` 应为 22，可直接用于 V3。若该缓存不可用，可从原 V1 点云缓存另建 22D 缓存。保留现有 V1/V2 缓存，不覆盖或删除它们。本文提供启动命令；本次没有启动训练或推送。V3 尚无长训结果，当前实现不能证明它比 V1/V2 有收益。

## V3 增加了什么

- **软运动先验。** 表面特征附加 SMPL 变形后三角面中心的世界速度和朝雷达方向的有符号径向速度。占据概率以 `|v_r|` 初始化先验：可训练阈值初值 0.1 m/s、过渡宽度初值 0.05 m/s；sigmoid 概率范围为 0.05 到 0.95。该先验以 logit 加到可学习的局部占据 logit 上，因此不是硬掩码，模型可以根据数据修正它。速度来自 SMPL 相邻有效帧，不是雷达 CSV 中的测量速度，也不是伪造的伪标签。缓存预处理及条件导出会拒绝中心帧速度不可用的样本，避免把未知速度当作实测零速度。
- **局部统计头。** 每个表面锚点及一个 unmatched 区域有占据 BCE 和正点数 `1 + NegativeBinomial(μ, r)` NLL。正点数项只在目标区域有点时计算；全局点数仍由 V2 的 `p(N|条件)` 预测。局部占据概率与条件正点数均值组成期望强度 `p × E[N|N>0]`，作为表面 token、全局特征及点数特征的附加条件；它不会独立抽样各区域点数或硬性分配生成点。
- **局部监督区域。** 训练时，每个有效雷达点只计入半径 0.15 m 内最近的一个表面锚点；不在任一锚点半径内的点进入 unmatched。多个点可以落在同一锚点。这只是基于空间邻近的统计分区，不表示雷达散射点与人体表面存在物理来源对应，也不是点云与锚点的一对一匹配。
- **扩散密度损失。** 对真实点和预测的 `x0` 使用同一套可微 softmax Gaussian 区域 membership：锚点带宽默认 0.08 m，另含背景 unmatched 区域。对各区域 `log1p(count)` 使用 Smooth L1，并按 `alpha_bar` 加权。训练配置中的 `xyz_scale` 取自缓存归一化，米制半径和带宽会换算到模型使用的归一化坐标。
- **V2 主目标继续保留。** 默认附加权重为 occupancy 0.1、局部正点数 0.05、密度 0.1；全局点数损失、扩散损失和质心辅助损失仍按 V2 路径计算。关闭新增损失和 conditioning 也不意味着参数结构与 V2 相同，因此不应宣称这等同于 V2。

局部统计使用真实点云作为**训练/teacher-forced 目标**；推理只读取 SMPL、雷达和运动条件，不将真实点云或局部目标计数作为输入。

密度评测遵循 [真实雷达分布标准](EVALUATION_STANDARD.md)：GT本身的非均匀聚团是需要学习的目标，不能默认视为错误。新增多尺度区域质量TV和邻域比例W1均对照GT，不使用均匀性或排斥目标。已有V3训练损失对照GT区域统计，本次不修改训练目标或权重。

## 缓存

先检查服务器已有缓存：`data_cache/single_person_v2_surface_velocity/index.json` 中 `geometry.surface_dim` 应为 `22`，表面点数应为 `48`。满足时直接训练，不重新生成缓存。

若没有该缓存，从完成的原 V1 缓存和同一份数据/SMPL 资产生成独立输出目录：

```bash
python -u -m radar_diffusion.prepare_v2 \
  --base-cache data_cache/single_person_v1 \
  --root dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --surface-points 48 \
  --output data_cache/single_person_v2_surface_velocity \
  --surface-velocity
```

`--surface-velocity` 产生 V3 所需 22D 表面条件，必须使用新目录，不能拿普通 18D V2 缓存训练 V3。它沿用 V1 的点云、划分和 train-only 归一化，不要求重做 V1 点云缓存；几何预处理仍需可访问匹配的 SMPL 标签和资产。若缓存中已有相同预处理产物，脚本可以复用。不要删除原缓存。

## 从头训练

示例使用完整训练集 10 轮、batch 16、`cuda:1`，每 5000 步验证并生成 128 个固定验证条件、每条件 2 次、50 步采样。若服务器 GPU 编号或资源不同，调整 `--device`、batch 和 worker 数；训练命令尚未在服务器执行。

```bash
python -u -m radar_diffusion.train \
  --cache data_cache/single_person_v2_surface_velocity \
  --architecture v3 \
  --output runs/single_person_v3 \
  --device cuda:1 \
  --epochs 10 \
  --batch-size 16 \
  --num-workers 4 \
  --seed 1234 \
  --eval-every 5000 \
  --generation-eval-every 5000 \
  --generation-eval-samples 128 \
  --generation-eval-repeats 2 \
  --generation-eval-steps 50 \
  --generation-eval-seed 20261103 \
  --generation-eval-cohort-seed 20261103
```

训练默认全局打乱训练窗口、无放回遍历，保留最后不足一批的样本；`--epochs 10` 是总目标轮数。`last.pt` 用于恢复；启用生成验证时 `best.pt` 和 `best_generated.pt` 都指向固定协议生成冠军，`best_loss.pt` 单独保存损失代理最优。默认额外保留生成前 3 名候选供统一复评，输出 `training_status.json` 描述近期生成趋势。这些名称都不代表 V3 已经收敛或测试集胜出。EMA 默认启用，推理优先使用 EMA 权重。

V3 从头开始训练，不能用 V1 或 V2 checkpoint 初始化或 resume。中断后可用同一 V3 缓存、checkpoint、训练配置和输出目录恢复，例如：

```bash
python -u -m radar_diffusion.train \
  --cache data_cache/single_person_v2_surface_velocity \
  --architecture v3 \
  --output runs/single_person_v3 \
  --resume runs/single_person_v3/last.pt \
  --device cuda:1 --epochs 10 --batch-size 16 --num-workers 4 \
  --eval-every 5000 --generation-eval-every 5000
```

恢复时 `--epochs 10` 仍表示总共完成 10 轮。检查点会恢复在线权重、优化器、EMA、随机状态和已消费的 epoch/batch 游标；显式提供的 V3 参数必须与 checkpoint 配置一致。

## 单项消融

每个消融使用新的输出目录，从头训练；保持缓存、随机种子、训练轮数和评测协议相同。与完整 V3 比较：

```bash
# 关闭运动先验
--no-v3-motion-prior

# 保留局部头和 conditioning，但不计入 x0 密度损失
--v3-density-weight 0

# 保留局部训练损失，但不把密度估计注入扩散条件
--no-v3-density-conditioning
```

这些是加到训练命令中的可选参数，每个实验应使用单独的 `--output`。还可分别调节 `--v3-occupancy-weight`、`--v3-local-count-weight`、`--v3-local-radius-m`、`--v3-density-bandwidth-m`、`--v3-radial-threshold-mps` 和 `--v3-radial-transition-mps`；所有参数会写入模型配置，resume 时不能与原配置冲突。

## 生成、评测与可视化

对验证集做固定条件、多次自主采样。比较 V2 与 V3 时，使用同一批底层样本、split、`max-examples`、cohort seed、generation seed、采样步数、每条件重复数、雷达配置和聚合方式；报告中的 `generation_protocol_fingerprint` 应一致。fingerprint 不一致时不要把分数差异归因于模型。示例：

```bash
python -m radar_diffusion.evaluate \
  --cache data_cache/single_person_v2_surface_velocity \
  --checkpoint runs/single_person_v3/best_generated.pt \
  --split val --max-examples 128 \
  --sample-steps 50 --samples-per-condition 2 \
  --seed 20261103 --cohort-seed 20261103 \
  --device cuda:1 \
  --output runs/single_person_v3/val_generated.json
```

`max-examples` 按序列和固定种子抽样；设为 0 可用完整 split。评估要同时看全局点数 NLL、MAE、分布 W1 和空帧率，以及世界坐标空间误差、Precision/Recall/F1、覆盖和点密度分布；点数 MAE 或单一几何指标都不足以评价条件生成。确定方案后再在 test 上作一次报告，不用 test 选择模型或超参数。

训练时用 128 条件选模，直接使用上面相同的 128 条件可重现其排序；扩大条件组时必须对所有候选一起重评。推荐在训练完成后使用 `tools/select_checkpoint.py` 做 512 条件、每条件 4 次的统一复评，并运行 `tools/check_training.py --run runs/single_person_v3` 检查轮数趋势。具体命令与边界见 [统一评测协议](EVALUATION_PROTOCOL_20261103.md)。

评测 JSON 的 `local_density_diagnostics` 是 teacher-forced 局部头诊断（占据 Brier、正区域计数 MAE、unmatched 比例及附加损失），不是生成点的自主区域计数质量：这些目标由真实点云构造。自主生成质量请看 `sample-steps` 打开的生成指标与固定协议报告。单独评测时 `--sample-steps 0` 会关闭自主生成。

`local_density_generation` 单独统计自主生成点云的局部质量：各区域点数 MAE、占据 F1 和未关联区域点数绝对误差。`motion_strata` 使用固定的 `|v_r| < 0.05 m/s` 与 `|v_r| >= 0.1 m/s` 两组，分别报告真实/生成的出点率，以及已经出点区域的平均点数；中间速度段不归入这两组。这两个分组阈值是诊断定义，不随可学习先验阈值改变，也不是传感器已确认的物理门槛。统计对每次生成重复对应 GT，按区域观测合并，不表示区域或相邻帧独立，不用于因果/显著性结论。

`local_density_diagnostics` 只覆盖训练点数上限内的样本；没有可评分样本时，其诊断数值为 `null`。自主生成的局部统计仍包含所选全部参考帧，不因为参考点数超过模型上限而略过。

对新动作，SMPL 轨迹、帧率和雷达配置需与模型对应；SMPL 资产及 48 个锚点必须与缓存一致，radar position/direction 也必须一致。以下坐标仅为默认示例，若缓存使用了其他位置或方向，应传入缓存对应值。请求中心帧必须有完整、连续的运动上下文，才能计算 22D 表面速度。

```bash
python -m radar_diffusion.prepare condition \
  --smpl new_motion/smpl.json --frame-index 100 --fps 15 --window 15 \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl --surface-points 48 \
  --radar-position 0 0 2.1 --radar-direction 0 0 -1 \
  --surface-velocity --output generated/condition_v3.npz

python -m radar_diffusion.sample \
  --checkpoint runs/single_person_v3/best_generated.pt \
  --condition generated/condition_v3.npz \
  --output generated/radar_v3.npz --samples 4 --steps 50 --device cuda:1
```

条件导出只需要 SMPL 和已知雷达配置，不需要真实点云。输出中的 `occupancy_probability`、`positive_count_mean` 和 `expected_local_count` 是由条件计算的局部先验诊断；生成时仍由全局点数头采样总点数，点坐标由扩散模型生成，不会按这些期望强度硬分配。

上述三个数组形状为 `[samples, surface_points + 1]`，最后一列代表未关联区域。`expected_local_count` 的总和是辅助局部边际均值之和，尚未与全局点数头强制一致，因此不能当作本次生成的总点数；实际总数读取 `counts`。背景区域没有径向速度门控，由单独的可学习分支预测。

缓存帧的世界坐标对照图可用普通可视化命令：

```bash
python tools/visualize_generation.py \
  --cache data_cache/single_person_v2_surface_velocity \
  --checkpoint runs/single_person_v3/best_generated.pt \
  --output-dir runs/single_person_v3/visual_val \
  --split val --samples 4 --steps 50 --device cuda:1
```

评测和可视化将验证帧真实点云用于报告比较，但生成器推理输入仅包括人体/雷达条件；不会把真实点云、GT 局部计数或目标强度送入采样器。世界坐标指标不做 ICP、点云重心对齐或硬删除异常远点。

## 当前证据范围

本地 `python -m pytest -q` 已通过 84 项检查，含 CPU/CUDA 梯度、空帧和补齐、几何缓存、训练与验证、EMA/断点恢复、独立生成及离线评测。使用合成小数据核验流程，没有启动服务器正式训练。详细范围和局限见 [V3 实现验证记录](analysis/density_v3_validation_20261103.json)。

本次也将服务器既有的 22D 表面速度预处理和共享评测协议整合回本地代码，避免基于过时的本地 V2 继续开发。服务器上的训练进程、权重和日志保持不变。按 README 的 Git 流程同步代码后，再在新的输出目录手动启动 V3；不能用 V2 权重执行 V3 resume。

V3 是新的训练架构和辅助目标，且额外引入了局部头及 conditioning 参数。关闭 motion prior、密度损失和 density conditioning 也不构成与 V2 参数同构的模型，更不能据此宣称 V3 等价于 V2。应在相同缓存源、固定验证条件与 generation fingerprint 下完成长训和消融；目前尚无长训结果或收益结论。
