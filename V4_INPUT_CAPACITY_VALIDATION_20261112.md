# V4 输入/容量验证计划（2026-11-12）

**状态（2026-11-12 更新）：own-data capacity sweep 已启动；baseline 从 step 24000 续跑，local/combined 排队，统一使用 `--preload-data`。探针仍未实现。服务器数据、权重和训练进程默认只读；训练进程变更需用户明确确认，本地代码改动由用户通过 Git 同步。**

## 1. 背景与目标

当前从 mmBody 对照回到自有数据集。需要回答的不是“V4 参数够不够大”，而是三个分开的问题：

| 问题 | 验证手段 | 失败意味着 |
|---|---|---|
| **能不能接收** | 真实 batch 的 shape/dtype/归一化/梯度检查 | 输入接口或归一化有问题 |
| **有没有在用** | 条件消融、置换、反事实扰动 | 模型忽略该条件，加容量没用 |
| **容量够不够** | 小样本过拟合 + capacity sweep | 去噪器/基座容量不足 |
| **泛化够不够** | held-out 序列/人员/动作 | 数据覆盖或条件多样性不足 |

已有 `tests/test_model_v4.py:8` 的合成测试和 2026-11-08 服务器 PPU 验收只证明**接线和梯度存在**，不证明训练后的模型真的在用这些条件。不能把“forward 能跑”当作“输入被接受”。

## 2. 当前状态

### 2.1 已有训练产物（自有数据）

| 项目 | 目录 | 备注 |
|---|---|---|
| V4-48 物理可见性 | `runs/v4_s48_ddp_b128_parallel`、`runs/single_person_v4_visibility` | 首批 V4 训练 |
| V4-96 | `runs/v4_s96_ddp_b128_parallel`、`runs/single_person_v4_visibility_s96`、`runs/v4_s96_ddp_b128_retrain` | 是否完成看各自 `training_status.json` |
| V4-48 + cosine | `runs/v4_s48_ddp_b128_cosine` | 与 capacity runner 的协议不同 |
| V3 速度分支 | `runs/single_person_v3_velocity` | 不是 V4 速度分支 |

mmBody 的 `runs/mmbody_fit50_mmwaveflow_v4_s48_cosine_midfinal` 不属于自有数据。该 run 的 best D2M 为 `0.01734 m²`（step 3090），step 15450 为 `0.01813 m²`；单 run、单 seed，不能据此判断自有数据。

### 2.2 已实现但未训练

| 项目 | 代码/入口 | 训练状态 | 说明 |
|---|---|---|---|
| V4 + local geometry | `model_v4.py:16`、`local_geometry.py:13`、`train.py:529`，有单测 | **未训练** | 每个 denoiser block 加 16 近邻的局部注意力残差，按 `alpha_bar²` 门控；默认关闭。现有 V4 checkpoint 不含该分支，启用后不能直接 resume，需要新训或自定义部分加载。只有可选 2-step smoke 入口。 |
| V4 capacity 变体：inducing64 / inducing128 / depth8 / local / combined | `tools/run_v4_capacity_experiments.py:30`、`tools/V4_CAPACITY_EXPERIMENTS.md` | **未训练** | 六组固定协议（含 baseline）在服务器 `runs/` 里没看到 `v4_capacity_20261111/` 的完成产物。capacity runner 的 baseline 协议为 15 epochs own、batch32/rank、lr4e-4、cosine，与现有 V4-48 权重不同，不能直接混比。 |
| V4 速度分支 | `train_velocity.py:153` 支持 `radar_visibility_v4` | **未训练** | 只有 V3 速度权重；V4 速度分支要绑定选定的 V4 XYZ checkpoint 后单独训练。它是雷达径向 V 的三分量高斯混合预测，不是 flow matching 的速度场。 |
| V4-96 + local geometry | 架构/runner 可配 96 cache | **未训练** | 没有 96+local 的 run；capacity runner 默认 own cache 是 48。 |
| V4-96 + velocity | 同上 | **未训练** | 先定 48/96 主线，再挂速度分支。 |
| V4 + DPM-Solver++ 少步 | `model_v2.py:693` | 不需要训练 | 推理侧已实现，但没有 10/20 步系统评测；可作为 flow matching 的低成本对照。 |

### 2.3 仅设计、未实现

- **一次散射/散射强度代理**：只有设计文档，未实现。
- **手臂速度修正**（`ARM_VELOCITY_CORRECTION_DESIGN_20261111.md`）：只有设计文档，未实现。
- **占据重采样**：已实现，但属于后处理，不是 V4 训练分支；已用于视频，未与 V4 训练联合消融。
- **4 视角/EasyMocap 稠密重建**：尚未接入。

## 3. 当前 V4 输入契约

| 字段 | 形状（示意） | 说明 |
|---|---|---|
| `features` | `[B, T, 173]` | 全局条件，含身体中心速度等 |
| `joint_features` | `[B, T, 24, 17]` | 24 个关节，含世界速度 |
| `surface_features` | `[B, S, 22]` | S=48/96 个表面锚点 |
| `physics_region_features` | `[B, S, 13]` | 完整网格可见性聚合到区域 |
| `physics_global_features` | `[B, 8]` | 全局物理量 |
| `points` / `mask` / `counts` | `[B, N, 3]` / `[B, N]` / `[B]` | 目标点云与可变点数 |

条件键定义见 `radar_diffusion/data.py:20` 的 `MODEL_CONDITION_KEYS`。V4 的物理编码器见 `radar_diffusion/model_v4.py:43`；`local_geometry` 作用于去噪器中的 noisy points，不是新的条件输入分支。

## 4. 验证方案（从便宜到贵）

### Step 0：真实数据接口审计（不训练，半天）

- 取一个真实 batch，检查所有条件字段 finite、shape、归一化、常量通道/低方差。
- 重点检查 physics 13D/8D 是否有大量常量或全零区域；如果有，先查缓存、掩码和归一化，不要先怪模型。
- forward/backward，统计 `physics_region_encoder`、`physics_global_encoder`、surface/joint/global 编码器的梯度范数。
- 该步只验证“接口通、梯度在”，不验证训练后的利用率。

### Step 1：条件消融/置换（不训练，现有 V4-48/96 checkpoint）

固定 cohort、固定 seed、固定 GT counts（隔离 count head），生成：

- `full`
- `physics_zero` / `physics_shuffle`（跨 batch 置换）
- `surface_zero` / `surface_shuffle`
- `joint_zero` / `joint_shuffle`
- `global_zero`（正控制）
- `all_zero`（负控制）

指标：

- `CD(full, ablated)`：输出变化量；接近 0 说明该条件被忽略。
- `F1 / Chamfer vs GT`：消融后是否变差。
- 自主点数下的 `count MAE/W1`、密度 TV、per-region density。
- 物理消融应让 visible/occluded 区域的点分布出现方向合理的变化，而不是只变噪声。

判定：

- `global_zero` 应大幅变化；若不变，评测/条件注入有问题。
- `physics_zero/shuffle` 应有可见但较小的变化；若 CD≈0、指标不变，说明模型没在用物理输入，此时加容量、加 token 都没用。
- `surface/joint` 同理；若 joint 消融无影响，模型可能只靠 global feature。
- 固定种子和相同初始噪声，确保 full 与 ablated 可配对比较。

### Step 2：小样本过拟合（短训练，验证容量/优化）

- 固定 32–128 帧（需要一个小 cache，或给 `train.py` 加 `--max-train-examples` 之类的固定子集入口）。
- 训练 `baseline` 和 `local`，目标是训练 loss 明显下降、能复现这些小样本。
- 连小样本都拟合不了 → 容量/优化/归一化问题；先试 `depth8`、`inducing128`、`local`，再查 LR/EMA。
- 能拟合但 held-out 差 → 数据/泛化问题，不是容量。

### Step 3：capacity sweep（正式训练）

用已实现的 runner：

```bash
python tools/run_v4_capacity_experiments.py --datasets own \
  --variants baseline local combined --devices 0 1 --preload-data
```

预算够再加 `inducing64 inducing128 depth8`；1 seed 只做筛选，结论要 3 seeds。

**数据管线前提（2026-11-12 实测）**：own cache 有 132 个序列且全局 shuffle；不要用 runner 的小 LRU/低 worker 默认（8 序列；历史服务器 0 workers，本地 runner 现为 4）做长跑。必须加 `--preload-data`（约 2.32 GiB/rank，~7 s/rank），否则每个样本都要重新 `np.load`、SHA256 校验和可见性对齐，实测约 46 ms/sample、GPU 利用率很低；preload 后约 0.07 ms/sample，step 从 ~1.8 s 降到 ~0.1 s。数据管线参数属于 manifest identity，改参数必须新建输出根；保留 checkpoint 的续跑方法见 `tools/V4_CAPACITY_EXPERIMENTS.md`。

解释：

- `depth8`/`inducing128`/`local` 稳定提升验证集和生成指标 → 容量/token 交互是瓶颈。
- 所有变体平台相同 → 容量不是瓶颈，回到数据/条件/表示。
- train 改善但 val/test 不改善 → 过拟合，不是容量。
- runner 的 baseline 是独立协议，必须用同一 runner 的 baseline 做对照，不能拿现有 V4-48 权重替代。

### Step 4：如果要接 4 视角/EasyMocap 稠密几何

- 冻结 V4，加一个轻量 adapter/新条件编码器，只训 adapter；看梯度是否流动、输出是否对新增条件敏感。
- 如果 adapter 能改善 held-out 指标，说明基座可接受；否则先做 `local`/`depth8`/`inducing`，再考虑改 backbone。
- 不要和 tokenizer 替换、96+local、velocity 同时改。

## 5. 判定标准

| 检查 | 通过 | 不通过 |
|---|---|---|
| 接口审计 | 所有条件有限、归一化一致、各编码器梯度非零 | 常量通道、NaN、形状/尺度错误、分支无梯度 |
| 条件消融 | 正控制大幅变化；physics/surface/joint 有方向合理的可见变化 | 消融前后 CD≈0、指标不变 |
| 小样本过拟合 | 训练 loss 明显下降，同帧生成接近 GT | 连小样本都拟合不了 |
| capacity sweep | 更大/更深/local 稳定改善验证与生成 | 所有变体平台相同 → 不是容量问题 |
| 泛化 | held-out 序列/人员/动作稳定 | 只在训练集好 → 数据/覆盖问题 |

## 6. 相关结论（供明天衔接）

### 6.1 扩散 vs flow matching

- 当前主线是 v-prediction 条件扩散：`prediction_type="v"`、1000 扩散步、DDIM/DPM-Solver++ 50 步采样；`model_v2.py:34/534/660/693`。
- v-prediction 已经在学速度场，其 probability-flow ODE 与 CFM 关系很近；差别主要是概率路径、coupling、sampler，不是完全不同的范式。
- 不建议现在整体切换 flow matching。先用现有 DPM-Solver++ 做 10/20 步评测；如果质量保持，已经拿到主要效率收益。
- mmWaveFlow（CVPR 2026）不是“只换了 flow”：它用可逆 transport 统一 dense/sparse 点云增强与生成，条件含稠密深度点云、固定 512 点、15 帧上下文。只把扩散目标换成 CFM 不会复现它的结果。
- 如果以后要做 flow matching，优先做受控消融（同一 V4 backbone/条件/数据/预算，只换 v-loss 与 sampler），或研究“SMPL 表面/深度 → 稀疏雷达点”的 transport，而不是简单噪声→点云。

### 6.2 FastVGGT/VGGT 与 4 视角

- FastVGGT 是 VGGT 的免训练加速版，不是新领域；VGGT 输出场景几何/位姿，不输出 SMPL，也不建模雷达物理。
- 4 视角 + EasyMocap 标定使 VGGT 可用于**每个同步时刻的静态多视角快照**：逐帧 4 视角重建稠密人体点图，再用 EasyMocap 位姿对齐；适合稠密/衣物表面或静态房间遮挡，不适合替代 SMPL 标签。
- 不要用 raw radar/SMPL token 直接替换 VGGT token；用 adapter/几何锚定（OmniVGGT、LiDAR-VGGT 的思路）。
- 对当前 V4 任务，VGGT 只能做辅助几何先验，不是雷达点云生成器。

### 6.3 当前优先级

1. V4 输入是否被使用（Step 0/1）。
2. 如果被使用但指标平台，再做容量（Step 2/3）。
3. V4 速度分支在选定 XYZ checkpoint 后单独训练。
4. Flow matching 只作为受控实验，不作为必要迁移。
5. 4 视角/VGGT 只作为稠密几何或房间遮挡的支线，不进入主线。

## 7. 明天继续（待办）

- [ ] 决定是否实现只读探针 `tools/probe_v4_conditions.py`，支持 `full/physics_zero/physics_shuffle/surface_zero/joint_zero/global_zero`，输出 ΔCD/ΔF1/Δcount/Δdensity 和梯度范数，并补回归测试。
- [ ] 在服务器用 V4-48 和 V4-96 checkpoint 跑 Step 0/1；固定 cohort、seed、GT counts，记录 full 与 ablated 的配对结果。
- [ ] 根据 Step 1 结果决定是否做 Step 2 小样本过拟合；如果需要，先准备固定子集 cache 或 `--max-train-examples` 入口。
- [ ] 如果 Step 1/2 通过，再启动 capacity sweep（先 `baseline local combined`，1 seed 筛选，3 seeds 结论）。
- [ ] 选定 V4 XYZ checkpoint 后，再训练 V4 速度分支；不要与容量实验同时改。
- [ ] 如果要接 4 视角/EasyMocap 稠密几何，先设计 adapter，不要替换 tokenizer。
- [ ] 不要同时改：物理可见性、local geometry、96+local、velocity、flow matching；一次只动一个变量。

## 8. 参考

- `radar_diffusion/model_v4.py`：V4 物理编码器与条件组合。
- `radar_diffusion/local_geometry.py`：local geometry 分支。
- `radar_diffusion/model_v2.py`：v-prediction、DDIM、DPM-Solver++。
- `radar_diffusion/train_velocity.py`：V4 速度分支支持。
- `tools/run_v4_capacity_experiments.py`、`tools/V4_CAPACITY_EXPERIMENTS.md`：capacity 套件。
- `tests/test_model_v4.py`：合成条件响应测试（只证明接线）。
- `SERVER_ACCEPTANCE_20261108.md`：PPU 前向/反向与物理分支梯度验收（只证明接线）。
- `PHYSICS_VISIBILITY_TRAINING.md`：V4 训练、mmWaveFlow 对照差异。
- `EVALUATION_STANDARD.md`：真实雷达分布评测口径。
- `ARM_VELOCITY_CORRECTION_DESIGN_20261111.md`：手臂速度修正（待实现）。
- `HUMAN_SINGLE_BOUNCE_PHYSICS_DESIGN_20261107.md`：一次散射设计（待实现）。
