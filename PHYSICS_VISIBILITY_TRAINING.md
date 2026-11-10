# V4 可见性条件训练

V4 在 V3 的 22D 表面几何条件之外，增加独立的区域可见性编码器（13D）和全局物理编码器（8D）。默认配置使用 24 个关节和 48 个表面几何令牌。区域物理编码进入表面令牌，全局物理编码进入全局条件，二者同时进入点数条件。训练沿用 V3 的损失、真实 GT 监督和评测协议。

本次仅准备训练入口与验收，不启动正式训练。模型是否改善生成分布，需要训练后的留出集、多 seed 对照；缓存与代码验证通过不代表生成质量已改善。

## 数据与版本

- 几何源：`data_cache/single_person_v2_surface_velocity`，保留原 22D 语义。
- 可见性源：`data_cache/single_person_v3_visibility_v2`，`human_visibility_v2`。
- 组合训练入口：`data_cache/single_person_v4_visibility_training`，索引 `version=4`。
- 新模型：`radar_visibility_v4`；训练参数用 `--architecture v4`。
- 正式输出：`runs/single_person_v4_visibility`。

组合缓存仅保存引用与来源签名，不复制旧点云或几何缓存。区域 13D / 全局 8D 标准化仅由 train 的有效窗口中心拟合；所有区域共用每通道统计。常量通道的 scale 取 1。val/test 不参与拟合。

准备器核对基础缓存、几何索引、物理索引、SMPL 资产、固定面集、区域顺序、划分及逐帧对齐。正式训练拒绝 partial 缓存。检查点保存物理条件和标准化来源；断点恢复、评测和采样使用相同条件，来源不一致时拒绝运行。

旧 V3 检查点继续使用旧缓存。V4 是独立架构，不能用旧 V3 的 `last.pt` 作为 V4 断点恢复；默认从头训练。

## 重建准备流程

完整流程和历史验收入口见 [HANDOVER_20261108.md](HANDOVER_20261108.md)。原始 NumPy 后端继续保留；服务器可用显式 native 后端和独立序列并行构建。native 只加速射线栅格化，聚合仍用 NumPy；其源码 hash、编译选项和运行参数写入缓存索引，编译产物写入忽略的 `runs/` 目录。

```bash
python -m pytest -q tests

python -u tools/prepare_physics_cache_parallel.py \
  --base-cache data_cache/single_person_v1 \
  --root dataset_compact --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --geometry-cache data_cache/single_person_v2_surface_velocity \
  --grid-profile training-audit --surface-points 48 --supersample 8 \
  --workers 16 --raster-backend native \
  --output data_cache/single_person_v3_visibility_v2

python -u tools/validate_physics_cache.py \
  --cache data_cache/single_person_v3_visibility_v2 \
  --require-complete --verify-source \
  --report runs/validation/visibility_v2_full_check.json

python -u tools/prepare_physics_training_cache.py \
  --cache data_cache/single_person_v2_surface_velocity \
  --physics-cache data_cache/single_person_v3_visibility_v2 \
  --output data_cache/single_person_v4_visibility_training
```

不要在训练期间重写源缓存或索引。并行数和后端不改变数值签名，但运行记录改变会影响索引 hash；若确实重建来源索引，须重新准备组合训练入口，并按来源检查决定能否复用检查点。

## 最终启动训练

在服务器项目目录、PT 环境运行：

```bash
bash tools/train_visibility_v4.sh
```

脚本采用现有 V3 基线的配置：width 192、6 blocks、6 heads、32 inducing、1000 diffusion steps、batch 16、10 epochs、lr 0.0002、seed 1234、EMA 0.999、4 个数据加载进程，设备 `cuda:1`。验证种子及每 5000 步的生成验证配置也与基线一致。PPU 通过该环境的 CUDA 接口使用。

中断后恢复：

```bash
bash tools/train_visibility_v4.sh \
  --resume runs/single_person_v4_visibility/last.pt
```

脚本末尾允许追加显式参数，例如 `--device cuda:0`。更改训练计划应记录在实验说明中；不要覆盖既有 V3 输出。

## 96 锚点对照（2026-11-09）

V4-96 使用 96 个 SMPL 表面锚点。每个锚点对应 22D 表面条件和 13D 可见性条件，模型共接收 24 个关节和 96 个表面几何令牌。对照使用相同的 V1 点云缓存、划分、15 cm 局部归属半径、10 轮训练计划和生成验证协议。几何原点为 2.1 m，物理原点为 2.404 m，角度子采样为 8×。

同步代码后，在服务器 PT 环境执行：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
bash tools/prepare_visibility_v4_96.sh
bash tools/train_visibility_v4.sh --surface-points 96
```

准备脚本依次构建 22D 几何缓存、物理缓存，验证所有序列，再生成组合索引。原 V1 点云通过索引引用。缓存与输出路径如下。

| 用途 | 路径 |
|---|---|
| 22D 几何 | `data_cache/single_person_v2_surface_velocity_s96` |
| 可见性 | `data_cache/single_person_v3_visibility_v2_s96` |
| 组合训练索引 | `data_cache/single_person_v4_visibility_training_s96` |
| 训练产物 | `runs/single_person_v4_visibility_s96` |

可见性默认使用 16 个序列进程和 Linux native 后端。通过 `VISIBILITY_WORKERS` 调整并发，或通过 `VISIBILITY_RASTER_BACKEND=numpy` 选择 NumPy。中断后用相同配置重跑准备脚本，已完成的序列可复用。

训练入口会校验组合缓存的锚点数。首次训练从随机初始化开始。恢复时使用同一 96 点缓存及其检查点：

```bash
bash tools/train_visibility_v4.sh --surface-points 96 \
  --resume runs/single_person_v4_visibility_s96/last.pt
```

导出新 SMPL 条件时，给 `radar_diffusion.prepare condition` 传入 `--surface-points 96 --surface-velocity --physics-training-cache data_cache/single_person_v4_visibility_training_s96`，并选择对应的 SMPL 资产。评测将同一组合缓存与 96 点检查点配对。

本地完整回归为 **184 passed、3 skipped**。96 点用例从合成 SMPL 构建真实 NumPy 栅格缓存，验证组合缓存、两步训练与恢复、离线评测、SMPL 条件导出和采样。两个 Bash 入口也在本地隔离目录中完成了并行准备和一轮合成训练（4 步），检查点确认为 96 锚点。另在本地 RTX 4070 SUPER 用正式模型宽度及层数检查 CUDA 前向、反向和采样，batch 为 2，包含 1,985 点样本，物理分支梯度有限且非零。3 项 Linux native 用例在本地 Windows 环境跳过。

生成质量用同条件的 V4-48 / V4-96 对照评估。联合报告 F1、尾部 Chamfer、点数误差和 5/10/20 cm 的 GT 参照密度指标。局部回波归属率用于诊断锚点覆盖。

## 双卡 DDP（2026-11-09）

`torchrun` 入口把同一份代码切成两个 rank；`--batch-size` 是**每张卡**的 batch，全局 batch 为 `batch_size * world_size`。rank 0 负责验证、生成验证、日志和 checkpoint；其余 rank 只参与训练并在验证点等待。checkpoint 保存未包装的模型/EMA/优化器，因此 `evaluate`、`sample` 和旧单卡脚本仍可读取。

启动前确认：

- 两张卡对当前进程可见（`CUDA_VISIBLE_DEVICES` 不要只留一张）。
- 48 使用 `data_cache/single_person_v4_visibility_training`；96 先执行 `bash tools/prepare_visibility_v4_96.sh`，再使用 `_s96` 组合缓存。
- DDP 模式会丢弃每个 epoch 末尾不足一个全局 batch 的样本（默认 64×2=128 时约几十个，可忽略）；不丢样本需要额外的加权损失实现，当前未启用。
- 当前 V4 train split 没有空帧；若未来缓存含空帧，DDP 的平均损失与单卡目标不完全等价，需要另行加权。若出现 DDP unused-parameter 报错，可在命令末尾追加 `--ddp-find-unused-parameters`（会略增开销）。

```bash
cd /mnt/data/lzy/workspace/mesh_gen

# 48 锚点，2 卡，每卡 64 -> 全局 128
bash tools/train_visibility_v4_ddp.sh

# 96 锚点（先准备 _s96 三个缓存）
bash tools/train_visibility_v4_ddp.sh --surface-points 96
```

默认 `NPROC_PER_NODE=2`、`BATCH_SIZE=64`、`LR=4e-4`、`WARMUP_STEPS=500`。`LR` 没有自动按 batch 缩放；4e-4 是从单卡 2e-4 的保守值，正式比较前应先用短程验证确认。需要覆盖时：

```bash
NPROC_PER_NODE=2 BATCH_SIZE=32 LR=4e-4 WARMUP_STEPS=500 \
  bash tools/train_visibility_v4_ddp.sh --surface-points 96
```

中断恢复时所有 rank 必须使用相同的 96/48 缓存、world size 和 batch size：

```bash
bash tools/train_visibility_v4_ddp.sh --surface-points 96 \
  --resume runs/single_person_v4_visibility_s96_ddp/last.pt
```

DDP 恢复会精确恢复模型、优化器、EMA 和 sampler 游标；rank 0 的扩散噪声 RNG 也恢复，rank>0 使用按 rank 派生的种子重新开始噪声序列。如果需要逐 rank 比特级一致的恢复，需要另行保存每个 rank 的 RNG 状态。

`--dist-backend` 默认 `auto`（有 NCCL 用 NCCL，否则 gloo）；如果厂商后端有专用后端名，可追加 `--dist-backend <name>`。gloo + CUDA 可以运行但通常明显更慢；若厂商的 `is_nccl_available()` 为 False 且 gloo 不支持当前加速器张量，需要确认厂商提供的分布式后端名。`--surface-points` 必须是脚本第一个参数；其他参数在它之后追加。

服务器验证命令：

```bash
python -m pytest -q tests/test_distributed_training.py
python -m pytest -q tests/test_training_epochs.py tests/test_physics_training_cache.py
```

## 采样与速度分支

训练后的评测继续使用 `python -m radar_diffusion.evaluate`，传入组合训练缓存和 V4 检查点。生成验证的条件切片与训练共用同一组条件字段。

新动作推理时，`python -m radar_diffusion.prepare condition` 可通过 `--physics-training-cache data_cache/single_person_v4_visibility_training`、`--surface-velocity` 和 `--smpl-model`，从新 SMPL 标签计算物理量，再由 `python -m radar_diffusion.sample` 使用检查点内的 train 标准化。新动作无需出现在原缓存中，不读取该动作的实测点云作为条件。

速度训练入口支持 V4，但速度分支绑定其 XYZ 检查点。旧 V3 速度权重不能静默挂到新 V4 检查点；需要在 V4 XYZ 训练完成后单独准备对应速度分支。

### 48 / 96 锚点动作视频

下面的批处理从验证集和测试集合并挑选，每种动作取一段连续有效的 300 帧。优先选动作幅度较大的片段，无法凑齐 300 帧的序列记录在 `manifest.json`。每个视频左栏是真实 GT，中栏是 V4 48 锚点，右栏是 V4 96 锚点。两个模型使用同帧、同种子，各自预测点数。三栏共用世界坐标、相机和速度色标。

```bash
cd /mnt/data/lzy/workspace/mesh_gen
out=runs/validation/v4_s48_vs_s96_video_300
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python -u tools/render_sequence_batch.py \
  --cache data_cache/single_person_v4_visibility_training \
  --checkpoint runs/v4_s48_ddp_b128_parallel/best_generated.pt \
  --compare-cache data_cache/single_person_v4_visibility_training_s96 \
  --compare-checkpoint runs/v4_s96_ddp_b128_parallel/best_generated.pt \
  --data-root dataset_compact --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --split heldout --one-per-action --frames 300 --steps 50 --seed 20261103 \
  --devices cuda:0 cuda:1 --workers 4 --output-dir "$out"
```

完成后打开输出目录的 `index.html`。页面与视频放在一起，可按动作筛选和播放。每段同时保存 MP4、首帧预览和采样 NPZ。命令加 `--plan-only` 可先查看选片清单。用相同参数重跑会复用完成的片段，已有有效 NPZ 的片段可以直接续做渲染。四个并发任务分配到两张卡，显存紧张时可改用 `--workers 2`。

颜色表示由同一 SMPL 网格估算的径向速度。低速为黑色，远离雷达为蓝色，朝向为红色，找不到速度参考的点为灰色。速度估计用于观看动作，V4 XYZ 权重本身只生成点云位置与点数。

同步后可用 `python -m pytest -q tests/test_sequence_video.py tests/test_learned_video_batch.py tests/test_velocity_gallery.py` 验证渲染、并行入口和网页生成。

## 验收边界

验收包括：完整回归、NumPy/native 真实帧对比、串并行数组一致性、两档小规模构建、复用文件完整性、全量逐序列数据契约，以及 V4 条件响应、梯度、检查点恢复、评测和新 SMPL 导出采样。PPU 验收中的未训练模型、短小合成测试和正式训练产物分开保存，不能当作已训练模型。

物理缓存默认原点 2.404 m 来自格点一致假设；原几何条件保留 2.1 m，两者均显式记录。可见性不是检出概率，也不包含完整 RF、CFAR、材料或多径。没有新增均匀化、去团块或孤立回波删除；质量判断仍遵循 [EVALUATION_STANDARD.md](EVALUATION_STANDARD.md)。
