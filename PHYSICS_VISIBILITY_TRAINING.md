# V4 可见性条件训练

V4 在 V3 的 22D 表面几何条件之外，增加独立的区域可见性编码器（13D）和全局物理编码器（8D）。表面区域仍为 48 个，原来的 24 个关节和 48 个表面几何令牌数量不变。区域物理编码进入表面令牌，全局物理编码进入全局条件；二者同时进入点数条件。原 V3 的损失、真实 GT 监督和评测协议不变。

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

## 采样与速度分支

训练后的评测继续使用 `python -m radar_diffusion.evaluate`，传入组合训练缓存和 V4 检查点。生成验证的条件切片与训练共用同一组条件字段。

新动作推理时，`python -m radar_diffusion.prepare condition` 可通过 `--physics-training-cache data_cache/single_person_v4_visibility_training`、`--surface-velocity` 和 `--smpl-model`，从新 SMPL 标签计算物理量，再由 `python -m radar_diffusion.sample` 使用检查点内的 train 标准化。新动作无需出现在原缓存中，不读取该动作的实测点云作为条件。

速度训练入口支持 V4，但速度分支绑定其 XYZ 检查点。旧 V3 速度权重不能静默挂到新 V4 检查点；需要在 V4 XYZ 训练完成后单独准备对应速度分支。

## 验收边界

验收包括：完整回归、NumPy/native 真实帧对比、串并行数组一致性、两档小规模构建、复用文件完整性、全量逐序列数据契约，以及 V4 条件响应、梯度、检查点恢复、评测和新 SMPL 导出采样。PPU 验收中的未训练模型、短小合成测试和正式训练产物分开保存，不能当作已训练模型。

物理缓存默认原点 2.404 m 来自格点一致假设；原几何条件保留 2.1 m，两者均显式记录。可见性不是检出概率，也不包含完整 RF、CFAR、材料或多径。没有新增均匀化、去团块或孤立回波删除；质量判断仍遵循 [EVALUATION_STANDARD.md](EVALUATION_STANDARD.md)。
