# Stage 1：基于全网格 SMPL 的初始 RD 倒推与条件 RD 二分类检出

日期：2026-11-29

## 1. 设计目标与解耦路线

现有物理仿真链路通过模拟 16 路复数 ADC 回波并做 DBF 测角生成先验点云，但实测对照表明，即使固定真实 GT RD 掩码，模拟复数回波在 DBF 测角阶段的同格三维中位误差仍达 16.9 cm（10 cm 内命中率仅 22.84%，见 [RD 测角实验](RD_DETECTION_ANGLE_EXPERIMENT_20261126.md)）。

新方案绕开不可靠的复幅相仿真与 DBF 测角，按两阶段解耦推进：

1. **阶段一（本文已实现）**：
   - 从完整 13,776 面 SMPL 网格做高精度角度栅格 first-hit 射线投射（含地面一次镜像反射）离线并行生成多通道初始物理图 `RD_init`；
   - 从预算重采样前的原始实测 `XYZV`（配合逐序列已核验雷达原点）精确回投构造 `128 × 128` 真实检出掩码 `GT_RD`；
   - 训练时空条件 ResUNet 二分类网络 `RadarRDDetector`（`SMPL + 可见性 + RD_init → RD_pred`），学习哪些 `(range, Doppler)` 格应当出点以及期望总点数。
2. **阶段二（待阶段一稳定后接入）**：
   - 冻结已稳定的 `RadarRDDetector`，将其输出的校准概率图/隐特征与稀疏缓存中预存的同格 3D 表面锚点（`rel_xyz_m` 及格内空间离散度 `xyz_rms_spread_m`）编码进条件 Latent Flow，映射到现有 1024 维连续 XYZV AE（`Stage A`）潜空间，沿用“先冻结 AE 训练 Flow、再联合微调 Decoder”的范式恢复三维点云与速度。

---

## 2. 物理口径与缓存结构

### 2.1 已核验原点与速度符号

- **逐序列雷达原点**：按 `radar1_height_lookup.csv`（状态要求 `verified_csv_origin`）逐序列读取有效原点 `(radar1_x_m, radar1_y_m, radar1_z_m)`（例如 `2.404 m` 或 `2.275 m`），不写死单一常数，并将高度偏置注入网络条件分支。
- **距离与速度栅格**：与 `radar_diffusion/fmcw.py` 及 [回投验证](RD_XYZV_BACKPROJECTION_VALIDATION_20261123.md) 严格一致：
  - `range_step_m = 0.059765625`（`0..127` 共 128 格）
  - `velocity_step_mps = 0.060530733471074377`（`0..127` 共 128 格，零速列为 `64`）
  - **径向速度符号**：采用实测 CSV 约定，**远离雷达（$dr/dt > 0$）为正，朝向雷达为负**。SMPL 网格顶点速度优先采用相邻有效帧中心差分（边界退化为单侧差分），同时记录帧内前后差分变化量作为微多普勒展宽线索。

### 2.2 稀疏 CSR 存储格式（适配 `--preload-data`）

为避免全量稠密存储 `[T, 8, 128, 128]` 占用百 GiB 内存，每条序列的 `sequences/<seq>.npz` 仅按 CSR 稀疏格式存储非零 RD 格（`uint16` 线性格号 `r_bin * 128 + v_bin`），全量训练集 `--preload-data` 常驻内存仅约 **1~2 GiB**，DataLoader 取样时在毫秒内散射回 `[F, 8, 128, 128]`：

- **`RD_init` 8 个物理通道**（`RD_FEATURE_NAMES`）：
  0. `direct_occupancy`：直达 first-hit 是否落格 `{0, 1}`
  1. `direct_log_rays`：`log1p(直达射线数)`
  2. `direct_log_area_cm2`：`log1p(可见面积 m² × 10⁴)`
  3. `direct_cos_max`：格内最大法向入射余弦 $\max \cos\theta \in [0, 1]$（表征 60 GHz 镜面强反射）
  4. `direct_cos_mean`：面积加权平均入射余弦
  5. `direct_rcs_log`：双程距离衰减 $1/r^4$、天线方向图与漫反射+镜面瓣合成散射代理 `log1p(10⁶ · E)`
  6. `direct_vr_spread_mps`：帧内径向速度变化幅度 $|\Delta v_r|$（表征快速摆臂等瞬时多普勒展宽）
  7. `ground_bounce_log_area_cm2`：`Z = 0` 地面一次镜像反射落格面积代理
- **预存同格 3D 表面锚点**（`CELL_ANCHOR_NAMES`，供覆盖率审计与后续 Stage 2 直接复用，无需重跑射线）：
  - `rel_x_m, rel_y_m, rel_z_m`：该 RD 格对应可见人体表面的面积加权三维均值（相对当帧 SMPL `Th`）
  - `xyz_rms_spread_m`：同格命中点的三维空间均方根离散度（区分单一紧凑散射部位与多部位同格混叠）

---

## 3. 条件二分类检出网络（`RadarRDDetector`）

实现见 [rd_detector.py](radar_diffusion/rd_detector.py)：

- **整图预测**：在完整 `128 × 128` RD 平面上做多尺度编码解码（`128 → 64 → 32 → 16 → 128`），既能抑制未检出的体表初值格，也能点亮因窗函数展宽、微多普勒或地面多径偏离 `RD_init` 的邻近格。
- **物理坐标与零速杂波凹口先验**：固定拼接归一化距离、归一化多普勒速度，以及 `v_bin = 64` 慢时间去均值凹口指示通道 $\exp(-\frac{1}{2}((v_{\text{bin}}-64)/1.5)^2)$；并在瓶颈层（`16 × 16`）加入全局空间自注意力模拟全图 CFAR 能量竞争。
- **时序与姿态调制**：每层残差块通过 FiLM 注入 30 帧 SMPL 运动、局部关节/表面几何、13D 物理可见性与雷达高度条件；中深层包含跨帧 1D 时序残差混洗。
- **保校准损失函数**：对逐格 BCE 按仅依赖标签的常数 $\max(N_{\text{gt}}, 32)$ 归一化（保持梯度 $O(1)$ 的同时不扭曲后验概率校准 $\sum \hat{p}_{r,d} \approx \mathbb{E}[N_{\text{gt}}]$），配合轻量 Soft Dice（默认 `0.15`）与帧总点数 `log1p` Smooth-L1（默认 `0.10`）。

---

## 4. 服务器运行命令

同步代码至服务器 `/mnt/data/lzy/workspace/mesh_gen` 后，按以下步骤执行（Linux 下 `--raster-backend auto` 会自动编译并调用 C++ 光栅化扩展 `physics_visibility_native`）。

### 4.1 单元测试验收

```bash
cd /mnt/data/lzy/workspace/mesh_gen
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q tests/test_rd_detection.py
```

### 4.2 多核并行构建全网格 `RD_init + GT_RD` 缓存

同时支持跨序列与序列内分块（`--chunk-frames 128`）并行，充分利用多核 CPU（`--workers` 可按服务器物理核心数设为 `32` 或 `64`）：

```bash
bash tools/prepare_single_person_holdout_20261129.sh

python3 tools/prepare_rd_cache.py \
  --cache data_cache/single_person_smpl_holdout_20261129/training \
  --data-root /mnt/data/lzy/dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --origins splits/radar1_origins_holdout_20261129.json \
  --output data_cache/rd_first_hit_compact_holdout_20261129 \
  --supersample 4 --ground-bounce \
  --workers 32 --chunk-frames 128
```

### 4.3 审计 `RD_init` 候选覆盖率上限与同格 3D 锚点误差

在启动训练前，先检查 `0/1/2/3/5` 格膨胀下的 `GT_RD` 召回上限、地面镜像增益，以及同格 3D 锚点相对实测点云的三维距离：

```bash
python3 tools/audit_rd_coverage.py \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --cache data_cache/single_person_smpl_holdout_20261129/training \
  --split train val \
  --output runs/rd_detector_audit_20261129.json
```

报告的 `cell_multiplicity` 按帧和 RD 格统计 `SMPL` 直达射线命中数与重采样前的实测点数，包括两侧各自的计数分布、同格联合计数和高速格子集。高速默认按格中心 `|v| ≥ 1 m/s`，可用 `--high-speed-mps` 调整。射线命中数取决于角度采样分辨率，同一块表面可被多条射线命中。

新生成的缓存以 `init_direct_ray_counts` 保存每格精确整数，旧缓存用 `direct_log_rays` 恢复分档计数。`gt_counts` 已保存每格的实测点数。二分类标签仍按格内是否有点生成。

### 4.4 训练条件 RD 检出网络

先做 20 步短测核对链路，再启动正式训练（默认开启 `--preload-data`）：

训练默认每 1,000 步用固定小样本验证，记录在 `validation.jsonl`。每 5,000 步遍历全量 `val` 的非重叠片段，记录在 `validation_full.jsonl`。达到全量验证间隔的训练也会在结束时全量验证。用 `--full-eval-every` 可调整间隔。

全量验证分别按 loss、AP、精确格 F1 保存 `best_full_loss.pt`、`best_full_ap.pt`、`best_full_f1.pt`，并随权重保存本次全量验证选出的阈值。续训旧 checkpoint 时，全量最佳值从首次全量验证开始累计。旧名称 `best_loss.pt`、`best_ap.pt`、`best_f1.pt` 继续对应小样本验证。

```bash
# 1) 20 步冒烟检查
python3 -m radar_diffusion.train_rd_detector \
  --cache data_cache/single_person_smpl_holdout_20261129/training \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --output runs/rd_detector_smoke_20261129 \
  --device cuda:0 --steps 20 --batch-size 4 --validation-clips 8 \
  --lr-schedule constant --warmup-steps 0 --eval-every 20 --save-every 20

# 2) 单卡正式训练（或用 torchrun --standalone --nproc_per_node=2 双卡训练并设 --device cuda）
python3 -m radar_diffusion.train_rd_detector \
  --cache data_cache/single_person_smpl_holdout_20261129/training \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --output runs/rd_detector_f6_c30_b16_20261129 \
  --device cuda:0 --steps 60000 --batch-size 16 \
  --lr 3e-4 --min-lr 1e-5 --warmup-steps 1000 --lr-schedule cosine \
  --preload-data --eval-every 1000 --full-eval-every 5000 --save-every 1000 --log-every 50
```

### 4.5 离线评测与稳定性判据

```bash
python3 -m radar_diffusion.evaluate_rd_detector \
  --cache data_cache/single_person_smpl_holdout_20261129/training \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --checkpoint runs/rd_detector_f6_c30_b16_20261129/best_full_ap.pt \
  --split val --max-clips 0 --batch-size 16 --device cuda:0 \
  --output runs/rd_detector_f6_c30_b16_20261129/eval_val_full.json
```

重点观察以下四组指标确认二分类网络收敛稳定后，即可开启后续 Stage 2 RD→Latent Flow 接入：

1. **排序与精确/容差检出**：`ap`、`at_selected_threshold.exact.f1`、`adaptive_expected_topk.exact.f1` 及 `±1` 格容差 `tol1.f1` 显著高于 `rd_init_direct_baseline`；
2. **点数与空帧校准**：`expected_count_mae`、偏差 `expected_count_bias` 收敛且 `empty_frame_match` 稳定；
3. **物理边缘分布**：`range_mass_tv`、`doppler_mass_tv` 与三分类 `doppler_sign_tv` 随训练稳定下降；
4. **未见受试人泛化**：在 `val`（`lzh`）选定最佳 checkpoint 与阈值后，在留出 `test`（`ljz, sjy`）上无明显退化。
