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

## 5. 速度分桶分析（2026-12-07）

先查看训练标签的速度分布，再结合相同速度区间的检测表现决定损失权重。当前新增分析不改变训练损失、阈值或选模协议。

默认区间为径向速度绝对值 `[0, 0.2)`、`[0.2, 1)`、`[1, 2)`、`[2, +∞)` m/s，下界包含、上界不包含。速度按 RD 格中心计算；同时输出正向、负向子集、零速格，以及超过各边界的累计桶。仅 `kind=partition` 的四个绝对速度桶可以直接求和，其余桶与它们重叠。负速度为朝向雷达，正速度为远离雷达。

**GT 占比统计**不加载模型、不需要 GPU，直接读取稀疏 RD 缓存中的 `gt_counts` 与格号。每个唯一有效 accepted center 统计一次，不重复统计重叠训练 clip。同格多点按实际计数保留，因此同时报告点数占比和非空格占比。分母只包括网格内的有效实测点；越界点和无效 GT 帧单独报告，不混入比例。

```bash
python tools/analyze_rd_speed.py \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --split train val --speed-bin-edges 0.2 1 2 \
  --output runs/rd_speed_analysis_20261207/gt_speed_train_val.json
```

本地全量统计使用 211 条训练序列的 315,536 帧（40,908,293 点）与 21 条验证序列的 27,641 帧（3,985,254 点），无跳过的无效 GT 帧、无越界点，实测点数与非空格数一致。本次未分析测试集。

| 径向速率区间（m/s） | 训练集点数占比 | 验证集点数占比 | 训练集平均点数/帧 |
|---|---:|---:|---:|
| `<0.2` | 32.70% | 30.03% | 42.40 |
| `0.2–1` | 46.75% | 47.10% | 60.60 |
| `1–2` | 14.30% | 16.10% | 18.54 |
| `≥2` | 6.25% | 6.77% | 8.11 |
| `≥1`（累计） | **20.55%** | **22.87%** | **26.65** |

表中为汇总全部点后的比例（`splits.<split>.pooled`），适合描述训练标签总量。报告还包含 `sequence_macro`（先计算各序列的汇总比例，再等权平均）、`per_sequence` 和 `by_action`。训练集 `≥1 m/s` 的序列宏平均占比为 17.84%，验证集为 20.27%。空帧参与每帧数量均值与出现率；整条空序列的点数比例为 null，在宏平均中跳过。

**分桶检测诊断**通过现有评测命令的可选参数启用，默认关闭，不增加已有训练内验证的分析开销：

```bash
python -m radar_diffusion.evaluate_rd_detector \
  --cache data_cache/single_person_smpl_holdout_20261129/training \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --checkpoint runs/rd_detector_f6_c30_b16_20261129/best_loss.pt \
  --split val --max-clips 0 --batch-size 1 --device cuda:0 \
  --threshold 0.25 --speed-bin-edges 0.2 1 2 \
  --output runs/rd_speed_analysis_20261207/detector_15k_val_full.json
```

该示例本地权重为 15,000 步，固定阈值 0.25；实际评估时替换为待检查权重及生成流程的真实阈值。检测报告统计的是有效非重叠 clip 的帧，可能少于 GT 全量 accepted centers，不能混用分母。

新增 `speed_buckets.buckets.<桶名>` 包含：

- `gt_cell_fraction`、每帧 GT 与预测期望格数、数量 MAE/偏差。
- `gt_probability`：GT 格上预测概率的均值及 P10/P50/P90；分位数使用 4096 桶直方图近似。
- `ap`、`at_selected_threshold`、`threshold_sweep`、全图自适应 Top-K 和 RD_init 直达基线的分桶检出表现。仅作诊断，不按桶重新挑选阈值。
- `bce_norm`：按当前 Stage 1 的归一化方式分解正例、负例与总 BCE 贡献及其占全图 BCE 的比例；配置了 focal 时包含相同调制因子，Dice/计数项不作分解。四个绝对速度桶的贡献之和应恢复原始 BCE。

检测指标按所有帧格汇总，不是序列宏平均。空 GT 桶的 Recall/AP 为 null，误检仍计入 Precision 和数量偏差。±1 格容差在整图膨胀后统计，因此允许邻近命中跨速度桶边界；它是覆盖口径，不是一对一匹配。

本地 15,000 步基线的全量非重叠验证为 4,548 clips、27,288 帧，固定阈值 0.25；总体精确格 F1 为 0.5981、AP 为 0.6447。它不是后续联合训练后的 Stage 1 权重。各桶读数如下，P/R 都是精确 RD 格口径：

| 径向速率（m/s） | 验证 GT 格占比 | Precision | Recall | GT 格概率中位数 | AP | 全图 BCE 贡献占比 |
|---|---:|---:|---:|---:|---:|---:|
| `<0.2` | 29.94% | 60.11% | 78.62% | 0.6565 | 0.7668 | 29.85% |
| `0.2–1` | 47.10% | 55.97% | 66.86% | 0.4312 | 0.6522 | 48.17% |
| `1–2` | 16.15% | 50.00% | 47.26% | 0.2268 | 0.5023 | 15.13% |
| `≥2` | 6.80% | 39.39% | 20.56% | 0.0615 | 0.2358 | 6.84% |

`≥1 m/s` 累计召回为 39.35%。`≥2 m/s` 的直达初值精确格召回只有 1.04%，检测器已能补出部分高速格，仍有明显缺口。单独查看该桶的阈值对照，阈值降到 0.10 时召回升至 39.52%，Precision 降至 23.79%；不能把降低阈值带来的更多输出直接解释为准确性改善。

高速桶当前确实参与 BCE，其贡献占比没有接近零。下一轮应区分困难高速正例、负例误检和分速度数量不足，而不是把问题归结为没有高速监督。尤其 `≥2 m/s` 区域每帧有 7,808 个候选格，训练集平均只有 8.11 个真阳性格。

不要仅按占比倒数直接设置权重：高速桶也包含大量负格。应联合检查高速正例漏检、负例误检与 BCE 分解，确认需要加强的项，并在固定验证帧上做对照。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_rd_speed_metrics.py tests/test_rd_detection.py
```

## 6. 高速 GT 的 Range / Doppler 分解

使用 `--rd-axis-analysis --threshold 0.25`，在同一批 GT 上分别放宽两轴的允许偏移。按 **GT** 的速度分桶，预测侧先按固定阈值取格；不会先删掉速度较低的预测，再计算主覆盖矩阵。

```bash
python -m radar_diffusion.evaluate_rd_detector \
  --cache data_cache/single_person_smpl_holdout_20261129/training \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --checkpoint runs/rd_detector_f6_c30_b16_20261129/best_loss.pt \
  --split val --max-clips 0 --batch-size 1 --device cuda:0 \
  --threshold 0.25 --rd-axis-analysis \
  --output runs/rd_speed_analysis_20261207/detector_15k_val_full_axes.json
```

报告 `rd_axis_analysis` 使用独立诊断协议 `rd_gt_axis_coverage_v1`，不改变原检测指标和选模口径。`buckets.<桶名>.recall_grid[i][j]` 的行是 Range 容差、列是 Doppler 容差，各轴顺序为 `0,1,2,3,5,10,null` 格；null 表示该轴完全不设限制。每个 GT 必须找到**同一个预测格**同时满足两轴的容差，才计作命中。1 个距离格约 5.98 cm，1 个速度格约 0.06053 m/s。

重点对照 `(Range ±1, Doppler ±5)` 与 `(Range ±5, Doppler ±1)` 在相同 GT 分母上的覆盖增益，观察局部速度偏移和距离偏移的影响。完全忽略 Doppler 的距离覆盖仅说明相应距离有预测支撑，可能来自低速躯干点，不能证明该高速散射点的位置预测正确。报告额外提供 `range_1_support_from_fast_predictions`，分别限制候选预测 `|v|≥1` 与 `|v|≥2 m/s`，检查距离支撑对预测速度范围的依赖。

`nearest_axis_distances` 给出不限制另一轴、以及另一轴限制 ±1 格时的最近轴向误差，报告格数与物理单位的 P50/P90。没有符合另一轴约束的候选时单独计为 `no_candidate_gt_cells`，不记成零误差；误差分位数只对有候选的 GT 计算，必须结合 `candidate_fraction` 解读。

`failure_partition` 在 ±1 格口径下划分五个互斥组：同一预测联合命中、仅距离有支撑、仅速度有支撑、两轴各自有支撑但没有联合命中、两轴都没有支撑。它描述候选支持情况，不是可相加的物理原因归因。所有指标都是 GT→预测的覆盖口径，不是一对一匹配；Range 为斜距，不能替代完整 XYZ 的空间评测。

本地 15k 步基线的轴向对照使用同样的 4,548 clips、27,288 帧、固定阈值 0.25，与上一份报告的检测结果完全一致。下表均使用各桶相同的 GT 分母，允许同一预测覆盖多个 GT，仅作为候选覆盖诊断：

| GT 径向速率（m/s） | 精确 RD | R±1/V±1 | R±1/V±5 | R±5/V±1 | R±1/V不限 | R不限/V±1 |
|---|---:|---:|---:|---:|---:|---:|
| `<0.2` | 78.62% | 91.07% | 93.24% | 96.70% | 93.59% | 99.94% |
| `0.2–1` | 66.86% | 83.25% | 91.92% | 89.46% | 95.87% | 95.77% |
| `1–2` | 47.26% | 61.83% | 72.56% | 68.99% | 96.42% | 73.13% |
| `≥2` | 20.56% | 29.46% | 34.69% | 36.89% | 95.53% | 39.46% |
| `≥1`（累计） | 39.35% | 52.24% | 61.33% | 59.47% | 96.16% | 63.15% |

主要缺口表现为高速 Doppler 支撑不足，而不是相应距离完全没有候选。对于 `≥2 m/s` 的 268,458 个 GT 格，60.54% 在任意距离都找不到速度 ±1 格内的预测，单纯移动预测距离不能补齐这部分速度支撑。其距离 ±1 格的覆盖为 95.53%；限制候选预测也需 `|v|≥1 m/s` 后为 85.19%，需 `|v|≥2 m/s` 后为 47.75%。这支持检查高速数量及速度幅值不足，同时仍需防止将其他身体区域的候选当作同一散射点。

Range 也存在局部偏差。对 `≥2 m/s`，保持速度 ±1 格、把 Range 从 ±1 放宽到 ±5 格，覆盖提高 7.43 个百分点（29.46%→36.89%）；完全放开 Range 后为 39.46%。在有速度 ±1 格候选的 39.46% GT 子集中，最近距离偏差 P90 为 4 格（23.91 cm），该条件统计不能外推为全部高速 GT 的距离误差。

高速速度误差还包含大偏移：对有 Range ±1 格候选的 95.53% `≥2 m/s` GT，最近 Doppler 偏差中位数为 14 格（0.847 m/s）、P90 为 40 格（2.421 m/s）。所以只放宽至速度 ±5 格（0.303 m/s）仍不足以覆盖许多高速点。上述现象是固定阈值下的覆盖诊断，不能据此给 Range 与 Doppler 划分可相加的因果误差比例，也不代表 Stage 2 的 XYZ 测角结果。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_rd_axis_metrics.py tests/test_rd_speed_metrics.py tests/test_rd_detection.py
```

## 7. 新数据版本与更长训练权重复核（2026-12-07）

从 Z 盘只读检查 `rd_detector_f6_c30_b16_armfix_20261205` 和 12 月 7 日的 soft / nosoft RD-pred 训练记录，并将候选权重复制到本地 `runs/rd_speed_analysis_20261207/new_data_candidates/rd_detector_armfix_20261205/`。复制时记录源路径、大小、修改时间与 SHA256，并校验本地副本。

本次读取的 soft 检查点为 99,300 步，nosoft 为 23,500 步；两者均未到 `joint_detector.start_step=116685`，也均未保存 `detector_model`。两者实际使用相同的 Stage 1 文件 `rd_detector_f6_c30_b16_armfix_20261205/best_loss.pt`，SHA256 为 `75655ec0fe22d012c040c21c1ea8db569d7843f1d463796e85db5461711b188e`，其 Stage 1 步数为 **7,000**。Stage 2 训练步数不能直接当作 Stage 1 训练步数。

本地复核的三个 Stage 1 候选为：

| 候选 | Stage 1 步数 | 选择依据 |
|---|---:|---|
| `best_loss.pt` | 7,000 | 最新 RD-pred 运行实际采用的初始 Stage 1；小验证 loss 最佳 |
| `best_full_f1.pt` | 10,000 | 本轮大验证 F1 最佳，同时也是本轮大验证 AP 最佳节点 |
| `last.pt` | 31,650 | 本轮末次保存，用于检查更长训练后的表现 |

新输入缓存为 `single_person_smpl_holdout_20261129_armfix_20261205/training`，指纹为 `803de03453ce8480e5c87403edfbd06b50662135ced17dd7ebe36990854d372f`。已按照 `train.cache_manifest` 的相同有序字段与序列化方式核对完整源缓存身份，包括物理文件 SHA；随后仅将验证所需的 67 个文件复制为本地验证镜像，并再次校验传输 SHA。镜像明确标记为仅含验证载荷，不是完整训练缓存。

三份权重共用同一次验证数据预加载，使用 4,548 clips、27,288 帧、阈值 0.25。新旧缓存的验证序列、accepted centers、frame indices、timestamps 以及 RD 标签文件身份已经核对一致；SMPL 条件经过修正，因此新旧模型对照包含输入修正与模型重训的共同影响，不能全部归因于训练步数。仅使用验证集，不评估测试集。

单份权重的服务器复现命令如下；替换 `best_loss.pt` 为其他候选即可：

```bash
python -m radar_diffusion.evaluate_rd_detector \
  --cache data_cache/single_person_smpl_holdout_20261129_armfix_20261205/training \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --checkpoint runs/rd_detector_f6_c30_b16_armfix_20261205/best_loss.pt \
  --split val --max-clips 0 --batch-size 1 --device cuda:0 \
  --threshold 0.25 --speed-bin-edges 0.2 1 2 --rd-axis-analysis \
  --output runs/rd_speed_analysis_20261207/armfix_best_loss_val_full.json
```

**已完成的全量验证结果**如下，全部固定阈值 0.25。Precision / Recall 均为精确 RD 格口径；高速桶按 GT 的径向速率划分。

| 候选 | 全局 AP | 全局 RD F1 | `≥1 m/s` Recall | `≥2 m/s` Precision | `≥2 m/s` Recall | 预测格数/帧 |
|---|---:|---:|---:|---:|---:|---:|
| 原缓存 15k（旧参照） | 0.6447 | 59.81% | 39.35% | 39.39% | 20.56% | 165.18 |
| armfix 7k（当前 RD-pred 实际使用） | 0.6355 | 59.16% | 37.97% | 40.43% | 19.35% | 171.18 |
| armfix 10k（本轮大验证 F1 最佳） | 0.6432 | **59.49%** | 42.19% | **41.34%** | 23.21% | 175.69 |
| armfix 31,650（末次保存） | 0.6285 | 58.24% | **45.25%** | 30.36% | **27.44%** | 186.38 |

GT 平均为 144.58 格/帧。三个 armfix 候选来自同一训练过程、使用同一份修正输入，可直接比较该训练过程中继续训练的变化。旧 15k 的 GT 帧和 RD 标签相同，但 SMPL 输入条件不同，仅作为跨版本参照。

10k 相比实际使用的 7k，同时提高了高速 Precision 与 Recall，是本次三个 armfix 候选中较均衡的参照。继续训练到 31,650 步后，高速 Recall 进一步上升，但高速 Precision 明显下降，预测总格数也增加，全局 AP/F1 降低；不能只根据高速召回或训练步数判断全部指标更优。10k 的源大验证选择使用自动阈值扫描（最佳阈值 0.30），本表为与实际 RD-pred 流程及旧分析保持一致，统一固定为 0.25。

`≥2 m/s` 的同 GT 轴向覆盖对照为：

| 候选 | R±1/V不限 | R不限/V±1 | R±1/V±1 | R±1/V±5 | R±5/V±1 |
|---|---:|---:|---:|---:|---:|
| 原缓存 15k（旧参照） | 95.53% | 39.46% | 29.46% | 34.69% | 36.89% |
| armfix 7k | 95.95% | 35.71% | 26.67% | 31.91% | 33.26% |
| armfix 10k | 95.97% | 39.26% | 30.79% | 36.30% | 36.77% |
| armfix 31,650 | 96.09% | 47.39% | 36.97% | 42.31% | 44.39% |

在 10k 候选中，高速 GT 的距离 ±1 格支撑为 95.97%，而即使完全放开距离，速度 ±1 格支撑也只有 39.26%；主要缺口仍表现为高速 Doppler 支撑不足。Range 也有局部偏移：保持速度 ±1 格，把距离从 ±1 放宽至 ±5 格，联合覆盖从 30.79% 升至 36.77%。限制预测候选本身 `|v|≥1 m/s` 后，其距离 ±1 格支撑为 86.55%。这些仍是候选覆盖，不是一对一散射点对应或完整 XYZ 位置准确率。

结果文件位于 `runs/rd_speed_analysis_20261207/new_data_candidates/`：

- `new_data_comparison.json`：三个新数据候选的汇总，`complete=true`。
- `detector_armfix_7000_val_full.json`、`detector_armfix_10000_val_full.json`、`detector_armfix_31650_val_full.json`：完整逐项指标。
- `rd_detector_armfix_20261205/candidate_audit.json` 和下载 manifest：权重来源、训练步数、最新 RD-pred 的冻结状态及 SHA256。

另发现旧缓存上真正更新过 Stage 1 的联合微调候选：Angle 节点 116,685、从 77,790 开始联合训练，即额外 38,895 次 Stage 1 更新，与原 15k 使用相同初始权重；已确认 231 个参数张量改变。该组在停止请求处理前已完成相同的全量验证，因此作为现有结果补充收录，不再追加其他验证。

| 原缓存候选 | 全局 AP | 全局 RD F1 | `≥1 m/s` Recall | `≥2 m/s` Recall |
|---|---:|---:|---:|---:|
| 原 15k | 0.6447 | 59.81% | 39.35% | 20.56% |
| 原 15k + 38,895 次联合更新 | **0.6464** | **59.88%** | **43.07%** | **23.09%** |

这一组与原 15k 的输入缓存及初始权重完全相同，可以直接观察该次额外联合训练后的变化。本批验证的全局 AP/F1 与高速召回有小幅改善，高速精确检出仍有明显缺口。该候选使用原缓存，不能将它与 armfix 三候选的差异全部归因于训练步数。完整报告为 `runs/rd_speed_analysis_20261207/new_data_candidates/detector_joint_angle116685_val_full.json`，来源与参数变化记录在 `legacy_joint_poisson_20261206/audit.json`。

## 8. `RD_init` 速度轴的时间尺度问题与待实现改法（2026-12-07）

本节只记录诊断结论与待实现改法。**未修改 `rd_init.py`、未修改损失或训练配置、未重跑缓存**，全部为只读统计。

### 8.1 结论

`RD_init` 的速度通道使用相邻帧中心差分，其时间窗口远长于雷达多普勒的相干处理窗口，快速运动会被系统性地平均掉。**这不是 SMPL 轨迹本身慢，而是差分窗口的产物。** 该结论为 §6「高速 Doppler 支撑不足」提供一个上游解释。

### 8.2 两个时间窗口

雷达侧由 `radar_diffusion/fmcw.py` 的常量决定：

- `CHIRP_PERIOD = 80e-6`、`TX = 4`、`SLOW = 128`。
- 慢时间总跨度 `TX × CHIRP_PERIOD × SLOW = 41.0 ms`，即多普勒速度的测量窗口。
- `VELOCITY_STEP = C / (2 · START_HZ · TX · CHIRP_PERIOD · SLOW) = 0.06053 m/s`，`v_max = 3.874 m/s`。

SMPL 侧：缓存 `timestamps` 的相邻帧间隔中位数为 **65.9 ms**（p10 15.5 ms、p90 116.7 ms）。`compute_vertex_velocity` 在前后邻居都可用时取 `(next − prev) / (dt_prev + dt_next)`，即约 **131.8 ms**，是雷达窗口的 **3.2 倍**。

正弦运动下中心差分相对雷达窗口的衰减 `sinc(ωT/2)`：

| 运动频率 | 周期 | 雷达 41.0 ms | SMPL 131.8 ms | 比值 |
|---:|---:|---:|---:|---:|
| 1.4 Hz（开合跳量级） | 714 ms | 0.995 | 0.945 | 0.95 |
| 2.5 Hz（挥手量级） | 400 ms | 0.983 | 0.831 | 0.85 |
| 4.0 Hz（快挥手） | 250 ms | 0.956 | 0.602 | 0.63 |
| 6.0 Hz（出拳量级） | 167 ms | 0.904 | 0.246 | 0.27 |
| 7.6 Hz | 132 ms | 0.848 | ≈0 | ≈0.00 |

### 8.3 缓存内的直接证据

`direct_vr_spread_mps`（通道 6）是 `|v_fwd − v_back|` 的径向投影，正好衡量速度在该 131.8 ms 窗口内的变化量。由于 `central ≈ (v_fwd + v_back) / 2` 且 `spread = |v_fwd − v_back|`，有 `max(|v_fwd|, |v_back|) ≥ spread / 2`，即单侧差分峰值速度的下界。

每类动作取 1 条序列、均匀抽 400 帧。「高速 GT 行」指该帧 `|v| ≥ 2 m/s` 的 GT 格所在 `r_bin ± 1`：

| 动作 | 高速 GT 行 spread p99 | 同行 init `\|v\|` p99 | 单侧峰值下界 `spread/2` |
|---|---:|---:|---:|
| jumpjack | 6.94 m/s | 2.30 m/s | 3.47 m/s |
| waving | 6.17 m/s | 2.30 m/s | 3.09 m/s |
| boxing | 3.03 m/s | 0.91 m/s | 1.52 m/s |
| jogging | 1.39 m/s | 0.54 m/s | 0.70 m/s |
| walking | 1.10 m/s | 0.67 m/s | 0.55 m/s |

即 SMPL 自己的 65.9 ms 单侧差分在这些行里已能到 1.5–3.5 m/s，而中心差分只报出 0.5–2.3 m/s。

对应的 `RD_init` 速度上限与 GT 的差距（每类 3 条序列）：

| 动作 | init `\|v\| ≥ 2` 占比 | init max | GT `\|v\| ≥ 2` 占比 | 高速 GT 同格命中 |
|---|---:|---:|---:|---:|
| jumpjack | 1.23%–4.68% | 3.45–3.87 | 10.06%–14.50% | 0.96%–6.97% |
| waving | 0.03%–1.72% | 2.24–3.87 | 4.33%–11.67% | 0.00%–6.61% |
| boxing | 0.00% | 1.27–1.57 | 0.99%–4.91% | 0.00% |
| jogging | 0.00% | 0.85–1.33 | 0.56%–6.16% | 0.00% |
| walking | 0.00% | 0.97–1.45 | 0.72%–3.19% | 0.00% |

### 8.4 排除 SMPL 逐帧抖动

如果是逐帧拟合抖动，速度会对称地散到高 `|v|`。但实测 init 速度是系统性压向 0：boxing / jogging / walking 的 `init ≥ 1 m/s` 占比分别为 0.00%、0.00%–0.05%、0.00%–0.14%，而 spread 显示单侧差分可达 1.5–3.5 m/s。平均与抵消能同时解释「中心值压向 0」和「spread 很大」，抖动只能解释后者。

### 8.5 该解释覆盖不到的部分

开合跳约 1.4 Hz，中心差分只损失约 5%，但其 `init ≥ 2 m/s` 占比仍只有 1.23%–4.68%（GT 10.06%–14.50%），相差约 3 倍。**平均窗口解释不了这部分差距**，仍需单独排查：SMPL 拟合本身低估肢体速度、顶装几何下径向速度以垂直分量为主、first-hit 可见性偏向躯干。

### 8.6 待实现改法（按代价排序，均未实现）

1. **缩短速度差分窗口。** 把 `RD_init` 速度通道从中心差分改为取 `|v|` 较大的单侧差分（131.8 ms → 65.9 ms），或同时保留 `v_fwd` / `v_back` 作为独立通道。只需重跑 `tools/prepare_rd_cache.py`，网络结构与损失不变。改动后需重新审计 `RD_init` 对高速 GT 的覆盖率上限，并重新训练 Stage 1。
2. **显式使用速度不可靠指示。** 通道 6 已给出「该格速度在窗口内变化剧烈」的直接证据，可用于高速正例的定位加权或速度展宽先验；是否改变概率校准需要单独对照。
3. **帧率上限。** SMPL 约 15 fps，65.9 ms 是可恢复的下限，雷达 41.0 ms 的瞬时速度在 SMPL 侧无法完全恢复；更接近需要更高帧率的姿态源。

以上三条都尚未实现，也未验证其对 Stage 1 指标的影响。

### 8.7 复现口径

统计只读 `data_cache/rd_first_hit_compact_holdout_20261129`，不使用 GPU，不写服务器。

- 只统计 `gt_valid` 且 `init_valid` 的 accepted center，每条序列均匀抽 400 帧。
- init 侧只取 `direct_occupancy > 0.5` 的直达格；`direct_vr_spread_mps` 为通道 6。
- 速度按格中心 `|v_bin − 64| × VELOCITY_STEP`。
- 「高速 GT 行」= 该帧 `|v| ≥ 2 m/s` 的 GT 格的 `r_bin ± 1`。

本次所用一次性脚本位于 `runs/rd_speed_analysis_20261207/`（`init_speed_reach.py`、`init_spread_check.py`）。该目录被 `.gitignore` 忽略，未纳入版本库；若需长期保留应移到 `tools/`。

## 9. 高速离体点的来源排查（2026-12-07）

本节只记录只读统计与结论，**未修改 `rd_init.py`、损失或训练配置，未重跑缓存**。

### 9.1 问题与口径

- **远点**：网格内实测点中，到最近 SMPL 体表顶点距离 `> 0.30 m` 且 `|v| ≥ 2 m/s` 的点。
- 全量背景（`tools/analyze_rd_region_speed.py`，train 315,536 帧 / 40,908,293 点）：`≥2 m/s` 的点有 69.3% 归为 `unmatched`（离所有骨骼 `> 0.15 m`），其到体表距离 p50 `0.174 m`、`> 30 cm` 占 22.7%；门控未命中帧仍有 16.3% 在 30 cm 以外。已归到部位的高速点则贴得很紧（手 p50 `0.052 m`、躯干 `0.033 m`，`> 15 cm` 为 0）。
- 要区分的三种可能：地面一次反射、稳定杂波/多径、拟合肢体没覆盖的真实手臂回波。

### 9.2 方法

本地 4 条 val 序列（jumpjack / waving / boxing / walking，全帧），逐帧用与 `tools/prepare_rd_cache.py` 相同的邻居规则计算顶点速度（中心差分），对每个远点统计：

1. 与**拟合身体地面镜像预测格**的切比雪夫距离（`r_eff = ½(r_dir + r_img)`、`vr_eff = ½(d_dir + d_img)·v`，与 `compute_frame_rd_init` 的地面通道同式，地面 `z = 0`，顶点 stride 4）；
2. 与**拟合身体直达预测格**的切比雪夫距离；
3. 跨帧持续性：上一 accepted center 的 ±1 格内是否存在同类远点（近点同样统计作对照）；
4. 相对身体的位置：是否高于身体顶端、到身体水平质心的距离；
5. 逐帧远点数与拟合最大径向速度、逐帧近点高速点数的相关。

### 9.3 结果

| 序列 | 远点数 | 镜像匹配 ≤1 / ≤2 格 | 直达匹配 ≤1 格 | 持续性 远 / 近 | 高于身体顶端（>0.2 m） | 水平偏移 p50 / p90 (m) | corr(远点数, 拟合 max\|v_r\|) |
|---|---:|---:|---:|---:|---:|---:|---:|
| jumpjack | 5,869 | 0.000 / 0.000 | 0.017 | 0.180 / 0.498 | 0.292（0.026） | 0.72 / 0.97 | +0.393 |
| waving | 3,013 | 0.000 / 0.000 | 0.012 | 0.157 / 0.456 | 0.525（0.060） | 0.57 / 0.89 | +0.314 |
| boxing | 182 | 0.000 / 0.000 | 0.000 | 0.355 / 0.547 | 0.016（0.000） | 0.67 / 0.96 | +0.022 |
| walking | 40 | 0.000 / 0.000 | 0.000 | 0.417 / 0.640 | 0.200（0.050） | 0.45 / 0.52 | −0.059 |

（boxing / walking 的远点样本很少，持续性与相关系数不作结论依据。）

### 9.4 结论

- **不是地面一次反射**：四条序列的镜像匹配率都是 0.000（≤1 与 ≤2 格）。注意这只排除了"**拟合**身体的镜像"，无法排除"**真实**手臂"的镜像——若手臂本身就拟合错了位置，其镜像同样不会被命中。
- **不是稳定杂波**：远点的跨帧持续性 16–18%，近点为 46–64%（jumpjack / waving）。
- **位置像"手臂够得到、但拟合手臂不在那里"**：水平偏移 p50 0.57–0.72 m、p90 0.89–0.97 m，正好是手臂伸展可达范围；只有 2.6–6.0% 高出身体顶端 0.2 m 以上。
- **身体快时才出现**：逐帧远点数与拟合最大径向速度正相关（+0.31~+0.39），与近点高速点数也正相关（+0.25~+0.50）。
- 帧级核对排除了整帧偏置：全体点到体表距离的帧中位数 p50 4.7–8.4 cm，中位数 `> 0.15 m` 的帧只占 0.1–6.9%。

综合：远点最可能是**手臂拟合位置错误、导致真实手臂回波无处可归**，而不是多径或杂波。

### 9.5 对 Stage 1 的含义

- 速度窗口（`max(|v_fwd|,|v_back|)` 单侧）与"手部加权"只改善**位置对、速度偏**的点；远点属于**位置错**，这两类改法都无效。
- 可行动方向：
  1. 手臂拟合修复，或用雷达回波反过来约束手臂姿态（`radar_diffusion/repair_jumpjack.py` 的 3-DOF 肩部修复已有先例，12 条 jumpjack 已换标签）；
  2. 让 `RD_init` 与条件对"手臂位置不确定"鲁棒，例如在手臂链周围给占据晕、或对多个手臂位置假设取并集；
  3. 检测器本身不依赖 init 支撑，可继续让它点亮无 init 的高速格（当前 `≥2 m/s` 召回 20.6%，`RD_init` 直达精确格召回仅 1.04%）。
- 手臂一致性门控只覆盖 7.6% 的帧、28.1% 的高速点，单靠门控不够。

### 9.6 复现口径与限制

- 本节为**本地 4 条 val 序列**，不是全量 232 条；全量脚本化（放服务器）尚未做。
- 镜像预测使用拟合身体的中心差分速度、顶点 stride 4、地面 `z = 0`；持续性以上一 accepted center 的 ±1 格计。
- 远点阈值 `0.30 m`、`|v| ≥ 2 m/s` 为本次取值；未做敏感性分析。

### 9.7 远点 RD 伴生与测角旁瓣归因诊断（诊断 A，2026-12-07 全量结果）

§9.3 的水平偏移与动态相关特征，无法单独区分「**SMPL 手臂位置拟合错**」与「**雷达 16 阵元 DBF 测角旁瓣/角度偏折**（点在 RD 平面上与近体表高速主瓣紧邻，但测角投到了同斜距旁侧 0.3–1.0 m）」，也尚未在全量 232 条序列上量化跳绳等非人体道具与近场行向宽带 Doppler 展宽的占比。

新增只读归因模块 [rd_offbody_attribution.py](radar_diffusion/rd_offbody_attribution.py)（协议 `rd_offbody_rd_attribution_v1`）与并行分析工具 [analyze_rd_offbody_rd.py](tools/analyze_rd_offbody_rd.py)，对所有高速离体点（`|v| ≥ 2.0 m/s`，主口径 `d_mesh > 0.30 m` 对齐 §9，另跑 `0.25 m` 对齐 `fast_offbody_clusters_v1`），按全部远点、空间成簇远点（12 cm 连通、≥5 点）与孤立远点分别统计：

1. **同帧 RD 邻域伴生率**：相对 `near15_fast_same_sign`（`≤15 cm`）、`near25_fast_same_sign`（`≤25 cm`）、`near_arm_fast_same_sign` 与异号 `near15_fast_opp_sign`，在 `r0_v0 / r1_v1 / r1_v2 / r2_v2 / r1_v5 / r1_vany` 容差下的命中率；并用 SMPL 肩轴（左肩 16 → 右肩 17）将 `r2_v2` 命中拆分为**同侧/中轴**（测角旁瓣强候选）与**对侧**（左右对称肢体混叠候选），同时记录匹配近点的 3D 距离、雷达视线夹角和所属身体部位。
2. **2D RD 8-邻域连通分量归属**：按正负高速分别在 `(r_bin, v_bin)` 上做 8-邻域连通，检查远点所在 RD 连通块是否包含 `≤15 cm` / `≤25 cm` 近体表点及近点占比。
3. **球坐标斜距 vs 切向正交分解**：相对最近 SMPL 顶点的斜距差 `|Δr|`、切向占比 `d_tangent / d_mesh`（接近 1 表示几乎纯测角偏折）、到 6 条拟合手臂骨段斜距区间的精确最小距离，以及是否比拟合双臂/身体更靠近雷达（`r_far < r_arm_min - 0.12 m`）。
4. **同行（`r_bin ± 1`）宽带 Doppler 与双极性展宽**：同行是否存在近体表低速锚点（`|v| < 1 m/s`）、覆盖的不同高速 Doppler 格数，以及是否同时出现正负高速点。
5. **互斥 5 分类汇总**：按优先级划分为 `rd_coincident_same_side`、`rd_coincident_opposite_side`、`rd_connected_broader`、`same_range_broadband_or_slow_anchor`、`rd_isolated_offbody`，并支持 `--arm-gate-split` 拆分 `clean` / `flagged` 与 `by_action` 汇总。

#### 服务器全量实测结果（2026-12-07）

已在服务器完成回归测试（`tests/test_rd_offbody_attribution.py`、`tests/test_offbody_speed.py`、`tests/test_rd_region_speed.py` 共 20 项通过）及全量只读统计，产物位于服务器：

- `runs/rd_speed_analysis_20261207/offbody_rd_attribution_30cm_train_val.json`（全量 `train` 211 序列 / 315,536 帧 / 401,943 远点；`val` 21 序列 / 27,641 帧 / 21,179 远点）
- `runs/rd_speed_analysis_20261207/offbody_rd_attribution_25cm_val.json`（全量 `val` 25 cm 口径 / 32,163 远点）

全量 `train`（40,908,293 点）与 `val`（3,985,254 点）的 `multi_point_rd_cell_fraction` 均为 **0.000000**（`max_points_per_rd_cell = 1`），核实了实测雷达后端为每检出 RD 格输出单点，因而 `r0_v0` 伴生恒为 0.0%。

**全部高速离体点（`all_far`）的互斥 5 分类与关键几何/RD 指标：**

| 分组 | 远点数 | 占高速点 | 成簇占比 | 同侧 RD (`r2_v2`) | 对侧 RD (`r2_v2`) | RD 连通延展 | 同斜距宽带/慢锚 | RD 独立离体 | RD 连通含 `near15`/`near25` | 切向比 `≥0.9` | 比拟合臂更近 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` 30cm pooled | 401,943 | 15.7% | 83.2% | 10.9% | 2.9% | 18.2% | **47.3%** | 20.7% | 30.0% / 47.1% | **62.8%** | 30.5% |
| `train` 30cm `clean` | 207,261 | 11.1% | 79.4% | 11.1% | 2.6% | 17.4% | **53.5%** | 15.3% | 29.0% / 47.1% | **72.4%** | 12.8% |
| `train` 30cm `flagged` | 194,682 | 28.2% | 87.1% | 10.7% | 3.2% | 19.0% | **40.7%** | 26.3% | 31.0% / 47.0% | 52.5% | **49.3%** |
| `val` 30cm pooled | 21,179 | 7.8% | 76.4% | 10.1% | 4.8% | 17.2% | **47.1%** | 20.8% | 29.5% / 48.5% | 52.9% | 24.9% |
| `val` 30cm `clean` | 12,789 | 6.7% | 74.3% | 9.3% | 4.7% | 17.9% | **49.7%** | 18.3% | 29.5% / 48.9% | 55.5% | 20.5% |
| `val` 30cm `flagged` | 8,390 | 10.5% | 79.6% | 11.3% | 4.8% | 16.2% | **43.1%** | 24.5% | 29.6% / 47.9% | 49.0% | **31.7%** |
| `val` 25cm pooled | 32,163 | 11.9% | 79.2% | 16.0% | 4.3% | 20.2% | **41.8%** | 17.6% | 37.9% / 59.4% | 45.7% | 30.4% |

**关键实测发现：**

1. **行向宽带/双极性满轴 Doppler 展宽是全量高速离体点的最显著共性指纹**。正负 `|v| ≥ 2 m/s` 合计只有 62 个 Doppler 格，而 `train` 30 cm 远点所在 `r_bin ± 1` 行覆盖 `≥10` 个不同高速 Doppler 格的占 **90.6%**（成簇 **94.8%**），`≥20` 格占 **76.1%**（成簇 **80.9%**），中位数达 **34.1 格**、P90 达 **58.5 格**；同行正负两极高速同时出现（`bipolar`）达 **73.5%**（`val` 60.4%）。单个同号高速 8-邻域 RD 连通块的速度跨度在成簇远点上中位数为 **18.6 格**（`val` 14.0 格）、P90 达 **31.0 格**（单侧总共 31 格，直接拉满）。这无法由单一刚体手臂的瞬时速度单独解释。
2. **在 `arm_gate clean` 帧里，纯切向测角偏折与 RD 伴生/宽带占绝对主导，真正 RD 独立离体较少**。`train clean` 207,261 个远点中，`tang_ratio ≥ 0.9` 占 **72.4%**（中位 0.965），到拟合手臂斜距范围 `≤2` 格占 **69.9%**（中位 1.2 cm），`closer_than_arm_min` 仅 **12.8%**；仅 **15.3%** 为 `rd_isolated_offbody`（成簇仅 **12.9%**），而 **53.5%** 为同斜距宽带、**31.1%** 直接与 `near15` 高速点在 RD 伴生或连通（按 `near25` 连通达 **47.1%**）。
3. **在 `arm_gate flagged` 帧与 `waving` 等动作中，“手臂漏抬升”与“极近场宽带展宽”级联出现**。`train flagged` 仅占 7.6% 帧却贡献了 **48.4%** 的 30 cm 远点，其中 **65.7%** 斜距 `< 1.0 m`（成簇中位 **0.814 m**），`closer_than_arm_min` 飙升至 **49.3%**（`train waving` 达 **51.5%**，`val waving` 39.4%），`rd_isolated_offbody` 升至 **26.3%**，同时同行 `fast_vbins` 中位高达 **36.7 格**、`bipolar = 79.2%`。对照已完成肩部修复的 `val jumpjack`（5,869 远点）：`closer_than_arm_min` 已降至 **8.2%**，但宽带行仍占 **49.8%**（`bipolar = 58.9%`），对侧 RD 伴生占 **9.0%**（对称双臂混叠）。
4. **按动作分化显著**：
   - **未建模道具**：`train jumping-rope` + `jumping-rope2` 合计 155,185 远点，独占全训练集 30 cm 远点的 **38.6%**（`rd_isolated_offbody` 30.8% / 21.0%，`c15` 仅 18.6%–21.9%）。
   - **近场宽带 + 纯切向主导**：`train backwalk`（宽带 82.4%、`tang≥0.9` 93.1%）、`train situp`（58.3%、94.5%）、`train lie`（65.7%、78.4%）、`val sit`（83.5%、97.6%）、`val walking`（72.5%、100.0%）。
   - **近体表 RD 伴生/连通突出**：`train boxing`（同侧+连通 53.0%、`tang≥0.9` 74.8%）、`train sidebend`（47.8%、64.7%）。
   - **对 Stage 1 的修正启示**：高速离体点并非单一的 SMPL 手臂位置错位；即使姿态正确，`< 1 m` 极近场强散射体也会在 RD 平面沿整个 Doppler 轴引发宽带/双极性展宽，并在 3D 侧以等斜距切向弧带呈现。因此 Stage 1 不能只依赖刚体单点速度窗口改造，还需要能沿同一 `r_bin` 行向展宽高频/近场强回波能量的结构或先验，并与下游阈值/概率采样方式（诊断 B）联动评估。

复现命令（只读，不修改数据集或缓存）：

```bash
cd /mnt/data/lzy/workspace/mesh_gen

# 1) 单元测试回归
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python3 -m pytest -q -p no:cacheprovider \
  tests/test_rd_offbody_attribution.py tests/test_offbody_speed.py tests/test_rd_region_speed.py

# 2) 全量 train + val 归因（30 cm 口径，对齐 §9，按 arm_gate 拆分）
nice -n 10 python3 -u tools/analyze_rd_offbody_rd.py \
  --cache data_cache/single_person_smpl_holdout_20261129_armfix_20261205/training \
  --data-root /mnt/data/lzy/dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --origins splits/radar1_origins_holdout_20261129.json \
  --split train val --offbody-m 0.30 --arm-gate-split --workers 12 \
  --output runs/rd_speed_analysis_20261207/offbody_rd_attribution_30cm_train_val.json

# 3) 25 cm 口径 val，直接对齐 fast_offbody_clusters_v1
nice -n 10 python3 -u tools/analyze_rd_offbody_rd.py \
  --cache data_cache/single_person_smpl_holdout_20261129_armfix_20261205/training \
  --data-root /mnt/data/lzy/dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --origins splits/radar1_origins_holdout_20261129.json \
  --split val --offbody-m 0.25 --arm-gate-split --workers 12 \
  --output runs/rd_speed_analysis_20261207/offbody_rd_attribution_25cm_val.json
```



