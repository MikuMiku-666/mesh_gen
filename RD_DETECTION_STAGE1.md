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

1. **行向宽带/双极性满轴 Doppler 展宽是全量高速离体点的最显著共性指纹**。正负 `|v| ≥ 2 m/s` 合计只有 61 个 Doppler 格（负侧 bin 0–30 共 31 格 + 正侧 bin 98–127 共 30 格），而 `train` 30 cm 远点所在 `r_bin ± 1` 行覆盖 `≥10` 个不同高速 Doppler 格的占 **90.6%**（成簇 **94.8%**），`≥20` 格占 **76.1%**（成簇 **80.9%**），中位数达 **34.1 格**、P90 达 **58.5 格**；同行正负两极高速同时出现（`bipolar`）达 **73.5%**（`val` 60.4%）。单个同号高速 8-邻域 RD 连通块的速度跨度在成簇远点上中位数为 **18.6 格**（`val` 14.0 格）、P90 达 **31.0 格**（单侧最多 30–31 格，直接拉满）。这无法由单一刚体手臂的瞬时速度单独解释。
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

## 10. Stage 1 高速概率校准、行向状态分解与解码策略诊断（诊断 B，2026-12-08）

为回答「高速低召回究竟源于**概率质量总量低估**还是**不确定性/宽带稀释后被 0.25 硬阈值截断**」，新增只读校准与解码评测模块 [rd_speed_calibration.py](radar_diffusion/rd_speed_calibration.py)（协议 `rd_speed_calibration_v1`）、多权重批量评测工具 [analyze_rd_speed_calibration.py](tools/analyze_rd_speed_calibration.py) 与单元测试 [test_rd_speed_calibration.py](tests/test_rd_speed_calibration.py)（服务端 17 项回归通过）。

全量 `val`（4,548 clips / 27,288 帧，27,282 非空 GT 帧，`sampling_seed = 20261208`）已于服务器 `cuda:1` 完成只读评测，完整产物位于服务器 `runs/rd_speed_analysis_20261207/speed_calibration_val_full.json`（及同名 `.log`）。全部权重共享 `armfix` 训练缓存指纹 `803de03453ce...` 与 `rd_first_hit_compact_holdout_20261129`；另经张量逐项核验，`joint_soft`（194,475 步联合微调）保存的 `detector_finetuned_best_joint.pt` 与 `detector_finetuned_best_pred.pt` 权重张量完全一致，下文合并记为 `joint_soft`。

### 10.1 分速度桶概率质量与四区域拆解

全量 `val` 各速度桶期望格数 `E[N] = Σp` 与 `0.25` 阈值 / `adaptive_topk` 预测格数相对 GT 的比值：

| 候选权重 | `0–0.2` (`43.29`) `exp/gt` | `0.2–1` (`68.10`) `exp/gt` | `1–2` (`23.35`) `exp/gt` (`@0.25/gt`) | `≥2` (`9.84`) `exp` (`exp/gt`) | `≥2` `@0.25` (`@0.25/gt`) | `≥2` `topk` (`tk/gt`) | `≥2` `p_gt` 中位 / P90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `armfix 7k` (`best_loss.pt`) | 1.014 | 0.925 | 0.842 (0.946) | 6.85 (**0.697**) | 4.71 (0.479) | 2.65 (0.269) | 0.0476 / 0.4319 |
| `armfix 10k` (`best_full_f1.pt`) | 1.007 | 0.941 | 0.890 (1.062) | 7.34 (**0.746**) | 5.52 (0.561) | 3.22 (0.328) | 0.0645 / 0.5073 |
| `armfix 31,650` (`last.pt`) | 1.021 | 0.997 | 0.969 (1.245) | 8.80 (**0.894**) | 8.89 (0.904) | 4.99 (0.507) | 0.0632 / 0.6313 |
| `joint_soft` (`ft@194,475`) | 1.005 | 0.947 | 0.839 (1.041) | 5.93 (**0.602**) | 5.53 (0.562) | 3.34 (0.340) | 0.0342 / 0.6086 |

对 `≥2 m/s`（7,808 候选格/帧，GT 均值 `9.838` 格/帧）按空间归属将期望概率质量拆为 4 个互斥区域（`on_gt`、`on_gt_tol1_non_gt`、`on_fast_gt_row_other`、非高速 GT 行的 `on_background`）：

| 候选权重 | 总 `exp` | `on_gt` | `tol1` 非 GT | 同高速 GT 行其余格 | **非高速行背景 `bg`** | 落在 `p < 0.05` 的 GT 占比 |
|---|---:|---:|---:|---:|---:|---:|
| `armfix 7k` | 6.853 | 1.342 (19.6%) | 1.151 (16.8%) | 1.601 (23.4%) | **2.759 (40.3%)** | **50.9%** (5.01 格) |
| `armfix 10k` | 7.336 | 1.585 (21.6%) | 1.274 (17.4%) | 1.770 (24.1%) | **2.707 (36.9%)** | **44.9%** (4.41 格) |
| `armfix 31,650` | 8.797 | 1.873 (21.3%) | 1.544 (17.6%) | 2.217 (25.2%) | **3.163 (36.0%)** | **46.5%** (4.57 格) |
| `joint_soft` | 5.927 | 1.597 (**26.9%**) | 1.161 (19.6%) | 1.367 (23.1%) | **1.804 (30.4%)** | **56.4%** (5.54 格) |

按预测概率分箱查看 `≥2 m/s` 的校准曲线（`pred_p` vs `emp_p`）：

| 概率分箱 | `armfix 10k` 格数/帧 | `10k` 质量 (`%exp`) | `10k` `pred_p` → `emp_p` | `10k` 背景占比 | `joint_soft` 质量 (`%exp`) | `joint_soft` `pred_p` → `emp_p` | `joint_soft` 背景占比 |
|---|---:|---:|---|---:|---:|---|---:|
| `[0, 0.01)` | 7,712.2 | 0.724 (9.9%) | `0.0001 → 0.0003` (**2.76×低估**) | 82.0% | 0.562 (9.5%) | `0.0001 → 0.0004` (**5.13×低估**) | 76.7% |
| `[0.01, 0.05)` | 64.6 | 1.482 (20.2%) | `0.0229 → 0.0374` (**1.63×低估**) | 60.7% | 0.971 (16.4%) | `0.0222 → 0.0608` (**2.74×低估**) | 54.0% |
| `[0.05, 0.10)` | 15.2 | 1.066 (14.5%) | `0.0701 → 0.0915` (1.30×低估) | 45.2% | 0.600 (10.1%) | `0.0699 → 0.1154` (1.65×低估) | 41.0% |
| `[0.10, 0.25)` | 10.4 | 1.601 (21.8%) | `0.1533 → 0.1676` (1.09×) | 29.8% | 0.955 (16.1%) | `0.1553 → 0.1750` (1.13×) | 30.4% |
| `[0.25, 0.50)` | 3.7 | 1.313 (17.9%) | `0.3514 → 0.3401` (0.97×) | 15.2% | 1.046 (17.7%) | `0.3569 → 0.3069` (0.86×高估) | 18.3% |
| `[0.50, 1.00]` | 1.8 | 1.150 (15.7%) | `0.6441 → 0.5670` (0.88×高估) | 4.8% | 1.794 (30.3%) | `0.6912 → 0.5112` (0.74×高估) | 6.7% |

（注：`armfix 31,650` 呈现严重过拟合锐化：`p < 0.01` 实证正率达预测的 5.31×，而 `[0.25, 0.50)` 与 `[0.50, 1.00]` 的实证正率跌至预测的 0.63× 和 0.66×。）

### 10.2 窄带 vs 单极宽带 vs 双极宽带行状态分解

将全部 `≥2 m/s` GT 格（268,458 格）按其自身 `r_bin ± 1` 行的 GT 高速 Doppler 覆盖划分为三类互斥状态：
- **`narrowband`**：`< 10` 个高速 Doppler 格（11,326 活跃行，均 `2.85` GT/行，占高速 GT **12.0%**）；
- **`broadband_unipolar`**：`≥ 10` 个高速格且仅单侧正/负号（4,427 活跃行，均 `10.71` GT/行，占 **17.7%**）；
- **`broadband_bipolar`**：`≥ 10` 个高速格且正负两极同现（8,630 活跃行，均 **`21.88` GT/行**，独占高速 GT **70.3%**）。

| 行状态（占高速 GT） | 候选权重 | `p_gt` 中位 / P90 | `rec@0.25` 精确 | `tol1` | `r1_v5` | `r1_vfast` | **同行 `row_exp/gt`** | `row_p0.25/gt` | `row_p0.10/gt` | `row_b0.05/gt` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`narrowband`** (12.0%) | `armfix 10k` | 0.0322 / 0.3040 | 12.6% | 19.3% | 26.9% | 24.9% | **0.662** | 0.491 | 1.682 | 0.500 |
| | `joint_soft` | 0.0188 / 0.3125 | 12.1% | 19.5% | 27.2% | 25.3% | 0.526 | 0.477 | 1.153 | 0.393 |
| **`broadband_unipolar`** (17.7%) | `armfix 10k` | **0.1907** / 0.6326 | **43.1%** | **57.2%** | 64.0% | **70.4%** | **0.602** | **0.838** | 1.602 | 0.561 |
| | `joint_soft` | 0.1543 / 0.7434 | 41.3% | 56.3% | 63.4% | 70.4% | 0.588 | 0.806 | 1.311 | 0.553 |
| **`broadband_bipolar`** (**70.3%**) | `armfix 7k` | 0.0388 / 0.3921 | 16.5% | 22.2% | 26.5% | 42.7% | **0.220** | 0.251 | 0.577 | 0.194 |
| | `armfix 10k` | 0.0564 / 0.4739 | 20.0% | 26.1% | 31.0% | 47.9% | **0.266** | 0.311 | 0.719 | 0.241 |
| | `armfix 31,650` | 0.0552 / 0.6045 | 25.1% | 33.5% | 38.2% | 53.7% | **0.333** | 0.451 | 0.836 | 0.315 |
| | `joint_soft` | 0.0283 / 0.5720 | 19.7% | 25.8% | 30.1% | 45.5% | **0.249** | 0.310 | 0.535 | 0.226 |

### 10.3 同概率图下 10 种解码策略对比

同一概率图下比较固定阈值（0.30 / 0.25 / 0.15 / 0.10）、`adaptive_topk`、分速度混合阈值（`<1 m/s: 0.25`，`≥1 m/s: 0.10`）、全局 Bernoulli（raw / floor 0.02 / floor 0.05）以及混合解码（`<1 m/s: 0.25`，`≥1 m/s: Bernoulli(p ≥ 0.05)`），并补充离散二值掩码的边际分布 TV（`rTV` / `dTV` / `sTV`）：

| 候选 / 解码策略 | 全局格数 | 全局精确 F1 | 全局 Tol1 F1 | 离散 `rTV` / `dTV` / `sTV` | `1–2` 格数 / R / P | `≥2` 格数 (`n/gt`) | `≥2` 精确 P / R / F1 | `≥2` Tol1 P / R / F1 |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **`armfix 10k`** `thresh_0.30` | 154.3 | **0.598** | 0.798 | 0.303 / 0.263 / 0.140 | 20.6 / 45.1% / 51.3% | 4.36 (0.44×) | 45.2% / 20.0% / 0.277 | 70.7% / 27.2% / 0.393 |
| `armfix 10k` `thresh_0.25` | 175.7 | 0.595 | 0.801 | 0.301 / **0.260** / **0.136** | 24.8 / 50.2% / 47.3% | 5.52 (0.56×) | 41.3% / 23.2% / 0.297 | 66.7% / 30.8% / 0.421 |
| `armfix 10k` `thresh_0.15` | 238.7 | 0.566 | 0.791 | 0.301 / 0.266 / **0.136** | 38.5 / 62.3% / 37.8% | **10.24 (1.04×)** | 31.6% / 32.9% / **0.322** | 55.5% / 41.7% / 0.477 |
| `armfix 10k` `thresh_0.10` | 293.0 | 0.532 | 0.771 | 0.306 / 0.278 / 0.142 | 51.1 / 70.1% / 32.1% | 15.97 (1.62×) | 25.3% / **41.0%** / 0.313 | 47.3% / **51.1%** / **0.491** |
| `armfix 10k` `adaptive_topk` | 135.8 | 0.592 | 0.789 | 0.306 / 0.269 / 0.144 | 16.7 / 39.6% / 55.3% | 3.22 (0.33×) | 49.6% / 16.3% / 0.245 | 74.8% / 23.4% / 0.357 |
| `armfix 10k` `hybrid_s025_f_t010` | 212.4 | 0.570 | 0.785 | 0.304 / 0.283 / 0.143 | 51.1 / 70.1% / 32.1% | 15.97 (1.62×) | 25.3% / 41.0% / 0.313 | 47.3% / 51.1% / 0.491 |
| `armfix 10k` `bernoulli_floor_0.05` | 126.2 | 0.495 | 0.797 | 0.308 / 0.290 / **0.136** | 18.4 / 33.4% / 42.3% | 5.13 (0.52×) | 29.5% / 15.4% / 0.202 | 51.2% / 42.8% / 0.466 |
| `armfix 10k` `hybrid_s025_f_b005` | 168.9 | 0.578 | **0.807** | **0.300** / 0.266 / **0.136** | 18.4 / 33.4% / 42.3% | 5.13 (0.52×) | 29.5% / 15.4% / 0.202 | 51.2% / 42.8% / 0.466 |
| **`joint_soft`** `thresh_0.25` | 172.8 | **0.600** | 0.806 | 0.292 / **0.259** / 0.135 | 24.3 / 49.5% / 47.5% | 5.53 (0.56×) | 40.3% / 22.6% / 0.290 | 65.5% / 30.4% / 0.416 |
| `joint_soft` `thresh_0.15` | 219.0 | 0.581 | 0.801 | 0.292 / 0.261 / 0.135 | 33.8 / 58.6% / 40.4% | **8.42 (0.86×)** | 33.3% / 28.5% / **0.308** | 57.7% / 37.1% / 0.452 |
| `joint_soft` `thresh_0.10` | 258.0 | 0.558 | 0.789 | 0.295 / 0.269 / 0.139 | 42.5 / 65.0% / 35.8% | 11.67 (1.19×) | 28.3% / **33.6%** / 0.307 | 51.5% / **43.0%** / **0.469** |
| `joint_soft` `adaptive_topk` | 133.5 | 0.597 | 0.795 | 0.298 / 0.266 / 0.141 | 16.6 / 39.5% / 55.6% | 3.34 (0.34×) | 47.7% / 16.2% / 0.242 | 72.9% / 23.7% / 0.357 |
| `joint_soft` `hybrid_s025_f_b005` | 165.1 | 0.589 | **0.812** | **0.291** / 0.262 / **0.134** | 17.7 / 35.2% / 46.4% | 4.41 (0.45×) | 34.6% / 15.5% / 0.214 | 58.0% / 37.0% / 0.452 |

### 10.4 核心结论与 Stage 1 改进方向

1. **高速漏检的头号根因不是「单纯被 0.25 阈值截断」，而是占高速 GT 70.3% 的 `broadband_bipolar` 行上总概率质量严重低估**：
   - `val` 中 **88.0%** 的 `≥2 m/s` GT 落在宽带行（`≥10` 高速格），其中 **70.3%** 属于正负同现的双极宽带行（均 21.88 格/行）。
   - 在**单极宽带行**（17.7%）上，Stage 1 表现已明显好于全局均值：`armfix 10k` 的 `p_gt` 中位 `0.1907`、精确召回 **43.1%**、Tol1 **57.2%**、`r1_vfast` **70.4%**、`row_pred0.25/gt = 0.838`。
   - 但在占主体的**双极宽带行**（70.3%）上，同行全部 61 个高速格的概率之和仅占 GT 格数的 **22.0%–33.3%**（`10k` 0.266、`joint_soft` 0.249），且有一半以上的高速 GT 格所在 `r_bin ± 1` 行连一个 `p ≥ 0.25` 的高速预测都未触发（`r1_vfast` 仅 42.7%–53.7%）。
   - 仅占 **12.0%** 的**窄带高速行**（均 2.85 格/行）则体现为显著稀释：`row_exp/gt` 已达 `0.662`（`10k`），但分散在同行多个候选格里导致 `p_gt` 中位仅 `0.0322`、`rec@0.25 = 12.6%`，降到 0.10 阈值反而会过预测至 `1.682×`。
2. **高速总期望格数看似有 `0.70–0.75×`，但其中 30%–40% 是非高速行的背景噪音，且概率校准呈 S 型失真**：
   - `armfix 10k` 的 `7.34` 高速期望格中有 `2.71`（36.9%）落在无高速 GT 的背景行，真正落在活跃高速行上的概率质量仅 `4.63`（不足 GT 9.84 的一半）；44.9%–56.4% 的高速 GT 格落入 `p < 0.05`。
   - 跨速度桶 `exp/gt` 随速度单调下跌（`1.007 → 0.941 → 0.890 → 0.746`），同时 `p < 0.10` 区间系统性低估实证正率（1.3×–5.1×）、`p ≥ 0.50` 系统性高估（0.66×–0.88×）。结合 [rd_detector.py](radar_diffusion/rd_detector.py) 源码，两项已知结构因素需作为下一步消融对象：① `dice_weight = 0.15` 并非严格恰当评分规则，对条件后验低于 `Dice/2 ≈ 0.30` 的不确定高速格施加向 0 压缩的梯度；② `count_weight = 0.10` 仅约束全图总格数（`~144.6`），缺乏分速度桶或行级高速能量约束；此外 2D 各向同性 ResUNet 仅在 `16×16` 瓶颈（8 个距离格已合并）才有全局注意力，缺乏高距离分辨率下的同行跨 Doppler 交互。
3. **`joint_soft`（194,475 步联合微调）使确定性主干更干净，但进一步压低了不确定高速长尾**：
   - 相比起点 `armfix 7k`，`joint_soft` 将全局精确 F1（0.592→**0.600**）、全局 Tol1 F1（0.798→**0.806**）及离散 `rTV/dTV/sTV` 全部推到最佳，并将 `≥2 m/s` 背景质量从 2.76 砍至 1.80（`on_gt` 质量占比由 19.6% 升至 26.9%），`≥2 m/s` `@0.25` 精确召回从 19.4% 升至 22.6%。
   - 但其概率分布进一步锐化，`≥2 m/s` `exp/gt` 从 `0.697` 降至 **`0.602`**、`p_gt` 中位从 `0.0476` 降至 **`0.0342`**、`p < 0.05` GT 占比升至 56.4%。
4. **解码策略定论（无重训改动空间与上限）**：
   - **`adaptive_topk` 对高速伤害最大**：`≥2 m/s` 仅分配 3.22–3.34 格/帧（0.33× GT，精确召回跌至 16.2%–16.3%），因高置信低速格抢占了全局 Top-K 配额。
   - **独立格 Bernoulli 采样（`hybrid_slow025_fast_bern005`）无法单独补齐高速点数**：虽然它将全局 Tol1 F1 推至全场最高（`10k` 0.807、`joint_soft` 0.812）、将 `≥2 m/s` Tol1 召回大幅抬升（`10k` 30.8%→42.8%，`joint_soft` 30.4%→37.0%），但由于底图 `Σ(p ≥ 0.05)` 本身仅 4.41–5.13 格（约为 GT 一半），高速总点数仍未补齐且精确 F1 下降（0.297→0.202）。
   - **短期最直接的无重训收益在分速度阈值**：`1–2 m/s` 在 `0.25` 阈值下数量已接近 GT（1.04–1.06×），而 `≥2 m/s` 在 `0.15` 阈值下恰好达到数量平衡（`10k` 10.24 格 = 1.04× GT，精确召回 23.2%→**32.9%**，精确 F1 0.297→**0.322**，Tol1 F1 0.421→**0.477**；`joint_soft` 8.42 格 = 0.86× GT，精确召回 22.6%→28.5%，精确 F1 0.290→**0.308**）。仅对 `|v| ≥ 2 m/s` 下调阈值至 `0.15`（保留 `<2 m/s` 为 `0.25`）可在几乎不扰动低/中速精度的前提下立即回收约 +6~10 pp 高速召回；但要突破双极宽带行 `row_exp/gt = 0.25–0.27` 的结构上限，仍必须从 **Stage 1 训练损失校准（消融 `dice_weight`/分速度桶 count 约束）、高分辨率同行跨 Doppler 交互（range-row attention/1D conv）及 §8 单侧速度窗口输入** 入手。

复现命令（只读，不修改数据集或缓存）：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u tools/analyze_rd_speed_calibration.py \
  --cache data_cache/single_person_smpl_holdout_20261129_armfix_20261205/training \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --checkpoint armfix_7k=runs/rd_detector_f6_c30_b16_armfix_20261205/best_loss.pt \
  --checkpoint armfix_10k=runs/rd_detector_f6_c30_b16_armfix_20261205/best_full_f1.pt \
  --checkpoint armfix_31650=runs/rd_detector_f6_c30_b16_armfix_20261205/last.pt \
  --checkpoint joint_soft_best_joint=runs/rd_angle_logits_parts_occupancy_joint_soft_20261207_gpu1_b8/training/detector_finetuned_best_joint.pt \
  --checkpoint joint_soft_best_pred=runs/rd_angle_logits_parts_occupancy_joint_soft_20261207_gpu1_b8/training/detector_finetuned_best_pred.pt \
  --split val --max-clips 0 --batch-size 16 --threshold 0.25 --device cuda:1 \
  --output runs/rd_speed_analysis_20261207/speed_calibration_val_full.json
```

## 11. 循环多普勒柱面建模、行内 1D 自注意力与损失校准（2026-12-08）

本节记录基于诊断 A（§9.7）与诊断 B（§10）的机理讨论与实现方案；其中圆柱面结构、行内 1D 循环自注意力与两项 Loss 校准开关均已作为 opt-in 选项实现并通过单测（默认关闭、100% 兼容历史权重）。消融 1（纯结构）已在服务器 `cuda:1` 启动，消融 2（结构 + Loss 校准）待消融 1 完成后同步代码并启动。

### 11.1 三类行状态的直观定义与物理含义

在 `128 × 128` RD 网格中，纵轴（行，`r_bin`）为斜距（`RANGE_STEP = 0.059765625 m ≈ 5.98 cm/格`），横轴（列，`v_bin`）为径向速度（`-3.87 ~ +3.81 m/s`，第 64 列为 `0 m/s`，步长 `0.0605 m/s`）。`|v| ≥ 2 m/s`（即 `|v_bin − 64| ≥ 33.04`）落在最左 31 列（`bin 0–30`，负高速，靠近雷达）和最右 30 列（`bin 98–127`，正高速，远离雷达），合计 **61 列**（`61 × 128 = 7,808` 格/帧）。按 `r_bin ± 1` 行带内 GT 点亮的不同高速列数与正负号分布划分：

- **窄带行（`narrowband`，占 `val` 高速 GT 12.0%）**：行带内高速列点亮 `< 10` 列（均 2.85 格/行），呈局部斑点；即便正负各有零星点（总数 `< 10`）也归入窄带，避免把正常双臂反向摆动混作双极宽带。
- **单极宽带行（`broadband_unipolar`，17.7%）**：行带内高速列点亮 `≥ 10` 列（均 10.71 格/行）且仅限单一正/负侧，呈单边水平亮带；多对应单向高速肢体运动与微多普勒展宽，SMPL 方向先验通常一致，`armfix 10k` 精确召回 43.1%、Tol1 57.2%。
- **双极宽带行（`broadband_bipolar`，70.3%）**：行带内高速列点亮 `≥ 10` 列（均 21.88 格/行）且正负两侧同时点亮，在 RD 图上呈左右贯通的高速横条纹。常见对应现象包括超过 `±3.87 m/s` 不模糊上限的多普勒混叠/折返、`< 1 m` 极近场强回波频谱展宽/泄漏、以及同斜距双肢体反相运动（具体成因占比仍属推断）。

### 11.2 关于「双极高速列是否被平均化并向中间低速拉扯」的拆解

需要区分**水平质量转移**与**垂直概率压制**：

1. **逐格 BCE 不会为了降 loss 把 `±3 m/s` 质量水平挪到 `v ≈ 0` 的空白格**：因为检测器做逐格独立二分类（非回归单一速度标量），在 `y = 0` 的中速格给高概率只会增加 FP 惩罚，并不能抵消高速 FN。诊断 B 实测 `0–0.2 m/s` 期望质量 `Σp = 43.60` vs GT `43.29`（`1.007×`）印证了这一点。
2. **但「向低速拉扯 / 平均化」在三个环节真实存在**：
   - **上游输入端（物理平均化）**：`RD_init` 的 131.8 ms 中心差分把往返速度平均成 `(v_fwd + v_back)/2 ≈ 0`（§8）。
   - **损失配额端（`dice_weight=0.15` + 全局 `count_weight=0.10`）**：Soft-Dice 会把条件后验低于 `Dice/2 ≈ 0.30` 的不确定高速格往 `p = 0` 压，把高置信低速格往 `1` 推；全局 `count_loss` 只约束总格数（144.6），导致模型通过低速慢锚周边扩边补齐总格数（`0.25` 阈值下 `< 1 m/s` 过预测 `+34` 格/帧、`1.29–1.34×`，而 `≥ 2 m/s` 欠预测 `-4.3` 格/帧、`0.56×`）。
   - **不确定性下的垂直压扁**：在 61 个高速列中难以精确定位具体亮格时，模型输出摊平在 `0.05–0.20`，再经 Soft-Dice 压低后在 `0.25` 阈值下整行截断。

### 11.3 圆柱面循环多普勒（Circular-Doppler）架构与行内 1D 自注意力方案

**核心设计共识**：FMCW 多普勒轴经 FFT 后天然首尾相接（`v_bin = 127` 即 `+3.81 m/s` 与 `v_bin = 0` 即 `-3.87 m/s` 在物理频谱上相邻）。RD 平面应建模为**沿 Doppler 周期闭环的圆柱面**（Range 维保留零边界，Doppler 维首尾循环），而不是在 `±3.87 m/s` 处一刀切开。

所有改动均设计为 [RadarRDDetectorConfig](radar_diffusion/rd_detector.py) 的 opt-in 开关（默认 `False`），保持历史权重 100% 向后兼容，且输出张量与 Stage 2 `rd_angle` 接口完全不变：

1. **周期多普勒坐标编码（`doppler_circular=True`）**：
   - 以 $\theta_v = 2\pi(v_{\text{bin}} - 64)/128$ 的 $(\cos\theta_v, \sin\theta_v)$ 替代在 `0 / 127` 处跳变的线性 `v_vals`，保留 `r_grid` 与 `dc_notch`（`coord_grid` 由 3 通道变为 4 通道）。`v = 0` 处为 `(+1, 0)`，正负混叠边界平滑汇合于 `(-1, 0)`。`dc_notch` 仍严格居中于 `v_bin = 64`、在混叠边界 `0 / 127` 处近乎为 0，不会被循环边界污染。
2. **全网柱面卷积（Range 零填充 + Doppler 循环拼接）**：
   - 覆盖 `local_splat`（5×5）、`stem`、所有 `_FiLMResBlock2d` 的 `conv1/conv2`、`down1/2/3`（`stride=2`）与 `up2/1/0`。
   - 为避免 PPU-ZW810E 上 `F.pad(..., mode='circular')` 的潜在兼容风险，Doppler 维循环填充统一采用原生张量切片拼接：`torch.cat((x[..., -pad_w:], x, x[..., :pad_w]), dim=-1)`，Range 维维持常值 0 填充。各尺度宽度 `128 → 64 → 32 → 16` 均为偶数，`stride=2` 下采样严格保持首尾连续。
3. **高/中分辨率行内 1D 循环多普勒自注意力（`doppler_row_attn=True`）**：
   - 将 `[B*F, C, H, W]` 按每个斜距行独立展开为 `[B*F*H, W, C]`，沿 Doppler 轴 `W` 做多头自注意力，并加入可学习**循环相对位置偏置** `rel_bias[(i - j) % W]`（仅 `heads × W` 参数），输出投影零初始化。
   - **邻行感受野说明**：该模块插在 ResUNet 中间尺度（`enc1/dec1` 的 `64×64` 和/或 `enc2/dec2` 的 `32×32`）的 2D 柱面卷积块之后。进入 `64×64` 前已经过 `5×5 local_splat`、`stem`、`enc0`、`down1` 和 `enc1`，特征图的单行在原图 Range 方向已覆盖约 `±4~6` 格（约 23.9–35.9 cm），因此不会盲视 `r_bin ± 1` 邻行，同时把复杂度控制在 $O(H W^2)$、避免不同斜距的无关肢体串扰。
   - 相比静态 1D 循环卷积，行内自注意力能一步打通 `v ≈ 0` 慢锚 / 高 `vr_spread` 格与正负双极高速区，且注意力权重可根据帧内运动强度动态开关，同时靠循环相对位置偏置无缝缝合 `±3.87 m/s` 混叠边界。
   - **三档备选规格**（以 `batch=16, clip_frames=6` 即 `BF=96` 计；以下为单块 FP32 注意力矩阵下界估算，反向传播需额外保存激活，总增量可达 GB 级，**须在 PPU 上带 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 实测峰值显存**）：
     - **轻量档**：全网柱面卷积 + 仅 `32×32`（`enc2/dec2`）行内 1D 循环注意力（单块注意力矩阵约 48 MB，单行 4 格 ≈ 23.9 cm）；
     - **标准档（本次首轮实现选定）**：全网柱面卷积 + `64×64` & `32×32`（`enc1, enc2, dec2, dec1` 共 4 处）行内 1D 循环注意力（`64×64` 单块约 384 MB，单行 2 格 ≈ 12.0 cm）；
     - **极简替代**：全网柱面卷积 + 行级池化广播 + 1D 循环大核卷积（`< 20 MB`，无自注意力）。
4. **配套 Loss 校准修复（已作为 opt-in 开关实现，留待纯结构首轮训练完成后启动消融 2）**：
   - 经对 [rd_detector.py](radar_diffusion/rd_detector.py) `compute_losses` 做精确梯度推导，原设想的 3 项中仅保留最关键的两项：
     - **固定常数 BCE 归一化（`bce_norm_constant > 0`，推荐 `128.0` 对齐训练集均值 `128.64`）**：原版 `bce_norm` 逐帧除以 `max(gt_count, 32)`。由于双极宽带爆发帧的 `gt_count`（200–350）远高于平静帧（80–130），在同 SMPL 条件下产生随机爆发时，理论最优解为 $p^*(x) = \mathbb{E}[y/G \mid x] / \mathbb{E}[1/G \mid x] < \mathbb{E}[y \mid x]$（例如 50%/50% 爆发 $G=100$ vs $250$ 会把真实概率 `0.50` 系统性压至 `0.286`），比 `dice_weight=0.15` 的 2%–3% 偏移大一个数量级。在真实 `rd_first_hit_compact_holdout_20261129` 缓存上直接量化该无条件偏置：
       - `train`（321,578 有效帧，`mean G = 128.64`）：纯 `1/max(G, 32)` 最优总期望仅 `1/mean(1/denom) = 91.38`（总量欠预测 **29.0%**），四速度桶最优 `exp/gt` 依次跌为 `0.882`（`0–0.2`）、`0.692`（`0.2–1`）、`0.472`（`1–2`）、**`0.319`**（`≥2 m/s`）；
       - `val`（28,105 有效帧，`mean G = 143.37`）：纯 `1/max(G, 32)` 最优总期望仅 `97.50`（总量欠预测 **32.0%**；仅 `init_valid` 的 27,635 帧口径为 `98.2` vs `144.2`），四速度桶最优 `exp/gt` 依次为 `0.882`、`0.667`、`0.458`、**`0.312`**。
       - 原版之所以在诊断 B 实测表现为“低速过预测 + 高速欠预测”（`1.007 / 0.941 / 0.890 / 0.746`），正是全局 `count_loss`（权重 `0.10`）被迫把总数从 `~98` 硬拉回 `~144`、通过低速慢锚周边扩边（`<1 m/s` `+34` 格/帧）部分掩盖该归一化偏置后的残差。改用不依赖单帧目标的固定常数归一化可从根源消除该降权偏差，并让 `bce_norm` 与 `count_loss` 不再互相拉扯。
     - **行级高速 Count 损失（`fast_row_count_weight > 0`，默认 `fast_row_speed_mps=2.0`、`fast_row_norm=4.0`）**：对每条距离行 `r = 0..127` 沿 61 个高速列求和 `row_pred_fast[r]` 与 `row_gt_fast[r]` 做 `smooth_l1(log1p(row_pred_fast), log1p(row_gt_fast))` 并按固定常数 `fast_row_norm` 归一化，直接将高速总能量锚定在活跃斜距行并压制非高速背景行。
     - **不单写 `dice_max_speed_mps` 与重复的全局分速度桶 count**：`dice_weight=0.15` 的平衡点偏移仅 ~2%–3%（且已有 `--dice-weight 0` 可直接做纯 BCE 对照）；固定常数 BCE + 行级高速 count 已覆盖帧级高速总数对齐。
   - **校准提示**：一旦启用新的 Loss 校准开关，概率校准曲线会随之改变，训练后必须重新运行 §10（`analyze_rd_speed_calibration.py`）的概率分桶校准与解码策略对比，不可直接沿用旧权重阈值。

### 11.4 计划的验证与消融对照

- **单元测试**：已新增 [test_rd_circular_doppler.py](tests/test_rd_circular_doppler.py) 与 [test_rd_loss_calibration.py](tests/test_rd_loss_calibration.py)，覆盖默认旧权重兼容、周期坐标与 `dc_notch` 零多普勒防污染、柱面卷积与行内注意力的精确循环移位等变性、`bce_norm_constant` 消除突发帧 43% 向下校准偏差的数值证明、以及 `fast_row_count` 对活跃行/背景行/慢速列的梯度方向与隔离验证。
- **服务器对照实验**（均新建独立输出目录从头训练，沿用同一 `armfix` 缓存与全量 27,288 帧 `val` + 诊断 B 口径，带 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，预设每 5k 全量验证节点，测试集保留）：
  1. **消融 1（标准档纯结构，已于 2026-12-08 在 `cuda:1` 启动）**：`runs/rd_detector_f6_c30_b16_armfix_circ_rowattn_20261208`，参数 `--doppler-circular --doppler-row-attn --doppler-row-attn-heads 4` + 原损失，实测 PPU `peak_alloc = 22.33 GiB`、`467.2 ms/step`；
  2. **消融 2（标准档结构 + Loss 校准修复，待消融 1 完成后同步代码启动）**：新建目录 `runs/rd_detector_f6_c30_b16_armfix_circ_rowattn_cal_20261208`，在消融 1 全部参数基础上追加 `--bce-norm-constant 128 --fast-row-count-weight 0.15 --fast-row-speed-mps 2.0 --fast-row-norm 4.0`，完成后与 `armfix` 及消融 1 同帧同口径重跑诊断 B。

### 11.5 复核修正记录（2026-12-08）

依据 `radar_diffusion/fmcw.py`、`radar_diffusion/rd_init.py`、`radar_diffusion/rd_speed_calibration.py` 复核后，已将此前笔误直接修正至 §9.7、§10.4、§11.1–§11.4 正文：

- **量程格宽修正**：`RANGE_STEP = 0.059765625 m ≈ 5.98 cm`（原误写 4.7 cm），派生值同步更正为 `32×32` 单行 ≈ 23.9 cm、`64×64` 单行 ≈ 12.0 cm、进 `64×64` 前 `±4~6` 格 ≈ 23.9–35.9 cm。
- **高速列数修正**：`|v| ≥ 2.0 m/s` ⇔ `|v_bin − 64| ≥ 33.04`，负侧 `bin 0–30`（31 列）+ 正侧 `bin 98–127`（30 列）= **61 列**（原误写 62 列；`61 × 128 = 7,808` 格/帧不变）。
- **设计提醒纳入**：补充了零多普勒列/`dc_notch` 防边界污染单测项、标准档 4 处注意力反向激活显存的 PPU 实测与 `expandable_segments:True` 要求，以及改损失后须重跑 §10 校准与解码对照的说明。

### 11.6 `bce_norm` 逐帧 `1/gt_count` 归一化的校准偏置（2026-12-08 复核，待实现）

复核 §11.3 第 4 项 Loss 校准开关时，对 `compute_losses` 逐行推导并用 `val` 实测后，结论有重要修正。**本节只记录结论，Loss 开关尚未实现**（`b95b0a8` / `bc2fe3a` 只实现了 §11.3 的结构项 1–3）。

#### 11.6.1 结论摘要

1. **`dice_weight=0.15` 的影响可忽略，不必实现 `dice_max_speed_mps`**：单格最优点偏移在 `q = 0.10` 时仅 `Δp ≈ −0.0018`（相对 1.8%）；`--dice-weight 0.0` 本来就在 CLI 里。
2. **真正的主因是 `bce_norm` 的逐帧 `1/max(gt_count, min_pos_norm)` 归一化**：它使理论最优点从 `E[y|x]` 变成 `E[y/G|x] / E[1/G|x]`，高密爆发帧上的每个格子被系统性降权 2–3 倍。
3. **行级高速 count loss 方向正确**（直接锚定活跃距离行的高速总能量），但必须按活跃行归一化；**分速度桶 count 与之重复，暂缓**。

#### 11.6.2 偏置推导

`compute_losses`（`radar_diffusion/rd_detector.py:520-524`）：

```python
gt_count = target_f.sum(dim=(-2, -1))
denom = gt_count.clamp_min(c.min_pos_norm)
bce_norm = (bce_map.sum(dim=(-2, -1)) / denom).mean()
```

单格损失为 `E[(1/G)·BCE(p, y)]`，对 `p` 求极小得

$$p^*(x) = \frac{\mathbb{E}[y/G \mid x]}{\mathbb{E}[1/G \mid x]}$$

只有当 `G` 在给定 `x` 下恒定（或与 `y` 条件独立）时才退化为 `E[y|x]`。代码注释“除以只依赖目标的常数可保持逐格恰当校准”正是在这个前提下成立；而 `G` 会随宽带爆发随机波动（爆发帧 `200–350` vs 平静帧 `80–130`），因此**正样本集中在高 `G` 帧的格子被系统性低估**——方向与诊断 B 中 `exp/gt` 随速度单调下滑一致。

#### 11.6.3 `val` 实测量化

口径：`denom = max(G, 32)`，`B` = 该速度桶的 GT 格数，桶阈值同 `DEFAULT_SPEED_EDGES = (0.2, 1.0, 2.0)`。偏置预测值 `E[B/denom] / (E[1/denom] · E[B])` 即“模型达到该损失校准最优点时”的 `exp/gt`。

`val` 27,635 帧，`mean G = 144.2`，`mean(1/denom) = 0.010186`：

| 速度桶 | 平均 GT 格数/帧 | 偏置预测 `exp/gt` | 诊断 B 实测 `exp/gt` |
|---|---|---|---|
| `0–0.2 m/s` | 43.30 | 0.883 | 1.007 |
| `0.2–1 m/s` | 67.93 | 0.669 | 0.941 |
| `1–2 m/s` | 23.22 | 0.460 | 0.890 |
| `≥ 2 m/s` | 9.76 | **0.314** | 0.746 |

实测明显好于纯偏置预测，**差额来自全局 `count_loss`（`log1p` 帧总数，`count_weight=0.10`）把帧总数拉回 144.6 的补偿**，补偿方式即 §11.2 记录的“低速慢锚周边扩边”（`< 1 m/s` 过预测 `+34` 格/帧、`1.29–1.34×`）。因此诊断 B 的“低速过预测 + 高速欠预测”是该偏置被 count 损失部分掩盖后的**残差**，不是两个独立现象。

#### 11.6.4 可证伪预测

纯 BCE 最优下的帧总期望格数为 `Σ p* = E[G/denom] / E[1/denom] ≈ 1/0.010186 ≈ 98.2`，而 GT 均值是 `144.2`——**仅这个归一化就会造成约 32% 的总量欠预测**，全靠 `count_loss` 硬拉回。验证方式：用 `--dice-weight 0 --count-weight 0` 跑一版，收敛后 `pred_cells_mean` 应停在 `~98` 而非 `~144`。作为对照，`armfix` 结构消融在 `step 1050` 时 `pred_cells_mean = 127.1` / `gt_cells_mean = 127.3`，说明 count 损失确实在主导总量。

#### 11.6.5 Dice 量级复核

取 `G = 145`、`P + G ≈ 291`、`I ≈ 68`（对应诊断 B 的 `Dice ≈ 0.53`），`bce_norm + 0.15·dice` 对 `q = 0.10` 的单格最优点偏移 `Δp ≈ −0.0018`（相对 1.8%）；`q = 0.05` 时同量级。方向存在但量级可忽略。

#### 11.6.6 实施注意事项

1. **换成固定常数分母会改变损失配比**：当前 BCE 每帧被 `1/G` 缩放（`G ≈ 144`），换成常数后 BCE 与 `dice`/`count` 的相对权重随之改变，等于同时改了 `0.15 / 0.10` 的配比。做消融时要么同时重调，要么明确记录为耦合变量。
2. **选模口径要换**：`bce_norm` / `loss` 的数值尺度会变，`best_loss.pt` 与 `best_full_loss.pt` 跨变体不可比，必须用 AP / F1 选模（`evaluate_rd_detector` 已提供）。
3. **幅度不是承诺**：`0.314` 是“模型达到最优点”的理论值，真实模型受 `count`/`dice` 补偿会偏离；修掉偏置后高速能回到多少须以重跑 §10 诊断为准。
4. **行级高速 count 需按活跃行归一化**：128 条距离行中多数帧只有少数活跃高速行，直接对 128 行取均值会被空行稀释。

#### 11.6.7 建议的下一步

- 保留正在跑的纯结构消融（§11.4 消融 1）不动，先拿 5k / 10k 全量验证。
- 下一轮消融只实现两项 opt-in Loss 开关：**固定常数 BCE 归一化**（根因）与**行级高速 count**（按活跃行归一化）；不实现 `dice_max_speed_mps` 与分速度桶 count。
- 改完须重跑 §10 诊断 B 复核校准，并按 §11.5 的数值口径（`5.98 cm/格`、高速 `61` 列）解读。



## 12. 消融 2（结构 + Loss 校准）运行记录与诊断 B 全量对比（2026-12-08）

### 12.1 运行状态与平台期判断

- 运行目录 `runs/rd_detector_f6_c30_b16_armfix_circ_rowattn_cal_20261208`，PPU1，`2026-12-08 09:46:49` 启动；参数 = 消融 1 全部参数 + `--bce-norm-constant 128 --fast-row-count-weight 0.15 --fast-row-speed-mps 2.0 --fast-row-norm 4.0`；`--steps 31650`、`--eval-every 1000`、`--full-eval-every 5000`（与消融 1 保持同口径，不用 epoch 制大验证/早停，避免混淆对照）。
- **全量验证节点**（同 val、同口径）：

  | step | AP | F1 | `cell_bce` |
  |---|---|---|---|
  | 5k | 0.6320 | 0.5915 | 0.01737 |
  | 10k | **0.6489** | 0.6008 | 0.01700 |
  | 15k | 0.6484 | **0.6024** | **0.01694** |
  | 20k | 0.6416 | 0.5970 | 0.01758 |
  | 25k | 0.6388 | 0.5947 | 0.01788 |

- **学习曲线分段**（小验证每 1k 一次；训练 `cell_bce` 为区间均值）：`1k–7k` 快速爬坡（验证 `cell_bce` `0.01870 → 0.01625`，AP `0.5896 → 0.6470`）；`7k–15k` 高位平台（验证 `cell_bce` `0.01614–0.01643`，AP `0.640–0.649`，训练 `cell_bce` 均值 `0.01376`）；`16k–19k` 验证 `cell_bce` 抬到 `0.01652–0.01687`、AP `0.6363–0.6479`、F1 `0.5862–0.5975`，而训练 `cell_bce` 继续降到 `0.01245`——训练/验证差开始拉大。
- **结论：已进入高位平台，不建议把预算延长到 31,650 步以上。** 依据：1 个 epoch = `311,157 / 16 ≈ 19,447` 步，`stride=1` + `clip_frames=6` 下每帧每 epoch 被监督 6 次，1.63 epoch ≈ 10 次；`armfix` 基线同样在 10k–15k 见顶后回落（AP `0.6432 → 0.6285`）。剩余 `19.8k → 31.65k` 正好是 cosine 从 `~1.1e-4` 退火到 `1e-5` 的收尾段。
- **剩余时间修正**：按实测 `1.35 step/s`，`19.8k → 31.65k` 约 **2.4 小时**（不是 1.5 小时）。

### 12.2 诊断 B 全量 `val`（27,288 帧）对比

报告 `runs/rd_speed_analysis_20261207/speed_calibration_val_run2_10k_15k.json`（协议 `rd_speed_calibration_v1`、`cohort_seed=20261116`、`primary_threshold=0.25`、`fast_mps=2.0`）；基线取 `speed_calibration_val_full.json`。以下数字均已逐条复核。

**四速度桶校准与 `≥2 m/s` 质量分解**：

| 权重 | 全局 `exp/gt` | `0–0.2` | `0.2–1` | `1–2` | `≥2` `exp/gt`（期望格数） | `≥2` 活跃行质量（占 GT） | `on_gt` | `bg`（占期望） | `p<0.05` 的 GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `armfix 7k` | 0.923 | 1.014 | 0.925 | 0.842 | 0.697 (6.85) | 4.09 (41.6%) | 1.34 | 2.76 (40.3%) | 50.9% |
| `armfix 10k` | 0.939 | 1.007 | 0.941 | 0.890 | 0.746 (7.34) | 4.63 (47.1%) | 1.59 | 2.71 (36.9%) | 44.9% |
| `armfix 31,650` | 0.992 | 1.021 | 0.997 | 0.969 | 0.894 (8.80) | 5.63 (57.3%) | 1.87 | 3.16 (36.0%) | 46.5% |
| `joint_soft` | 0.923 | 1.005 | 0.947 | 0.839 | 0.602 (5.93) | 4.12 (41.9%) | 1.60 | 1.80 (30.4%) | 56.4% |
| **`run2_10k`** | 1.083 | 1.063 | 1.092 | 1.176 | **0.900 (8.85)** | **5.82 (59.1%)** | **2.02** | 3.03 (34.3%) | **38.3%** |
| **`run2_15k`** | **1.020** | **1.021** | **1.024** | 1.087 | 0.834 (8.21) | 5.18 (52.7%) | 1.82 | 3.03 (36.9%) | 42.3% |

> **口径提醒**：表中"活跃行质量占比"的分母是 GT 格数（如 `5.82 / 9.84 = 59.1%`），而"`bg` 占比"的分母是该桶**期望质量**（如 `3.03 / 8.85 = 34.3%`）。两者分母不同，**不可相加**；`bg` 的绝对值 `3.03` 低于 `armfix 31,650` 的 `3.16`。

**三类行状态（主阈值 `0.25`）**：

| 行状态（占 `≥2` GT） | 权重 | `p_gt` 中位 | `rec@0.25` | `tol1` | `r1_v5` | `r1_vfast` | `row_exp/gt` | `row_p0.25/gt` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `narrowband` (12.0%) | `armfix 10k` | 0.0322 | 12.6% | 19.3% | 26.9% | 24.9% | 0.662 | 0.491 |
| | **`run2_10k`** | **0.0439** | **16.5%** | **25.5%** | **36.0%** | **33.4%** | **0.848** | **0.761** |
| | `run2_15k` | 0.0403 | 15.7% | 24.0% | 33.6% | 31.3% | 0.806 | 0.704 |
| `broadband_unipolar` (17.7%) | `armfix 10k` | 0.1907 | 43.1% | 57.2% | 64.0% | 70.4% | 0.602 | 0.838 |
| | **`run2_10k`** | **0.2544** | **50.4%** | **64.6%** | **70.8%** | **75.9%** | **0.761** | **1.122** |
| | `run2_15k` | 0.1621 | 40.4% | 56.3% | 63.9% | 71.0% | 0.607 | 0.845 |
| `broadband_bipolar` (**70.3%**) | `armfix 10k` | 0.0564 | 20.0% | 26.1% | 31.0% | 47.9% | 0.266 | 0.311 |
| | `armfix 31,650` | 0.0552 | 25.1% | 33.5% | 38.2% | 53.7% | 0.333 | 0.451 |
| | **`run2_10k`** | **0.0830** | **26.8%** | **34.6%** | **41.7%** | **59.4%** | **0.354** | **0.466** |
| | `run2_15k` | 0.0679 | 23.9% | 32.2% | 38.3% | 54.0% | 0.319 | 0.403 |

**多阈值 / 同格数对照**（全局格数与 `≥2 m/s` 精确/容差 F1）：

| 解码 | 权重 | 全局格数 | 全局 Exact / Tol1 F1 | `≥2` 格数 | `≥2` Exact P / R / F1 | `≥2` Tol1 P / R / F1 |
|---|---|---:|---|---:|---|---|
| `thresh_0.30` | `armfix 10k` | 154.3 | 0.598 / 0.798 | 4.36 | 45.2% / 20.0% / 0.277 | 70.7% / 27.2% / 0.393 |
| | **`run2_10k`** | 181.6 | 0.597 / 0.803 | 6.48 | 39.7% / **26.2%** / **0.315** | 64.9% / **34.9%** / **0.454** |
| | `run2_15k` | 168.1 | **0.601** / **0.804** | 5.51 | 40.3% / 22.6% / 0.290 | 65.4% / 31.6% / 0.426 |
| `thresh_0.25` | `armfix 10k` | 175.7 | 0.595 / 0.801 | 5.52 | 41.3% / 23.2% / 0.297 | 66.7% / 30.8% / 0.421 |
| | `armfix 31,650` | 186.4 | 0.582 / 0.792 | 8.89 | 30.4% / 27.4% / 0.288 | 52.8% / 37.0% / 0.435 |
| | **`run2_10k`** | 206.2 | 0.587 / 0.800 | 8.07 | **36.2%** / **29.7%** / **0.327** | 61.0% / **38.8%** / **0.474** |
| | `run2_15k` | 191.5 | 0.595 / **0.804** | 6.96 | 36.5% / 25.8% / 0.303 | 60.9% / 35.4% / 0.448 |
| `thresh_0.15` | `armfix 10k` | 238.7 | 0.566 / 0.791 | 10.24 | 31.6% / 32.9% / 0.322 | 55.5% / 41.7% / 0.477 |
| | **`run2_10k`** | 277.1 | 0.546 / 0.779 | 14.02 | 28.0% / **39.9%** / **0.329** | 50.3% / **50.3%** / **0.503** |
| `adaptive_topk` | `armfix 10k` | 135.8 | 0.592 / 0.789 | 3.22 | 49.6% / 16.3% / 0.245 | 74.8% / 23.4% / 0.357 |
| | **`run2_10k`** | 156.6 | 0.599 / 0.799 | 4.57 | 45.2% / **21.0%** / **0.287** | 70.5% / **29.6%** / **0.417** |
| | `run2_15k` | 147.5 | **0.600** / **0.800** | 3.95 | 45.0% / 18.1% / 0.258 | 70.4% / 26.6% / 0.386 |

### 12.3 结论与后续杠杆

1. **不是牺牲精度换召回**：同预算对照下全局与高速 F1 同时抬升。`run2_10k @0.30`（181.6 格）对比 `armfix 10k @0.25`（175.7 格）：全局 Exact/Tol1 F1 更高，`≥2` 精确 F1 `0.297 → 0.315`、Tol1 F1 `0.421 → 0.454`；`run2_10k @0.25`（`≥2` 仅 8.07 格）对比 `armfix 31,650 @0.25`（8.89 格）：用更少预测格同时做到精度 `+5.8 pp`、召回 `+2.3 pp`，`≥2` 精确 F1 `0.288 → 0.327`。
2. **`10k` 与 `15k` 分化**：`10k` 高速排序与各阈值高速 F1 全场最高（全局 `exp/gt` 偏高 `1.083×`）；`15k` 全局校准最紧（`1.020×`）且全局 F1 最高。再次印证 [真实雷达分布的评测标准](EVALUATION_STANDARD.md)：**全局 F1 冠军与高速综合最优未必是同一节点**。
3. **残余瓶颈**：双极宽带行 `row_exp/gt` 从 `0.266 → 0.354` 是实打实突破，但距 `1.0` 仍有约 65% 空间；这部分大概率受上游输入可预测性限制——§8（`RD_init` 131.8 ms 中心差分把往返速度平均到 0）与 §9.7（未建模的跳绳/残留手臂误差）。
4. **后续杠杆**：优先做 §8 的 `RD_init` 速度窗口改造（65.9 ms 单侧差分保留 `v_fwd`/`v_back`），并把 `run2_10k` / `run2_15k` 接到下游 Stage 2 `rd_angle` 测端到端收益；不建议继续加训练步数。

### 12.4 复现口径与快照

- 诊断 B 报告记录了 `checkpoint_sha256`；`run2_10k` 用 `best_full_ap.pt`（step 10000）、`run2_15k` 用 `best_full_f1.pt`（step 15000）。
- 快照 `snapshots/step10000_best_full_ap.pt`、`step15000_best_full_f1.pt`、`step15000_best_full_loss.pt` 与当前 `best_full_*` 逐字节一致（20k 节点写入前核对）；后续若 `best_full_*` 被新节点覆盖，重跑诊断必须改用快照。
- 消融 1（纯结构）`runs/rd_detector_f6_c30_b16_armfix_circ_rowattn_20261208` 在 `step ≈ 2,500` 被中止，**未到 5k 全量验证节点**，因此"纯结构 vs 结构 + Loss 校准"的同 step 对照目前缺失；§12.2 的基线对照是 `armfix`（无结构、无 Loss 校准），结构与损失两个变量是混合的。

## 13. SMPL 速度窗口审计与 10 通道 `vsplit35 + wrap` 输入升级（2026-12-08）

为进一步突破 §12.3 指出的上游输入瓶颈（131.8 ms 中心差分在往返折返瞬间把速度平均为 0，以及超 `±3.87 m/s` 径向速度被丢弃而非折返），在改代码前先对 `val` 集做物理先验审计，再以 opt-in 方式实现 10 通道缓存与自动通道适配。

### 13.1 `val` 集 SMPL 速度窗口与多普勒混叠审计

脚本在 `val` 21 条序列抽样 **8,400 帧**（每序列均匀 400 帧，报告 `runs/rd_speed_analysis_20261207/init_velocity_window_val_audit.json`）对比 12 种速度差分与折返模式：

1. **短时间隔噪声陷阱**：`val` 相邻帧间隔 $\Delta t$ 分位数为 `p1 = 13.0 ms, p5 = 15.9 ms, p10 = 18.5 ms, p25 = 59.2 ms, p50 = 65.8 ms, p90 = 113.8 ms`，有 **17.5%** 的相邻帧 $\Delta t < 30\text{ ms}$。若直接用相邻单侧差分（`v_back_raw` / `v_fwd_raw`），SMPL 逐帧拟合抖动除以 13–19 ms 会被放大 4–5 倍：平静帧假高速格从 `0.087 → 2.00 / 2.31`（暴涨 **23–27×**），`≥2 m/s` Tol1 精度从 `59.5%` 暴跌至 `24.6% / 23.5%`。
2. **自适应最小跨度 `min_dt = 35 ms` 消除抖动**：单侧差分沿同身份连续帧最多回溯/前瞻 4 步，直到累计跨度 $\ge 35\text{ ms}$（且 $\le 250\text{ ms}$）再做位置差。此举把平静帧假高速压回 `0.073 / 0.050`，与中心差分持平。
3. **三路并集 + Nyquist 混叠折返（`|vr| ≤ 8.0 m/s`）**：单侧 `v_back_min35` 或 `v_fwd_min35` 单独都不优于 `central`；将 `central` + `v_back_min35` + `v_fwd_min35` 合并并开启 `% 128` 多普勒折返后，物理命中率全面最高且精度干净：

| 模式（`val` 8,400 帧） | 全速 Exact / Tol1 | `1–2 m/s` Exact / Tol1 | `≥2 m/s` Exact / Tol1 | `≥2` `r1v5` / `r1vf` | `≥2` 预测格数 | `≥2` Tol1 精度 / F1 | 平静帧假高速 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `central`（原 8 通道） | 18.69% / 36.15% | 6.18% / 12.35% | 3.80% / 8.02% | 10.52% / 17.26% | 0.96 | 59.5% / 0.1414 | 0.09 |
| `v_back_raw` | 19.22% / 36.59% | 7.22% / 13.84% | 5.21% / 10.45% | 12.74% / 20.10% | 3.67 | 24.6% / 0.1466 | 2.00 |
| `v_back_min35` | 18.16% / 35.44% | 6.12% / 12.22% | 3.24% / 7.17% | 9.58% / 16.55% | 0.92 | 55.2% / 0.1270 | 0.07 |
| `v_fwd_min35` | 17.37% / 34.26% | 4.95% / 10.18% | 3.29% / 6.90% | 9.00% / 15.18% | 0.75 | 63.2% / 0.1244 | 0.05 |
| `union_all_min35`（不折返） | 24.73% / 41.87% | 10.08% / 17.70% | 6.06% / 11.37% | 14.08% / 21.67% | 1.82 | 52.8% / 0.1871 | 0.18 |
| **`union_min35_wrap8`（采用）** | **24.75% / 41.89%** | **10.08% / 17.70%** | **6.22% / 11.65%** | **14.47% / 21.68%** | **1.91** | **51.6% / 0.1900** | **0.18** |

4. **真实混叠验证**：在 8,400 帧中共有 **7,596** 条可见 SMPL 射线落入 `3.87 < |vr| ≤ 8.0 m/s`（`> 8.0 m/s` 为 **0** 条），按 `% 128` 折返到 395 个对侧高速格后，其中 **115 格（29.1%）**在 Tol1 内命中真实 GT、**134 格（33.9%）**在 `r1v5` 内命中真实 GT。

### 13.2 10 通道 opt-in 实现

所有改动严格向后兼容旧 8 通道缓存与历史权重：

- **[radar_diffusion/rd_init.py](radar_diffusion/rd_init.py)**：
  - 新增 `RD_EXTRA_VELOCITY_FEATURE_NAMES = ('direct_log_area_vback_cm2', 'direct_log_area_vfwd_cm2')`、`RD_FEATURE_NAMES_VSPLIT`（10 通道）及 `SUPPORTED_RD_FEATURE_SETS`；
  - 新增 `find_temporal_neighbor(...)`（沿同身份连续帧最多走 `max_steps=4` 步至累计 `total_dt >= min_dt` 且 `<= max_gap`）和 `_doppler_bins_and_mask(...)`（可选 `|vr| <= doppler_wrap_max_mps` 的 `% 128` 周期折返）；
  - `compute_frame_rd_init(...)` 新增 opt-in 参数 `vertex_velocity_back`、`vertex_velocity_fwd`、`split_velocity_channels`、`doppler_wrap_max_mps`，复同一次射线求交结果分别投影至通道 8 与通道 9，原通道 0–7 与 `anchors` 语义不变；
  - `scatter_rd_init` 与 `PairedRDClips` 动态适配 8 / 10 通道。
- **[tools/prepare_rd_cache.py](tools/prepare_rd_cache.py)**：
  - 新增 `--split-velocity-channels`、`--velocity-min-dt-ms`（需配合前者开启）、`--doppler-wrap-max-mps`；
  - `_process_chunk` 将 SMPL 顶点解码边界扩充至 `neighbor_pad = 4`，保证不同 `--workers` / `--chunk-frames` 下逐字节一致；未开启新开关时 `raycast` 字典与 `preparation_signature` 保持逐字节不变。
- **[radar_diffusion/train_rd_detector.py](radar_diffusion/train_rd_detector.py)**：
  - 新训练读取 `rd_cache/index.json` 自动设置 `config.in_rd_channels = len(rd_feature_names)`；`--resume` 严格校验断点 `in_rd_channels` 与缓存通道数一致。
- **[tests/test_rd_vsplit_cache.py](tests/test_rd_vsplit_cache.py)**：覆盖 `find_temporal_neighbor`、往返折返双通道点亮、Nyquist 折返与超限丢弃、多进程 chunk 不变性、自动 10 通道训练与跨通道断点拦截。

### 13.3 消融 3（`vsplit35 + wrap` 10 通道输入）实验配置

- **新缓存路径**（独立新建，不修改原 `rd_first_hit_compact_holdout_20261129`）：
  `data_cache/rd_first_hit_compact_holdout_20261129_vsplit35_wrap`（`--split train val test --supersample 4 --ground-bounce --ground-supersample 1 --raster-backend native --split-velocity-channels --velocity-min-dt-ms 35.0 --doppler-wrap-max-mps 8.0`）。
- **新训练目录**：
  `runs/rd_detector_f6_c30_b16_armfix_circ_rowattn_cal_vsplit35_20261208`（`cuda:1`，与消融 2 完全相同的模型架构、循环多普勒、行内注意力、Loss 校准、31,650 步 cosine 调度及每 5k 全量验证节点，仅将 `--rd-cache` 换为 10 通道缓存，`in_rd_channels=10`）。


## 13. 消融 3（10 通道速度窗口）与测试集评估（2026-12-09）

### 13.1 配置与训练结果

- 新 RD 缓存 `data_cache/rd_first_hit_compact_holdout_20261129_vsplit35_wrap`：**10 通道**（原 8 + `direct_log_area_vback_cm2` / `direct_log_area_vfwd_cm2`），单侧差分加 `min_dt = 35 ms` 自适应短窗与 `% 128` 多普勒折返；网格速度步长仍为自有数据 `0.06053 m/s`。
- 训练 `runs/rd_detector_f6_c30_b16_armfix_circ_rowattn_cal_vsplit35_20261208`：除 `--rd-cache` 外与消融 2 完全一致（循环多普勒 + 行内 1D 注意力 + `--bce-norm-constant 128 --fast-row-count-weight 0.15`），`in_rd_channels = 10`。

| step | 消融 3 AP / F1 | 消融 2 AP / F1 | ΔAP | ΔF1 |
|---|---|---|---|---|
| 5k | 0.6326 / 0.5908 | 0.6320 / 0.5915 | +0.0006 | −0.0007 |
| 10k | 0.6491 / 0.6012 | 0.6489 / 0.6008 | +0.0002 | +0.0004 |
| 15k | **0.6508 / 0.6040** | 0.6484 / 0.6024 | +0.0024 | +0.0016 |
| 20k | 0.6428 / 0.5989 | 0.6416 / 0.5970 | +0.0012 | +0.0019 |
| 25k | 0.6410 / 0.5966 | 0.6388 / 0.5947 | +0.0022 | +0.0019 |
| 30k | 0.6376 / 0.5951 | 0.6341 / 0.5918 | +0.0035 | +0.0033 |
| 31,650 | 0.6373 / 0.5951 | 0.6337 / 0.5916 | +0.0036 | +0.0035 |

- 除 5k 的 F1 外每个节点都更好，且越到后期优势越大（对"15k 后单调退化"的耐受更好）。
- 三个 `best_full_*` 都是 **step 15,000** 的同一权重；**10k 节点（AP 0.6491）未留快照**，已被 15k 覆盖。

### 13.2 消融 3 的诊断 B（`run3_15k`，全量 val / test）

| 指标 | val | test |
|---|---:|---:|
| 全局 `exp/gt` | 1.043 | 1.024 |
| `≥2` `exp/gt`（期望格数） | 0.841（8.27） | 0.935（5.98） |
| `≥2` 活跃行质量（占 GT） | 5.23（53.2%） | 3.08（48.1%） |
| `p<0.05` 的高速 GT | 41.2% | 50.8% |
| 双极宽带行 exact / `row_exp/gt` | 25.1% / 0.331 | 17.7% / 0.242 |
| 单极宽带行 exact | 42.8% | 35.4% |
| `≥2` 精确 F1 @0.25 | 0.311 | 0.240 |
| `≥2` Tol1 F1 @0.25 | 0.462 | 0.363 |
| 全局 exact F1 @0.25 | 0.5940 | 0.5646 |

### 13.3 三方 test AP/F1（`evaluate_rd_detector --split test --max-clips 0`，阈值 0.35 取自 checkpoint，未在 test 上扫）

| | `run2_10k` | `run2_15k` | `run3_15k` |
|---|---:|---:|---:|
| AP | 0.6080 | **0.6108** | 0.6097 |
| 精确 P / R / F1 | 0.5523 / **0.5929** / **0.5719** | **0.5815** / 0.5617 / 0.5714 | 0.5688 / 0.5728 / 0.5708 |
| Tol1 P / R / F1 | 0.8082 / **0.7384** / **0.7717** | **0.8277** / 0.7168 / 0.7683 | 0.8180 / 0.7270 / 0.7699 |
| `pred` / `gt` 格数 | 136.2 / 126.6 | 124.9 / 126.6 | 129.6 / 126.6 |

**结论**：三者在 test 上无法区分（AP 差 ≤0.003、精确 F1 差 ≤0.001、Tol1 F1 差 ≤0.003）。**消融 3 的 val 优势没有传到 test**——val 上 AP 比 `run2_15k` 高 0.0024，test 上反而低 0.0011。同一权重（`run2_10k`）的 val → test：AP `0.6489 → 0.6080`（**−0.041**）、精确 F1 `0.6008 → 0.5719`（−0.029）、精确召回 `0.6349 → 0.5929`（−0.042）。两者都用阈值 0.35（val 的 sweep 也选到 0.35），所以这个差是真实泛化差，不是阈值选择乐观。

### 13.4 测试集为什么更难

1. **不是数据更"多"或更"快"**：GT 统计上 test 反而更稀疏、高速占比更低。
   - val：每帧 GT 格数 mean `144.5`（p10 `103.7` / p90 `219.4`），高速占比 mean `5.68%`（p10 `1.75%` / p90 `10.66%`），5 条序列高速占比 >10%、4 条每帧 GT >180。
   - test：每帧 GT 格数 mean `132.8`（p10 `84.9` / p90 `191.8`），高速占比 mean `4.59%`（p10 `0.98%` / p90 `10.90%`），5 条高速占比 >10%、5 条每帧 GT >180。
2. **划分构成差异很大**：`train` 211 条（42 条 `1radar/`、10 个受试者）；`val` 21 条（**0 条 `1radar/`、只有 1 个受试者 `lzh`**、含 6 条 `mixed-*` 复合动作）；`test` 35 条（**13 条 `1radar/`、2 个受试者 `ljz` 17 / `sjy` 18**、无 `mixed`、含 6 条摔倒）。
3. **但 `1radar/` 不是主因**：`1radar` 组（13 条）逐序列 `frame_exact_f1_topk` 均值 `0.5733`，反而略高于非 `1radar` 组（22 条）的 `0.5577`；受试者之间也接近（`ljz` `0.5675` / `sjy` `0.5596`）。
4. **真正恶化的是计数校准**：
   - `|expected_count_bias|`：val mean `14.3` / max `39.1` / 2 条 >30；test mean `15.3` / max `64.9` / **6 条 >30**。
   - `corr(逐序列 F1, |bias|)`：val `−0.136` → test **`−0.434`**，即 test 上"数不准"与"预测差"强相关。
   - 逐序列 F1 分布整体下移且下尾更长：val mean `0.5864` / min `0.4940` / p25 `0.5614` / median `0.5995`；test mean `0.5635` / min `0.4570` / p25 `0.5360` / median `0.5647`。
5. **最难的是持续/周期性运动动作**，且伴随大幅计数偏差（正负都有）：
   - `sjy sweeping` `0.4570`（bias `+40.4`）
   - `ljz jumping-rope`（`1radar`）`0.4574`（每帧 GT `246.3`、高速占比 `21.9%`、bias `−50.1`）——最极端：又密又快，模型严重欠预测
   - `sjy jogging` `0.4754`（bias `+56.2`）
   - `sjy goose-step` `0.4929`（bias `+14.3`）
   - `sjy squart` `0.4985`（bias `+29.2`）
   - `ljz drink`（`1radar`）`0.5199`（bias `+38.2`）、`sjy walking` `0.5219`、`sjy waving` `0.5297`、`sjy frontfall` `0.5314`、`ljz sit` `0.5405`、`ljz squat` `0.5418`（bias `+64.9`）
   - 最好的是静态/简单姿态：`ljz situp`（`1radar`）`0.6887`、`sjy situp` `0.6797`、`sjy lie` `0.6390`、`sjy front-leg-stretch` `0.6220`、`ljz waving`（`1radar`）`0.6161`
   - 注意 `jogging` 在 val（`0.4940`）和 test（`0.4754`）都是最差一档，说明它是**动作本身**难，不只是 test 特有的偏移。

### 13.5 复现口径

- 诊断 B：`runs/rd_speed_analysis_20261207/speed_calibration_{val,test}_run3_15k.json`（`run3_15k = .../best_full_f1.pt`，step 15,000）。
- test AP/F1：`runs/rd_speed_analysis_20261207/eval_rd_detector_test_{run2_10k,run2_15k,run3_15k}.json`（每个权重配它训练时用的 RD 缓存：消融 2 用 8 通道、消融 3 用 10 通道）。
- val 逐序列对照：`runs/rd_speed_analysis_20261207/eval_rd_detector_val_run2_10k.json`。
- 训练自带全量验证：`runs/rd_detector_..._20261208/validation_full.jsonl`（只跑 val，且阈值在 val 上 sweep）。

### 13.6 选模可靠性：val 上的差异同样在噪声量级（2026-12-09）

同一口径（全量 val、训练自带的 AP/F1）取各变体自己的最优节点：

| 变体 | 最优 AP | 最优 F1 |
|---|---:|---:|
| `armfix` 基线 | 0.6432（10k） | 0.5978（10k） |
| 消融 2（结构 + 损失校准） | 0.6489（10k） | 0.6024（15k） |
| 消融 3（+ 10 通道速度窗口） | 0.6508（15k） | 0.6040（15k） |

- 消融 2 vs 基线：`+0.0057 AP / +0.0046 F1`
- 消融 3 vs 基线：`+0.0076 AP / +0.0062 F1`
- **消融 3 vs 消融 2：仅 `+0.0019 AP / +0.0016 F1`**

而 test 上三个消融候选的 AP 为 `0.6080 / 0.6108 / 0.6097`，跨度 `0.0028`——与 val 上消融 3 vs 消融 2 的 `0.0019` 同一量级，且符号相反（val `+0.0019` → test `−0.0011`）。

**结论**：当前 val（1 个受试者、21 条序列）分辨不了 `~0.002` 量级的差异，用它做精细排序接近抽签。这与 §13.4 的结论一致——问题不在"要不要 test 集"，而在于 val 本身太窄，既不代表 test，也不是可靠的选模集。

**两个明确的缺口（尚未验证）**：

1. **基线 → 消融 2 那一档（val `+0.0057 AP`）在 test 上是否成立，没有测**——test 只跑了三个消融候选，没有 `armfix` 基线。所以目前只能确定"消融 3 相对消融 2 的增益不成立"，**不能**说"结构 + 损失校准整体在 test 上无效"。
2. `0.002` 究竟是真差异还是噪声，可通过对同一批 val 序列做**配对比较**（21 条序列上两个候选的逐序列差值，看均值 ± 标准误）判定。本轮只有 `run2_10k` 的 val 逐序列指标，补齐 `run2_15k` / `run3_15k` 的 val 逐序列评测即可算（各约 3 分钟）；**本次未跑**。

**选模与评测方法的建议**（未实施）：

- 把 val 扩成多受试者（从 `train` 的 10 个受试者里挪 2–3 个，**不动 test**），让选模集与 test 的受试者分布更接近；代价是训练数据减少。若不愿动训练集，则只把 val 当"粗筛"（排除明显退化节点，如消融 2 的 31,650），不做精细排序。
- 选模只看 val、报告只报 test。
- **选模口径事先定死**（AP 还是固定阈值的高速 F1）。本轮两个口径在 val 上排序就不一致（AP 最优是消融 3 的 15k，固定阈值高速 F1 最优是消融 2 的 10k），事后挑口径等于在 val 上再过拟合一次。

### 13.7 `RD_init` / `RD_pred` / `RD_GT` 三联对照图（2026-12-09）

用消融 3 的最优权重画出每帧三联图：**`RD_init`（`direct_occupancy` 通道）| `RD_pred` 概率（阈值 0.35）| `RD_GT` 稠密掩码**，横轴多普勒（m/s）、纵轴斜距（m）。

- 模型：`runs/rd_detector_f6_c30_b16_armfix_circ_rowattn_cal_vsplit35_20261208/best_full_f1.pt`（step 15,000），阈值用**它自己的 `selected_threshold = 0.35`**。
- 缓存：10 通道 `data_cache/rd_first_hit_compact_holdout_20261129_vsplit35_wrap`。
- 抽样：全量 val 21 条序列、73 个 clip、438 帧；行状态分布 `none 310 / narrowband 81 / broadband_bipolar 42 / broadband_unipolar 5`（按帧计；按高速 GT 格数加权才是诊断 B 的 70.3% 双极占比）。
- 选帧规则：每个行状态取高速 GT 最多的一帧，且强制来自不同序列。

| 序列 | 帧 | 行状态 | 高速 GT | GT 格 | 预测格 |
|---|---|---|---|---|---|
| `normal_lzh_people1_fast_move_gym_001` | 1031 | 双极宽带 | 201 | 498 | 312 |
| `normal_lzh_people1_fast_move_waving_001` | 452 | 双极宽带 | 195 | 523 | 302 |
| `normal_lzh_people1_fast_move_mixed_walking_bend_situp_004` | 1299 | 双极宽带 | 144 | 433 | 189 |
| `normal_lzh_people1_fast_move_jumpjack_001` | 986 | 窄带 | 27 | 277 | 235 |
| `fall_lzh_people1_fast_move_backfall_001` | 13 | 无高速 | 0 | 26 | 48 |
| `fall_lzh_people1_fast_move_frontfall_001` | 85 | 无高速 | 0 | 90 | 78 |

**图上直接可见的三点**：

1. **双极宽带行是最难的一类**。GT 在固定斜距上出现横贯 `±3.87 m/s` 的整条亮带（如 gym f1031 的 `~1.1 m`、mixed f1299 的 `~2.1 m`），而 `RD_pred` 只在 `v ≈ 0` 附近给出一团概率、向两侧高速端迅速衰减——这正是 §11.2 / §13 里 `row_exp/gt` 偏低的那类行。
2. **`RD_init` 已经含有那条横带**（同一斜距上 `direct_occupancy` 横跨 `-3.5 ~ +3.5 m/s`），说明先验看到了、检测器没有把它转成预测概率——**瓶颈在检测器而不是输入先验**。
3. **两个固定伪影**：`RD_pred` 在 `v ≈ 0` 有一条细竖线（`dc_notch` 特征的表现）；地面反射行（`~0.6–1.1 m` 的水平线）在 `RD_init` 与 `RD_GT` 中都出现。

**复现口径**（脚本与图片都在 `runs/`，被 `.gitignore` 忽略，未纳入版本库；若需长期保留应移到 `tools/`）：

```bash
PYTHONPATH=. python3 runs/plot_rd_init_pred_gt.py   --cache data_cache/single_person_smpl_holdout_20261129_armfix_20261205/training   --rd-cache data_cache/rd_first_hit_compact_holdout_20261129_vsplit35_wrap   --detector runs/rd_detector_f6_c30_b16_armfix_circ_rowattn_cal_vsplit35_20261208/best_full_f1.pt   --output runs/rd_init_pred_gt_preview_20261209 --sequences 21 --device cpu
```

产物 `runs/rd_init_pred_gt_preview_20261209/rd_init_pred_gt.png` 与 `frames.json`（记录所选帧的序列/帧号/行状态/计数）。
