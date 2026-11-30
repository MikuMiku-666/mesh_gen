# RD 检出后阶段二映射与深度学习测角方案讨论

整理日期：2026-11-30  
状态：**设计讨论与待选方案存档**（尚未修改模型代码，未启动阶段二新实验，未触碰留出 `test` 集）

相关前置文档：
- [Stage 1：初始 RD 倒推与条件 RD 二分类检出](RD_DETECTION_STAGE1.md)
- [基于 RD 检出的点云生成思路与测角实验](RD_DETECTION_ANGLE_EXPERIMENT_20261126.md)
- [实测 XYZV 回投 RD 格点验证](RD_XYZV_BACKPROJECTION_VALIDATION_20261123.md)
- [VQVAE2 多普勒头诊断与 doppler_weight 快筛](VQVAE2_DOPPLER_PROBE_FINDINGS_20261127.md)
- [XYZV 自主生成验证实验](XYZV_VALIDATION_EXPERIMENTS.md)
- [真实雷达分布的评测标准](EVALUATION_STANDARD.md)

---

## 1. 背景与核心问题

60 GHz 毫米波雷达的 16 通道复数回波受微尺度姿态、衣物材质、相干散斑与环境多径共同支配，几何光学/物理光学仿真极难复现真实通道间相位。此前固定真实 `GT_RD` 掩码的对照实验表明，RF-Genesis 模拟复数回波经 DBF 测角后的同格三维中位误差仍达 **16.9 cm**，10 cm 内命中率仅 **22.84%**（见 [测角实验](RD_DETECTION_ANGLE_EXPERIMENT_20261126.md)）。

自主生成阶段既没有实测原始 ADC 回波，也无法依赖模拟复数回波做传统 DBF。因此在两阶段解耦路线下，当阶段一（`SMPL + RD_init → RD_pred`）稳定解决“哪些 `(range, Doppler)` 格出点及出多少点”之后，阶段二的核心问题是：

1. **如何将 `RD_init` 与阶段一转换后的 `RD_pred` 映射回起始空间 / 三维 `XYZV` 空间？**
2. **在缺少原始通道回波的条件下，如何用深度学习完成最后一步“条件测角”，同时保留真实雷达点云的非均匀聚团分布、连续帧点数与精确径向速度？**

---

## 2. 已核实的实验与数据事实（方案设计的硬约束）

### 2.1 当前训练进度与 Stage 1 检出准确度（截至 2026-11-30 13:02）

当前服务器双卡并行运行两项新划分（`single_person_smpl_holdout_20261129`，`211 / 21 / 35` 条序列）实验：
- **物理卡 0**：`stage2_xyzv_smpl_pooled_b32_holdout_20261129_ae`（1024 维连续向量 XYZV Stage A AE，已推进至约 `253k / 650.4k` 步，稳态约 `7.7 step/s`，预计次日凌晨完成 AE 后自动衔接 RF-Genesis Pooled Flow 与 Joint 微调对照基线）。
- **物理卡 1**：`rd_detector_f6_c30_b16_20261129`（Stage 1 条件 RD 检出器，12:29 从卡 0 无损续训切至 `cuda:1`，`step=13050` 跨卡重跑逐位一致；截至 13:02 已推进至 `16,100 / 60,000` 步，稳态约 `1.85 step/s`，预计当日晚间跑完）。

在未见受试人验证集 **`val`（标识 `lzh`，21 条序列）的固定在线抽样子集（128 clips = 768 帧，正例率 0.85%）** 上，`RadarRDDetector` 对比裸 `RD_init` 直达基线表现如下：

| 评测维度 / 指标 | 裸 `RD_init` 直达基线 | `best_ap` (10k 步) | 16k 步快照 | 说明 |
|---|---:|---:|---:|---|
| 全图排序 `AP` | — | **0.6508** | 0.6446 | 16,384 格中约 138.9 个正例格 |
| 精确格命中 `F1`（扫最优阈值 `0.30/0.35`） | 0.251 (P 0.369 / R 0.191) | **0.600** (P 0.568 / R 0.635) | 0.594 (P 0.585 / R 0.604) | 距离与速度 0 格误差（6 cm × 6 cm/s） |
| 精确格命中 `F1`（自适应期望 Top-K） | — | **0.595** (P 0.600 / R 0.589) | 0.592 (P 0.581 / R 0.603) | 按 $\sum \hat{p}$ 自动截断，无需调阈值 |
| ±1 格容差 `tol1 F1`（最优阈值） | 0.484 (P 0.696 / R 0.372) | **0.802** (P 0.832 / R 0.774) | 0.795 (P 0.839 / R 0.756) | 允许 ±6 cm 斜距、±0.06 m/s 速度 |
| ±1 格容差 `tol1 Precision`（Top-K） | 0.696 | **0.852** | 0.834 | **挑出的格中 84%–85% 落在真实 GT ±1 格内** |
| 每帧预测格数 vs GT (`138.9`) | 71.9 | **136.3** (bias `-2.6`) | **144.3** (bias `+5.4`) | 跨动作（深蹲 66 到开合跳 290）动态自适应 |
| 逐帧点数 `expected_count_mae` | — | **39.3** | 41.9 | 显著低于四档量化 Stage 2 的 `~60.1` |
| 距离边缘分布 `range_mass_tv` | — | 0.291 | 0.290 | 128 个 6 cm 距离桶归一化 TV |
| 多普勒边缘分布 `doppler_mass_tv` | — | 0.258 | 0.262 | 128 个 6 cm/s 速度桶归一化 TV |
| 速度符号三分类 `doppler_sign_tv` | — | **0.133** | 0.138 | 优于旧划分 Stage 2 终态（`0.158`）与 AE（`0.160`） |

- **分动作特征**：21 条验证序列中 18 条 `tol1 F1` 在 `0.79–0.88` 之间（如 `sidefall 0.878`、`situp 0.878`、`squart 0.873`、`waving 0.831`、`walking 0.824`）；当前短板集中在高频全身位移/摆动动作，特别是 `jogging_001`（exact `0.436` / tol1 `0.654`、`doppler_mass_tv = 0.408`），其次为 `gym_001` 与 `boxing_001`。
- **严格的评测口径提醒（非测试集结论）**：
  1. 上表来自 **`val`（`lzh`）的 128-clip 在线子集（768 / 27,641 帧，占 `val` 2.8%）**，尚未跑全量 `val`（`--max-clips 0`），**更未触碰留出 `test` 集（`ljz, sjy`，35 条序列）**；
  2. `val` 仅含单个标识 `lzh`（含 `2.404 m` 15 条、`2.275 m` 6 条），跨个体泛化必须在 60k 步训完后，锁定全量 `val` 选出的 checkpoint 与阈值，在 `test`（35 条，缓存已就绪）上一次性核验。

### 2.2 覆盖率与同格 3D 表面锚点审计（`rd_detector_f6_c30_b16_20261129_coverage_audit.json`）

1. **65%–80% 的真实检出格无同格直达锚点**：
   - 在全量 `val`（27,641 帧，398.5 万实测点）上，裸 `RD_init` 直达仅覆盖 **18.6%** 的 `GT_RD` 格（加地面一次反射为 **19.3%**；膨胀 ±1 格 35.7%、±2 格 47.5%、±3 格 55.5%、±5 格 66.5%）。
   - 这说明真实雷达因窗函数旁瓣、帧内微多普勒展宽与多径点亮的大量格点，在 `RD_init` 中并没有同格直达射线命中（无同格 `init_anchors`）。**任何只靠“查同格预存锚点”的映射都会丢失大部分检出点**。
2. **同格均值锚点本身存在 ~20 cm 切向误差**：
   - 即使在精确命中的 ~19% 格上，`init_anchors`（同格可见表面面积加权均值 `rel_xyz_m`）相对实测 GT 在 `val` 上的三维中位误差为 **20.4 cm**（P95 为 `68.8 cm`，≤10 cm 仅 **18.0%**，格内平均离散度 `xyz_rms_spread_m = 6.6 cm`；`train` 中位 `17.8 cm`、≤10 cm `23.4%`）。
   - 误差来源一是**同格多部位混叠被单均值平均到了身体间的空隙**，二是真实 60 GHz 镜面反射偏置与天线阵列波束特性。因此 `init_anchors` 只能作为**几何提示条件**，不能直接当作最终 3D 坐标。

### 2.3 硬件测角几何与“1 格 ⇔ 1 点”严格约束

1. **全量实测无同格多点**：`train`（4,090.8 万点）与 `val`（398.5 万点）的 `multi_point_cell_fraction` 均为 **0.0**。硬件 `PointCloudProcessor.estimate_points` 对每个检出 `(r_bin, v_bin)` 格最多输出 1 个三维方向。
2. **正弦方向余弦参数化**（见 [fmcw.py](radar_diffusion/fmcw.py) 与 [sampling_grid.py](radar_diffusion/sampling_grid.py)）：
   - 雷达 1 顶装朝下（`boresight = -Z`），设当序列已核验原点为 $\mathbf{o} = (o_x, o_y, o_z)$。
   - 给定格号 $(r_{\text{bin}}, v_{\text{bin}})$，斜距 $r_k = r_{\text{bin}} \cdot \Delta r$ 与径向速度 $v_{r,k} = (v_{\text{bin}} - 64)\cdot \Delta v$ 已完全确定（回投残差 $< 1.5\times 10^{-5}$ 格）。
   - 实测 CSV 点的未知量仅剩圆盘内的**二维正弦方向余弦** $\mathbf{s}_k = (u_k, v_k) = (\sin b_k, \sin e_k)$（硬件搜索格 $b_k, e_k \in \{-80^\circ, \dots, +80^\circ\}$，满足 $u_k^2 + v_k^2 < 1$）：
     $$X_k = o_x - r_k u_k, \qquad Y_k = o_y - r_k v_k, \qquad Z_k = o_z - r_k\sqrt{1 - u_k^2 - v_k^2}$$
3. **天线孔径不对称性**：水平方位阵元跨度约 `3.74λ`（瑞利波束宽 ~15°），俯仰阵元仅 3 行、跨度约 `1.12λ`（瑞利波束宽 ~51°），因此世界 $Y$（对应俯仰 $e$）的天然散射展宽与多部位混叠显著大于世界 $X$（对应方位 $b$）。

### 2.4 现有 Stage A 1024 维 AE 与 Stage 2 基线的结构瓶颈

对照旧划分（`20261116`）已跑完的 `stage2_xyzv_smpl_xattn_joint_b32_20261129`（60k 步：`F1@10cm = 0.7163`、`F1@5cm = 0.3900`、`Chamfer = 8.83 cm`、`voxel_mass_tv_10cm = 0.7300`、`count_abs_error = 60.13`、已覆盖高速点同向概率仅 **`0.2588`**）以及 [vqvae2.py](radar_diffusion/vqvae2.py) 结构：
- **AE 编码器不吃速度**：`RadarVQVAE2._encode` 仅输入三维 `XYZ`，1024 维潜向量不显式编码速度；解码端 `doppler_head` 从重建 trunk 重新预测 128-bin 速度，已证实存在结构性瓶颈（[多普勒探针报告](VQVAE2_DOPPLER_PROBE_FINDINGS_20261127.md) 中 `doppler_weight` 放大 5 倍仍无法压低验证 NLL）。
- **四档点数量化**：AE 解码器输出点数被限制在 `{32, 64, 128, 256}` 四档，把点数 MAE 卡在 `~60`。

---

## 3. 候选技术路线设计

围绕“起始空间”的两种定义，整理出**路线 A（对接现有 1024 维 Latent Flow 起始潜空间）**与**路线 B（在活跃 RD 格上做深度学习条件测角，直接恢复三维 XYZV）**。

```mermaid
flowchart LR
  SMPL["SMPL 全网格 + 30帧运动 + 可见性"] --> INIT["离线物理投射 RD_init + init_anchors"]
  SMPL --> DET["冻结 Stage 1: RadarRDDetector"]
  INIT --> DET
  DET --> PRED["RD_pred 概率图 / 隐特征 u0"]

  PRED --> RA["路线 A: 编码至 1024维 Stage A 起始潜空间"]
  INIT --> RA
  RA --> FLOWA["LatentFlow + Stage A AE Decoder"]
  FLOWA --> OUTA["四档预算 XYZV"]

  PRED --> RB["路线 B: 活跃 RD 格集合 + 条件测角网络 (Angle Flow)"]
  INIT --> RB
  SMPL --> RB
  RB --> OUTB["逐格反投精确 (r, vr) + 生成方向 (u, v) -> 连续点数 XYZV"]
```

---

### 3.1 路线 A：映射到 Stage 2 Latent Flow 的 $t=0$ 潜空间（同框架控制变量路线）

保持卡 0 正在训练的 1024 维 Stage A AE 与 [latent_flow.py](radar_diffusion/latent_flow.py) 训练协议不变，仅用冻结 `RadarRDDetector + RD_init` 替代 RF-Genesis 的 `rf_xyzv` 构造 $t=0$ 潜空间起点 `anchor` 与 `context`：

- **子方案 A1（RD 衍生 3D 先验点云 → PTv2 源编码器）**：
  - 按 `RD_pred` 期望点数 Top-K（或阈值上限 256 格）选格；
  - 对无同格 `init_anchors` 的展宽格，用 RD 邻域内 `RD_init` 锚点方向加权插值得到单位方向 $\hat{\mathbf{d}}$，再按该格精确斜距 $r_k$ 重投影到球面 $\mathbf{p}_k = \mathbf{o} + r_k \hat{\mathbf{d}}$；
  - 每个先验点拼接 8 维特征 `[rel_x, rel_y, rel_z, v_r, p_rd, has_direct_anchor, anchor_spread, r_norm]`，经 `RadarPTv2Encoder` 映射为 1024 维 `anchor`。
- **子方案 A2（稠密 2D RD 软概率与特征图直接编码）**：
  - 不做硬阈值截断，直接将 `[RD_prob (1), RD_init (8), 补全锚点图 (4), valid_mask (1)]` 与检测器瓶颈特征 `rd_bottleneck (16×16×192)` 经 2D 编码 + Attention Pooling 压成 `[B, F, 1024]` `anchor`（也可 A1+A2 双路融合）。
- **优缺点评估**：
  - **优点**：代码改动最小，能与卡 0 正在跑的 `stage2_xyzv_smpl_pooled_b32_holdout_20261129`（RF-Genesis 先验）做严格同 AE、同 split 的控制变量对比。
  - **缺点**：Stage 1 已学准的精确 $(r, v_r)$（85% 在 ±1 格内）与连续帧点数（MAE ~40）在进入 1024 维瓶颈后被丢弃，最终仍受限于 AE 的四档点数量化和 `doppler_head` 瓶颈。

---

### 3.2 路线 B：深度学习条件测角——在活跃 RD 格上恢复 $(u, v)$ 反投 3D XYZV（物理保真路线）

利用实测“1 格 ⇔ 1 点”结构，**不再经过 1024 维 XYZ AE 瓶颈**，锁死每个活跃 RD 格的 $(r_k, v_{r,k})$，用深度学习专门解决缺失复数回波下的**条件测角** $(r_k, v_{r,k}, \text{Cond}) \mapsto \mathbf{s}_k = (u_k, v_k)$。

#### 3.2.1 无需重建缓存即可拼齐的四类测角输入线索
对每帧选出的 $M$ 个活跃格（约 50–290 格），每个格构造一个 Cell Token：
1. **格物理坐标与高度**：$(r_k, v_{r,k})$、多频傅里叶位置编码、当序列雷达高度 $o_z$。
2. **冻结检测器局部隐特征**：`RadarRDDetector` 最后一层高分辨率特征 `u0[:, :, r_k, d_k]`（48 维，已聚合邻域与全图 CFAR 竞争信息）及校准概率 $\hat{p}_k$。
3. **`RD_init` 散射与局部锚点线索**：该格及局部邻域的 8 通道特征（重点是表征 60 GHz 镜面强反射的 `direct_cos_max`、`direct_rcs_log` 与 `ground_bounce`）、同格或最近邻插值锚点方向 $(u_k^{\text{anc}}, v_k^{\text{anc}})$、`has_direct` 标志，以及表征同格多部位混叠程度的 `xyz_rms_spread_m`。
4. **全身 SMPL 几何与可见性 Cross-Attention**：格 Token 对当帧 **SMPL 关节 + 22 个可见表面区域 Token**（已在 `training` 缓存中，含各区域位置、速度、可见面积、入射角余弦与遮挡率）做 Cross-Attention，使那 65%–80% 无同格直达射线的展宽格也能直接定位激发它的身体部位。
   - *后续可选增强*：若单均值 `init_anchors` 在多部位混叠帧仍有瓶颈，可在离线 `prepare_rd_cache.py` 中对同格命中面元按方向聚类补存 Top-2/Top-3 候选方向锚点（无需重跑光栅化主流程）。

#### 3.2.2 三种深度学习测角头对比

| 测角建模范式 | 核心机制 | 优势 | 关键缺陷 / 定位 |
|---|---|---|---|
| **B0. 逐格确定性回归** | MLP / Transformer 直接回归 $(u_k, v_k)$，最小化三维欧氏误差 | 最简单、单步前向 | **同格多部位混叠（如双肩/双腿等距同速）时必然坍缩到两部位中间的空气**，吃掉身体跨度与局部团块；仅可作快速诊断下界 |
| **B1. 逐格离散角谱分类** | 预测 `161×161`（或行列分解）$(b_k, e_k)$ 分布并逐格采样 | 天然支持多峰分布，严格对齐硬件 `1°` 角度格 | **逐格独立采样会打散聚团**：同一手臂展宽出的多个相邻 RD 格若独立掷骰子，会分裂到不同候选部位，破坏真实非均匀聚团 |
| **B2. 稀疏格集合条件流匹配（`Angle Flow`，推荐）** | 在整帧/clip 所有 $M$ 个活跃格的 $\mathbf{S} \in \mathbb{R}^{M\times 2}$ 上做联合 Flow Matching（8 步积分） | 1) 支持多模态分叉不塌缩均值；<br>2) **格间 Self-Attention（带 $(\Delta r, \Delta v_r)$ 偏置）+ 跨帧时序注意力**使同肢体展宽格协同落向同一局部团块；<br>3) 每帧仅 ~140 个 2D Token，计算极轻 | 需做好“训练喂 `GT_RD` 格 → 推理喂 `RD_pred` 格”的抗偏移衔接 |

#### 3.2.3 `Angle Flow` 的关键设计细节与训练红利

1. **严格一对一配对监督（无 Chamfer 模糊匹配）**：
   - 训练期直接取 `GT_RD` 格集合，每个格 $k$ 拥有唯一精确的实测目标 $\mathbf{s}_k^{\text{gt}} = (u_k^{\text{gt}}, v_k^{\text{gt}})$，复杂度 $O(M)$，无最近邻误配与软匹配平滑地板。
2. **斜距加权的物理米制流损失**：
   - 方向余弦误差 $\Delta \mathbf{s}_k$ 对应的三维切向位移正比于 $r_k$。在流匹配速度场损失上按斜距 $r_k$ 加权（或直接在下半球单位向量 $\hat{\mathbf{d}}_k \in S^2_{-Z}$ 上计算 $r_k \|\hat{\mathbf{v}}_k - \mathbf{v}_k\|_2^2$），使近处与远处按统一的物理米制精度优化，并对 $u_k^2 + v_k^2 < \sin^2 80^\circ$ 做光滑边界约束。
3. **两步解耦验证与训练-推理衔接**：
   - **第一步（Oracle `GT_RD` 纯测角验证）**：输入真实 `GT_RD` 格，在 `val` / `test` 上直接测同格三维中位误差、P95、`≤10 cm` 命中率、方位 $b$ 与俯仰 $e$ 误差，直接同口径对标 RF-Genesis DBF（`16.9 cm / 22.84%`）与裸 `init_anchors`（`val` 命中子集 `20.4 cm / 18.0%`）。
   - **第二步（冻结 `RadarRDDetector` + `Angle Flow` 端到端自主生成）**：推理时输入 `RD_pred` 选出的格。为消除 `RD_pred` 中约 25% `±1` 格偏移带来的训练-推理差异，可在训练后期加入小比例邻格坐标扰动（或混入冻结 `RD_pred` 格，以最近同部位散射点方向作目标）。

---

## 4. 评测准则与红线（遵循 `EVALUATION_STANDARD.md`）

无论选择路线 A 还是路线 B，后续实现与实验均须遵守以下准则：

1. **保留真实非均匀分布**：不添加点间排斥损失、去团块后处理或孤立点删除；以匹配条件下的实测 GT 为参照，同时检查 `voxel_mass_tv_5cm/10cm/20cm`、`neighbor_fraction_w1_5cm/10cm/20cm` 与 `knn8_mean_distance_w1_m`。
2. **联合检验三维与速度分布**：除空间 `F1@5cm/10cm`、`Chamfer` 及尾部 `chamfer_top5/10/20pct_m`、质心误差外，必须同时报告**点数误差（MAE / bias / 空帧率）**与**速度联合指标**（`velocity_w1_mps`、`sign_mass_tv`、`range_velocity_mass_tv_25cm`、`region_velocity_mass_tv`、`xyzv_mass_tv_10cm`、高速点 `|v|≥1 m/s` 的 5 cm 覆盖率与同向概率），以及集合诊断 `1-NNA-CD`。
3. **严格隔离诊断上限与自主生成成绩**：固定 `GT_RD` 格的结果仅作为纯测角上限诊断单独报告，不得与 `RD_pred` 自主生成结果混同；所有模型结构、超参数与阈值仅在 `val`（`lzh`）确定，留出 `test`（`ljz, sjy`）仅作最终一次性验证。

---

## 5. 待拍板决策清单（供后续选择）

等当前两项训练推进或完成后，回来只需确认以下选项即可启动实现：

1. **阶段二主路线优先级**：
   - [ ] **选项 1（直接主攻路线 B）**：直接实现稀疏 RD 格上的 `Angle Flow` 条件测角网络（先测 `GT_RD` 纯测角上限，再接 `RD_pred` 端到端对比卡 0 跑出的 RF-Genesis Stage 2 基线）。
   - [ ] **选项 2（先 A1 快筛对照，再做路线 B）**：先用补全锚点的 RD 先验点云接卡 0 的 1024 维 AE + Latent Flow 做一次严格同框架对比，同时推进路线 B。
   - [ ] **选项 3（仅走路线 A）**：暂不新建独立测角流，聚焦 `RD → 1024 维 AE 潜空间`（A1 / A2 / A1+A2）。
2. **若采用路线 B（`Angle Flow`），流匹配的 $t=0$ 起点**：
   - [ ] **标准高斯起点 $\mathcal{N}(0, I)$ + 锚点作条件输入**（*默认建议*：对 65%–80% 无直达锚点格最干净，无插值偏置，天然支持多模态分叉）。
   - [ ] **以同格/邻域插值锚点为中心局部加噪出发**。
3. **若采用路线 B，是否锁死格点 $(r_k, v_{r,k})$**：
   - [ ] **第一版严格锁死 $(r_k, v_{r,k})$，仅预测 2 维 $(u_k, v_k)$**（*默认建议*：自由度最少、100% 保持 RD 速度与距离校准、最易定位纯测角误差；推理可选是否投影回 `1°` 硬件角度格）。
   - [ ] **在预测 $(u_k, v_k)$ 之外允许受限的亚格/邻格残差 $(\Delta r_k, \Delta v_k)$**（如 `tanh` 限幅在 `±1~1.5 bin` 内）。
4. **自主推理时从 `RD_pred` 选格的策略**：
   - [ ] **同时支持并对比两种无手调参数模式**（*默认建议*）：① 自适应期望点数 `Top-K`（确定性选格，随机性由 `Angle Flow` 承担）；② 基于校准概率 $\hat{p}_{r,d}$ 的随机采样 / Gumbel-Top-K（同时保留帧间检出格随机波动，对照 `1-NNA-CD` 与 `set_level` 指标选择）。
5. **缓存是否需要扩充多候选锚点**：
   - [ ] **第一版直接复用现有缓存**（*默认建议*：零重算成本，靠 `init_anchors` + `xyz_rms_spread_m` + 22 区域 SMPL Cross-Attention 解混叠；仅当 `GT_RD` 纯测角诊断证明 22 区域粒度不足时，再在 `prepare_rd_cache.py` 增存同格 Top-K 面元方向候选）。

---

## 附录：当前 Stage 1 训练结束后的标准收尾评测命令

等 `rd_detector_f6_c30_b16_20261129` 完成 60,000 步后，在服务器执行以下只读命令核实全量 `val` 与留出 `test` 指标：

```bash
cd /mnt/data/lzy/workspace/mesh_gen

# 1) 全量 val（lzh，21 条序列 / 27,641 帧）选定最终 checkpoint 与固定阈值
python3 -m radar_diffusion.evaluate_rd_detector \
  --cache data_cache/single_person_smpl_holdout_20261129/training \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --checkpoint runs/rd_detector_f6_c30_b16_20261129/best_ap.pt \
  --split val --max-clips 0 --batch-size 16 --device cuda:1 \
  --output runs/rd_detector_f6_c30_b16_20261129/eval_val_full.json

# 2) 用步骤 1 在 val 上选定的固定阈值（示例 0.30，以 eval_val_full.json 的 selected_threshold 为准）一次性评测留出 test（ljz + sjy，35 条序列）
python3 -m radar_diffusion.evaluate_rd_detector \
  --cache data_cache/single_person_smpl_holdout_20261129/training \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --checkpoint runs/rd_detector_f6_c30_b16_20261129/best_ap.pt \
  --split test --max-clips 0 --threshold 0.30 --batch-size 16 --device cuda:1 \
  --output runs/rd_detector_f6_c30_b16_20261129/eval_test_full.json
```
