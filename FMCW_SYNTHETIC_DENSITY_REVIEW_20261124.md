# FMCW 合成点云密度复核与检测层建模建议（2026-11-24）

本文记录对当前 FMCW 人体点云仿真的复核结论：合成点云在空间上覆盖了过多的人体表面，形态更像"射线打到表面就留点"的可见性采样，而实测 GT 是稀疏、聚团的强散射检测结果。文中给出可复现的数据、指标、原因分析和后续建模建议。

> 结论先行：**只调 gain/noise 只能整体变稀，不能把"均匀表面壳层"变成 GT 的稀疏团块。** 需要先把前向模型补到检测层（镜面/漫反射 RCS、天线方向图、距离-Doppler-角度单元聚合、检测阈值），再考虑在物理底座上接扩散/流残差。

> 可视化口径：黑色空心圈为实测 GT，彩色点为合成点，灰色实体为 SMPL 标注网格（不是雷达点，而是仿真的输入人体）；画布是固定 1+3 布局（左侧大 3D，右侧 Top/Front/Side），世界范围与相机只从整段 SMPL/GT 计算一次，逐帧不重排。

## 1. 数据与链路核对

序列：`normal_zjr_people1_fast_move_bend_001`（单人，bend）。

| 项目 | 结果 |
|---|---|
| 本地原始 ADC | `references/normal_zjr_people1_fast_move_bend_001/rowdata.dat`，950,009,856 B = **906 帧 × 1 MiB** |
| 本地捕获点云 | `pc_data.csv`，906 行，15.16 Hz，59.67 s |
| 服务器 compact GT/SMPL | `dataset_compact/normal_zjr_people1_fast_move_bend_001/`，**904 帧**（尾部 2 帧未用） |
| 对齐 | GT 第 i 行 ↔ raw 第 i 帧，i=0…903 |
| 本地 `pc_data.csv` vs compact GT | 前 904 行逐点完全一致（86,646 点，0 差异） |
| SMPL | 904 帧，每帧恰好 1 人（id 0），无空帧，shape 恒定 |
| 有效原点 | **2.404 m**：GT 距离 100% 落在 5.975 cm 格点（±0.02 bin）；2.275 m 仅 46.6% 落在 ±0.1 bin |
| 安装方向 | 该序列雷达装反，参考 CSV 相对回放多一次整体反号；使用 **`--rotation-deg 0 0 180`** |
| 水平范围 | compact GT \|X\|、\|Y\| max ≈ 1.10 → 使用 `--crop -1.1 1.1 -1.1 1.1 0 2.1` |
| 速度/距离轴 | V 为 0.060531 m/s 的整数倍；距离格 5.975 cm |

真实 ADC 回放验证（180° yaw）：

| 指标 | 结果 |
|---|---|
| RD 格召回 / 精度 | **99.34% / 98.82%** |
| 六位小数 XYZV 一致 | **86,048 / 86,643 = 99.31%** |
| 每帧点数绝对误差 | 均值 0.75（p95=2） |

因此 Python 回放链路本身没有问题；后续合成差异可以归因于散射/检测模型，而不是坐标或 FFT 链路。

> GT 点云是同一套 CFAR/DBF 链路对同一份 raw 的输出，不是独立的几何真值。评估合成质量前必须先确认回放一致。

## 2. 合成基线与可量化现象

200 帧窗口：**450–649**（含 bend 峰值约 536），15 fps。

| 版本 | 点数/帧 | vs GT | F1@10cm（点级、按帧匹配） | precision | recall | \|V\|>2 | RD 召回/精度 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GT | 86.0 | 1.00 | — | — | — | 2.6% | — |
| baseline（gain 50000 / noise 25） | 521.5 | **6.69×** | **0.490** | 0.392 | 0.656 | **22.7%** | 75.8% / 13.0% |
| calibrated（gain 10000 / noise 75） | 64.3 | **0.82×** | **0.451** | 0.450 | 0.452 | **0%** | 41.8% / 54.5% |

> 16 帧扫描时 calibrated 的 F1 曾到 0.577；扩展到 200 帧后为 0.451。单一全局 gain/noise 对动作段不稳定，不能把 16 帧结果当成全段结论。

覆盖面诊断（SMPL 正面面片中心在点云 10 cm 内算覆盖；10 cm 体素按世界坐标统计）：

| 版本 | 正面表面覆盖@10cm | 10cm 体素/帧 | 点/体素 |
|---|---:|---:|---:|
| GT 实测 | **25.6%** | **35.9** | **2.52** |
| baseline | **67.5%** | **98.9** | **5.60** |
| calibrated | **50.1%** | **32.0** | **2.08** |

解释：

- baseline 覆盖 **2.6×** 的 GT 人体表面、**2.75×** 的体素，且每体素点更多，是致密的表面壳层。
- calibrated 把总点数压到 0.82×，体素数接近 GT（32 vs 36），但仍是 **2× 表面积的薄壳**：点被均匀摊在身体上，而不是集中在 GT 的强散射团块。
- GT 是稀疏、聚团的检测结果：只在少数强回波处有多个点。

**评估口径警告**：不要用跨帧最近邻计算覆盖率。相邻帧人体位置接近，会把合成点“借”到邻帧 GT 上；同一批数据跨帧统计曾得到 85% within 10 cm，按帧匹配只有 36.3% precision。所有覆盖率/精度指标必须按帧匹配。

## 3. 机制：为什么像"射线打到表面"

当前 `radar_diffusion/fmcw_simulation.py` 的 `SurfaceSampler`：

1. 在 neutral SMPL 上按面积 CDF 选 384 个固定面；
2. 每帧只保留朝向雷达、投影面积 > 0、且未被全网格遮挡的面；
3. 幅度是平滑朗伯代理：`0.5 · 投影面积 · area_scale · sqrt(cosθ) / R²`；
4. 所有可见面进入 ADC，随机相位避免完全相干叠加；
5. CFAR 在每个面附近检出多个距离/Doppler bin。

这本质上是**表面可见性/面积采样器**，不是**雷达检测模型**。它缺少：

- 镜面/漫反射 RCS 与材质/粗糙度：真实强回波主要来自镜面朝向和边缘，而不是所有可见面；
- 天线方向图/视场衰减：当前只判 `z<0`，视场外仍有贡献；
- 距离-Doppler-角度分辨率单元聚合：同一单元内的多个面元应合并，通常一个单元最多一个检测；
- 与噪声/CFAR 阈值耦合的检测概率：真实点云是"超过阈值"的稀疏子集。

因此"射线打到人体表面就留一个点"是当前模型的预期行为，而不是渲染问题。

## 4. 建议的修正顺序

### 4.1 先补检测层物理

1. **RCS / 镜面瓣**：为面元增加镜面 + 漫反射项（Beckmann/Phong 类），用粗糙度/材质控制；强回波只出现在接近镜面朝向或边缘的面元。
2. **天线方向图 / FOV**：按阵元/波束方向图衰减离轴面元；不要只用 `z<0`。
3. **分辨率单元聚合**：在距离（5.975 cm）、Doppler（0.060531 m/s）、方位/俯仰（DBF 1° 网格）单元内聚合；相干或非相干求和后，每单元按阈值最多产生一个检测。
4. **阈值标定**：用 GT 的每帧点数、CFAR bin 数、覆盖/聚团分布标定检测阈值；真实背景状态（含环境杂波）要匹配，不要用没有杂波的合成背景直接对比。
5. **再评估**：按 `EVALUATION_STANDARD.md`，真实非均匀/聚团是目标，不要用排斥损失或去团块“美化”。

### 4.2 再接学习层

- 在完成 4.1 后，物理底座已经能给出合理的稀疏强回波，扩散/流残差只负责 RCS、多径、材质、天线方向图等未建模因素。
- 条件应包含物理量：可见性、入射角、距离、区域、速度、RD 功率、雷达位姿、人数。
- 必须做消融：physics-only / residual-only / physics+residual / end-to-end；去掉或打乱物理条件性能应下降；跨序列/跨人/跨位姿验证。
- 不建议直接拿 baseline 的旁瓣壳层训练残差模型，因为模型会把 Doppler 旁瓣学成“信号”；calibrated 版是更干净的底座（尽管 recall 偏低）。

### 4.3 不改仿真代码的快速诊断

对现有合成点做 **range-Doppler-angle 单元 NMS**（每个单元保留 RD 功率最大的点），再计算点数、覆盖、F1。若 NMS 后能接近 GT 的稀疏团块，说明“检测单元聚合”是主要缺失项；若仍不像，说明面元 RCS/镜面项也需要先补。

已有的 top-K RD 功率实验显示：点级 F1@10cm 最高约 0.52（K≈300），仅靠全局稀疏化不足以恢复 GT 结构。

## 5. 评估指标建议

按帧匹配统计，至少报告：

- 每帧点数、点数比（合成/GT）及分位数；
- 正面表面覆盖率@10/15/20 cm；
- 10 cm 占据体素数、点/体素、体素质量 TV；
- 点级 F1@10/15/20 cm、Chamfer；
- 距离/高度/速度分布（分位数、1D TV）；
- RD 格召回/精度、CFAR bin 数；
- 分区域（头/躯干/臂/腿）覆盖与聚团；
- 高速度比例 `|V|>2`、`|V|>1`（当前 baseline 22.7% vs GT 2.6%）。

不要只用一个 F1 判断；也不要用跨帧最近邻。

## 6. 复现命令（本机 PT 环境）

真实回放（904 帧）：

```bash
python -m radar_diffusion.fmcw_cli \
  --raw references/normal_zjr_people1_fast_move_bend_001/rowdata.dat \
  --timestamps references/normal_zjr_people1_fast_move_bend_001/pc_data.csv \
  --origin 0 0 2.404 --rotation-deg 0 0 180 \
  --crop -1.1 1.1 -1.1 1.1 0 2.1 --frames 904 \
  --matlab-cfar references/Debug/scripts/CFAR \
  --reference-csv references/normal_zjr_people1_fast_move_bend_001/pc_data.csv \
  --output runs/fmcw_zjr_bend001_replay_rz180
```

合成 baseline（200 帧窗口）：

```bash
python -m radar_diffusion.fmcw_cli \
  --smpl references/normal_zjr_people1_fast_move_bend_001/smpl.json \
  --model runs/fmcw_walk004_local/inputs/SMPL_NEUTRAL.pkl \
  --timestamps references/normal_zjr_people1_fast_move_bend_001/pc_data.csv \
  --origin 0 0 2.404 --rotation-deg 0 0 180 \
  --crop -1.1 1.1 -1.1 1.1 0 2.1 --motion-fps 15 \
  --background-start 450 --start 450 --frames 200 \
  --matlab-cfar references/Debug/scripts/CFAR \
  --reference-csv references/normal_zjr_people1_fast_move_bend_001/pc_data.csv \
  --save-rd --output runs/fmcw_zjr_bend001_vis200
```

校准版把 `--gain 10000 --noise-std 75` 加到合成命令即可。SMPL 模型来自 EasyMocap 的 `SMPL_NEUTRAL.pkl`（本机 `runs/fmcw_walk004_local/inputs/SMPL_NEUTRAL.pkl`）。

可视化（本地脚本，未纳入本次提交）：

```bash
python tools/render_fmcw_points.py \
  --sim-dir runs/fmcw_zjr_bend001_vis200 \
  --reference-csv references/normal_zjr_people1_fast_move_bend_001/pc_data.csv \
  --smpl-json references/normal_zjr_people1_fast_move_bend_001/smpl.json \
  --smpl-model runs/fmcw_walk004_local/inputs/SMPL_NEUTRAL.pkl \
  --smpl-cache runs/fmcw_zjr_bend001_smpl_cache_450_649.npz \
  --workers 10 --output-dir runs/fmcw_zjr_bend001_vis200/vis_smpl
```

## 7. 产物与注意事项

- 原始数据、GT、SMPL、视频和 `runs/` 产物都在服务器/本机数据目录，不进入 Git；本文只同步结论和复现口径。
- 服务器数据、权重和训练进程只读；本文不要求改动服务器。
- 真实回放使用 MATLAB `myCACFAR`；服务器无 MATLAB 时便携 CA-CFAR 不等价（首帧曾 12 vs 27 点），真实/合成必须使用同一检测器或明确标定。
- 雷达 2 只有点云、没有 raw，且存在 `radar2_zminus030` 的 -0.30 m 实验；双雷达合成尚未验证。
- 当前合成的 `gain/noise` 未标定；baseline 只用于观察模型行为，不作为最终物理结论。