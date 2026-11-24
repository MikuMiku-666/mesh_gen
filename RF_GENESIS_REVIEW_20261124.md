# RF Genesis 调研与对本项目 FMCW 仿真的借鉴建议（2026-11-24）

本文总结 RF Genesis（SenSys 2023, Xingyu Chen & Xinyu Zhang）的做法，并对照当前 `mesh_gen` 的 ADC 级 FMCW 链路，给出可落地的借鉴点。配套的密度/覆盖复核见 [FMCW_SYNTHETIC_DENSITY_REVIEW_20261124.md](FMCW_SYNTHETIC_DENSITY_REVIEW_20261124.md)。

> 核心判断：RFGen 最值得借鉴的是 **PIR 角网格 first-hit 采样 + 边缘自适应补射线 + Fresnel/POI/天线增益** 这套散射前端；扩散模型主要用于 **环境/多径生成和 sim-to-real**，不是用来把点云补密或去团块。我们的精确 ADC/DSP 链路应保留，与 RFGen 的散射前端组合，而不是整体替换。

## 1. RFGen 的流程

论文：Xingyu Chen, Xinyu Zhang. *RF Genesis: Zero-Shot Generalization of mmWave Sensing through Simulation-Based Data Synthesis and Generative Diffusion Models.* SenSys 2023. DOI: 10.1145/3625687.3625798。

```text
RF Sensing Prompts
  ├─ Object Diffusion（MDM 人体运动 + SMPLify）→ 人体 mesh/motion
  ├─ Path Tracer（Mitsuba 3）→ PIR = [energy, ToA, velocity] + 首次交点 point cloud
  ├─ Environment Diffusion（Stable Diffusion/Protogen + RF LoRA）→ 环境 PIR
  ├─ Path Diffusion（ControlNet image-to-image）→ 融合/修正 traced + environment PIR
  └─ Signal Generator（POI + Fresnel + FSPL + 天线增益；FMCW MIMO）
        → 与真实雷达同格式的 ADC/基带采样
```

关键概念：

- **PIR（Path-based Intermediate Representation）**：二维图像，每个像素代表一条 RF 路径，通道为能量、ToA、速度；它把物理路径变成图像扩散模型可处理的格式，再交给具体设备的 signal generator。
- **Path Tracer**：从雷达位置发射射线，取第一次交点；材质用相对介电常数/磁导率与 Fresnel 反射/透射；paper 还提出 **RF adaptive sampling**：先发 guide rays，相邻射线距离差 >5% 判为边缘，再向边缘/楔形区域补射线。
- **Signal Generator**：用 Physical Optics Integral（POI）+ Fresnel + FSPL + 天线方向图 `A(α,γ)`，把每条路径的 ToA/能量/速度合成为 FMCW MIMO 信号（paper 式 (3)）：
  `S_IF(t) = Σ_i A(α,γ) exp(2πj(μ t τ_i + f_c τ_i))`，`μ = B/T`，`τ = d/c`。
- **扩散模型**：Object Diffusion 生成人体动作/网格；Environment Diffusion 生成环境 PIR；Path Diffusion 用 ControlNet 对 traced + environment PIR 做 image-to-image 修正；RF LoRA 把 Stable Diffusion 适配到 PIR 格式。
- **设备相关/无关分离**：PIR 与具体雷达参数解耦；signal generator 才注入具体频率、阵列、功率、天线增益。

## 2. 论文报告的关键结果

- 平台：TI AWR1843（77 GHz，3T4R），另验证 TI Cascade（12T16R）与 Infineon Position2Go（24 GHz）。
- 数据：10 名受试者、10 个环境、800 个样本；受试者在雷达前 1.5–5 m。
- 信号级：Spectrogram SSIM/PSNR = 0.971/32.45；DRAI = 0.924/31.75。
- 点云级：AWR1843 Hausdorff 0.37 m；Cascade 13.7 cm。
- 下游：mmMesh 未见姿态，V 54.78→11.21 cm、S 48.52→7.59 cm、Q 31.95→8.14°、T 23.94→3.76 cm；另有 DRAI 姿态分类在 seen/unseen 环境下的增益。
- 计算：人体 ray tracing 约 10–50 ms/帧、3–15 s/动作（GPU+BVH）；扩散生成 512×512/50 步约 90 s，1000 个动作数据集约 5 小时–1 天（RTX3070）。

**注意**：论文的 case study 是“真实简单动作 + RFGen 合成数据”训练，测试未见复杂动作/环境；标题的 zero-shot 指泛化能力，不是“完全不用真实数据”。

## 3. 公开代码与论文的差异

参考代码：[Asixa/RF-Genesis](https://github.com/Asixa/RF-Genesis)。

| 模块 | 论文 | 公开代码 |
|---|---|---|
| Path tracer | Fresnel/POI、材质参数、边缘自适应 | Mitsuba 3 **direct + diffuse + spot light**，光学强度代理；`pathtracer.py` 输出 `[distance, intensity, velocity]` + 首次交点 |
| Signal generator | POI + Fresnel + FSPL + 天线增益 + MIMO | FSPL × intensity、理想 TX/RX 位置、简单 FMCW dechirp；无实测通道相位/TDM；`radar.py` / `signal_generator.py` |
| Environment | Environment Diffusion + Path Diffusion | 当前入口默认启用 Environment Diffusion，并提供跳过环境生成的参数 |
| 人体 | Object Diffusion + 真实/重建 mesh | MDM + SMPLify；仅用于生成动作 |
| 平台 | 77 GHz / 24 GHz 多平台 | 默认 TI1843 config；需要自备 `models/TI1843_config.json` |

因此：**不要把公开 pathtracer 的光学强度当成真实 RCS，也不要把公开 signal generator 当成完整的 Calterah 传感器模型。** 论文的 POI/Fresnel 是更完整的方案；公开代码是简化版。

公开人体 PIR 的生成端按 `[distance, intensity, velocity]` 堆叠，信号生成端却把前两列分别命名为 `intensity` 和 `depth`。借鉴模块接口时应明确每一路的含义和单位，chirp 时序和 TDM 排列沿用本项目的采集配置。 [PIR 输出](https://github.com/Asixa/RF-Genesis/blob/main/genesis/raytracing/pathtracer.py#L61-L74) · [PIR 读取](https://github.com/Asixa/RF-Genesis/blob/main/genesis/raytracing/signal_generator.py#L73-L89) · [公开运行入口](https://github.com/Asixa/RF-Genesis/blob/main/run.py#L60-L69)

## 4. 对照当前项目

当前 `mesh_gen` 已有：

- 真实的 Calterah 60.5 GHz、3 GHz 带宽、4T4R TDM、256 采样/512 chirp 配置；
- 实测 16 虚拟阵元位置、通道相位、TDM 时序、Hamming/CFAR/DBF 链路；
- 真实 ADC 回放：zjr bend001 上 RD 召回 99.34%、六位小数 XYZV 一致 99.31%；
- 合成 ADC：`SurfaceSampler` 选 384 个面积加权面，可见面全部进入 ADC，CFAR 再检出多个距离/Doppler bin。

当前主要问题（详见密度复核文档）：合成点云覆盖 **67.5%** 的 SMPL 正面表面（GT 25.6%）、**98.9** 个 10 cm 体素/帧（GT 35.9）、**5.60** 点/体素（GT 2.52），形态是均匀表面壳层，而 GT 是稀疏聚团的强散射检测。

| 层次 | RFGen | 当前项目 | 建议 |
|---|---|---|---|
| 动作/网格 | Object Diffusion | 已有 SMPL 标注 | 不需要动作扩散；直接用标注 |
| 采样 | PIR 角网格 first hit + 边缘补射线 | 384 面积加权面 + 全网格遮挡 | **优先借鉴**：用每个角度单元的首次交点构造路径 |
| 散射 | Fresnel/POI/材质/天线增益 + 阈值 | 平滑朗伯面积代理 | **借鉴**：用镜面和漫反射、材质与方向图建模返回强度，再对照实测标定 |
| 环境 | Environment + Path Diffusion | 无环境/多径 | **先做单平面消融**，分别验证静态地面回波和人体–地面的动态反射 |
| 信号 | POI + FSPL + FMCW MIMO | 精确 ADC + 实测通道相位/TDM + CFAR/DBF | **保留我们的 ADC/DSP**，把 RFGen 的散射/路径模型接在前面 |
| 扩散 | Object/Environment/Path | VQ-VAE-2 / flow 点云模型 | 用于环境/sim-to-real，不用于补密度 |
| 评估 | SSIM/PSNR、Hausdorff、下游任务 | 点云/密度/RD 指标 | 增加信号级与 Hausdorff/Chamfer；定义 subject/environment split |

## 5. 直接可落地的借鉴点

### 5.1 PIR 角网格 first hit（最高优先级）

- 复用 `radar_diffusion/physics_visibility.py` 现有的 b/e 角网格 ray-triangle 可见性，扩展为 per-cell `[distance, energy, velocity]`；
- 每个角度 cell 只保留 first hit；用 energy 阈值（Fresnel/POI/天线增益）筛选；
- 把筛选后的点送入现有 `synthesize_adc`（替换或并列于 `SurfaceSampler`），继续走同一 CFAR/DBF；
- 验证角度采样和散射权重能否减少过检，同时保住实测聚团位置和覆盖。单条路径可在处理后贡献多个 RD 检出格，射线数与最终点数的关系需通过对照测量。

PIR 分辨率/FOV 必须匹配我们的 DBF 网格（±80°/1° 或更细），不能直接套论文公开代码的 128×128、60°。

### 5.2 边缘自适应补射线

- 在 PIR 的深度图上检测相邻 cell 距离差 >5% 的区域，向边缘/楔形补射线；
- 边缘/楔形是强散射体，正好对应 GT 的稀疏聚团；
- 注意补射线的面积/立体角权重，避免“射线数决定点数”。

### 5.3 Fresnel/POI/材质/天线增益

- 用人体皮肤/衣物等相对介电常数与电导率、Fresnel 反射/透射、POI 积分；
- 加入实测/规格天线方向图 `A(α,γ)`；
- 把当前 `A ∝ 投影面积·sqrt(cosθ)/R²` 的平滑代理替换为“镜面 + 漫反射 + 边缘”模型；
- 保留可标定的整体增益/噪声，不要直接继承论文/公开代码的绝对功率。

**当前实现（2026-11-24）。** `radar_diffusion/scattering.py` 实现了 Fresnel（ε_r、σ、H/V/power）、Kirchhoff 粗糙度衰减、Lambertian albedo + Beckmann 镜面瓣，以及 cosine 电压天线方向图。CLI 新增 `--scattering physical`、`--surface-albedo/epsilon-r/conductivity/specular-fraction/roughness-slope/polarization`、`--ground-fresnel`、`--ground-epsilon-r/conductivity/polarization/roughness-m` 和 `--antenna-cosine-exponent`。这是 **Fresnel + Lambertian + Beckmann 近似，不是完整 POI**；极化仍是标量（不宣称圆极化共/交叉极化），材质、粗糙度和天线参数是名义值，需要实测标定。`--scattering physical` 会改变直达基线；`--ground-fresnel` 只切换地面；`--antenna-cosine-exponent` 独立作用于直达和地面路径。回归测试见 `tests/test_scattering.py`。

### 5.4 环境/多径与 Path Diffusion

当前环境较简单，**首轮将环境建模为一个水平地面 `Z = 0`**，人体继续用同帧 SMPL。单平面和常数复反射系数构成一个可独立开关的模型，可以测出地面反射对现有误差的贡献。 [平面反射示例](https://www.mathworks.com/help/radar/ug/radar-signal-simulation-and-processing-for-automated-driving.html)

- **静态地面回波**沿 `TX → 地面 → RX` 返回。它可出现在 ADC 中。现有处理在 Doppler FFT 前减去每帧的慢时间均值，理想恒定地面回波会被大幅压低。 [当前 FFT 实现](radar_diffusion/fmcw.py)
- **随人体运动变化的地面回波**包含 `TX → 地面 → 人体 → RX` 和 `TX → 人体 → 地面 → RX`。分别将 TX 或 RX 关于地面做镜像，用镜像阵元到人体散射点的距离替代对应一段，再加上另一段直达距离。镜像线与平面的交点给出反射位置，可以据此检查各段遮挡。按总路程计算时延和随 chirp 变化的相位，使用地面的复反射系数表示衰减和相移。与人体直达回波在 ADC 合成时相干相加，再走同一 FFT、CFAR、DBF。逐通道近场计算需要在同一坐标系标定物理 TX/RX 位置。 [RF Genesis §4](https://escholarship.org/content/qt3md56452/qt3md56452.pdf)

**第一轮开关对照。** 使用 `normal_zjr_people1_fast_move_bend_001` 的 450–649 帧，雷达 1 有效原点 `(0, 0, 2.404) m`，导出采用已验证的 Z 轴 180° 旋转。固定人体散射、噪声种子、天线参数、原版首帧 CA-CFAR、后续 7 倍背景门槛和背景起始帧 389。先复现人体直达基线，再加入人体–地面路径。地面复反射系数若需拟合，使用独立片段，并在正式对照前固定。

重点核对第 519 帧斜向外伸的点带，以及整段的 RD 峰位与幅值、检出格、实测覆盖和局部点数占比。历史门槛对照中，7 倍与 14 倍分别生成约 956 与 734 点/帧，实测约 86 点/帧，实测点覆盖率从 71.8% 降到 68.0%。地面路径可能通过相干干涉增强或减弱局部检出。全段普遍过密的部分仍需用人体散射幅度、天线方向增益和背景功率的独立对照来定位。若单平面解释不了稳定出现的额外回波，再考虑加入更多环境路径。 [项目评测标准](EVALUATION_STANDARD.md)

**实现（2026-11-24）。** `radar_diffusion/ground_reflection.py` 用镜像法实现三类路径，`fmcw_cli.py` 新增 `--ground-human`、`--ground-static`、`--ground-height`、`--ground-reflection-magnitude/phase-deg` 和 `--ground-static-amplitude`。TX/RX 物理位置由标定虚拟相位坐标 `[ARRAY_X, -ARRAY_Z]` 做秩一分解（残差与结果写入 `config.json` 的 `ground.element_fit/tx_local_m/rx_local_m`），虚拟阵元质心对齐 CSV 原点。该分解存在“在 TX 与 RX 之间平移公共向量”的规范自由度，当前用 TX/RX 分别居中固定；绝对 TX/RX 几何与相位中心仍需实测标定。反射系数为常数复数；静态回波幅度是正式对照前需固定的名义标量。人–地面路径逐通道计算总路程和 Doppler，与直达回波相干相加后走同一 FFT/CFAR/DBF。回归测试见 `tests/test_ground_reflection.py`。

在两版合成命令上分别加开关即可做单变量对照：基线不加；人体–地面路径加 `--ground-human`；需要静态地面回波时再加 `--ground-static`。同一 `--seed` 保证直达散射和噪声逐帧一致。

**首轮开关对照结果（2026-11-24，本机）。** 服务器 `mesh_gen` 当前 HEAD 为 `9f89064`，不含 FMCW 代码（FMCW 在本机 `7b4bd60` 引入），因此对照对象是服务器 compact 数据与文档已报告指标，而不是服务器代码实现。数据核对：本地 `pc_data.csv` 前 904 行与服务器 `pcdata_aligned.csv` 逐点一致（86,646 点，0 差异）；`smpl.json`、`pcdata_aligned.csv`、`pcdata2_aligned.csv`、`SMPL_NEUTRAL.pkl` 的 SHA256 均一致。真实 ADC 回放（904 帧，MATLAB `myCACFAR`）XYZV 六位小数一致 86,048/86,643 = 99.31%，每帧点数绝对误差均值 0.75、p95=2，与密度复核一致；RD 召回/精度为 99.71%/99.26%（文档记录的 99.34%/98.82% 应为 RD 聚合或 MATLAB/MEX 口径差异，XYZV 与点数完全对齐）。

合成对照使用服务器 SMPL、本地同一 SMPL 模型、450–649 帧、`--motion-fps 15`、MATLAB 首帧 CFAR 和后续 7 倍背景门槛；评测按帧匹配，覆盖为 SMPL 正面面片中心 10 cm 内：

| 配置 | 点/帧 | P | R | F1 | 正面覆盖 | 体素/帧 | 点/体素 | \|V\|>2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 基线 | 521.55 | 0.392 | 0.655 | 0.490 | 67.49% | 98.9 | 5.60 | 22.69% |
| `--ground-human`（\|Γ\|=0.5，180°） | 522.62 | 0.391 | 0.656 | 0.490 | 67.64% | 99.4 | 5.59 | 22.68% |
| 仅 `--ground-static` | 521.24 | 0.392 | 0.656 | 0.491 | 67.45% | 98.6 | 5.62 | 22.71% |
| `--ground-human`（\|Γ\|=1.0，180°） | 521.55 | 0.392 | 0.656 | 0.491 | 67.43% | 99.2 | 5.60 | 22.71% |

与 GT（25.56%、35.9 体素、2.52 点/体素、2.6% 高速度）对比，基线的壳层/过密问题没有被地面路径改变。机制检查：第 519 帧人体–地面路径 14 条，地面单独 RD 功率仅为直达的 0.05%，强 RD 格相对变化中位数 3.5e-5；逐帧增/删点 3,121/2,907，其中距 GT 10 cm 内分别为 713/664，基本中性。第 519 帧 +13/−7 点、净 +2 个 GT 匹配，但离正面 >10 cm 的点 86→88，外伸带仍在。静态回波因慢时间均值减法与基线几乎一致，验证了抑制机制；\|Γ\| 从 0.5 提到 1.0 仍无实质变化。

结论：在首轮模型（单水平面、常数复反射系数、漫反射面代理、无天线方向图）下，地面反射是弱扰动，不能解释 6× 过密或第 519 帧外伸带。

**物理散射模型消融（2026-11-24）。** 使用同一 450–649 帧窗口，`--scattering physical` 的名义参数为 albedo 0.3、ε_r 3.0、σ 0.01 S/m、镜面占比 0.5、Beckmann 斜率 0.3；地面 Fresnel 为 ε_r 5.5、σ 0.01 S/m、H 极化、粗糙度 0；天线为 `cos(q)` 电压方向图。除注明外增益保持 50000、噪声 25：

| 配置 | 点/帧 | P | R | F1 | 正面覆盖 | 体素/帧 | \|V\|>2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| legacy 基线 | 521.55 | 0.392 | 0.655 | 0.490 | 67.49% | 98.9 | 22.69% |
| physical，gain 50k | 150.33 | 0.448 | 0.548 | 0.493 | 60.80% | 51.0 | 1.58% |
| physical，gain 100k | 274.69 | 0.435 | 0.605 | **0.506** | 64.38% | 67.8 | 9.34% |
| physical，gain 250k | 478.29 | 0.394 | 0.653 | 0.491 | 67.97% | 95.6 | 21.34% |
| physical + 地面 Fresnel，100k | 281.76 | 0.430 | 0.609 | 0.504 | 64.67% | 69.5 | 9.32% |
| physical + 地面 Fresnel + 天线 q=1，100k | 243.28 | 0.410 | 0.586 | 0.482 | 64.35% | 65.1 | 6.81% |

- 仅把地面换成 Fresnel（legacy 人体表面）：522.50 点/帧，F1 0.490，覆盖 67.63%，\|V\|>2 22.69%，与常数 Γ 几乎相同，说明地面 Fresnel 的角度/材质项在本场景仍是弱扰动。在 physical 100k 上叠加地面 Fresnel 只把 F1 从 0.506 降到 0.504，结论不变。
- legacy 人体表面 + 名义天线 q=1 / q=2：474.3 / 439.5 点/帧，F1 0.483 / 0.465，均低于基线；在没有实测方向图前，cosine 方向图不是可靠的增益。
- physical 人体表面在 gain 100k 下把 F1 从 0.490 提到 0.506，点数从 6.1× GT 降到 3.2×，\|V\|>2 从 22.7% 降到 9.3%，但正面覆盖仍为 64.4%（GT 25.6%），壳层没有被消除；gain 250k 时又回到 legacy 的壳层，gain 50k 时过稀（1.75× GT）。增益是自由标定量，F1 提升同时伴随点数/覆盖 trade-off，不能当作单一冠军。
- 结论：Fresnel + Lambertian + Beckmann + 天线已经实现并可开关，但名义参数下不足以解决壳层/过密；地面 Fresnel 仍然可忽略。剩余主要杠杆是 PIR first-hit、POI/边缘绕射和距离-Doppler-角度单元聚合，以及用实测材质/天线参数替换名义值。

### 5.5 sim-to-real 扩散/流

- RFGen 的扩散主要用于生成多样 3D 场景/环境/路径，再用合成数据增强下游模型；不是直接修点云密度；
- 本项目已有 VQ-VAE-2/flow 相关代码，可把 PIR/RD/点云作为条件，训练 sim-to-real 翻译器；
- 训练集应覆盖多受试者、多动作、多环境、多雷达位姿；测试用 held-out subject/environment/action；
- 物理前端必须先稀疏/真实，否则扩散会把“表面壳层”学成真实分布。

## 6. 建议的落地顺序

1. **PIR 前端（单序列验证）**：在一两帧/一个窗口上生成角网格 first-hit，阈值后送入 `synthesize_adc`，比较点数、10 cm 体素、正面覆盖率、F1。若壳层明显收敛到 GT 的稀疏水平，再扩展到全序列。
2. **Fresnel/POI + 天线 + 边缘补射线**：Fresnel + Lambertian + Beckmann + cosine 天线已实现（§5.3）；下一步补 POI/边缘绕射，并用实测材质/天线参数替换名义值。
3. **环境/多径**：§5.4 的单地面开关对照已完成；结论是弱扰动，常数和 Fresnel 地面系数都没有解释过密或外伸带。
4. **sim-to-real 扩散/流**：在物理底座上训练条件翻译器；按 subject/environment/action 划分做 zero-shot。
5. **评估**：信号级（RD/DRAI 的 SSIM/PSNR）、点云级（Hausdorff/Chamfer、覆盖/体素/F1）、下游任务；按帧匹配，不用跨帧最近邻；遵循 `EVALUATION_STANDARD.md`，不把真实非均匀性当错误。

## 7. 风险与开放问题

- **PIR 分辨率/FOV**：必须与 DBF 角网格和天线方向图一致；128×128/60° 不能直接套。
- **材质参数**：皮肤/衣物/环境的介电常数、电导率、粗糙度需要来源与标定；不要直接继承论文/公开代码的绝对强度。
- **公开代码简化**：pathtracer 是光学强度代理，signal generator 是 FSPL×intensity；不能宣称复现了论文的 POI/Fresnel。
- **零样本协议**：RFGen 评的是下游任务精度；我们的目标是点云分布/覆盖，需要自定义 held-out subject/environment/action split，并先用真实回放确认链路。
- **GT 同链**：GT 点云是同一套 CFAR/DBF 的输出，不是独立几何真值；物理前端改变后要重新核对回放与检测器状态。
- **计算/许可**：ray tracing/PIR 可 GPU 加速；扩散有额外成本；若直接使用 RF-Genesis 代码，需核对许可证并固定 commit，本文只借鉴方法。
- **雷达参数**：RFGen 以 77 GHz TI 为主；我们是 60.5 GHz Calterah，需要重新配置 FOV/阵列/波形/天线增益。

## 8. 参考

- [RF Genesis 论文 PDF](https://xyzhang.ucsd.edu/papers/Xingyu.Chen_SenSys23_RFGen.pdf)
- [ACM DOI](https://doi.org/10.1145/3625687.3625798)
- [RF-Genesis 官方代码](https://github.com/Asixa/RF-Genesis)
- [pathtracer.py](https://github.com/Asixa/RF-Genesis/blob/main/genesis/raytracing/pathtracer.py)
- [signal_generator.py](https://github.com/Asixa/RF-Genesis/blob/main/genesis/raytracing/signal_generator.py)
- [Generative AI for RF Sensing in IoT systems（综述，含 RFGen 引用）](https://arxiv.org/html/2407.07506v2)
- 本项目密度复核：[FMCW_SYNTHETIC_DENSITY_REVIEW_20261124.md](FMCW_SYNTHETIC_DENSITY_REVIEW_20261124.md)

## 9. RF Genesis 物理前端

`--scattering rf-genesis` 将论文 §4 的角网格 first-hit、5% 深度跳变补射线和物理光学积分接到项目的 Calterah TDM ADC。首次命中点保留三角形内位置，按相邻帧的同一组三角形重心权重求速度。光学积分以角像素投影面积加权，在局部面元上积分线性化相位，逐 TX/RX 输出复电压、路径长度和长度变化率。直达、木地板镜像路径和显式楔边路径在 ADC 端相干叠加。当前实现是标量、高频、局部平面近似。 [RF Genesis §4](https://xyzhang.ucsd.edu/papers/Xingyu.Chen_SenSys23_RFGen.pdf)

默认人体材质是 0.2 mm 棉质 T 恤参数，覆盖 SMPL 表面，薄膜后接表皮和真皮，默认接触皮肤。羊毛用 `--rf-textile wool`，服装空气间隙用 `--rf-cloth-gap-m`。木地板用 ITU-R P.2040-4 的 50–100 GHz floorboard 系数，实木通用参数用 `--rf-floor-material wood`。板面粗糙度可通过 `--ground-roughness-m` 输入，默认平面。公开的材料参数代表对应材料类别，实际木板与衣物样品的测量可通过 `--rf-materials` 覆盖。 [织物参数表](https://doi.org/10.3389/fpubh.2022.795414) · [ITU-R P.2040-4](https://www.itu.int/rec/R-REC-P.2040-4-202509-I/en)

该模式默认开启木地板路径和 RDA 聚合。RDA 使用 Hamming 距离窗、矩形慢时间窗及 TDM 相位校正的解析复数响应，归并与同一目标局部主瓣一致的邻格。原始 CFAR 和历史背景持续使用原始 RD 功率。带 `--save-rd` 时，`cfar` 和 `point_peaks` 分别记录原始与聚合后的掩码。带 `--save-pir` 时，每帧 NPZ 记录 `delay_s`、`round_trip_rate_mps`、`voltage` 和 `path_type`，通道按 TX-major 排列。

### 实测和场景文件

- `--rf-materials material.json` 接收 `textile` 和/或 `floor` 对象。每项包含实部 `epsilon_r`、正值损耗 `epsilon_loss`、`frequency_hz` 和 `source`。织物项额外包含 `thickness_m`。参数按所给频率附近的常量使用，报告记录数据来源。
- `--rf-antenna-pattern pattern.npz` 接收 `azimuth_deg`、`elevation_deg` 两条升序轴，以及 `tx_voltage`、`rx_voltage`，各表形状为 `[4, azimuth, elevation]`。角度由 `asin(-x/r)`、`asin(y/r)` 定义。填入与项目通道相位基准一致的单程复电压，角域外为零。缺实测表时用各向同性或显式 `--antenna-cosine-exponent`。
- `--rf-wedges edges.json` 接收 `{"wedges": [...]}`。每项用 `world` 给出米制的四个 XYZ 点，或用 `mesh_vertices` 给出四个 SMPL 顶点索引。前两项为楔边端点，后两项为相邻两个面的各一个点。前者用木材参数，后者用织物参数，并随 SMPL 运动。仅给实体凸楔边，原始序列缺实际楔边坐标，因此默认运行中楔边路径为零。 [一阶 UTD 推导](https://nvlabs.github.io/sionna/rt/tech-report/A1.html#A8)

### 对照命令

在具备对应原始 ADC、SMPL、模型和检测器的机器上执行。下例假定 `RAW`、`TIMESTAMPS`、`GT`、`SMPL`、`SMPL_MODEL` 已指向同一序列的输入文件。真实与合成命令使用同一首帧检测器。若要与原 Windows MEX 的历史结果直接比较，两条命令都加同一个 `--matlab-cfar` 路径。

```bash
python -m pytest -q tests/test_fmcw.py tests/test_ground_reflection.py tests/test_scattering.py \
  tests/test_fmcw_rf_genesis.py tests/test_physics_visibility.py

python -m radar_diffusion.fmcw_cli --smpl "$SMPL" --model "$SMPL_MODEL" \
  --timestamps "$TIMESTAMPS" --reference-csv "$GT" --score-distribution \
  --origin 0 0 2.404 --rotation-deg 0 0 180 --crop -1.1 1.1 -1.1 1.1 0 2.1 \
  --background-start 450 --start 450 --frames 200 --motion-fps 15 \
  --scattering rf-genesis --rf-textile cotton --rf-floor-material floorboard \
  --save-pir --save-rd --output runs/fmcw_zjr_bend001_rf_genesis

python -m radar_diffusion.fmcw_cli --raw "$RAW" \
  --timestamps "$TIMESTAMPS" --reference-csv "$GT" --score-distribution \
  --origin 0 0 2.404 --rotation-deg 0 0 180 --crop -1.1 1.1 -1.1 1.1 0 2.1 \
  --background-start 450 --start 450 --frames 200 --rda-aggregate \
  --save-rd --output runs/fmcw_zjr_bend001_rda_replay
```

同一窗口可用 `--no-rda-aggregate` 和 `--no-rf-floor` 分别关掉检测聚合与地板路径，用更小的 `--rf-pir-step-deg` 检查复场和检出位置的积分收敛。与 legacy、physical 100k 对照时固定背景起帧、检测器、种子和对齐，分别记录增益与裁切。分布评估输出在 `frames.jsonl` 和 `config.json`，F1 用逐帧均值，同时查看 GT 位置、点数、速度尾部和 5/10/20 cm TV/W1。

比较 RF 1e8 的 CFAR 后限额时，两次合成均使用 `--gain 100000000 --no-rda-aggregate`，限额组加 `--rd-top-k 128` 并使用新输出目录。首帧 CFAR 和后续历史背景仍根据完整 RD 功率更新。测角前在已有检出格中按通道总功率排序，只取至多 128 格。若同时开启 RDA，先聚合再限额。用 `--save-rd` 导出时，`cfar` 保存原检出格，`aoa_candidates` 保存实际送入测角的候选格。

bend001 的 450–649 帧使用便携 CFAR、增益 1e8、关闭 RDA 做同一份 ADC 的配对对照。不限额分支的 CFAR 格数和输出点数逐帧复现了已有运行。限额后平均点数 462.0 → 116.5，实测为 86.0。逐帧宏 Precision@10cm 为 0.403 → 0.541，Recall 为 0.592 → 0.457，F1 为 0.4646 → 0.4721。`abs(V) > 2 m/s` 的逐帧比例均值为 30.39% → 1.31%，同窗口实测约 0.38%。10cm 网格质量 TV 为 0.873 → 0.885，5/10/20cm 邻域比例 W1 均升高。第 519 帧从 712 点降到 120 点，高速点从 284 降到 0，F1 从 0.612 升到 0.711。结果来自内存对照，保存在本节汇总。
