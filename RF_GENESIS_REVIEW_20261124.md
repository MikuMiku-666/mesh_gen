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
| Environment | Environment Diffusion + Path Diffusion | 公开代码中 Environment Diffusion 曾临时禁用（Jan 2024 注释） |
| 人体 | Object Diffusion + 真实/重建 mesh | MDM + SMPLify；仅用于生成动作 |
| 平台 | 77 GHz / 24 GHz 多平台 | 默认 TI1843 config；需要自备 `models/TI1843_config.json` |

因此：**不要把公开 pathtracer 的光学强度当成真实 RCS，也不要把公开 signal generator 当成完整的 Calterah 传感器模型。** 论文的 POI/Fresnel 是更完整的方案；公开代码是简化版。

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
| 采样 | PIR 角网格 first hit + 边缘补射线 | 384 面积加权面 + 全网格遮挡 | **优先借鉴**：按雷达角分辨率每 cell 取 first hit，点数被 FOV/分辨率限制 |
| 散射 | Fresnel/POI/材质/天线增益 + 阈值 | 平滑朗伯面积代理 | **借鉴**：镜面/漫反射 RCS、材质、天线方向图；强回波只出现在镜面/边缘 |
| 环境 | Environment + Path Diffusion | 无环境/多径 | **借鉴**：简单房间 mesh 或 environment/path diffusion 生成杂波/多径 |
| 信号 | POI + FSPL + FMCW MIMO | 精确 ADC + 实测通道相位/TDM + CFAR/DBF | **保留我们的 ADC/DSP**，把 RFGen 的散射/路径模型接在前面 |
| 扩散 | Object/Environment/Path | VQ-VAE-2 / flow 点云模型 | 用于环境/sim-to-real，不用于补密度 |
| 评估 | SSIM/PSNR、Hausdorff、下游任务 | 点云/密度/RD 指标 | 增加信号级与 Hausdorff/Chamfer；定义 subject/environment split |

## 5. 直接可落地的借鉴点

### 5.1 PIR 角网格 first hit（最高优先级）

- 复用 `radar_diffusion/physics_visibility.py` 现有的 b/e 角网格 ray-triangle 可见性，扩展为 per-cell `[distance, energy, velocity]`；
- 每个角度 cell 只保留 first hit；用 energy 阈值（Fresnel/POI/天线增益）筛选；
- 把筛选后的点送入现有 `synthesize_adc`（替换或并列于 `SurfaceSampler`），继续走同一 CFAR/DBF；
- 预期直接效果：点数从“每帧数百”降到与 GT 同量级，覆盖从均匀壳层变成稀疏强回波；同时保留边缘/镜面聚团。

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

### 5.4 环境/多径与 Path Diffusion

- 当前合成没有房间杂波/多径，真实 CFAR 背景却包含它们；这是 sim-to-real 的主要缺口；
- 简单方案：用房间 mesh + 同一 ray tracer 生成环境路径；
- 完整方案：Environment Diffusion 生成环境 PIR，Path Diffusion 用 ControlNet 融合/修正；
- 公开代码中 Environment Diffusion 被禁用，复现前需核对版本与 RF LoRA。

### 5.5 sim-to-real 扩散/流

- RFGen 的扩散主要用于生成多样 3D 场景/环境/路径，再用合成数据增强下游模型；不是直接修点云密度；
- 本项目已有 VQ-VAE-2/flow 相关代码，可把 PIR/RD/点云作为条件，训练 sim-to-real 翻译器；
- 训练集应覆盖多受试者、多动作、多环境、多雷达位姿；测试用 held-out subject/environment/action；
- 物理前端必须先稀疏/真实，否则扩散会把“表面壳层”学成真实分布。

## 6. 建议的落地顺序

1. **PIR 前端（单序列验证）**：在一两帧/一个窗口上生成角网格 first-hit，阈值后送入 `synthesize_adc`，比较点数、10 cm 体素、正面覆盖率、F1。若壳层明显收敛到 GT 的稀疏水平，再扩展到全序列。
2. **Fresnel/POI + 天线 + 边缘补射线**：替换朗伯代理，加入材质与天线方向图；比较 RD/点云指标。
3. **环境/多径**：先用简单房间 mesh，或 environment/path diffusion；比较杂波/背景/低速点。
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