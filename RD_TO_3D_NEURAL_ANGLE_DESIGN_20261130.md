# 从条件 RD 检出到真实三维点云：一对一神经测角（Learned DBF）与物理感知 RD-CVAE 设计方案

日期：2026-11-30  
状态：**Stage 1（条件 RD 检出）已完成全量留出评测。Stage 2 的两级 CVAE 已实现并启动训练。**

---

## 1. 背景与核心思路转型

毫米波雷达人体点云生成面临的核心难点，在于**难以精确模拟 16 通道复数基带回波的相位干涉**，从而无法依赖传统信号处理（如数字波束成形 DBF）从仿真回波中还原准确的三维方向。

此前在 `normal_zjr_people1_fast_move_bend_001`（200 帧）上的固定 GT RD 格测角对照实验（见 `RD_DETECTION_ANGLE_EXPERIMENT_20261126.md`）已定量揭示了这一瓶颈：

| 16 路复数 RD 来源（固定完全相同的 17,202 个真实 GT RD 格） | 方向误差中位数 | 同格 XYZ 误差中位数 | 同格 XYZ 误差 $\le 10\text{ cm}$ |
|---|---:|---:|---:|
| 实测 ADC 回放（校验链路） | $0.000016^\circ$ | $0.49\,\mu\text{m}$ | 99.55% |
| 旧版面元仿真 + DBF | $8.08^\circ$ | 17.9 cm | 20.63% |
| RF Genesis 物理仿真 + 地面反射 + DBF | $7.96^\circ$ | **16.9 cm** | **22.84%** |

由此确定**两阶段完全解耦路线（Learned CFAR + Learned DBF）**，绕开不可靠的复数回波仿真与传统 DBF：

1. **Stage 1（Learned CFAR，已实现并完成全量评测）**：训练时空条件 ResUNet `RadarRDDetector`，输入 SMPL 姿态、可见性与全网格 first-hit 物理初值 `RD_init`，预测 `128 × 128` 的校准检出概率图与检出格集合 `RD_pred`。
2. **Stage 2（Learned DBF，本文核心方案）**：不再将 `RD_pred` 压缩进全局 1024 维连续 AE 与 `32/64/128/256` 固定预算档的 Folding 解码器，而是利用**真实雷达点云与 RD 检出格严格一对一**的物理与数据性质，用深度学习在每个检出格上直接模拟测角，还原精确的三维点云 `XYZV`。

---

## 2. 物理与数据实证：严格一对一映射与三维离散格结构

### 2.1 为什么 RD 格到真实三维点云在实际上严格是一对一的？

1. **硬件/DSP 算法定义**：项目所用 Calterah 60.5 GHz 4T4R 雷达在 `PointCloudProcessor.estimate_points`（`radar_diffusion/fmcw.py`）中，对每个通过检出的 `(r_bin, v_bin)` 格执行两步单峰 DBF——先在方位角 $b \in [-80^\circ, +80^\circ]$ 取唯一 `argmax`，再固定该方位在俯仰角 $e \in [-80^\circ, +80^\circ]$ 取唯一 `argmax`。即**算法机制上每个检出 RD 格至多输出 1 个三维点**。
2. **全量实测核验**：在 2026-11-29 统一受试人留出划分（`single_person_smpl_holdout_20261129.json`，211 train / 21 val / 35 test）的全量训练集审计（`rd_detector_f6_c30_b16_20261129_coverage_audit.json`）中：
   - 共计 **211 条序列、315,536 帧、40,908,293 个原始有效实测点**；
   - 回投到 `128 × 128` RD 格后，总非空格数为 **40,908,293**；
   - **同帧同格多点比例 `multi_point_cell_fraction = 0.0`（严格为 0%）**，越界点数为 `0`；
   - 距离格最大取整残差 $1.44 \times 10^{-5}$ bin，多普勒格最大取整残差 $9.64 \times 10^{-6}$ bin。

### 2.2 角度离散采样格全量抽检与解析重建公式

2026-11-30 在服务器上对跨 `train / val / test` 共 **86 条序列（含全部 21 条 val 与 35 条 test）、586,910 个原始实测点**，相对逐序列标定原点 $\mathbf{o}_{\text{seq}} = (o_x, o_y, o_z)$（如 `2.404 m`、`2.275 m`、`2.233 m`）核验视线方向角：

- 位于雷达上方（$z \ge o_z$）的点数：**0**；
- 超出 $\pm 80^\circ$ 搜索范围的点数：**0**；
- 角度 $\theta_x = \arcsin((x - o_x)/R)$、$\theta_y = \arcsin((y - o_y)/R)$ 到整数度 $\{-80^\circ, -79^\circ, \dots, +80^\circ\}$ 的残差中位数仅 **$5.39 \times 10^{-5}$ 度**（最大 $1.30 \times 10^{-4}$ 度，属 CSV 六位小数打印精度）。

因此，一旦 Stage 1 给出检出格集合 $\{(r_i, d_i)\}_{i=1}^{N}$，最终三维点云的 4 个维度中已有 **2 个零误差解析锁定**，Stage 2 只需预测每个格子的二维有界方向正弦 $\mathbf{s}_i = (s_{x,i}, s_{y,i}) = (\sin\theta_{x,i}, \sin\theta_{y,i})$（满足 $s_{x,i}^2 + s_{y,i}^2 \le \sin^2 80^\circ$）：

$$
R_i = r_i \Delta r, \qquad V_i = (d_i - 64)\Delta v
$$

$$
\mathbf{x}_i = \mathbf{o}_{\text{seq}} + R_i \begin{bmatrix} s_{x,i} \\ s_{y,i} \\ -\sqrt{1 - s_{x,i}^2 - s_{y,i}^2} \end{bmatrix}
$$

其中 $\Delta r = 0.059765625\text{ m}$，$\Delta v = 0.0605307335\text{ m/s}$。相比将 RD 压入全局 1024 维 XYZV AE + 固定预算档解码器，直接逐格神经测角具有四项结构优势：

1. **斜距 $R$ 与多普勒速度 $V$ 100% 物理守恒**：不再经过全局瓶颈后靠 128-bin Doppler head 重新猜测速度（此前 AE 探针精确 bin 命中率仅 ~14.4%）；
2. **自然可变点数 $N$**：检出多少格即输出多少点（含空帧 0 点），摆脱 `32/64/128/256` 粗档位截断与人工重复补点；
3. **自由度减半且与雷达安装高度解耦**：模型只预测球壳上的二维单位方向，自动兼容 `2.233 / 2.275 / 2.404 m` 等不同序列标定原点；
4. **训练监督无需 Chamfer 匹配**：在所有 `GT_RD` 格上，每个格子都有唯一精确对应的真实方向标签 $\mathbf{s}_i^{\text{gt}}$，逐格一对一直接监督，梯度干净无匹配噪声。

### 2.3 核心概念辨析：「严格一对一」与「方向条件歧义」并不矛盾

讨论生成模型（尤其是 VAE / Flow）时，必须明确区分两个层面：

- **数量对应关系（Cardinality）是严格一对一的**：1 个激活 RD 格永远只生成 **1 个** 三维点，绝不会一个格子生出多个点。
- **缺失 16 路复数相位导致的方向条件不确定性（Directional Ambiguity）**：真实雷达靠 16 个天线通道的复数相位差区分回波来自左侧还是右侧；而神经网络的输入 `RD_pred` 只有标量格坐标 `(r_bin, d_bin)`，不含复数相位，只能通过当帧 SMPL 姿态反推这 **1 个点** 的方向。
  - **典型场景**：正对雷达做开合跳或双臂对称挥动时，左手腕与右手腕到雷达斜距同为 $R_i$、径向速度同为 $V_i$，两手同时落入同一个 `(r_i, d_i)` 格。真实雷达由于瞬时散射强弱差异，该格的唯一 DBF 主峰要么落在左手、要么落在右手（**二选一，仍只出 1 个点**）。
  - **为什么不能用普通确定性 MSE 回归**：面对 50% 左手 / 50% 右手的条件分布，确定性回归为最小化期望平方误差，会把这 **1 个点** 预测到两手正中间的**胸前空气**里；同理，在单侧躯干上，等斜距球壳切过的是一段 20~30 cm 的表面弧线，确定性回归会把局部聚团压成一条过度平滑的细线。
  - **生成潜变量的物理角色**：引入条件 VAE 的潜变量 $\mathbf{z}$（或条件 Flow 的噪声初值），相当于替模型补上了“未观测到的瞬时复相位/散射强弱抽签”——让这 **1 个点** 干净地落向左腕 **或** 右腕，并在同一强散射部位的相邻格之间保持符合真实 GT 的局部聚团形态。

---

## 3. Stage 1（`RadarRDDetector`）最新进展与全量留出评测

Stage 1 采用时空条件 2D ResUNet（`radar_diffusion/rd_detector.py`），在完整 `128 × 128` RD 平面上由 `SMPL + 可见性 + RD_init` 映射到校准检出概率图 `RD_pred`（含 `5 × 5` 可学习 `local_splat`、零速杂波凹口先验、`16 × 16` 全局空间自注意力、FiLM 条件调制与保校准损失）。

### 3.1 训练监控与早停决策
在 `single_person_smpl_holdout_20261129`（`stride=1`，315,536 个重叠训练片段，`batch_size=16`，约 19,721 步 = 1 epoch）上训练时：
- 验证指标在 **6k–15k 步（0.3~0.75 epoch）** 达到峰值（`best_f1.pt` @ 6k、`best_ap.pt` @ 10k、`best_loss.pt` @ 15k）；
- 进入第 2 个 epoch（15k → 31k 步）后，训练损失从 `1.868` 续降至 `1.586`，但未见受试人 `val (lzh)` 的损失从 `2.074` 反弹至 `2.202`、AP 从 `0.651` 降至 `0.629`，呈现明显跨受试人过拟合。因此于 31.1k 步提前终止，并基于已落盘的 `best_*.pt` 完成全量 `val / test` 评测。

### 3.2 全量留出评测结果（2026-11-30 实测）

- **全量 `val`（未见受试人 `lzh`，21 条序列，27,288 帧，GT 均值 144.6 格/帧）**：

| 权重 / 基线 | Val Loss | AP | 选定阈值 `t` | Exact P / R / **F1** (`sel_t`) | `±1` 格 Tol-1 **F1** (`sel_t`) | Top-K Exact / Tol-1 F1 | Range / Doppler / Sign TV |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RD_init` 直达基线 | — | — | — | 0.363 / 0.185 / **0.2454** | **0.4697** | — | — |
| `best_f1.pt` (6k) | 2.1148 | 0.6326 | 0.30 | 0.576 / 0.609 / **0.5918** | 0.7925 | 0.5862 / 0.7849 | 0.290 / 0.262 / 0.141 |
| `best_ap.pt` (10k) | 2.1080 | 0.6434 | 0.30 | 0.568 / 0.631 / **0.5976** | 0.7989 | **0.5940** / **0.7918** | 0.291 / 0.257 / 0.132 |
| **`best_loss.pt` (15k)** | **2.0676** | **0.6447** | **0.25** | 0.561 / 0.641 / **0.5981** | **0.8046** | 0.5904 / 0.7911 | **0.287 / 0.254 / 0.131** |

- **全量 `test`（未见受试人 `ljz` 17 条 + `sjy` 18 条 = 35 条序列，50,652 帧，GT 均值 126.6 格/帧；锁定 `val` 选出的 `best_loss.pt` 与 `t = 0.25` 单次评测）**：

| 口径 | 平均检出格/帧 | Exact P / R / **F1** | `±1` 格 Tol-1 P / R / **F1** |
|---|---:|---:|---:|
| `RD_init` 直达基线 | 72.6 | 0.3486 / 0.1998 / **0.2540** | 0.6781 / 0.3841 / **0.4904** |
| **`RadarRDDetector` (`t = 0.25`)** | **135.7** | **0.5537 / 0.5935 / 0.5729** | **0.8150 / 0.7479 / 0.7800** |
| `RadarRDDetector` (`adaptive Top-K`) | 108.1 | 0.6120 / 0.5224 / **0.5636** | **0.8541** / 0.6944 / **0.7660** |

  - 其他指标：`test AP = 0.6084`，`empty_frame_match = 0.9990`（序列宏 `0.9994`），`range_mass_tv = 0.3029`，`doppler_mass_tv = 0.2693`，`doppler_sign_tv = 0.1397`；两名未见测试受试人表现稳定（`ljz` 序列宏 Exact/Tol-1 = `0.5674 / 0.7735`；`sjy` = `0.5553 / 0.7801`）。

**对 Stage 2 的关键接口启示**：
1. 冻结 `best_loss.pt`（15k 步）与阈值 `t = 0.25` 即可产出稳定前端：**81.5% 的预测检出格落在真实回波 `±1` 格内**，且平均点数（135.7）紧贴真实 GT（126.6）。
2. `RadarRDDetector.forward(..., return_features=True)` 已直接提供全分辨率 `rd_features [B, F, 48, 128, 128]`；但由于 Detector 内部用 4 个 query 把 SMPL 条件全局池化成单一帧向量做空间均匀 FiLM，**`rd_features` 本身不含精细三维方位对应**，Stage 2 必须直接重新接入未池化的 SMPL 三维表面与关节几何。
3. `rd_init` 的预存 3D 锚点 `init_anchors` 在**纯地面反射格上默认全为 `(0, 0, 0, 0)`**，Stage 2 读取时必须以 `direct_occupancy > 0.5` 过滤；同时对空帧保护需防止 `probs.sum()` 底噪累加导致误检出 1 个点。

---

## 4. 关于「用 VAE 思想处理 RD 图」的物理分析

在设计 Stage 2 测角器时，我们重点讨论了：**能否借用图像 VAE 的思想，让 RD 单元像图像像素一样相互交互，并单次前向解码出整帧三维点云？**

### 4.1 为什么不能把 `(R, D)` 图直接当普通 2D 图像做卷积 VAE？

普通图像的 `(H, W)` 两轴均为欧氏空间坐标，而 RD 图的 `(R, D)` 轴具有截然不同的物理含义：

1. **`R` 轴仅表示球面半径，不决定球面方位**：同一 `r_bin` 对应以雷达为球心、半径 $R$ 的整张下半球壳，相距 1 米的不同部位可以落在同一 `R` 行或相邻 `R` 行。
2. **`D` 轴是径向速度投影，不是空间坐标轴**：
   - **空间相邻但 `D` 相距极远（同肢体断裂）**：快速挥臂或踢腿时，肩 $\to$ 肘 $\to$ 腕在三维空间连续相邻，但径向速度可从 `0.1 m/s` 跨到 `2.5 m/s`，在 `D` 轴上横跨 30~40 列。标准 `3 × 3` 卷积或局部窗口无法连通同一肢体。
   - **`(R, D)` 紧邻但空间相距极远（异肢体错混）**：左手远离雷达（`R=2.10 m, v=+0.50 m/s`）与右小腿远离雷达（`R=2.16 m, v=+0.56 m/s`）在 RD 图上是紧邻像素 `(35, 72)` 与 `(36, 73)`。若采用图像 VAE 的 2D 下采样（如 `128 → 16`）再双线性插值上采样输出角度图，会把左手和右腿的角度强行混合，在半空制造鬼影点。
3. **`D` 轴唯一合法的局部耦合尺度**：仅在 **`±1~2` 格的信号处理点扩散函数（PSF）尺度**内成立——同一个强散射体经 Hamming 窗展宽与帧内微多普勒会在 `(r±1, d±1)` 形成小簇相连格；超出 2~3 格后，`D` 仅作为去人体上检索对应运动部位的**运动学匹配钥匙**，绝不能当作空间邻近度量。

### 4.2 正确的物理建模方式：剥离长程 `D` 假定，用「球壳 + 人体三维中继 + 窄 PSF」构建交互

因此，用 VAE 思想做 RD 单元交互完全可行且非常契合，只需做两项关键改造：

1. **只在激活检出单元上建图，不做全图 2D 下采样插值**：每帧 16,384 个格中 99.2% 是空白背景，只对检出的 $N \approx 130$ 个有效 RD 单元建立交互图，彻底消除背景稀释和跨部位上采样插值伪影。
2. **用两种物理合法的“桥”替代 2D 像素卷积**：
   - **桥 1：SMPL 三维人体部位中继（`RD Cell ↔ 3D Body Tokens ↔ RD Cell`）**  
     将当帧 48 个表面区域 + 24 个关节（共 $M = 72$ 个三维部位锚点）按本序列真实标定原点 $\mathbf{o}_{\text{seq}}$ 精确换算到球面坐标 $(R_m, \mathbf{d}_m, V_m, \cos\theta_m, a_m)$（并可附加 `Z=0` 地面一次镜像路径的 $(R_m^{\text{gnd}}, V_m^{\text{gnd}})$）。RD 单元以硬球壳距离 $|R_i - R_m|$ 和软径向速度差 $|V_i - V_m|$ 与部位 tokens 交互并汇聚回传：同一条挥动手臂上的肘部格（`d=76`）和腕部格（`d=96`）即使 `D` 相差 20 列，也通过挂在同一手臂部位上实现长程协同；而紧邻的左手格与右腿格因挂在不同肢体上而自然隔离。
   - **桥 2：物理分解的单元间直接注意力（`Cell ↔ Cell`）**  
     注意力偏置拆分为三个物理正交项，**绝不使用各向同性的 $\Delta r^2 + \Delta d^2$**：
     - 连续球壳径向差 $|R_i - R_j|$；
     - **窄门控旁瓣 PSF 核** $K_{ij}^{\text{psf}} = \exp\!\big(-(\Delta r_{ij}^2 + \Delta d_{ij}^2)/(2\sigma_{\text{psf}}^2)\big)$（$\sigma_{\text{psf}} \approx 1.2$ 格，超出 `±2` 格迅速归零，不强行建立长程 `D` 关联）；
     - **两阶段严格定义的三维邻近度**（见 §4.3）。

### 4.3 关键数学细节：消歧前与消歧后「三维邻近度」的严格定义

在设计单元间三维邻近偏置时，必须避开一个隐蔽漏洞：**在潜变量 $\mathbf{z}$ 尚未打破对称歧义之前，不能先对候选部位方向取加权平均作为该格的粗估三维点**。

- **为什么单点初估均值有漏洞？**  
  若按 $(R_i, V_i)$ 匹配度算出单元 $i$ 对 72 个人体部位的软归属权重 $\mathbf{w}_i \in \Delta^{71}$：
  $$
  w_{im} = \operatorname{softmax}_m \!\left(-\frac{(R_i - R_m)^2}{2\sigma_R^2} - \frac{(V_i - V_m)^2}{2\sigma_V^2} + \log(a_m + \epsilon)\right)
  $$
  对于左右手对称双峰格（$w_{i,\text{左手}} \approx 0.5,\; w_{i,\text{右手}} \approx 0.5$），若直接算单点平均方向 $\tilde{\mathbf{d}}_i \propto \sum_m w_{im}\mathbf{d}_m$，初估点 $\tilde{\mathbf{x}}_i = \mathbf{o}_{\text{seq}} + R_i\tilde{\mathbf{d}}_i$ 会落到两手正中间的胸口前，进而与无关的胸口格 $j$ 算出近乎为 0 的假三维距离。

- **严密的两阶段定义**：

| 阶段 | 方向是否已消歧 | 单元间三维邻近关系的严格定义 | 物理作用 |
|---|---|---|---|
| **编码 / 先验阶段**<br>（采样 $\mathbf{z}$ 前） | **否** | **期望部位三维邻近核**：<br>$K_{ij}^{\text{body-3D}} = \mathbf{w}_i^\top \mathbf{G} \mathbf{w}_j \in [0, 1]$，<br>其中 $G_{mn} = \exp\!\big(-\|\mathbf{p}_m - \mathbf{p}_n\|_2^2 / (2\ell_{\text{3D}}^2)\big)$，$\ell_{\text{3D}} \approx 0.15\text{ m}$ | 不对方向取均值：双峰挥手格（0.5 左手 + 0.5 右手）与胸口格内积 $\approx 0$；同肢体跨 `D` 格因 $\|\mathbf{p}_m - \mathbf{p}_n\|$ 小而自然连通；同 `(R, D)` 异肢体格因距离远而隔离 |
| **解码精修阶段**<br>（采样 $\mathbf{z}$ 后） | **是** | **球壳三维弦长距离**：<br>解码第 1 层已结合 $\mathbf{z}$ 输出消歧初估方向 $\hat{\mathbf{d}}_i^{(1)}$，投回半径 $R_i$ 球壳得 $\hat{\mathbf{x}}_i^{(1)} = \mathbf{o}_{\text{seq}} + R_i \hat{\mathbf{d}}_i^{(1)}$；<br>$d_{ij}^{(1)} = \|\hat{\mathbf{x}}_i^{(1)} - \hat{\mathbf{x}}_j^{(1)}\|_2 = \sqrt{R_i^2 + R_j^2 - 2 R_i R_j (\hat{\mathbf{d}}_i^{(1)} \cdot \hat{\mathbf{d}}_j^{(1)})}$ | 在同心球壳上直接度量真实米制距离，供解码第 2 层对同一散射部位周围的检出格协同精修局部聚团形态与法向外浮偏移 |

---

## 5. Stage 2 神经测角模型实现方案

我们在**完全共享的数据底座与物理条件编码器**之上，整理出两条具体可实现的 Stage 2 模型方案：**方案 A（物理感知 RD-CVAE，单步直出，对应本轮 VAE 讨论主线）** 与 **方案 B（2D 球壳方向联合 Flow，多步迭代对照）**。

### 5.1 共享数据底座与零缓存重建设计

无需重新构建耗时的离线大缓存，直接复用已验证的 `single_person_smpl_holdout_20261129/training` 与 `rd_first_hit_compact_holdout_20261129`：

- **一对一真实角度标签对齐**：从训练缓存的原始 `attributes[N, 4]`（未重采样实测 `XYZV`）与 `radar_origin_m` 在预加载阶段即时换算每个 `gt_cell` 对应的整数度索引 `(bx_idx, by_idx) ∈ [0..160]^2`（`uint8` 存储）及连续正弦目标 $\mathbf{s}_i^{\text{gt}} = (\sin\theta_{x,i}, \sin\theta_{y,i})$。全量 211 条训练序列 4,090 万个点仅额外占用 **约 78 MiB** 内存。
- **精确原点 SMPL 几何重算**：原缓存 `surface_features` 的部分相对特征基于旧固定 `z = 2.1 m`；模块内部直接取 `world_pos = local_xyz * xyz_scale + Th` 与 `world_vel`，结合本序列真实 `radar_origin_m` 在 GPU 上解析重算 48 表面区域 + 24 关节的真实 $(R_m, V_m, \mathbf{d}_m, \cos\theta_m)$ 及 `Z = 0` 地面镜像路径特征。
- **零泄露上下文与 `±1` 格偏移鲁棒训练**：
  - 全程以 `eval()` / `no_grad()` 实时调用冻结的 `RadarRDDetector`（`best_loss.pt`，21M 参数，batch 16 前向约 15 ms），提取 `probs` 与 `rd_features [B, F, 48, 128, 128]` 供测角器按格索引，**绝不将 `rd_gt` 掩码作为输入特征**；
  - 读取 `rd_init` 预存 3D 锚点时严格按 `direct_occupancy > 0.5` 掩码过滤；
  - 训练期对约 `20%` 的正样本查询格施加向其 `±1` 邻域内高置信 `RD_pred` 格的坐标扰动 $(r_i + \delta r, d_i + \delta d)$（监督目标取同一真实三维点在新斜距 $R'_i$ 球壳上的方向），使推理期 `81.5%` 的 `±1` 格命中也能高保真还原到对应身体部位。

---

### 5.2 方案 A：物理感知 RD 单元条件 VAE（`RadarRDAngleCVAE`）

```mermaid
flowchart TD
    IN["冻结 Stage 1 (best_loss.pt) 输出：检出格集合、probs 与 rd_features"] --> ENC["物理条件编码器：Cell 与 72 SMPL 球面部位中继 + 单元间物理分解注意力"]
    SMPL["SMPL 48 表面 + 24 关节 + 可见性（按本序列真实 radar_origin 精确重算）"] --> ENC
    ENC --> PRIOR["条件先验网 p_theta(z_body, z_cell | Cond)"]
    GT["训练期真值：GT_RD 逐格一对一真实球面方向 s_gt"] --> POST["后验编码器 q_phi(z_body, z_cell | s_gt, Cond)"]
    ENC --> POST
    POST -. "训练期 KL_free-bits(q_phi || p_theta)" .-> PRIOR
    PRIOR --> Z["两级物理潜变量：部位级 z_body（跨 D 共享）+ 格级 z_cell（局部散布）"]
    POST --> Z
    Z --> DEC1["解码第 1 层（消歧）：结合潜变量与部位中继，输出初估球壳方向与坐标"]
    ENC --> DEC1
    DEC1 --> DEC2["解码第 2 层（聚团精修）：以球壳三维弦长距离 + 窄 PSF 核交互，输出残差修正"]
    DEC2 --> OUT["球壳解析重建（可选 1° 采样格吸附）：x_i = o_seq + R_i * d(s_hat_i), V_i"]
```

1. **端到端张量规格与前向链路（以 6 帧片段、批大小 $B$、单帧最大补齐检出格数 $N$ 为例）**：

| 模块 | 输入张量与物理字段 | 核心运算 | 输出张量 |
|---|---|---|---|
| **SMPL 球面几何编码器** | `surface_features[B,F,48,22]`、`physics_region_features[B,F,48,13]`、`joint_features[B,F,15,24,17]`、`center[B,F,3]`、`radar_origin[B,3]` | 按 `radar_origin` 精确重算 72 个部位的 $(R_m, V_m, \mathbf{d}_m, \cos\theta_m, a_m)$ 及 `Z=0` 镜像 $(R_m^{\text{gnd}}, V_m^{\text{gnd}})$，线性投影 + 30 帧时序上下文融合 | `body_tokens [B, F, 72, C]` 及 `body_geom`（含 `72×72` 真实 3D 邻近矩阵 $\mathbf{G}$） |
| **检出格初始化** | 检出格 $(r_i, d_i)$、`probs(r_i, d_i)`、`rd_features[B,F,48,128,128]`、过滤后 `init_anchors`（仅 `direct_occupancy=1`） | 拼接解析 $(R_i, V_i)$、傅里叶编码、局部 `rd_features` 与直达锚点指示，得到初始单元表征与 72 部位软归属 $\mathbf{w}_i$ | `cell_tokens [B, F, N, C]`、`cell_mask [B, F, N]`、`W [B, F, N, 72]` |
| **物理条件编码器**（2 层） | `cell_tokens`、`body_tokens`、$\mathbf{w}_i$、$\mathbf{G}$ | 每层交替执行：① `Cell ↔ Body` 球壳–速度中继交叉注意力（带 $|R_i - R_m|, V_i - V_m$ 偏置）；② `Cell ↔ Cell` 物理分解自注意力（偏置为 $|R_i - R_j|$、窄 PSF 核 $K_{ij}^{\text{psf}}$、期望部位三维核 $K_{ij}^{\text{body-3D}} = \mathbf{w}_i^\top \mathbf{G} \mathbf{w}_j$） | 条件表征 `h_cell [B, F, N, C]`、`h_body [B, F, 72, C]` |
| **条件先验 $p_\theta$ / 后验 $q_\phi$** | 先验只读 `h_cell, h_body`；后验额外注入 `GT_RD` 一对一真实方向 $\mathbf{s}^{\text{gt}} [B, F, N, 2]$ 与 $\mathbf{x}^{\text{gt}}$ | 经部位聚合槽（$K_{\text{body}} = 12$）+ 跨 6 帧 1D 时序注意力输出部位潜分布；逐格输出局部潜分布 | $\mathbf{z}_{\text{body}} [B, F, 12, d_z]$、$\mathbf{z}_{\text{cell}} [B, F, N, d_z]$（默认 $C=192$，$d_z=8 / 4$） |
| **两阶段物理感知解码器** | `h_cell, h_body`、采样的 $\mathbf{z}_{\text{body}}, \mathbf{z}_{\text{cell}}$ | **第 1 层（消歧）**：$\mathbf{z}_{\text{body}}$ 广播回 `Body` 中继并融合 $\mathbf{z}_{\text{cell}}$，经 `tanh` + 圆盘投影输出消歧初估方向 $\hat{\mathbf{s}}^{(1)}$ 及球壳三维点 $\hat{\mathbf{x}}^{(1)}$；<br>**第 2 层（聚团精修）**：以精确球壳弦长 $d_{ij}^{(1)} = \|\hat{\mathbf{x}}_i^{(1)} - \hat{\mathbf{x}}_j^{(1)}\|_2$ 与窄 PSF 核做 `Cell ↔ Cell` 注意力，预测残差 $\Delta\hat{\mathbf{s}}$ | 最终方向 $\hat{\mathbf{s}} [B, F, N, 2]$，解析还原 $\hat{\mathbf{x}}_i = \mathbf{o}_{\text{seq}} + R_i \mathbf{d}(\hat{\mathbf{s}}_i)$ 与 $V_i$ |

2. **两级物理潜变量设计**：
   - **部位/帧级潜变量 $\mathbf{z}_{\text{body}} \in \mathbb{R}^{K_{\text{body}} \times d_z}$**（例如对应头、躯干、四肢上下段共 $K_{\text{body}} = 10\sim 12$ 个语义部位槽位，每槽 $d_z = 8$）：**跨整个 `D` 轴共享**，表达该部位在这一帧的整体散射主导分支（如对称肢体选左/选右）与整体法向外浮偏置，使同一条挥动手臂跨 30 列 `D` 的所有检出格协同一致；
   - **逐检出单元潜变量 $\mathbf{z}_{\text{cell}} \in \mathbb{R}^{N \times d_z}$**（$d_z = 4\sim 8$）：表达单个 `(r_i, d_i)` 格内的角闪烁与局部团块厚度；采样后进入解码第 2 层经窄 PSF 核与球壳三维弦长距离交互耦合，避免各格独立抖成散沙。
3. **训练损失与防后验坍缩机制**：
   $$
   \mathcal{L}_{\text{CVAE}} = \underbrace{\frac{1}{|M|}\sum_{i} R_i^2 \big\|\mathbf{d}(\hat{\mathbf{s}}_i) - \mathbf{d}(\mathbf{s}_i^{\text{gt}})\big\|_2^2}_{\text{严格等于世界坐标三维 MSE } \|\hat{\mathbf{x}}_i - \mathbf{x}_i^{\text{gt}}\|_2^2} + 0.25\,\mathcal{L}_{\text{coarse}}\!\big(\hat{\mathbf{s}}^{(1)}, \mathbf{s}^{\text{gt}}\big) + \beta(t)\,\text{KL}_{\text{free-bits}}\!\big(q_\phi \,\|\, p_\theta\big)
   $$
   - 采用线性 **KL Warmup** + **Free-bits 下限**（每潜维保留 $\lambda_{\text{free}} \approx 0.15\text{ nat}$ 免罚额度），防止 $\text{KL} \to 0$ 退化成确定性均值回归；
   - **跨帧一致性**：在 6 帧片段内，部位潜变量 $\mathbf{z}_{\text{body}}$ 经轻量跨帧 1D 时序注意力交互，保持连续帧的散射形态连贯；
   - **推理方式**：单次前向采样 $\mathbf{z} \sim p_\theta$ 即可直出整帧三维点云（毫秒级）；同时支持切换 $\mathbf{z} = \boldsymbol{\mu}_\theta$（主模态诊断）与多次采样 $\mathbf{z} \sim p_\theta$（集合级分布评测）。

---

### 5.3 方案 B（对照方案）：检出格集合 2D 球壳方向联合 Flow Matching（`RadarRDAngleFlow`）

保留同一套 SMPL 球面几何底座与物理分解注意力主干，仅将「CVAE 潜变量单步解码」替换为「检出格二维正弦圆盘上的条件流匹配」：

- **流状态与目标**：在有界二维正弦圆盘 $\mathbb{D}$ 上定义线性概率路径 $\mathbf{s}_i^{(\tau)} = (1 - \tau)\boldsymbol{\epsilon}_i + \tau \mathbf{s}_i^{\text{gt}}$（$\tau \in [0, 1]$），监督一对一速度场目标 $\mathbf{u}_i^* = \mathbf{s}_i^{\text{gt}} - \boldsymbol{\epsilon}_i$，并按斜距尺度加权 $w_i = (R_i / 2.0)^2$ 对齐世界坐标三维误差。
- **实时三维试探点反馈**：在流积分每一步 $\tau$，将当前 $\mathbf{s}_i^{(\tau)}$ 实时投回半径 $R_i$ 球壳得到当前三维试探点 $\mathbf{x}_i^{(\tau)} = \mathbf{o}_{\text{seq}} + R_i \mathbf{d}(\mathbf{s}_i^{(\tau)})$；前期（$\tau \approx 0$）依赖 $(|R_i - R_m|, V_i - V_m)$ 锁定候选部位，后期（$\tau \to 1$）直接利用试探点到 SMPL 表面与相邻检出格的三维距离完成局部聚团精修。
- **推理**：8 步 Heun 积分（状态维度仅 $N \times 2$），末端可选 `1°` 采样格吸附。

### 5.4 方案 A 与方案 B 对比

| 维度 | 方案 A：物理感知 `RadarRDAngleCVAE` | 方案 B：2D 球壳方向联合 `RadarRDAngleFlow` |
|---|---|---|
| **推理耗时** | **1 次前向直出**（最快） | 需 8 步 Heun 积分（仍很快，因状态仅 $N \times 2$） |
| **多峰与聚团表达** | 靠两级潜变量 $(\mathbf{z}_{\text{body}}, \mathbf{z}_{\text{cell}})$ + 两阶段球壳解码；需合理设置 $\beta$ 与 free-bits | 连续概率流天然拟合任意多峰与聚团，无 KL 权衡负担 |
| **可解释性** | **显式物理瓶颈**：可分离查看部位潜变量与格级潜变量的作用，可切换确定性均值与随机采样 | 隐式 ODE 轨迹，需看采样统计分布 |
| **实现复用度** | 两者共享 90% 的数据加载、SMPL 球面重算与物理分解注意力模块，可同主干消融 | 同左 |

---

## 6. 工程落地与两级评测验收口径

所有代码作为独立新模块落地，**不修改现有卡 0 正在运行的连续 XYZV AE 与 Latent Flow 代码**：

- `radar_diffusion/rd_angle_data.py`：复用现有缓存实现零重建 `GT_RD ↔ (bx, by, sx, sy)` 一对一加载、逐序列 `radar_origin` 精确 SMPL 球面几何与 `Z=0` 镜像特征重算；
- `radar_diffusion/rd_angle_model.py`：实现共享的物理分解注意力主干、两级潜变量 `RadarRDAngleCVAE`（及可选 `RadarRDAngleFlow` 对照头）与球壳 / `1°` 采样格解析解码器；
- `radar_diffusion/train_rd_angle.py` 与 `radar_diffusion/evaluate_rd_angle.py`：支持 `--preload-data`、单卡/DDP 训练、离线全量验收；
- `tests/test_rd_angle.py`：覆盖球壳正反投影亚毫米精度、无 `rd_gt` 泄露、空帧与变长掩码、`direct_occupancy` 过滤及小规模训练恢复回归。

### 两级验收标准（严格遵循 `EVALUATION_STANDARD.md`）

1. **第一关：Oracle `GT_RD` 同格测角基准（隔离测角器本身精度）**  
   输入真实 `GT_RD` 格坐标（特征仍仅来自冻结 `RadarRDDetector` 与 SMPL），按同帧同格配对报告方向角误差中位数、同格 XYZ 误差中位数 / P95 及 $\le 10\text{ cm}$ 命中率，直接对照：
   - RF Genesis 模拟 DBF：`16.9 cm` 中位误差 / `22.84%`（$\le 10\text{ cm}$）；
   - `RD_init` 同格几何均值：`20.4 cm`（val） / `18.0%`（$\le 10\text{ cm}$）。
2. **第二关：端到端 `RadarRDDetector (best_loss.pt, t=0.25) + Neural DBF → XYZV` 自主生成评测**  
   在 `single_person_smpl_holdout_20261129` 的 `val (lzh)` 与留出 `test (ljz, sjy)` 上，完全不使用 `GT_RD` 掩码，采用多次随机采样、序列宏统计，全面对照卡 0 的「1024D 连续 XYZV AE + 模拟 RF Top-128 Latent Flow」基线：
   - **位置与覆盖**：`F1@5cm / 10cm`、`Chamfer` 及双向尾部 `chamfer_top5/10/20pct`；
   - **GT 参照非均匀密度（不奖励均匀化）**：固定世界网格 `voxel_mass_tv_5/10/20cm`、`neighbor_fraction_w1_5/10/20cm`；
   - **点数与空帧**：点数 MAE / Bias、空帧匹配率；
   - **多普勒与联合分布**：`velocity W1`、`sign_mass_tv`、`region × velocity TV`、`xyzv_mass_tv_10cm`；
   - **集合级与随机性诊断**：按 `set_level_v2` 报告参考带 `band_ratio`、条件内离散度及 `unmatched 1-NNA-CD`（检验 CVAE 潜变量是否产生真实的跨采样多样性而无模式坍缩）。

### 首版运行配置

首轮使用新版划分上的 Stage 1 RD 缓存和已做全量留出评测的 `best_loss.pt`，固定阈值为 0.25。新版划分为 211/21/35 条序列，正式训练使用预载、单卡 batch size 8，预算 60,000 步。训练以真实 `GT_RD` 格逐格对齐。验证从条件先验采样，分别报告真实格的测角误差和冻结检出器预测格上的端到端表现。

实现中每个 6 帧片段共享 12 个部位潜变量槽。逐格潜变量进入第二层，约束方向修正不超过 4°，并满足 DBF 的下半球和两轴方向限幅。冻结检出器的格特征先做逐格归一化，另保留对数强度。粗方向从同格直达锚点或按斜距和速度筛选出的 SMPL 候选初始化，再用部位潜变量与上下文预测修正。

训练入口 `python3 -m radar_diffusion.train_rd_angle` 支持 `--mode deterministic`、`--mode body`、`--mode two_level` 和 `--resume last.pt`。离线入口 `python3 -m radar_diffusion.evaluate_rd_angle` 支持 `--oracle-only`、`--max-clips 0` 和多次先验采样。
