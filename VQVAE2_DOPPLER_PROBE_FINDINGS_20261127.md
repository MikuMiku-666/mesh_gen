# VQVAE2 多普勒头诊断与 doppler_weight 快筛（2026-11-27）

对象：`runs/vqvae2_f6_c30_ae_vector1024_xyzv_free32_b8_gpu0_20261127`（连续向量 AE，`latent_mode=continuous_vector`、`vector_dim=1024`、free32、batch 8、`--doppler-weight 0.02`、650400 步、budget-aug；目录名带 gpu0，2026-11-27 14:23 UTC 起实际在卡1续训，PID 3826619，~4.3 step/s）。所有时间为服务器 UTC。

多普勒头结构：每生成点输出 128 bin 分类（bin 宽 0.0605 m/s，±3.87 m/s，`radar_diffusion/fmcw.py` 的 SLOW 网格）；监督是软双向 XYZ 匹配 NLL（`radar_diffusion/vqvae2.py` `_doppler_nll`，匹配带宽 0.03 m，匹配不回传 XYZ 梯度）；验证/评测从预测分布采样取速度（`doppler_velocity`，multinomial），不是 argmax。

问题：日志里只有分布级 `xyzv` 指标，没有逐点"准确率"；以及用户假设"权重 0.02 太低，加大是否有改善"。

## 1. 日志级指标（validation.jsonl）

**坑**：step < 68k 的行的 `xyzv` 段是旧代码 `summarize` bug 写入的空间指标副本，**无速度指标**；速度指标仅 step ≥ 68k 有效（08:52 在 67k resume 时带了 `evaluate_vqvae2.summarize(metric_keys=...)` 修复）。

step 213k（overall / sequence_macro 基本一致）：

| 指标 | 值 | 说明 |
|---|---|---|
| velocity W1 | 0.240 m/s | 逐帧池化，采样口径 |
| abs velocity W1 | 0.179 m/s | |
| sign mass TV | 0.160 | 三分类（<−0.2 / \|v\|≤0.2 / >0.2）|
| region×velocity TV | 0.462 | 条件级联合分布，主要差距 |
| range×velocity TV (25cm) | 0.362 | |
| xyzv mass TV (10cm) | 0.703 | |

边缘分布大致对齐：static 0.437 vs 0.391、\|v\| p50 0.333 vs 0.435、p95 1.287 vs 1.252。自 68k 起各指标基本平台期。

## 2. 逐点准确率探针

**方法**：与训练 NLL 相同的软双向匹配口径——每个预测点对帧内 GT 点做 softmax 匹配（权重 ∝ exp(−½(d/0.03)²)），在该匹配下统计：精确 bin 命中（argmax bin 落在软匹配目标内）、符号 3 分类准确率、软匹配期望 |Δv|、NLL（pred→ref 与 ref→pred）、预测分布熵/pmax/std；另配基线：全局边缘众数、从全局边缘随机采样、均匀、零速。cohort 与验证完全相同（config.json 的 validation_indices，128 clips / 768 帧），只读、GPU 峰值 0.4 GiB、约 30–90 s。

step 214k（best_reconstruction.pt）/ 218k（last.pt）：

| 指标 | 值 | 基线 |
|---|---|---|
| 符号 3 分类（argmax） | 66.3% / 65.7% | 全局众数 46.7% / 44.4%；边缘随机 34.6% / 34.4%；均匀 33.3% |
| 精确 bin ±3cm/s（argmax） | 14.4% / 13.5% | 众数 10.1% / 9.4%；边缘随机 ~4%；均匀 0.8% |
| 软匹配 \|Δv\| | 0.307 / 0.321 m/s | 零速 0.441 / 0.474；边缘众数 0.445 / 0.477 |
| NLL（pred→ref / ref→pred） | 2.99/3.22 / 3.05/3.23 | 仅边缘预测 3.61 / 3.68；均匀 4.85 |
| 预测分布熵 / pmax | 3.07 / 0.131；3.18 / 0.119 | 均匀上限 4.85 |
| argmax 平均 \|v\| vs GT | 0.268 vs 0.529；0.303 vs 0.529 m/s | argmax 低估速率（分布宽、众数居中）|
| 最近 GT 硬匹配（距离 3.7 cm） | 符号 67.1% / 66.3% | 与软匹配口径接近 |

按预算递减：exact/sign 从 32 点的 22%/76–78% 降到 256 点的 10–11%/60–62%。采样口径（与 W1 一致）比 argmax 低：exact ~7.7–8.5%、sign ~56–57%。

## 3. NLL 分解：地板 vs 可压低 KL

NLL = 软匹配目标熵（**地板**，由当前 XYZ 匹配质量决定，与 doppler 权重无关）+ KL(目标‖预测)（**更强训练可压低**）。

step 231k（last.pt）：

| 分量 | 全部点 | 移动点（54%，\|v\|>0.2）|
|---|---|---|
| NLL 总计 | 3.01 | 3.51 |
| 地板（软匹配目标熵） | 1.18 | 1.52 |
| KL（可压低） | 1.83（61%）| 1.99 |
| 符号 argmax 天花板 | 87.6% | 83.1% |

模型符号 66.8% vs 天花板 87.6%（+20.8pt）；wp 平均有效邻居 8.2。**注意**：早前"NLL≈帧直方图 oracle（3.105）→ 接近饱和"的判断是量级巧合；正确的地板是 1.18，头部远未到匹配口径上限。地板由当前 XYZ 质量决定（最近 GT 距离 3.7 cm）。

## 4. doppler_weight 快筛（0.05 / 0.10，各 +5k 步）

**方法**：拷贝 last.pt@234k 到 `/root/dw_probe/init.pt`，生成 `init_dw005.pt`/`init_dw010.pt`（**只改副本 `identity.model.doppler_weight`**）；CLI 传同值 + 新 `--output` + `--resume` 续训。identity 校验由此通过，optimizer/sampler/LR 调度状态全部延续，探针与主 run 从同一分叉点按相同 step 对齐、数据顺序相同。两探针并行在卡0，主 run（0.02）在卡1继续，不受影响。

| checkpoint | 训练权重 / 步数 | 精确 bin | 符号 | \|Δv\| | val NLL |
|---|---|---|---|---|---|
| init | 0.02 @234k | 14.28% | 66.93% | 0.300 | 3.097 |
| dw005 | 0.05，+5k → 239k | **15.28%** | **68.30%** | **0.295** | 3.100 |
| dw010 | 0.10，+5k → 239k | 13.83% | 66.82% | 0.312 | 3.098 |
| canonical 对照 | 0.02，+8k → 242k | 14.58% | 67.05% | 0.301 | 3.082 |

val NLL 曲线（235k–239k，含 recon 与 F1@128）三条完全重叠（3.09–3.11，噪声 ±0.02）；recon ~0.065、F1@128 ~0.949 均无变化（加权无空间副作用，但也无速度收益）。

**结论**：
1. **val NLL 对权重完全不敏感**——0.05/0.10 与 0.02 对照重叠；权重的直接目标没有移动。
2. **无剂量响应**：0.05 有 +1.4pt 符号小移动（对照漂移 +0.1pt），0.10 反而略差；量级在噪声边缘，不构成可靠证据。
3. **结构性瓶颈证据增强**：0.10 时 doppler 项（0.10×3.1≈0.31）已是 recon（0.065）的 5 倍仍压不动 NLL → head 的输入特征（为重建优化的 decoder trunk）携带不了更多速度信息，加大梯度只是在饱和项上白费。
4. **不建议为 doppler_weight 开 650k 正式消融**。

## 5. 后续方向（若继续追多普勒准确率）

可学空间确实存在（KL 1.83 nat、符号天花板 87.6%），但权重拿不到它。候选：
- **结构**：doppler head 独立特征分支或更高容量，而非共享重建特征；
- **目标构造**：软匹配 wp 平均混合 ~8 个 GT 邻居（0.03 m 带宽），该混合目标的不确定性可能是主要天花板——匹配带宽消融比权重消融更值得做；
- **接受现状**：分布级指标（sign TV 0.16、边缘对齐）已可用；KL 在长训练中自然缓降（canonical 160k 步降 ~0.2）。

局限：5k 步短筛不能完全排除长期累积效应；地板随 XYZ 质量变化；region×velocity TV 混有 XYZ 放错区域的成分，加强 doppler 未必降它。

## 6. 复现

- 探针已固化为 `tools/probe_doppler.py`（逐点准确率 + 基线 + NLL 分解，一次前向全产出；数值已与本文各表核对一致），用法与口径说明见 [tools/DOPPLER_PROBE.md](tools/DOPPLER_PROBE.md)：
  `CUDA_VISIBLE_DEVICES=0 python3 tools/probe_doppler.py --run <run_dir> --cache data_cache/single_person_smpl_holdout_20261116/training --checkpoints last.pt best_reconstruction.pt`。
- 快筛启动：`setsid nohup env CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -u -m radar_diffusion.train_vqvae2 <原参数> --doppler-weight 0.05 --output /root/dw_probe/dw005_20261127 --resume /root/dw_probe/init_dw005.pt > log 2>&1 &`（改副本 identity 的方法见 tools/DOPPLER_PROBE.md 末节）。
- 产物（约 1.2 GB，可删）：`/root/dw_probe/{init.pt,init_dw005.pt,init_dw010.pt,dw005_20261127/,dw010_20261127/,eval_*.json,dw005.log,dw010.log}`。
- 遵循 AGENTS.md：全程只读检查 + 用户明确批准后才启动/停止探针与训练；canonical run 与其输出目录未被修改。
