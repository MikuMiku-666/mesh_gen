# Doppler 探针工具（probe_doppler.py）

`tools/probe_doppler.py` 对带多普勒头的 VQVAE2 checkpoint 做**只读**诊断：在与训练 NLL 完全相同的软双向 XYZ 匹配口径下，给出逐点准确率、边缘基线、NLL 地板/KL 分解和预测分布诊断。一次前向（验证同 cohort，128 clips / 768 帧）同时产出全部指标；GPU 峰值 ~0.4 GiB，服务器上每个 checkpoint 约 30–180 s（含 preload 与 PPU RTC 编译）。

背景与结论见 [VQVAE2_DOPPLER_PROBE_FINDINGS_20261127](../VQVAE2_DOPPLER_PROBE_FINDINGS_20261127.md)。

## 为什么不用"最近 GT 速度标签"算准确率

生成点与 GT 点没有物理一一对应，逐点硬匹配会把 XYZ 误差和速度误差混在一起。工具的主口径与 `radar_diffusion.vqvae2._doppler_nll` 一致：每个预测点对帧内全部 GT 点做 softmax 匹配（权重 ∝ exp(−½(d/0.03 m)²)，d 用 `xyz_scale` 还原为米），在该匹配下统计命中与偏差。最近 GT 硬匹配（`nearest_gt`）只作参考列。日志/评测的 W1、sign TV 用的是**从预测分布采样**的速度；工具同时报 argmax 与 sampled 两种口径（`--` 见下），argmax 是点估计上界、sampled 与分布级指标可比。

## 指标一览

| 块 | 指标 | 含义 |
|---|---|---|
| `exact_bin` | `argmax` / `sampled` / `argmax_seq_macro` | 预测 bin（argmax 或采样）落在软匹配目标内的比例；`_seq_macro` 为 15 序列宏平均 |
| `exact_bin` | `marginal_mode_baseline` / `marginal_random_baseline` / `uniform` | 同口径下：恒输出全局边缘众数 bin；从全局边缘随机采样；均匀 |
| `sign` | 同上结构 | 三分类（<−0.2 / \|v\|≤0.2 / >0.2 m/s，与 `xyzv_metrics.sign_mass_tv` 一致）+ `marginal_shares` |
| `abs_error_mps` | `argmax_soft` / `zero` / `marginal_mode` / `marginal_random` | 软匹配期望 \|Δv\|；恒零速 / 恒众数 / 边缘随机 |
| `nll` | `pred_to_ref` / `ref_to_pred` / `mean` | 与训练损失同公式，可和 validation.jsonl 的 `doppler_nll` 直接对照 |
| `nll` | `marginal_only` / `uniform` / `frame_hist_oracle` | 只会全局边缘的预测器 / 均匀 / 知道每帧速度直方图的 oracle 熵 |
| `decomposition` | `floor_soft_target_entropy` | **地板**：软匹配目标分布的熵，由当前 XYZ 匹配质量决定，任何训练都降不到这以下 |
| `decomposition` | `kl_reducible` / `kl_share` | **KL(目标‖预测)**：更强训练/更大权重可压低的部分及其占比 |
| `decomposition` | `sign_ceiling` / `headroom_sign` | 该匹配下任何单类预测器的符号准确率上限，及其与当前 argmax 的差 |
| `decomposition` | `mean_match_perplexity` | 匹配权重的平均有效邻居数（混合目标的"宽度"）|
| `moving_points` | `share`/`nll`/`floor`/`kl`/`ceiling` | 移动点（软匹配主导符号 ≠ 静止）子集 |
| `predictive` | `mean_entropy`/`mean_pmax`/`mean_std_mps`/... | 预测分布形状；`argmax_mean_abs_v` 通常低估 `gt_mean_abs_v` |
| `nearest_gt` | `distance_m`/`exact`/`sign`/`abs_error` | 最近 GT 硬匹配参考 |
| `by_budget` | `exact` / `sign` | 按 32/64/128/256 预算分解 |

## 用法

```bash
# 服务器（仓库根目录；裸 python3 即训练解释器）。不要用 `python -m tools.probe_doppler`：
# 服务器 site-packages 有带 __init__.py 的 tools 常规包，会遮蔽仓库的命名空间包。
CUDA_VISIBLE_DEVICES=0 python3 tools/probe_doppler.py \
  --run runs/vqvae2_f6_c30_ae_vector1024_xyzv_free32_b8_gpu0_20261127 \
  --cache data_cache/single_person_smpl_holdout_20261116/training \
  --checkpoints last.pt best_reconstruction.pt \
  --json /tmp/doppler_report.json   # 可选：额外落盘（只写这个本地文件）
```

- cohort 固定取 `--run` 下 `config.json` 的 `validation_indices`，与训练验证完全同批，结果可直接和 validation.jsonl 对照。
- `--device cpu` 可用但明显更慢；`--no-preload` 省内存换速度；`--checkpoints` 逐个顺序评估，单个加载失败（如 last.pt 正被训练改写）会记为 `load_failed` 并继续。
- 脚本自插仓库根到 `sys.path`，因此**必须放在仓库 `tools/` 下运行**；拷到别处执行需自己设 `PYTHONPATH=<repo>`。

## 参考值（本 run，2026-11-27）

| checkpoint | exact bin | sign | \|Δv\| | NLL | 地板 / KL | 符号天花板 |
|---|---|---|---|---|---|---|
| canonical 0.02 @231k | 14.3% | 66.9% | 0.300 | 3.10 | 1.18 / 1.83 (61%) | 87.6% |
| 0.05 快筛 @239k | 15.3% | 68.3% | 0.295 | 3.10 | 1.05 / 1.90 (64%) | 88.7% |
| 0.10 快筛 @239k | 13.8% | 66.8% | 0.312 | 3.10 | — | — |
| 主 run 0.02 @242k | 14.6% | 67.1% | 0.301 | 3.08 | — | — |

解读要点：地板由 XYZ 质量（最近 GT 距离 ~3.7 cm）决定；KL 占 60%+ 说明头部有未利用信息，但 doppler_weight 0.05/0.10 快筛（5k 步）证明加大权重拿不到它——NLL 三条曲线与 0.02 对照完全重叠，且无剂量响应。详见 findings 文档。

## 已知坑

1. **validation.jsonl 的 xyzv 段**：该 run step < 68k 的行是旧代码 bug 写入的空间指标副本，无速度指标；本工具不依赖 validation.jsonl，不受影响。
2. checkpoint 训练中每 1000 步重写 `last.pt`，偶发读到半写文件 → `load_failed`，重跑即可。
3. argmax 口径低估速率（众数居中效应），不要拿 `argmax_mean_abs_v` 当速度幅值评估。
4. 地板/KL 以当前重建 XYZ 为条件；XYZ 变好后地板会下移，"KL 占比"要重测，不能跨阶段直接比。

## 附：doppler_weight 快筛的续跑技巧

`--resume` 有严格 identity 校验（`doppler_weight` 在其中），直接换权重续跑会被拒。做法：拷贝 last.pt，**只改副本的 `identity.model.doppler_weight`** 并在 CLI 传同值，即可在保留 optimizer/sampler/LR 状态的情况下以新权重续训，并与主 run 按 step 严格对齐（数据顺序也相同）：

```python
import torch
p = torch.load("init.pt", map_location="cpu", weights_only=False)
p["identity"]["model"]["doppler_weight"] = 0.05
torch.save(p, "init_dw005.pt")
```

```bash
setsid nohup env CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  python3 -u -m radar_diffusion.train_vqvae2 <原参数…> --doppler-weight 0.05 \
  --output /root/dw_probe/dw005_20261127 --resume /root/dw_probe/init_dw005.pt \
  > /root/dw_probe/dw005.log 2>&1 < /dev/null &
```

注意：这只用于快筛（同一权重起点分叉），不是从头单变量对照；正式结论仍需同 seed 从头跑。
