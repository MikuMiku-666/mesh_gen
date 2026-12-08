# Flow 后处理 RD 多普勒赋值：验证结果与归因

整理日期 2026-12-04。对应设计见 [Flow 点云回投与 RD 多普勒赋值](RD_FLOW_DOPPLER_ASSIGNMENT_20261201.md)。本次只改速度，不改生成 XYZ 与点数，位置类指标不变；整体口径遵循 [真实雷达分布的评测标准](EVALUATION_STANDARD.md)。后续进展见 [Flow 点云最近邻 RD logits 赋速](RD_FLOW_DOPPLER_ASSIGNMENT_FINDINGS_20261208.md)。

## 结论摘要

1. 之前"后处理效果很差"的主因是**歧义过滤剔除了 97% 的已匹配点对**，速度覆盖率只有 2.5%；不是"生成点回投后对不准 RD 格"。
2. 但关掉过滤只把覆盖率提到 82%，**逐点速度正确性并不会自动变好**：同一距离行内的两个 cell 对同行的两个点代价完全相同，没有外部逐点先验时配对是任意的。同点对照下纯距离方案与 AE 速度头持平。
3. 加入 SMPL 径向速度先验后，同点对照有稳定但不大的收益（MAE 0.719→0.637，1 格命中率 +2.4pp）。
4. RD 格一致性明显改善（`rd_exact_f1` 0.365→0.505），**高速联合指标没有改善**（`fast_joint_recall_5cm` 0.0536→0.0551），受三维覆盖限制（高速 GT 的 5 cm 覆盖率只有 0.454）。
5. 因此不能用覆盖率或 RD F1 单独判断这条路线是否值得做；需要置信门限或训练端回投损失。

## 两次运行

| 运行 | 输出 | 规模 | 口径 |
|---|---|---|---|
| A 距离行指标 | `runs/stage2_xyzv_rd_pred_range_row_val_20261204.json` | val 50%，2274/4548 clips，13644 帧 | 采样 8 步，checkpoint `..._joint/last.pt`（finetune 30000） |
| B 赋值对照 | `runs/stage2_xyzv_rd_velocity_compare_val_20261204.json` | val 10%，455 clips，2730 帧 | 同一 checkpoint，`rd_flow_velocity_comparison_v2`，配置 `default` 与 `loose` |

两次运行使用同一 checkpoint、同一采样步数和 seed。B 的规模较小，用于归因；A 的规模与既有验证报告一致。历史对照为 `runs/validation/rd_flow_velocity_20261202_142639/validation.json`（v1 协议，13644 帧）。

## 1 距离行支撑（运行 A）

`anchor` 指 RD 与 SMPL 条件编码得到的起点 latent 经同一 decoder 解码后的点云，用作"不经 flow 积分"的对照。

| 指标 | flow 生成点 | anchor |
|---|---|---|
| `rd_range_row_recall_0`（精确行） | 0.9209 | 0.8501 |
| `rd_range_row_recall_1`（±1 行） | 0.9735 | 0.9277 |
| `rd_range_row_measured_recall_1`（实测行被覆盖） | 0.8994 | 0.9020 |
| `rd_exact_f1` | 0.3632 | 0.3364 |
| `rd_fast_recall` | 0.1267 | 0.0789 |
| `rd_doppler_mass_tv` | 0.3395 | 0.3523 |

生成点 `f1_10cm` 0.6751、`count_abs_error` 51.12。

**这个指标的边界**：它只检查生成点的距离行 ±1 内是否存在**实测 GT 占据行**，即径向支撑。它不检查预测 RD 在该行是否有足够 cell、不检查一对一容量、也不检查点与速度的对应关系，因此不能单独证明逐点赋速可行。flow 积分后距离行对齐优于 anchor，只说明径向位置没有因积分变差。

## 2 赋值漏斗（运行 B）

分母为每帧生成点数 132.29（参考点 141.13）。

| 关卡 | range+置信度 | +SMPL 先验 |
|---|---|---|
| ±1 行内存在预测 RD 格 | 128.25（96.95%） | 128.25（96.95%） |
| 代价低于 `unmatched_cost=1.6` | 127.24（96.19%） | 126.99（95.99%） |
| 一对一匹配成功 | 108.91（82.32%） | 107.49（81.25%） |
| 默认：被歧义过滤剔除 | 105.66（占点 79.87%，占已匹配 97.0%） | 95.31（72.05%，88.7%） |
| 默认：最终速度覆盖率 | 0.0245 | 0.0921 |
| `loose`：最终速度覆盖率 | 0.8232 | 0.8125 |

要点：

- **代价阈值不是瓶颈**。预测 cell 与点同处一个取整距离行且 $p_j\ge0.25$ 时，$c_{ij}\le0.5-0.5\ln0.25\approx1.193<1.6$，这些边本来就能通过阈值；实测 96.19% 的点有可负担的边。放宽 `unmatched_cost` 没有帮助。
- **容量竞争确实存在**：约 14% 的点在一对一分配中落败（128.25 合格 → 108.91 匹配）。
- **歧义过滤是覆盖率崩塌的直接原因**：默认配置剔除 97.0% 的已匹配点对。`loose`（`reject_ambiguous=false`）不剔除任何点对。

## 3 同行交换歧义是结构性的

纯距离方案的代价为

$$
c_{ij}=|r_i-r_j|-0.5\log p_j .
$$

当两个候选 cell 位于同一距离行、两个生成点也位于该行时，$|r_i-r_j|$ 对两点相同，交换配对后的总代价差为 0，与置信度无关。只要两个 cell 的 Doppler 相差至少 2 bin，当前歧义检查就会拒绝这两个配对。因此：

- 调大 `ambiguity_margin` 或 `unmatched_cost` **不能**消除这种歧义；
- 提高检出置信度也**不能**消除，因为平局来自距离项而非概率项；
- 只有逐点的外部先验（如 SMPL 径向速度）能打破平局。

这解释了为什么 `loose` 覆盖率上去了，逐点质量却没有同步改善。

## 4 同点对照（运行 B）

在同一批生成点、同一批 GT 配对（GT 点 5 cm 内最近生成点且该点速度有效）上比较 AE 速度头与赋速结果，避免选择偏差。括号内为占全部可配对点（166597）的比例。

| 方法 | 同点配对数 | AE MAE | 赋速 MAE | AE 符号 | 赋速符号 | AE 1 格 | 赋速 1 格 |
|---|---|---|---|---|---|---|---|
| range+置信度（default） | 1269（0.8%） | 0.432 | 0.226 | 0.641 | 0.776 | 0.225 | 0.425 |
| +SMPL（default） | 8433（5.1%） | 0.529 | 0.406 | 0.677 | 0.765 | 0.162 | 0.236 |
| range+置信度（loose） | 155050（93.1%） | 0.718 | 0.683 | 0.626 | 0.615 | 0.107 | 0.118 |
| +SMPL（loose） | 153164（92.0%） | 0.719 | 0.637 | 0.626 | 0.647 | 0.107 | 0.131 |
| range 混合（loose） | 166597（100%） | 0.711 | 0.679 | 0.626 | 0.616 | 0.109 | 0.119 |
| +SMPL 混合（loose） | 166597（100%） | 0.711 | 0.636 | 0.626 | 0.645 | 0.109 | 0.131 |

- 默认配置下的"明显更好"来自 0.8%–5% 的极端选择偏差子集，不能外推。
- `loose` 下纯距离方案与 AE 持平（符号略差），与第 3 节的结构性分析一致。
- 只有 SMPL 先验给出稳定收益：MAE 改善约 11%，1 格命中率 +2.4pp。

## 5 RD 格指标与"拒绝赋速"的影响

未匹配点速度为 `NaN`，仅有效点参与回投，因此"仅赋速点"口径会把拒绝赋速的代价混进 RD 指标。混合口径在未匹配处沿用 AE 速度。

| 方法 | `rd_exact_f1` | `rd_fast_recall` | `rd_doppler_mass_tv` | 速度覆盖率 |
|---|---|---|---|---|
| ae_head | 0.3652 | 0.1253 | 0.3393 | 1.000 |
| range 赋速（default，仅有效点） | 0.0259 | 0.0004 | 0.8498 | 0.025 |
| range 混合（default） | 0.3711 | 0.1255 | 0.3369 | 1.000 |
| +SMPL 混合（default） | 0.3799 | 0.1216 | 0.3332 | 1.000 |
| range 赋速（loose，仅有效点） | 0.5221 | 0.1799 | 0.2848 | 0.823 |
| range 混合（loose） | 0.5045 | 0.1863 | 0.2849 | 1.000 |
| +SMPL 混合（loose） | 0.5053 | 0.1676 | 0.2881 | 1.000 |
| `rd_pred`（检测器原始集合，参照） | 0.5894 | 0.3284 | 0.2551 | — |

- 默认配置下 `rd_exact_f1` 0.026 主要是拒绝赋速造成的；混合口径回到 0.371。
- `loose` 混合口径 0.505，比 AE 高 0.14。
- `rd_pred` 的 0.589 **只能作为参照，不是严格上限**：固定 XYZ 的重投结果还受点数、距离行容量和配对约束影响，丢弃点又会抬高精确率（"仅有效点" 0.522 高于混合 0.505 即是这一效应）。

## 6 高速联合指标没有改善

| 方法 | `fast_joint_recall_5cm` | `fast_gt_xyz_coverage_5cm` |
|---|---|---|
| ae_head | 0.0536 | 0.4539 |
| range 赋速（loose） | 0.0506 | 0.4539 |
| +SMPL 赋速（loose） | 0.0367 | 0.4539 |
| range 混合（loose） | 0.0551 | 0.4539 |
| +SMPL 混合（loose） | 0.0428 | 0.4539 |

分母为全部实测高速 GT 点。高速 GT 的 5 cm 空间覆盖率只有 0.454，先限制了联合指标；SMPL 先验把赋速拉向慢速，平均 MAE 变好但高速召回变差。

## 7 撤回的早期结论

以下说法在本次核对后撤回，记录以免复用：

- "位置不是瓶颈" → 径向支撑与预测格可达性都很好（96.95%），但这只说明有格可配，不说明配对正确；容量竞争还吃掉约 14%。
- "放宽阈值就能解决" → 覆盖率瓶颈确实是歧义过滤，但放宽后逐点正确性依赖外部先验，同点对照下纯距离方案持平。
- "检测器 0.588 是可达上限" → 只能作为参照。
- "距离行召回 > 0.85 就做后处理、< 0.6 就上训练端损失" → 缺少实验依据，撤回。

## 8 代码与复现

提交 `6c5384c`（本地修改后 Git 同步）：

- [rd_flow_velocity.py](radar_diffusion/rd_flow_velocity.py)：`VelocityAssignment` 增加漏斗计数 `eligible_points` / `affordable_points` / `matched_before_ambiguity` / `ambiguous_rejected`；新增 `reject_ambiguous` 开关与 `assignment_configs`；新增同点对照 `_same_point_control`（逐帧与点加权 pooled）；新增混合口径 `rd_range_hybrid` / `rd_smpl_hybrid`；协议升为 `rd_flow_velocity_comparison_v2`。默认配置行为不变。
- [evaluate_latent_flow.py](radar_diffusion/evaluate_latent_flow.py)：新增可重复的 `--rd-assignment LABEL:KEY=VALUE,...`，一次前向并排多档配置。
- [test_rd_flow_velocity.py](tests/test_rd_flow_velocity.py)：新增歧义计数与开关、混合口径、多配置、同点对照四组回归。

```bash
cd /mnt/data/lzy/workspace/mesh_gen
python -m pytest -q tests/test_rd_flow_velocity.py tests/test_rd_flow_encoder.py
CUDA_VISIBLE_DEVICES=1 python -m radar_diffusion.evaluate_latent_flow \
  --cache data_cache/single_person_smpl_holdout_20261129/training \
  --codec runs/stage2_xyzv_smpl_pooled_b32_holdout_20261129_ae/last.pt \
  --checkpoint runs/stage2_xyzv_rd_pred_xattn_b32_holdout_20261129_joint/last.pt \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --detector runs/rd_detector_f6_c30_b16_20261129/best_loss.pt \
  --split val --fraction .1 --batch-size 8 --device cuda:0 --compare-rd-velocity \
  --rd-assignment default: --rd-assignment loose:reject_ambiguous=false \
  --output runs/stage2_xyzv_rd_velocity_compare_val_20261204.json
```

主读数：`rd_velocity_comparison.methods.<方法>.point_pooled` 下的 `generated_velocity_coverage`、`fast_joint_recall_5cm`、`same_point_*`；漏斗读 `overall` 下的 `eligible_points` / `affordable_points` / `lsa_matched_points` / `ambiguous_rejected_points`。

## 9 后续方向

1. **置信门限**：只在 SMPL 支持度足够且无竞争格的点上覆盖 AE 速度，其余保留 AE。目标是拿到 RD 格收益而不伤高速点，门限用同点对照在验证集确定。
2. **训练端回投损失**：让 flow 把点推到速度可读的位置，绕开同行不可分辨的问题。
3. **扩大复核**：本次归因用 10% 验证集，需在 2274 clips 上复核后再据此改默认配置或训练目标。
