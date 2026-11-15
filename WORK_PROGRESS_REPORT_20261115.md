# 工作进展报告（2026-11-15）

> 时间口径：服务器时间为 UTC；本文中的服务器操作时间均为 UTC。11-12 完成 V4 合成点云 → V6 评测闭环，11-13/14 服务器空闲。本地仓库未提交任何改动，由使用者通过 Git 同步。

## 0. 结论摘要

1. **V4 capacity sweep**：`baseline`、`local` 已完成正式评测；`combined` 训练完整跑完 51,300 steps（15 epochs），但 runner 在收尾评测阶段被自身 manifest 的 code-hash 校验拒绝（同步代码导致），状态标记为 `failed`，checkpoint 完好。
2. **V4 cosine → V6 单人评测闭环已跑通**：15 条无训练重叠序列、4 套生成点云（3 套随机预测点数 + 1 套 GT 点数）、V6 标准版权重评测与 GT 对比全部完成。
3. **下游可用但仍有差距**：公共 20,912 帧上，合成点云使 V6 MPJPE 从 109.54 mm 升至 120.81–123.33 mm（+11.3–13.8 mm），root MPJPE +7.4–8.3 mm，MPVPE +12.3–15.3 mm。
4. **点数不是主要瓶颈**：GT 点数集没有优于随机预测点数集（整体反而略差）；三套随机点数之间的差异很小（MPJPE 极差约 1.6 mm）。
5. **速度是关键因素之一**：在 walking_001 的同种子受控对比中，V=0 的 MPJPE 为 96.09 mm，换用“几何先验 + 学习残差”的速度分支后为 85.35 mm，GT 为 84.71 mm；但这是单序列结果，整体差距主要由其他动作序列贡献。

---

## 1. 服务器与训练状态

### 1.1 V4 capacity sweep（`runs/v4_capacity_20261112_preload_v2`）

| 变体 | 状态 | 参数 | 训练耗时 | 说明 |
|---|---|---:|---:|---|
| baseline（6 blocks / inducing 32） | completed | 6.57 M | 续跑后仅评测 16 s | 从已完成 51,300 step 的 checkpoint 续跑，本次只做正式评测 |
| local（baseline + local geometry） | completed | 7.69 M | 11,861 s（约 3.3 h） | 完整训练 |
| combined（8 blocks / inducing 64 + local geometry） | **failed（评测阶段）** | 9.75 M | 14,843 s（约 4.1 h） | 训练到 step 51300/51300 完成；runner 报 `ManifestConflict: Runner or project code changed after this experiment manifest was created` |

- combined checkpoint：`runs/v4_capacity_20261112_preload_v2/own__combined__seed1234/last.pt`，`step=51300`、`partial=False`，EMA/优化器状态齐全；仅最终 val/test 评测缺失。
- 冲突原因：训练期间项目代码被同步（提交推进到 `f741016`/`a814871` 之后），runner 的 code-hash 校验拒绝继续执行评测。`tools/V4_CAPACITY_EXPERIMENTS.md` 已记录：XYZ 模型、训练与评测源码未变，只是 velocity/video 相关代码变化；**不要改写历史 manifest 或放宽校验**，应使用独立评测工具。

**已完成变体的正式指标（51,300 step、seed 1234、global batch 64）**

| 指标 | baseline | local |
|---|---:|---:|
| val F1@10cm | 0.5848 | **0.5866** |
| test F1@10cm | **0.6549** | 0.6525 |
| val / test Chamfer (m) | 0.11820 / **0.10781** | **0.11794** / 0.10804 |
| val / test count MAE | **47.99** / 54.64 | 48.30 / **53.05** |
| val / test voxel TV@20cm | 0.6385 / 0.5963 | **0.6359** / **0.5935** |

单 seed 下 local geometry 与 baseline 基本打平：val F1 +0.0018、test F1 −0.0024，属于噪声量级；不能据此认定 local 分支有稳定收益。

### 1.2 其他进程

- 一个 **29 天前** 启动的 `torchrun train_smpl_ddpv5.py`（来自 `/mnt/data/lzy/workspace/mm-smpl`，不是 mesh_gen）仍是僵尸状态：两个 worker 子进程 defunct，累计 CPU 约 4 s，不占 GPU。要清理可 `kill 163520`，需要确认后执行。
- 当前没有正在运行的训练/评测进程，两卡空闲。

---

## 2. V4 合成点云 → V6 单人评测

### 2.1 子集选择（无训练重叠）

mm-smpl V6 test 共 58 条，与 mesh_gen V4 训练集的关系：

| 关系 | 数量 | 处理 |
|---|---:|---|
| 落在 mesh_gen train（V4 已训练） | 35 | 排除 |
| 落在 mesh_gen val | 8 | 纳入（仅参与过 V4 的 checkpoint 选择） |
| 落在 mesh_gen test | 7 | 纳入（完全隔离） |
| mesh_gen 无缓存/数据 | 8 | 不纳入 |

最终：**15 条序列、23,085 帧**。已核对 V4 缓存帧数与 V6 `coverage.csv` 的 `source_frames` 逐条一致；其中 269 帧没有 15 帧条件窗（首尾各 7 帧、标签无效帧、`sit_001` 起始缺 46 帧、`walking_001` 尾部缺 27 帧），导出为空行，每套实际生成 22,816 帧。

### 2.2 生成配置（实际执行）

- XYZ：`runs/v4_s48_ddp_b128_cosine/best_generated.pt`，50 步 DDIM，batch 8；
- 格点化：`training-audit` 网格（原点 `[0,0,2.404]`），训练集 occupancy bank `train_motifs_v1.npz`，`max_move=0.12 m`，平均位移 4.76 cm；
- 速度：`runs/v4_s48_cosine_velocity_v2/best.pt`（10 epochs，`--preload-data`，约 1 h）；验证集 matched MAE **0.389 m/s** vs 几何先验 **0.461 m/s**（−15.6%），moving sign accuracy 0.799；
- 四套点云：
  - `pred_s20261112`、`pred_s20261113`、`pred_s20261114`：count head 随机抽样（三套独立随机）；
  - `gt_s20261112`：强制真实点数（oracle 上界）；
- 每套平均点数：pred 131.1–131.7，gt-count 125.7；V6 输入 FPS 后平均有效点：合成 102.4–102.5，GT 98.2。

### 2.3 执行时间线（服务器 UTC）

| 阶段 | 时间 | 结果 |
|---|---|---|
| pilot（1 条，V=0） | 11-12 13:32–13:35 | CSV/manifest/评测闭环通过；V=0 仅用于流程验证 |
| 速度分支训练 | 13:35–14:35（约 1 h） | 10 epochs 完成，val matched MAE 0.389 m/s |
| 4 套全量生成 | 14:35–16:34（约 2 h，单卡约 30 min/套） | 每套 15 条、22,816 帧 |
| 4 次 V6 评测 | 16:34–17:01（约 27 min） | 每次 ~21.6k 评测帧，全部 `in_memory_fallback` |
| GT vs 合成对比 | 17:02 | `comparison/`、`comparison_val/`、`comparison_test/` |

### 2.4 结果（公共 20,912 帧，GT 与 4 套的交集）

| 指标 | GT | pred 1 | pred 2 | pred 3 | GT-count |
|---|---:|---:|---:|---:|---:|
| MPJPE (mm) | 109.54 | 122.41 (+12.88) | 120.81 (+11.27) | 121.09 (+11.55) | 123.33 (+13.79) |
| root MPJPE (mm) | 77.48 | 85.72 (+8.24) | 84.85 (+7.37) | 85.62 (+8.14) | 85.82 (+8.34) |
| MPVPE (mm) | 119.58 | 133.55 (+13.97) | 131.92 (+12.34) | 132.73 (+13.15) | 134.85 (+15.27) |
| PA-MPJPE (mm) | 60.32 | 65.89 (+5.56) | 65.34 (+5.02) | 66.28 (+5.95) | 66.24 (+5.92) |
| pelvis error (mm) | 75.64 | 85.00 (+9.36) | 84.22 (+8.57) | 83.55 (+7.91) | 86.06 (+10.42) |
| root rotation (deg) | 13.24 | 15.15 (+1.91) | 15.12 (+1.87) | 15.20 (+1.96) | 15.34 (+2.09) |
| 序列宏平均 MPJPE (mm) | 106.62 | 120.77 (+14.16) | 119.66 (+13.04) | 119.69 (+13.07) | 121.62 (+15.00) |

> 注：这里的 GT 109.54 mm 是 15 条子集、公共帧上的 GT 结果，不是全 58 条 GT 的 99.8 mm；两者口径不同，不能直接比较。

**分组结果（MPJPE delta）**

- `test`（7 条，完全隔离）：+11.47 / +11.03 / +10.24 / +11.09 mm；
- `val`（8 条，参与过 checkpoint 选择）：+13.87 / +11.44 / +12.48 / +15.70 mm；
- 两个子组都显示合成数据有退化，但 val 组的退化略大；严格泛化口径应主要看 `test` 组。

**逐序列差异（pred 1）**

- 明显变差：`fall_fzz...sidefall_001` +49.4 mm、`normal_sjy...drink_001` +27.4、`normal_yhl...front-leg-stretch_001` +23.5、`normal_sjy...sit_001` +23.2、`normal_fzz...jumpjack_001` +19.6、`normal_lzh...waving_001` +16.9；
- 反而略好于 GT：`normal_sjy...boxing_001` −9.8 mm、`normal_lzh...situp_001` −4.6、`normal_sjy...goose-step_001` −0.5；
- 说明差距不是全局均匀退化，而是与动作/场景相关；需要继续按动作和点云几何分布定位。

### 2.5 受控速度消融（walking_001）

pilot 与 `pred_s20261112` 使用相同 seed、相同点数、相同扩散噪声，唯一差别是 V：

| 点云 | 评测帧 | MPJPE | root MPJPE |
|---|---:|---:|---:|
| 合成 + V=0 | 782 | 96.09 mm | 63.06 mm |
| 合成 + 学习 V（几何先验 + 残差） | 782 | 85.35 mm | 49.71 mm |
| GT 点云 | 804 | 84.71 mm | 47.24 mm |

在该序列上，学习 V 把合成点云与 GT 的 MPJPE 差距从 11.4 mm 拉回到 0.64 mm，说明速度通道对 V6 很关键；但这是单序列证据，不能外推到全部 15 条。

### 2.6 覆盖率与密度

- 合成评测帧：21,520–21,657；GT 与各套的 pairwise 公共帧 21,114–21,508；四套共享公共帧 20,912；
- 逐序列覆盖率 84%–97%，最低为 `sit_001`（0.84–0.90）、`lie_001`（0.89）、`walking_001`（0.91）；
- 合成 FPS 后有效点（102.4–102.5）略高于 GT（98.2）；点数差异不是性能差距的主要来源。

---

## 3. 交付物

### 3.1 新增/更新文件（mesh_gen）

| 文件 | 作用 |
|---|---|
| `tools/export_v6_synthetic.py` | V4 采样 → 世界坐标 → 格点化 → 速度分支 → mm-smpl CSV/manifest/克隆资产 |
| `tools/compare_v6_synthetic_eval.py` | GT 与多套合成 per-frame 指标对比（公共帧、序列宏平均、覆盖率） |
| `tools/run_v6_synthetic_eval.sh` | check/pilot/velocity/export/evaluate/compare 分阶段驱动脚本 |
| `tools/v6_synthetic_sequences.txt` | 15 条评测序列清单 |
| `V6_SYNTHETIC_EVAL_HANDOVER_20261112.md` | 设计、子集依据、命令与口径的交接文档 |
| `tests/test_v6_synthetic_tools.py` | 工具单元测试（服务器 `check` 阶段） |

### 3.2 产物位置

- 生成数据与评测：`runs/v6_synth_v4cosine_v2/`
  - `{pred_s20261112,pred_s20261113,pred_s20261114,gt_s20261112}/<sequence>/...`
  - `evaluation/<set>/summary.md`、`coverage.csv`、`per_frame.csv` 等
  - `comparison/`、`comparison_val/`、`comparison_test/`
  - `export_meta_*.json`、`split.json`
- 速度分支：`runs/v4_s48_cosine_velocity_v2/`
- 日志：`runs/v6_synth_logs_v2/{velocity,export,evaluate,compare}.log`
- pilot：`runs/v6_synth_v4cosine_v2_pilot/`

### 3.3 仓库同步状态

- 服务器 mesh_gen：`657321a Update mesh_gen`，工作区干净；新增工具与驱动脚本已同步。
- 本地 mesh_gen：落后服务器若干提交；新工具需要使用者按 `push.bat` 流程同步。
- mm-smpl：本地落后 origin 5 个提交；服务器 `fa2f0f1` 干净。本方案未修改 mm-smpl 代码，评测通过 `--data-root/--cache-root/--split-manifest` 指向合成数据。
- 本地无 SMPL/SMPL-X 模型文件（`smplx/smpl`、`assets/v7/smplx` 仅有说明或代码）；服务器模型齐全。SSHFS 的 UNC 路径可用，旧 `Z:` 盘映射会挂起。

---

## 4. 结论与建议

### 4.1 当前结论

- **管线可用**：合成点云能被 V6 正常加载、FPS、评测；覆盖率与 GT 接近，说明格式、坐标系、manifest 全部正确。
- **存在稳定但有限的退化**：整体 MPJPE +11–14 mm（约 +10–13%），测试子组 +10–11.5 mm；root/MPVPE 同步变差。
- **点数不是主因**：GT 点数没有带来改善；预测点数与 GT 点数差异只有几个点，FPS 后都接近 128 上限。后续优化应优先看几何分布、速度场和可见性/遮挡模式，而不是 count head。
- **速度是重要通道**：单序列受控对比中，学习 V 相比 V=0 大幅缩小差距；但整体差距显然还来自其他因素（sidefall/drink/sit 等序列）。
- **随机性可控**：三套 pred 之间的差异远小于与 GT 的差距，单 seed 结论具备一定稳定性。

### 4.2 建议的下一步

1. **补齐 combined 的正式评测**（不影响现有权重）：
   ```bash
   cd /mnt/data/lzy/workspace/mesh_gen
   conda activate PT
   python tools/evaluate_v4_capacity_checkpoints.py \
     --source-root runs/v4_capacity_20261112_preload_v2 \
     --output-root runs/v4_capacity_20261113_eval_multiseed \
     --eval-seeds 20261103 20261104 20261105 --devices 0 \
     --run-ids own__combined__seed1234
   ```
   注意：评测队列运行期间不要同步代码；不要改写历史 manifest。
2. **定位逐序列差距**：优先分析 sidefall、drink、front-leg-stretch、sit、jumpjack；对比合成与 GT 的可见性区域、点云密度、速度分布、遮挡比例，而不是只看全局点云均匀性。
3. **扩大速度消融**：在 5–8 条代表性序列上重复 V=0 vs 学习 V 的同种子对比，确认速度贡献是否普遍；再决定是否继续改速度分支或格点化。
4. **可选**：评估 20 步 DPM-Solver++ 的质量/成本权衡；补建 8 条缺失序列的条件缓存。
5. **清理僵尸进程**（可选，需确认）：`kill 163520`。

---

## 5. 口径与风险

- **val 组存在选择泄漏**：V4 `best_generated.pt` 与速度分支 `best.pt` 的早停/选择使用 mesh_gen val，而 8 条评测序列来自该 val；严格结论以 `comparison_test` 为准。GT 与合成对比均在同一公共帧集合上计算，但 synthetic 与 GT 的帧覆盖率不同，需同时报告覆盖率。
- **GT-count 是 oracle**：使用真实点数，不可作为部署配置；它没有带来收益，反而说明点数条件不是瓶颈。
- **单训练 seed**：capacity 与合成评测均为单训练 seed；三套 pred 只反映生成随机性，不反映训练方差。
- **合成点云没有逐点 GT 速度标签**：速度只能通过下游 V6 指标间接评估，不能报告点级速度误差。
- **评测为单机单卡运行**：4 次评测约 27 min，未使用 DDP；如需更快可并行到两张卡，但需保持每个 set 的空 FPS cache。
- 本报告未修改任何训练进程、权重或 mm-smpl 代码；所有训练/评测均由使用者在服务器执行。
