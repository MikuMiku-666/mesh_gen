# V4 合成点云 → mm-smpl V6 单人版评测交接（2026-11-12）

> **执行修订（2026-11-12）：以下新增入口替代本文第 4 节的旧命令。**
> 本地目录为 `E:\Project\mesh_gen`；Git 同步由用户执行。不要使用旧的训练日志重定向命令。
> 本轮只做代码检查和修改，未在本地执行测试或在服务器启动任务。

使用 `tools/run_v6_synthetic_eval.sh` 分阶段运行，默认单卡顺序执行，避免两个写入进程争用；
V6 checkpoint 在脚本中显式指定。先确认现有 capacity **整条队列**结束，再同步本轮代码：
本轮修改了 `radar_diffusion/train_velocity.py`，capacity runner 的 code hash 会包含它。

```bash
cd /mnt/data/lzy/workspace/mesh_gen
git pull --ff-only
bash tools/run_v6_synthetic_eval.sh check
CUDA_VISIBLE_DEVICES=0 bash tools/run_v6_synthetic_eval.sh pilot
```

`check` 检查必要资产、编译三个 Python 入口并运行专项回归；`pilot` 导出 walking 序列并评测，
自动检查每条 coverage 非零且 `fps_source=in_memory_fallback`。pilot 使用 V=0，仅检查流程和耗时。
pilot 通过后，在现有持久终端中执行以下命令；或将整个命令块放在已配置的 tmux 会话中。

```bash
cd /mnt/data/lzy/workspace/mesh_gen
mkdir -p runs/v6_synth_logs_v2
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
bash tools/run_v6_synthetic_eval.sh velocity 2>&1 | tee runs/v6_synth_logs_v2/velocity.log
bash tools/run_v6_synthetic_eval.sh export 2>&1 | tee runs/v6_synth_logs_v2/export.log
bash tools/run_v6_synthetic_eval.sh evaluate 2>&1 | tee runs/v6_synth_logs_v2/evaluate.log
bash tools/run_v6_synthetic_eval.sh compare 2>&1 | tee runs/v6_synth_logs_v2/compare.log
```

- 速度分支默认目录：`runs/v4_s48_cosine_velocity_v2`；启用 `--preload-data`，日志放在该目录外。
  原命令先创建 `train.log` 会触发“非空输出但没有 last.pt”拒绝启动。`--split val` 指验证集，实际训练仍使用 train。
- 正式产物：`runs/v6_synth_v4cosine_v2`；pilot 使用独立的 `_pilot` 目录。
- 导出默认 `--resume`：每套配置 identity 相同且序列完成记录、CSV/标签哈希匹配才跳过；不兼容旧目录。
  batch size 影响随机数流，现已纳入 identity。改变 steps、batch、权重、bank 等配置须新建输出根。
- 导出额外检查 V6 test 成员、不与 mesh-gen train 重叠、bank 拟合序列不重叠，以及 CSV/cache 时间戳和行号。
- 汇总采用 GT 与四套合成结果的**统一交集**；有限指标逐项统一有效行，同时输出序列宏均值、覆盖率和各套与 GT 的成对交集数量。
  各套与 GT 的成对交集统计保存在 `pairwise_summary`，用于发现统一交集掩盖的覆盖损失。
- `comparison/comparison.md` 为15条总体；`comparison_val/comparison.md` 为8条生成器验证集；
  `comparison_test/comparison.md` 为7条生成器测试集。V4和速度分支都经过 val 选模，8条 val 不能称为严格独立测试。
- `gt_s20261112` 是使用真实点数的 oracle **对照**，不是 V6 指标的数学上界，误差不保证比 pred 更低。
- 代码接口检查通过不代表服务器闭环通过；运行 `check` 和 `pilot` 后再开始长任务。

---

**状态：工具已实现，尚未在服务器执行；本文档中的所有命令由使用者在服务器上运行。**
本地 mm-smpl 不改代码；本方案只新增 mesh_gen 两个工具节点，数据、权重、训练进程仍按原有约定（服务器只读、用户手动同步）。

---

## 1. 目标

验证当前 mesh_gen 的 V4 cosine 生成点云能否直接用于真实的 mm-smpl V6 单人任务：

1. 以 mm-smpl V6 单人 test 划分为目标，但**只取与 V4 训练集无重叠、且 mesh_gen 有条件缓存**的序列（见第 2 节）。
2. 用 `runs/v4_s48_ddp_b128_cosine/best_generated.pt` 逐帧生成点云，应用**格点化**（训练集 occupancy motif bank 重采样）。
3. 速度使用**几何外推 + 模型预测结合**：训练一个绑定 V4 cosine 的 `VelocityBranch`，其结构本身就是“最近表面锚点径向速度先验 + 学习残差”（`radar_diffusion/velocity.py:57-88`）。
4. 生成 **4 套**点云：
   - `pred_s20261112` / `pred_s20261113` / `pred_s20261114`：模型自带 count head 随机抽样（三套独立随机，同时改变点数与扩散噪声，用于估计生成方差）；
   - `gt_s20261112`：强制使用真实点数（oracle 点数上界）。
5. 分别用 V6 标准版权重评测，与 GT 点云评测结果按公共帧对比。

---

## 2. 评测子集的选择依据（关键）

mm-smpl V6 test 共 58 条，与 mesh_gen V4 缓存的 132 条训练序列存在重叠：

| 关系 | 数量 |
|---|---:|
| V6 test 落在 mesh_gen **train**（泄漏，排除） | 35 |
| V6 test 落在 mesh_gen val | 8 |
| V6 test 落在 mesh_gen test | 7 |
| V6 test 不在 mesh_gen 缓存/dataset_compact（无法生成，排除） | 8 |

最终子集 = **15 条**（8 val + 7 test），共 **23,085 帧**，全部未参与 V4 cosine、occupancy bank、速度分支的训练。

| 序列 | V4 split | 帧数 |
|---|---|---:|
| fall_lzh_people1_fast_move_backfall_001 | test | 1470 |
| normal_sjy_people1_fast_move_boxing_001 | val | 2047 |
| normal_sjy_people1_fast_move_drink_001 | val | 1956 |
| normal_yhl_people1_fast_move_front-leg-stretch_001 | test | 1550 |
| normal_sjy_people1_fast_move_goose-step_001 | val | 2090 |
| normal_lzh_people1_fast_move_gym_001 | test | 1427 |
| normal_fzz_people1_fast_move_jogging_001 | val | 1315 |
| normal_fzz_people1_fast_move_jumpjack_001 | val | 1246 |
| normal_sjy_people1_fast_move_lie_001 | val | 1935 |
| fall_fzz_people1_fast_move_sidefall_001 | val | 1302 |
| normal_yhl_people1_fast_move_sit_001 | test | 1824 |
| normal_sjy_people1_fast_move_sit_001 | val | 1688 |
| normal_lzh_people1_fast_move_situp_001 | test | 1459 |
| normal_lzh_people1_fast_move_walking_001 | test | 859 |
| normal_lzh_people1_fast_move_waving_001 | test | 917 |

未纳入的 8 条（无 mesh_gen 条件缓存）：
`normal_ljz_people1_fast_move_boxing_001`、`normal_ljz_people1_fast_move_gym_001`、
`normal_ljz_people1_fast_move_squart_001`、`normal_lzy_people1_fast_move_jumping-rope_001`、
`normal_qm_people1_fast_move_jumping-rope2_001`、`normal_qm_people1_fast_move_sit_004`、
`normal_qm_people1_fast_move_walking_001`、`normal_qm_people1_fast_still_bend_001`。

已核对的资产与前提：

- V4 缓存 `data_cache/single_person_v4_visibility_training` 中 15 条序列的 `frames` 与 V6 `coverage.csv` 的 `source_frames` **逐一相等**；条件窗中心帧连续（首尾各缺 7 帧；`normal_sjy_people1_fast_move_sit_001` 起始缺 46 帧，`normal_lzh_people1_fast_move_walking_001` 尾部缺 27 帧，属标签无效帧）。
- occupancy bank `runs/single_person_v3_velocity/occupancy/train_motifs_v1.npz`：`fit_split=train`，443 帧 / 120 序列，与上述 15 条**无重叠**。
- V4 cosine：`runs/v4_s48_ddp_b128_cosine/best_generated.pt`（`radar_visibility_v4`，48 surface anchors，cosine，width 192，6 blocks / 6 heads / inducing 32，`best_generated.pt`）。
- V6 标准版：`checkpoints/smplv6/v6_ptv2_enc3_g6_8_10_w51_b32/best.pt`（epoch 42，原生 torch 后端）。
- GT 参照：`outputs/smpl_evaluation/v6_native_earlystop`（58 条 / 77,527 帧；mpjpe 0.09979 m，root 0.07556 m，mpvpe 0.10978 m）。

---

## 3. 新增工具

### 3.1 `tools/export_v6_synthetic.py`

逐序列生成并导出 mm-smpl 兼容数据树：

```
<output-root>/<set>/<sequence>/pointcloud/pcdata_aligned.csv
<output-root>/<set>/<sequence>/smpl/smpl.json        # 从真实数据集克隆
<output-root>/<set>/<sequence>/calibration/...       # 存在时克隆
<output-root>/split.json                             # smpl_sequence_split_v2
<output-root>/export_meta.json                       # 各 set 的 count/steps/bank/seed 统计
```

核心流程（逐帧）：

1. `RadarFrameDataset(cache, split)` 取该帧的 15 帧条件（`features` + joint/surface + physics），`model.sample(..., steps, solver, generator)` 生成归一化点；
2. `relative_to_world(points, item['center'], xyz_scale)` 还原世界坐标（米）；
3. 格点化：`OccupancyBank.resample(grid, world, seed, max_move_m=0.12)`，网格为 `grid_profile('training-audit', origin=(0,0,2.404))`；无 bank 时退化为 `grid.project`；
4. `world_to_relative` 后送入 V4 速度分支：`branch(points, encoded_condition, surface_features)`，默认取 `branch.mean`（确定性 CSV 约定 V）；`--velocity-output sample` 可改为随机 V；
5. 写 CSV：`timestamp, X_1..X_N, Y_1..Y_N, Z_1..Z_N, V_1..V_N`；timestamp 原样复制真实 CSV 字符串，数值 6 位小数；**没有条件窗的帧写空行**（仅 timestamp，mm-smpl 明确支持空检测帧）；
6. `split.json` 把 15 条全部放进 `test` 组（`eval_smpl.py` 只评测 test 组），train/val 留空，`seed/val_ratio/test_ratio/actions` 从原始 `checkpoints/smpl/dataset_split.json` 复制/过滤，避免触发 loader 的 manifest 校验。

计数模式：

- `pred:<seed>`：不传 `counts`，由 count head 的 `torch.multinomial` 抽样；扩散初始噪声与 count 共用该 seed；
- `gt:<seed>`：`counts=item['counts']`（真实点数），噪声用该 seed。

其他行为：`--resume` 跳过已存在 CSV；`--sequences-file` 一行一个序列名；`--splits` 用于限定在哪个缓存 split 里找序列。

### 3.2 `tools/compare_v6_synthetic_eval.py`

读取 GT 与各合成评测目录的 `per_frame.csv`，按 `(sequence, frame)` 取交集，汇总 MPJPE / root MPJPE / MPVPE / PA-MPJPE / pelvis error / root rotation error，输出：

- `comparison.md`：GT 与各 set 的均值及 delta（synthetic − GT）；
- `comparison.json`：含 per-sequence 明细；
- `per_sequence.csv`：每条序列的公共帧数、两侧 MPJPE、delta。

不重算任何 V6 指标，只重组已有 per-frame 表。

---

## 4. 执行步骤（服务器）

> 前置：当前 `runs/v4_capacity_20261112_preload_v2` 的 combined 训练仍在占用两张卡（预计 UTC 15:20 左右结束），请等它结束后再启动。所有训练/评测按约定由使用者执行。

### 0) 同步代码

本地 `F:\Study\PKU\workspace\mesh_gen` 落后 origin/main 1 个提交，先 `git pull --ff-only`，再按 `push.bat` 推送；服务器：

```bash
cd /mnt/data/lzy/workspace/mesh_gen && git pull --ff-only
/root/miniconda3/envs/PT/bin/python -m py_compile tools/export_v6_synthetic.py tools/compare_v6_synthetic_eval.py
```

mm-smpl 本地落后 origin 5 个提交，但本方案不需要改 mm-smpl，只要服务器保持当前 `fa2f0f1` 即可。

### 1) 建序列清单

```bash
cd /mnt/data/lzy/workspace/mesh_gen && mkdir -p runs/v6_synth_v4cosine
cat > runs/v6_synth_v4cosine/sequences.txt <<'EOF'
fall_lzh_people1_fast_move_backfall_001
normal_sjy_people1_fast_move_boxing_001
normal_sjy_people1_fast_move_drink_001
normal_yhl_people1_fast_move_front-leg-stretch_001
normal_sjy_people1_fast_move_goose-step_001
normal_lzh_people1_fast_move_gym_001
normal_fzz_people1_fast_move_jogging_001
normal_fzz_people1_fast_move_jumpjack_001
normal_sjy_people1_fast_move_lie_001
fall_fzz_people1_fast_move_sidefall_001
normal_yhl_people1_fast_move_sit_001
normal_sjy_people1_fast_move_sit_001
normal_lzh_people1_fast_move_situp_001
normal_lzh_people1_fast_move_walking_001
normal_lzh_people1_fast_move_waving_001
EOF
```

### 2) pilot（1 条，V=0，仅验证闭环 + 测吞吐）

```bash
cd /mnt/data/lzy/workspace/mesh_gen && mkdir -p runs/v6_synth_pilot
nohup /root/miniconda3/envs/PT/bin/python tools/export_v6_synthetic.py \
  --cache data_cache/single_person_v4_visibility_training \
  --checkpoint runs/v4_s48_ddp_b128_cosine/best_generated.pt \
  --source-data-root /mnt/data/lzy/workspace/mm-smpl/dataset \
  --source-split-manifest /mnt/data/lzy/workspace/mm-smpl/checkpoints/smpl/dataset_split.json \
  --output-root runs/v6_synth_pilot \
  --splits test --sequences normal_lzh_people1_fast_move_walking_001 \
  --sets pred:20261112 --steps 50 --batch-size 8 --device cuda \
  > runs/v6_synth_pilot/export.log 2>&1 &
```

```bash
cd /mnt/data/lzy/workspace/mm-smpl
mkdir -p outputs/smpl_evaluation/v6_synth_pilot_pred_s20261112 outputs/synth_fps_cache_unused/pilot
/root/miniconda3/envs/PT/bin/python eval_smpl.py --version v6 \
  --data-root /mnt/data/lzy/workspace/mesh_gen/runs/v6_synth_pilot/pred_s20261112 \
  --cache-root /mnt/data/lzy/workspace/mm-smpl/outputs/synth_fps_cache_unused/pilot \
  --split-manifest /mnt/data/lzy/workspace/mesh_gen/runs/v6_synth_pilot/split.json \
  --out-dir outputs/smpl_evaluation/v6_synth_pilot_pred_s20261112 \
  --device cuda
```

验收点：

- `export.log` 出现 `[pred_s20261112] ...` 且无异常；`export_meta.json` 中 `generated_frames + empty_frames == frames`；
- `eval_smpl.py` 的 `coverage.csv`：`fps_source=in_memory_fallback`、`evaluated_frames > 0`（若误用真实 FPS 缓存会显示 `cache_variant_0`，说明 `--cache-root` 指错）；
- 用 pilot 日志的 batch/s 推算全量 4 套（92,340 帧）耗时，再决定是否把 `--steps` 改为 20 + `--solver dpmpp_2m`（少步质量未系统评测，需额外对照）。

pilot 的 V=0 指标只用于验证流程，不作为结果。

### 3) 训练 V4 速度分支

```bash
cd /mnt/data/lzy/workspace/mesh_gen && mkdir -p runs/v4_s48_cosine_velocity
CUDA_VISIBLE_DEVICES=1 nohup /root/miniconda3/envs/PT/bin/python -m radar_diffusion.train_velocity \
  --cache data_cache/single_person_v4_visibility_training --split val \
  --xyz-checkpoint runs/v4_s48_ddp_b128_cosine/best_generated.pt \
  --output runs/v4_s48_cosine_velocity \
  --epochs 10 --batch-size 16 --learning-rate 1e-3 \
  --components 3 --velocity-scale 1 --csv-units-per-mps 1 \
  --velocity-positive away --seed 20261107 --device cuda --no-progress \
  > runs/v4_s48_cosine_velocity/train.log 2>&1 &
```

- 监控：`tail -f runs/v4_s48_cosine_velocity/train.log`；`wc -l runs/v4_s48_cosine_velocity/metrics.jsonl`（10 行 = 完成）。
- 参考：V3 分支 10 epochs 约 5–6 h（单卡）；验证集 `conditional_mean_mae_matched` 0.427 m/s vs 几何先验 0.461 m/s，`moving_sign_accuracy` 0.798（阈值 0.2 m/s），说明 V 单位是 m/s、`away` 方向约定正确。
- `--max-train-examples N` 可缩短训练，但 checkpoint 会标记 `partial=True`；正式结果建议完整 10 epochs。

### 4) 全量生成 4 套

速度分支完成后，两进程各占一张卡：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
COMMON="--cache data_cache/single_person_v4_visibility_training \
  --checkpoint runs/v4_s48_ddp_b128_cosine/best_generated.pt \
  --velocity-checkpoint runs/v4_s48_cosine_velocity/best.pt \
  --source-data-root /mnt/data/lzy/workspace/mm-smpl/dataset \
  --source-split-manifest /mnt/data/lzy/workspace/mm-smpl/checkpoints/smpl/dataset_split.json \
  --output-root runs/v6_synth_v4cosine \
  --splits val test --sequences-file runs/v6_synth_v4cosine/sequences.txt \
  --steps 50 --batch-size 8 --device cuda"

CUDA_VISIBLE_DEVICES=0 nohup /root/miniconda3/envs/PT/bin/python tools/export_v6_synthetic.py $COMMON \
  --sets pred:20261112,pred:20261113 > runs/v6_synth_v4cosine/export_a.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup /root/miniconda3/envs/PT/bin/python tools/export_v6_synthetic.py $COMMON \
  --sets pred:20261114,gt:20261112 > runs/v6_synth_v4cosine/export_b.log 2>&1 &
```

产物：`runs/v6_synth_v4cosine/{pred_s20261112,pred_s20261113,pred_s20261114,gt_s20261112}/<sequence>/...`，以及共享的 `split.json`（两进程写入内容相同）。`--resume` 可续跑已完成的序列。

### 5) 4 次 V6 评测

```bash
cd /mnt/data/lzy/workspace/mm-smpl
for SET in pred_s20261112 pred_s20261113 pred_s20261114 gt_s20261112; do
  mkdir -p outputs/smpl_evaluation/v6_synth_$SET outputs/synth_fps_cache_unused/$SET
  /root/miniconda3/envs/PT/bin/python eval_smpl.py --version v6 \
    --data-root /mnt/data/lzy/workspace/mesh_gen/runs/v6_synth_v4cosine/$SET \
    --cache-root /mnt/data/lzy/workspace/mm-smpl/outputs/synth_fps_cache_unused/$SET \
    --split-manifest /mnt/data/lzy/workspace/mesh_gen/runs/v6_synth_v4cosine/split.json \
    --out-dir outputs/smpl_evaluation/v6_synth_$SET --device cuda
done
```

两次并行时用 `CUDA_VISIBLE_DEVICES=0/1` 各跑一个 set。注意 `--cache-root` 必须指向空目录，让 loader 走 `in_memory_fallback`，否则会误用真实数据的 FPS 缓存。

### 6) 汇总对比

```bash
cd /mnt/data/lzy/workspace/mesh_gen
/root/miniconda3/envs/PT/bin/python tools/compare_v6_synthetic_eval.py \
  --gt-dir /mnt/data/lzy/workspace/mm-smpl/outputs/smpl_evaluation/v6_native_earlystop \
  --set pred1=/mnt/data/lzy/workspace/mm-smpl/outputs/smpl_evaluation/v6_synth_pred_s20261112 \
  --set pred2=/mnt/data/lzy/workspace/mm-smpl/outputs/smpl_evaluation/v6_synth_pred_s20261113 \
  --set pred3=/mnt/data/lzy/workspace/mm-smpl/outputs/smpl_evaluation/v6_synth_pred_s20261114 \
  --set gt=/mnt/data/lzy/workspace/mm-smpl/outputs/smpl_evaluation/v6_synth_gt_s20261112 \
  --output-dir runs/v6_synth_v4cosine/comparison
```

输出：`comparison.md`、`comparison.json`、`per_sequence.csv`。

---

## 5. 结果口径与注意事项

- **公共帧对比**：合成评测与 GT 评测的 evaluated frames 可能不同（空行帧、`min_valid_points=24`、窗口质量过滤），对比脚本只统计两边都评测到的 `(sequence, frame)`；`coverage.csv` 的 `evaluated_fraction` 要一并报告。
- **三套 pred 的随机性**：同时改变 count head 抽样与扩散初始噪声，衡量的是完整生成方差；若后续需要“仅点数随机”的分解，需要再固定噪声种子单独跑一版。
- **GT 点数集**是 oracle 上界（使用真实点数），用于分离“点数误差”和“几何误差”，不能当作可部署配置。
- **速度**：分支输出为 CSV 约定（`away` 正向，m/s），与真实 CSV 的 V 列一致；格点化后的坐标再送分支，和 `render_sampling_grid_video.py` 的口径一致。
- **不把均匀性当质量指标**：按 `EVALUATION_STANDARD.md`，合成点云的非均匀聚团/疏密变化本身不是错误；最终判断以 V6 的 MPJPE/root MPVPE 等下游指标和 GT 对比为准，同时报告点数、覆盖和公共帧。
- **未实现/未验证**：8 条缺失序列的条件补建；20 步 DPM-Solver++ 的质量对照；仅改变 count 随机性的分解实验。
- **资源**：当前 capacity combined 训练结束前不要启动 GPU 任务；训练/评测进程只读约定不变，代码改动由使用者通过 Git 同步。
