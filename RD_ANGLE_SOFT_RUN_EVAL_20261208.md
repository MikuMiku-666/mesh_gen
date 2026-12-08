# Stage 1 联合测角 soft 变体：全量验证、选型与测试集评估（2026-12-08）

本文记录 `rd_angle_logits_parts_occupancy_joint_soft_20261207_gpu1_b8` 训练完成后的全量验证、选型依据与一次性测试集评估。**未修改训练配置、未重跑训练**；全部为评测与只读核对。

## 1. 运行身份

- 输出根：`runs/rd_angle_logits_parts_occupancy_joint_soft_20261207_gpu1_b8/`，代码快照为同目录 `code/`（`train_gpu.py` + `radar_diffusion/`）。
- 关键参数：`--mode logits --batch-size 8 --steps 194475 --rd-gt-only-steps 38895 --rd-pred-ramp-steps 38895 --joint-detector-start-step 116685 --joint-detector-lr 5e-06 --joint-detector-scope full --joint-detector-warmup-steps 500 --joint-rd-weight 1 --lr 3e-4 --min-lr 2e-05 --warmup-steps 1000 --width 128 --heads 4 --threshold .25 --part-mass-weight 1.0 --part-count-weight 0.1 --part-coverage-weight 1.0 --part-loss-version occupancy --part-pool-topk 32`。
- soft 变体参数：`--unmatched-soft-weight 0.1 --unmatched-soft-sigma 1.5 1.5 --unmatched-soft-min-mass 0.05`。
- 数据：`--cache data_cache/single_person_smpl_holdout_20261129_armfix_20261205/training`、`--rd-cache data_cache/rd_first_hit_compact_holdout_20261129`、`--detector runs/rd_detector_f6_c30_b16_armfix_20261205/best_loss.pt`。
- 训练历史：首轮在 `--joint-detector-start-step 116685` 打开检测器梯度的第一步反向时 `CUDA error: out of memory`；2026-12-07 13:47 以 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`、`CUDA_VISIBLE_DEVICES=1`、`--resume .../training/last.pt` 续跑（`launch_gpu1_resume_20261207.sh`），2026-12-08 05:44 跑完 194,475 步（续跑段 15h48m），续跑日志中 `out of memory` / `Traceback` / `CUDA error` 命中数为 0。

## 2. 评测口径

- 脚本：同一代码快照的 `radar_diffusion.evaluate_rd_angle`。
- 参数：`--split {val,test} --max-clips 0 --device cuda:0 --batch-size 8 --sample-angles --angle-temperature 0.5 --samples 2 --report-body-parts`，与训练内验证口径一致。
- 检测器：命令行传原始 Stage 1 权重，脚本在 checkpoint 含 `detector_model` 时自动改用联合阶段微调后的检测器；四份报告均为 `detector_finetuned=true`。
- 队列：val 4,548 clips、test 8,442 clips（`--max-clips 0` 即全部 clip）。

复现命令（替换 `--split` 与输出名即可）：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
RUN=runs/rd_angle_logits_parts_occupancy_joint_soft_20261207_gpu1_b8
PYTHONPATH=$PWD/$RUN/code CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 -u -m radar_diffusion.evaluate_rd_angle \
  --cache data_cache/single_person_smpl_holdout_20261129_armfix_20261205/training \
  --rd-cache data_cache/rd_first_hit_compact_holdout_20261129 \
  --detector runs/rd_detector_f6_c30_b16_armfix_20261205/best_loss.pt \
  --checkpoint $RUN/training/milestone_194475.pt \
  --output $RUN/eval_full_test_milestone_194475.json \
  --split test --max-clips 0 --device cuda:0 --batch-size 8 \
  --sample-angles --angle-temperature 0.5 --samples 2 --report-body-parts
```

## 3. 选型：四个候选权重完全相同

对 `milestone_194475.pt`、`best_oracle.pt`、`best_pred_part_recall_10cm.pt`、`best_joint_pred_f1_10cm.pt` 逐一 `torch.load` 比对：

- `model` 与 `detector_model` 的全部张量逐个 `torch.equal` 为真；
- `step` 均为 194,475，其余非权重字段（除 `optimizer` / `rng` 未比）也无差异；
- 四份全量 val 报告数值逐位一致。

即最后一次里程碑在所有被跟踪的指标上都是本轮最好，`best_*` 只是同一份权重的不同落盘文件，**选型无分歧，选定 `milestone_194475.pt`**。

## 4. 全量验证结果

| 指标 | 全量 val（4,548 clips） | 参考：155,580 步的 50% 子集（2,274 clips） |
|---|---:|---:|
| oracle 中位 / 10 cm 内 | 0.1459 m / 34.28% | 0.1429 m / 35.13% |
| fast oracle 中位 / 10 cm 内 | 0.1490 m / 33.58% | 0.1456 m / 34.34% |
| predicted exact 中位 / 10 cm 内 | 0.1354 m / 24.36% | 0.1323 m / 24.98% |
| predicted displaced 中位 / 10 cm 内 | 0.1993 m / 18.14% | 0.1965 m / 18.45% |
| RD 精确格 F1 / recall / precision | 0.5996 / 0.6582 / 0.5506 | 0.5999 / 0.6558 / 0.5528 |
| part_count_mae | 4.493 | 4.476 |
| distal_recall_10cm / priority_recall_10cm | 0.4748 / 0.4727 | 0.4717 / 0.4711 |
| arm gate 命中帧占比 | 11.43% | — |

全量比 50% 子集低 0.4–0.6 个点，属于换队列（2,274 → 4,548 clips）的正常差异，不构成退化证据。

## 5. 测试集结果（只跑一次）

| 指标 | val（4,548 clips） | test（8,442 clips） |
|---|---:|---:|
| oracle 中位 / 10 cm 内 | 0.1459 m / 34.28% | 0.1459 m / 35.28% |
| fast oracle 中位 / 10 cm 内 | 0.1490 m / 33.58% | 0.1644 m / 31.89% |
| predicted exact 中位 / 10 cm 内 | 0.1354 m / 24.36% | 0.1280 m / 24.49% |
| predicted displaced 中位 / 10 cm 内 | 0.1993 m / 18.14% | 0.2083 m / 17.26% |
| RD 精确格 F1 / recall / precision | 0.5996 / 0.6582 / 0.5506 | 0.5762 / 0.6124 / 0.5441 |
| part_count_mae | 4.493 | 3.861 |
| distal_recall_10cm / priority_recall_10cm | 0.4748 / 0.4727 | 0.4093 / 0.4046 |
| arm gate 命中帧占比 | 11.43% | 8.69% |

## 6. 解读

- **角度侧对未见受试人基本无退化**：oracle 中位与 val 完全一致（0.1459 m），10 cm 内高 1.0 个点；端到端 `predicted exact` 中位 0.1280 m 略优于 val，10 cm 内 24.49% vs 24.36%。
- **退化集中在两处**：
  1. RD 侧：精确格 F1 0.5996 → 0.5762、recall 0.6582 → 0.6124（−4.6 个点），与 `fast oracle` 10 cm 内 33.58% → 31.89% 相互印证；这是联合阶段微调后的检测器在未见受试人上的召回下降。
  2. 远端部位覆盖：`distal_recall_10cm` 0.4748 → 0.4093（−6.6 个点）、`priority_recall_10cm` 0.4727 → 0.4046（−6.8 个点），手/脚在未见受试人上明显更难。
- **不能用"手臂错位帧更多"解释退化**：手臂一致性门控在 test 上触发更少（8.69% vs 11.43%）。
- 计数没有崩：`part_count_mae` 在 test 上更好（3.861 vs 4.493）。

## 7. 限制与未完成项

- 测试集只对选定权重评估过一次，未在 test 上比较任何其他候选，符合"测试集留给最终评估、模型选择以大验证为依据"。
- 本轮只评估了 soft 变体。nosoft 对照（`rd_angle_logits_parts_occupancy_joint_nosoft_20261207_cpu_c30`）迁到 PPU1 后按用户要求停在 step 56,475，**未跑完、未评测**，因此 soft vs nosoft 的对照目前没有可比数字。
- `--validation-fraction .5` 的里程碑验证与本文的全量口径不可直接混用分母（2,274 vs 4,548 clips）。
- 报告中的 `predicted exact` / `displaced` 是端到端（检测器预测 RD + 角度）口径；`oracle` 系列使用 GT RD 格，是角度模型的上限参考。

## 8. 产物

- 全量 val：`eval_full_val_{milestone_194475,best_pred_part_recall_10cm,best_joint_pred_f1_10cm,best_oracle}.json`
- 测试集：`eval_full_test_milestone_194475.json`
- 脚本：`eval_full_val_20261208.sh`、`eval_full_test_20261208.sh`；日志同名 `.log`
- 权重：`training/milestone_194475.pt`（= 各 `best_*.pt`）、`training/detector_finetuned_{last,best_pred,best_joint}.pt`
