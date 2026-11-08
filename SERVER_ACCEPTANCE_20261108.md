# 2026-11-08 服务器准备验收

当前 V4 训练未运行。服务器代码、完整物理缓存、组合训练索引及最终启动脚本已准备，使用方式见 [PHYSICS_VISIBILITY_TRAINING.md](PHYSICS_VISIBILITY_TRAINING.md)。曾按用户中途指示短暂启动，随后停止，并按用户最新要求丢弃该次输出。正式输出目录不存在，供用户同步代码后开始全新训练。

服务器项目目录：`/mnt/data/lzy/workspace/mesh_gen`。本轮日志与验证产物：

```text
runs/validation/visibility_v2_20261108_agent_23d6efa7/
```

## 已通过的检查

| 项目 | 结果 |
|---|---|
| 完整回归 | `186 passed in 27.66s`，日志 `pytest_v4_complete.log` |
| 新 SMPL 导出→独立采样补充测试 | `4 passed in 3.46s`，日志 `pytest_fresh_smpl_sampling.log` |
| Native / NumPy 合成与缓存工具回归 | `22 passed in 3.25s` |
| 100 个真实动作帧 NumPy/native 对照 | 命中面逐像素一致；距离在双精度容差内一致；区域特征最大误差 0 |
| 栅格化平均单帧耗时 | NumPy 0.981 s；native 0.049 s（相同服务器、同组帧） |
| 串行/并行完整缓存对照 | 6 个真实 SMPL 帧，所有序列及区域数组完全一致 |
| 4× / 8× smoke | 每个划分一整条序列，均完成构建与数据契约检查 |
| 断点复用 | 三条 smoke 序列 NPZ 的 SHA256 重跑前后不变 |
| 全量缓存 | 190 序列、314,350 帧；16 workers 构建约 17 分 15 秒 |
| 全量逐序列验收 | dtype/shape、来源 hash、区域划分、逐帧对齐、有限值、聚合及窗口中心全部通过 |
| V4 小型训练链路 | 合成数据训练、检查点恢复、离线评测通过；只用于验收 |
| PPU 合成验证 | 前向、反向、物理编码器梯度、未训练权重读写及采样通过 |
| PPU 真实数据验证 | batch 16、4 个加载进程、包含最大 N=1985 的训练帧；前后向与物理分支梯度均通过 |
| 真实 SMPL 条件导出与采样 | 不读点云目标作为条件；未训练模型、强制 N=3，仅验证通路 |
| 最终训练脚本 | bash 语法和 `--help` 通过；正式输出目录未启动训练 |

耗时是本轮实测，不保证其他机器或姿态具有相同速度。Native 只替换数值等价的射线栅格化实现，特征聚合保持 NumPy。

## 全量物理缓存摘要

缓存：`data_cache/single_person_v3_visibility_v2`，版本 `human_visibility_v2`。

| 划分 | 序列 | 原始帧 | 有效网格帧 | 有效窗口中心 |
|---|---:|---:|---:|---:|
| train | 132 | 222950 | 221732 | 218930 |
| val | 31 | 52159 | 52120 | 51686 |
| test | 27 | 39241 | 39241 | 38812 |
| 合计 | 190 | 314350 | 313093 | 309428 |

1,257 个无效非中心网格帧保留原始行位置，不压缩或移动行；所有被采用的窗口中心均具有有效物理条件。

组合训练索引：`data_cache/single_person_v4_visibility_training`，版本 4；引用原 22D 几何及独立物理缓存。13D / 8D 标准化仅由 train 的 218,930 个有效中心拟合。

## 占据重采样

训练模板库已生成：443 个训练帧接受、69 个跳过，共 3,537 个模板，多点模板占比 81.37%。跳过规则保持原阈值，未为视频放宽场景匹配条件。

三种动作各 30 帧的 smoke 已完成；250 帧批量视频完成 18 段。用户明确允许跳过 jumpjack / walking 两段补跑，已停止该补跑；中间文件保留，不再阻塞训练准备。此项不宣称 20 段全部验收通过，记录见 `occupancy_skipped_by_user.json`。

## 正式启动

用户在服务器 PT 环境执行：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
bash tools/train_visibility_v4.sh
```

输出为 `runs/single_person_v4_visibility`，与原 V3 分开。训练计划沿用 V3 基线：10 epochs、batch 16、width 192、6 blocks、6 heads、lr 0.0002、EMA 0.999、设备 `cuda:1`。

恢复命令：

```bash
bash tools/train_visibility_v4.sh \
  --resume runs/single_person_v4_visibility/last.pt
```

验收目录中的 `v4_untrained_*sanity.pt` 和强制点数样本不是训练结果；本轮真实 PPU 验收没有执行优化器更新。已有数据、V3 权重和其他训练任务保留。

## 结果边界

本记录确认实现与训练准备链路可运行，不证明生成质量改善。正式训练后仍需 V3/V4 的真实留出集、多 seed 对照，联合看数量、位置、覆盖、GT 参照密度与速度。散射代理和占据后处理未合入 V4 训练；没有新增均匀化、去团块或孤立回波删除。

`training_readiness.json`、`check_full_visibility.json`、`native_equivalence.json`、`parallel_equivalence.json`、`resume_integrity.json` 保存机器可读结果；本次同步前的服务器源文件备份保存在同目录的 `source_before/`。
