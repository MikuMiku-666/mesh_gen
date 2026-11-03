# 表面速度 V2：服务器快速指南

本文用于运行 opt-in 的“增加表面速度条件”消融。它沿用现有 V2 的 SMPL、点云、划分和 train-only 归一化，只给 48 个表面锚点增加运动特征。完整基线与新版须使用独立缓存和输出目录；新建实验不从18维旧 checkpoint 恢复。同一22维任务可以从自己的检查点续训，更新评测协议无需重新训练。

已通过本机几何、速度方向、缺失历史、缓存隔离、训练/恢复/生成/评测测试。真实行走序列8帧复核中，本机新旧编码器的原有特征逐值一致；与服务器旧缓存的位置差异小于微米量级，法向存在小幅浮点差异。该检查不代表已完成新版全量缓存或训练，也不提供生成效果改善结论。

## 特征与适用条件

旧 V2 仍是默认配置，surface 特征为 18 维。只有准备缓存时显式加入 `--surface-velocity` 才构建新版 22 维：原 18 维后追加世界坐标表面中心差分速度 xyz（m/s），以及 signed 径向速度（朝向固定雷达为正）。这来自 SMPL 连续帧几何，不是 CSV 的 V 标签；CSV V 的符号和单位尚未验证。

中心帧必须有同一身份的连续上一帧来计算差分速度。缓存准备或条件导出遇到缺少有效上一帧时明确报错，不静默跳过窗口，不把未知速度冒充静态。原 SMPL 坐标处理、XYZ 处理、划分和 train-only 归一化保持 V1/V2 协议。新缓存仍引用 `data_cache/single_person_v1` 中的点缓存，因此保留 V1 缓存目录。

模型通过现有 encoder 将动态 surface_dim=22 的条件提供给 count head 和 denoiser；使用 `--architecture v2`，不需要新增 architecture 名称。未添加速度门控或局部损失；生成点局部速度密度审计当前尚未实现。此实验只增加输入条件，不包含所有物理信息，也不保证指标一定改善。

## 服务器准备

在服务器项目目录拉取本次文档和代码变更，然后准备独立缓存：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
git pull --ff-only
python -u -m radar_diffusion.prepare_v2 \
  --base-cache data_cache/single_person_v1 \
  --root dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --output data_cache/single_person_v2_surface_velocity \
  --surface-velocity
```

`--surface-velocity` 同时参与几何版本和缓存签名，旧 V2 默认与缓存不变。准备完成后检查实际样本数及缓存签名；应保留同一套有效窗口，计划值是 218930 个训练样本、batch=16 时每 epoch 13684 steps、10 epochs 共 136840 steps，实际以缓存输出为准。不要用 `--limit-per-split` 的 partial 缓存做正式训练。

## 从头训练

完整 V2 baseline 使用 10 epochs、batch 16、learning rate 0.0002、seed 1234。按相同设置训练新版，输出目录独立：

```bash
python -u -m radar_diffusion.train \
  --cache data_cache/single_person_v2_surface_velocity \
  --architecture v2 \
  --output runs/single_person_v2_surface_velocity_b16 \
  --device cuda \
  --epochs 10 \
  --batch-size 16 \
  --lr 0.0002 \
  --seed 1234 \
  --num-workers 4 \
  --eval-every 5000 \
  --generation-eval-every 5000 \
  --generation-eval-samples 128 \
  --generation-eval-repeats 2 \
  --generation-eval-seed 20261103 \
  --generation-eval-cohort-seed 20261103 \
  --generation-eval-steps 50 \
  --ema-decay 0.999
```

新建22维表面速度实验时，不要从18维的 `runs/single_person_v2_full_b16` 恢复；同一22维缓存的任务可以从自己的 `last.pt` 续训，更新评测协议不要求从头训练。保持其他模型默认值：width 192、6 blocks、6 heads、32 inducing tokens、diffusion steps 默认值。训练样本量与步数以缓存和训练日志为准。

## 导出新动作条件并采样

导出动作的中心帧也需要同一身份连续上一帧：

```bash
python -u -m radar_diffusion.prepare condition \
  --smpl new_motion/smpl.json \
  --frame-index 100 \
  --fps 15 \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --surface-velocity \
  --output generated/condition_surface_velocity.npz
```

将 `new_motion/smpl.json` 替换为合并 SMPL JSON 文件，帧率和目标帧号按实际动作填写。然后生成：

```bash
python -m radar_diffusion.sample \
  --checkpoint runs/single_person_v2_surface_velocity_b16/last.pt \
  --condition generated/condition_surface_velocity.npz \
  --output generated/radar_surface_velocity.npz \
  --samples 2 --steps 50 --device cuda
```

22 维条件需要匹配的新版 checkpoint；混用旧条件或旧缓存会报错。

## 独立生成评测

生成评测的口径、主指标和结果解释见[评测协议](EVALUATION_PROTOCOL_20261103.md)。训练内验证每5000步抽取128个固定条件、每条件采样2次，50个扩散步。验证 batch size 8、生成 seed 20261103 和 cohort seed 20261103 均固定；这些设置与训练 batch、学习率和训练 seed 独立。新版的 `best_generated.pt`、`best.pt` 和 `last.pt` 都应分别评估。选定实验设置后再使用测试集。

```bash
for checkpoint in best_generated best_loss last; do
  python -u -m radar_diffusion.evaluate \
      --cache data_cache/single_person_v2_surface_velocity \
      --checkpoint "runs/single_person_v2_surface_velocity_b16/${checkpoint}.pt" \
      --split val \
      --max-examples 128 \
      --batch-size 8 \
      --sample-steps 50 \
      --samples-per-condition 2 \
      --seed 20261103 \
      --cohort-seed 20261103 \
      --device cuda \
      --output "analysis/surface_velocity_v2_val_${checkpoint}.json"
done
```

独立评测可用 `--split val --max-examples 128 --samples-per-condition 2 --seed 20261103 --cohort-seed 20261103 --sample-steps 50 --batch-size 8`。`--cohort-seed` 固定按序列比例分层抽取的条件组；`--seed` 控制每个条件的生成噪声。训练内验证可用 `--validation-batch-size 8 --validation-seed 20261103` 固定验证损失口径。条件级生成 seed 由 base seed、sequence:frame 和 sample id 单独哈希得到，因此不依赖 batch 分组或之前条件生成了多少点；不同模型若预测点数 N 不同，不能保证逐点初始噪声完全相同。

训练中断后如需采用新协议，使用相同输出目录恢复训练以载入新代码。协议变化会重置相应的 best 分数并将旧 best 归档为 `previous_protocol_before_step_*`，权重、优化器和训练进度保留。恢复后继续训练才会让新评测生效；已在运行的进程不会热切换。`best.pt` 是兼容旧命名的 loss 代理最优权重，`best_loss.pt` 明示同一含义；`best_generated.pt` 按新主指标选择；`last.pt` 是最新恢复点。最终训练 step 也参加同一选择。

## 证据边界

`analysis/velocity_density_review_20261103/review.md` 中三条完整序列均来自 fzz：结果支持继续做表面径向速度输入消融，但样本范围有限；分层趋势并非所有动作都稳定，也不能推导确定性速度到点数公式。该审计研究真实数据，不审计模型生成结果。生成点的局部速度密度审计尚未实现，不应报告为已支持。当前实验没有速度门控、局部速度监督损失，也没有验证 CSV V 的符号或单位。


