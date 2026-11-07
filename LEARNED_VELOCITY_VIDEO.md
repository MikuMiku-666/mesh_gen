# 实测 V / GT 点预测 V / 生成点预测 V 三栏视频

复用 `tools/render_sequence_video.py`，增加 `--velocity-checkpoint` 即可使用已训练速度分支。生成点数和 XYZ 均由原生成器自主预测，不向其传入 GT 点数或 GT V。

| 左栏 | 中栏 | 右栏 |
|---|---|---|
| 原始 GT XYZ，实测 CSV V 上色 | 与左栏完全相同的 GT XYZ、相同行顺序，学习分支预测 V 上色 | 自主生成 XYZ，学习分支预测 V 上色 |

三个视图共享原始世界坐标、同一 SMPL 网格、相机和色标。所有 V 按速度检查点配置转换为物理 m/s，并统一朝向雷达为正（红色）、远离为负（蓝色）。默认色标 ±2 m/s，可用 `--velocity-limit 3` 修改；只影响显示饱和范围，不裁剪保存的 V 或 MAE。

## 服务器命令

同步本地代码后，在服务器仓库根目录执行：

```bash
python -m pytest -q tests/test_sequence_video.py tests/test_velocity.py tests/test_xyzv_metrics.py

python tools/render_sequence_video.py \
  --cache data_cache/single_person_v2_surface_velocity \
  --checkpoint runs/single_person_v3/best_generated.pt \
  --velocity-checkpoint runs/single_person_v3_velocity/best.pt \
  --velocity-output mean --velocity-limit 2 \
  --data-root dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --sequence normal_fzz_people1_fast_move_boxing_001 --split val \
  --frames 150 --steps 50 --seed 20261107 --device cuda:1 \
  --output runs/single_person_v3_velocity/videos/boxing_best_mean.mp4
```

示例序列已核对属于当前 val。默认从第一个有效条件窗口中心开始，可显式指定 `--start-frame`；整个区间必须连续，不能越过缺失帧。可先用 `--frames 10 --steps 10` 和新输出路径做流程检查，再跑正式片段。

`--velocity-output mean` 是条件均值，用于观察 GT 逐点预测与 MAE；`sample` 则从模型分布随机采样，适合查看实际生成速度的幅度与随机性。两种模式在三个面板标题中明确标注，不把均值图当作采样分布图。V 的种子与 XYZ 独立；同一父 XYZ 权重、片段、步数与 seed 下，更换速度权重或 mean/sample 模式不会改变 XYZ。

GT 位置上的 V 预测不读取实测 V，实测标签只用于左栏颜色及报告。顶部显示当前帧 GT 点上的 V MAE；JSON 记录整段点平均 MAE、`|实测 V| > 0.2 m/s` 的方向准确率及逐帧 MAE。右栏生成点没有逐点真实 V 对应，仅用于与左栏作分布和视觉比较，不输出伪造的生成点逐点 MAE。

输出 MP4、首帧预览、NPZ 和 JSON 均使用新的文件名前缀，不覆盖旧文件。NPZ 保留 `gt_velocity_toward_mps` 与 `generated_velocity_toward_mps`，后者按每帧“GT 点预测 / 生成点预测”两栏打包，严格与 `generated_offsets` 的行配对。JSON 记录速度检查点实际 epoch、摘要、单位与正负方向配置、mean/sample 模式，便于确认用了哪一轮。

## 重渲染与模型比较

保存的 NPZ 已包含所有预测速度；换相机、色标或裁剪片段时不再加载模型：

```bash
python tools/render_sequence_video.py \
  --render-only runs/single_person_v3_velocity/videos/boxing_best_mean.npz \
  --velocity-limit 3 --camera-azim -45 \
  --output runs/single_person_v3_velocity/videos/boxing_best_mean_limit3.mp4
```

重渲染会自动识别预测速度字段，仍使用原来的三栏语义；不重复执行最近顶点投影。若通过 `--start-frame` / `--frames` 裁剪，点、offset 和速度数组同步裁剪，并对选中片段重新计算 MAE。不能将新的 `--velocity-checkpoint` 与 `--render-only` 混用，以免误以为保存的预测已被替换。

比较第 9 轮与 best：先确认 `last.pt` 的实际 epoch 为 9，最好单独保留对应 epoch 文件，以免后续训练覆盖。然后对两份速度权重运行完全相同的视频命令，只修改 `--velocity-checkpoint` 与输出文件名；JSON 中的 `velocity_epoch` 必须确实是 9，不能按文件名猜测。脚本加载时核对文件是否变化，加载完成后固定使用内存中的同一份模型。

视频只能辅助定位动作和部位问题。选模还需要固定 512 个真实 XYZ 条件的 NLL/均值 MAE，以及固定条件自主 XYZV 报告。第 9 轮对照命令如下，要求 `epoch_009.pt` 是实际保存的第 9 轮 checkpoint：

```bash
python -m radar_diffusion.train_velocity \
  --cache data_cache/single_person_v2_surface_velocity \
  --xyz-checkpoint runs/single_person_v3/best_generated.pt \
  --resume runs/single_person_v3_velocity/epoch_009.pt --evaluate-only \
  --split val --max-eval-examples 512 --seed 20261107 \
  --velocity-positive away --csv-units-per-mps 1 --velocity-scale 1 \
  --output runs/single_person_v3_velocity/val_velocity_epoch009.json --device cuda:1

python -m radar_diffusion.evaluate_xyzv \
  --cache data_cache/single_person_v2_surface_velocity \
  --xyz-checkpoint runs/single_person_v3/best_generated.pt \
  --velocity-checkpoint runs/single_person_v3_velocity/epoch_009.pt \
  --velocity-positive away --csv-units-per-mps 1 \
  --split val --max-examples 128 --samples-per-condition 4 --sample-steps 50 \
  --seed 20261107 --cohort-seed 20261107 --device cuda:1 \
  --output runs/single_person_v3_velocity/xyzv_val_epoch009.json
```

以上文件不会由本指南自动创建。若第 9 轮仍在训练，只能比较前面已完成轮次；批次中间的训练 loss 不能与完整验证 best 直接比较。当前训练器仅保存 best/last，已被覆盖且不是 best 的历史轮次无法直接恢复，需在下一次覆盖前保留。

本次按仓库约定仅在本地修改代码并作静态检查，没有在本地生成视频或运行测试，没有改动服务器训练、数据和权重。
