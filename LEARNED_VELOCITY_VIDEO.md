# 实测 V / GT 点预测 V / 生成点预测 V 三栏视频

复用 `tools/render_sequence_video.py`，增加 `--velocity-checkpoint` 即可使用已训练速度分支。生成点数和 XYZ 均由原生成器自主预测，不向其传入 GT 点数或 GT V。

| 左栏 | 中栏 | 右栏 |
|---|---|---|
| 原始 GT XYZ，实测 CSV V 上色 | 与左栏完全相同的 GT XYZ、相同行顺序，学习分支预测 V 上色 | 自主生成 XYZ，学习分支预测 V 上色 |

三个视图共享原始世界坐标、同一 SMPL 网格、相机和色标。所有 V 按速度检查点配置转换为物理 m/s，并统一朝向雷达为正（红色）、远离为负（蓝色），接近零速度为绿色。默认色标 ±2 m/s，可用 `--velocity-limit 3` 修改；只影响显示饱和范围，不裁剪保存的 V 或 MAE。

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

## 批量覆盖动作：每段 250 帧及实时进度

`render_sequence_batch.py` 已接入同一学习速度三栏模式。以下命令在 val 中每种动作挑一条有效序列，选择 SMPL 姿态变化量最大的连续 250 帧；不依据生成质量、GT V 或雷达点云密度挑片。优先处理 jumpjack、walking、boxing，再处理其他动作。

```bash
python -m pytest -q tests/test_learned_video_batch.py tests/test_sequence_video.py tests/test_velocity.py

python -u tools/render_sequence_batch.py \
  --cache data_cache/single_person_v2_surface_velocity \
  --checkpoint runs/single_person_v3/best_generated.pt \
  --velocity-checkpoint runs/single_person_v3_velocity/best.pt \
  --velocity-output mean --velocity-limit 2 \
  --data-root dataset_compact --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --split val --one-per-action --prioritize-actions jumpjack walking boxing \
  --frames 250 --steps 50 --seed 20261107 --device cuda:1 --workers 1 \
  --output-dir runs/single_person_v3_velocity/videos/val_actions250_best_mean
```

默认一进程依次渲染，不要求同时占用多份 GPU 显存。选片阶段有序列进度；执行阶段有总视频进度（完成数、失败数、耗时和 ETA），并实时显示当前视频的逐帧预测/生成和编码进度。每段完整输出同时写入对应 `.log`。使用多 worker 时仅显示总进度，子进程输出保留在日志中，避免多个逐帧进度条混写。

输出目录包含每段 MP4、preview、NPZ、JSON、日志和 `manifest.json`。原命令重跑会检查配置并跳过匹配的完整视频；失败编码若只留下 NPZ，会复用其中的点和速度重新编码。已存在部分 MP4/preview/JSON 时会标记失败并提示检查，不自动删除。改变色标、速度权重或 mean/sample 模式时使用新目录。权重及缓存摘要写入 manifest；若同名权重在批量期间被训练覆盖，会标记失败，避免多段视频混用不同版本。

可以给相同命令额外加 `--plan-only`，只生成 manifest 而不采样或渲染。删除 `--one-per-action` 则覆盖 split 中全部可用序列，而不只每动作一条。序列没有足够连续帧时记录跳过原因；同一动作仍会尝试其他序列。若要检查实际随机生成速度，用新输出目录并改成 `--velocity-output sample`。

当前缓存只读核对可选出 20 段，均为 250 帧；实际运行结果以服务器 manifest 为准。这里是动作覆盖的活跃片段展示，不代表随机条件总体成绩，也不代表受试者平衡抽样。

| 动作 | 受试者 | 起止 frame_index |
|---|---|---|
| jumpjack | sjy | 54–303 |
| walking | sjy | 190–439 |
| boxing | sjy | 7–256 |
| backfall | fzz | 139–388 |
| backwalk | sjy | 853–1102 |
| bend | sjy | 26–275 |
| drink | sjy | 92–341 |
| front-leg-stretch | sjy | 614–863 |
| frontfall | sjy | 1568–1817 |
| goose-step | sjy | 126–375 |
| jogging | sjy | 347–596 |
| lie | sjy | 924–1173 |
| side-leg-stretch | sjy | 1437–1686 |
| sidebend | sjy | 1019–1268 |
| sidefall | fzz | 7–256 |
| sit | sjy | 151–400 |
| situp | sjy | 884–1133 |
| squart | sjy | 1596–1845 |
| sweeping | sjy | 1493–1742 |
| waving | sjy | 1622–1871 |
