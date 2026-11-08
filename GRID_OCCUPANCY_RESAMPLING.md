# 格点占据重采样实验

这一版重新抽取局部关联的占据形状，区别于上一版逐点就近取整。扩散生成点提供宏观位置、局部质量和总 N；从 **train** GT 提取的相对格点形状提供微观关联。不复制当前片段 GT，也不运行 RF 回波或 CFAR 仿真，属于统计观测模型。

## 工作方式

1. 标定阶段只读训练帧，转换成 `(range_bin, beam_b_bin, beam_e_bin)`。依据 26 邻接提取有连接关系的局部片段，保留同格多点及单点片段。每个片段默认最多 16 点，不把这一截断长度误称为完整连通簇大小分布。
2. 库中仅保存相对整数格偏移、片段长度和中心距离，不保存绝对 GT 点坐标。默认从固定 512 个训练条件各采最多 8 个片段，固定种子可复现。
3. 推理时按生成点位置选局部中心，在相近雷达距离的训练片段中抽样，把整个相邻格形状放在中心附近。小规模最优分配将新位置对应到原生成点的身份，限制每点移动（多点片段默认不超过 12 cm）。输出 N 与输入严格相同，允许重复格。
4. 不合适的片段尝试后会回退单点投影；真实抽中的单点模板也会保留。剩余位置不足时使用连通片段前缀，并记录截断次数。不会为了成条带而放大格距或强制删除孤立点。
5. 在新的 XYZ 上重新预测 V。mean/sample、可选 Doppler 量化规则保持显式。

这是首版局部经验模板模型，尚未按人体部位或动作学习完整占据概率，片段间无全局结构约束，也未建模跨帧相关。是否更真实必须通过 GT 参照指标及视频验证，不能仅凭重新排列就宣称物理仿真成功。

## 第一步：服务器标定训练片段库

同步代码后，在服务器仓库执行：

```bash
python -m pytest -q tests/test_grid_occupancy.py tests/test_sampling_grid.py tests/test_velocity.py

python -u tools/fit_grid_occupancy.py \
  --cache data_cache/single_person_v2_surface_velocity \
  --grid-profile training-audit \
  --max-frames 512 --patches-per-frame 8 --max-patch-points 16 \
  --seed 20261108 \
  --output runs/single_person_v3_velocity/occupancy/train_motifs_v1.npz
```

工具没有 val/test 标定选项，也拒绝 train 与留出序列重叠。默认用已在训练样本确认的 2.404 m 原点；多场景可传 `--scene-origins origins.json`，格式为 `{"训练序列名":[X,Y,Z]}`。未知序列使用预设原点。

如果一帧 GT 投影的 P95 误差超过 2 mm，或出现配置量程外/雷达后方点，则整帧跳过并记录原因，不把错位场景默认为真实格内噪声。标定输出会显示接受/跳过帧数、模板数、多点模板比例。大量跳过时，先核对场景参数；不要通过放宽误差阈值掩盖错位。该库只代表实际接受的训练场景，可能有选择偏差。

## 第二步：对现有开合跳生成点重采样

```bash
python -u tools/render_sampling_grid_video.py \
  --input runs/single_person_v3_velocity/videos/val_actions250_best_mean/normal_sjy_people1_fast_move_jumpjack_001_54_303.npz \
  --grid-profile training-audit \
  --occupancy-bank runs/single_person_v3_velocity/occupancy/train_motifs_v1.npz \
  --resample-max-move 0.12 \
  --cache data_cache/single_person_v2_surface_velocity \
  --xyz-checkpoint runs/single_person_v3/best_generated.pt \
  --velocity-checkpoint runs/single_person_v3_velocity/best.pt \
  --velocity-source recompute --velocity-output mean \
  --frames 250 --seed 20261108 --device cuda:1 \
  --output runs/single_person_v3_velocity/grid_simulation/jumpjack_occupancy_v1.mp4
```

三栏为 **GT／原始生成／占据重采样**。没有新的 XYZ 扩散采样，GT 只用于第一栏和报告。库中若包含当前 val/test 序列，会拒绝运行。输出原点取训练阶段确认的场景配置，这个开合跳 val 片段此前也已只读验证匹配 2.404 m，不能对所有场景盲用同一高度。

三栏共用新的蓝—深紫—红色标：低速/零速度使用深紫色，远离雷达为蓝色、朝向雷达为红色；缺失速度为单独的浅灰色。没有白色中心段，避免低速点在白背景上消失。配色只改变显示，不改变 V 或误差计算。已有 MP4 需要用其 NPZ 重新编码才会更换颜色，不会随代码同步自动改变。

可先用 `--frames 30` 和新输出前缀检查流程，再跑 250 帧。走路/拳击可替换为已有的：

- `normal_sjy_people1_fast_move_walking_001_190_439.npz`
- `normal_sjy_people1_fast_move_boxing_001_7_256.npz`

验证选择参数后可更换种子做重复实验。12 cm 不是物理分辨率，是保护宏观分布的实验移动上限；可显式调整并记录。改变原点时模板可以跨原点使用，但格距、角度步长和范围必须一致；不同设备配置须另建库。

## 如何确认这次真的重采样

JSON `projection_summary` 增加：

- `rearranged_from_projection_points`：与逐点投影相比，实际换了格点的位置数。为零表示没有产生额外重排，不能宣称成功。
- `motif_assigned_points`：由多点关联模板安排的点数。
- `sampled_singleton_points`：来自真实单点模板的点数。
- `singleton_fallback_points`：因空间稀疏、边界或移动限制而回退的点数。
- `resampled_displacement_m`：启用模板库时，原始生成点到最终重采样位置的位移统计。`projection_displacement_m` 始终只保留纯逐点投影位移，不再被重采样位移覆盖，两种移动分开报告。

每帧 `resampling_diagnostics` 还记录模板数、截断次数及实际满足移动上限的点比例。回退点使用原投影，因此范围外等特殊点仍可能超过 12 cm，不能把上限理解为所有异常点的硬保证；全体位移统计和异常点数继续报告。

**报告兼容性（2026-11-08）**：`projection_displacement_m` 自本次修复起始终表示纯逐点投影位移；模板库模式的最终位移在 `resampled_displacement_m`。本次修复之前生成的 bank 报告曾把最终重采样位移写入 `projection_displacement_m`，新旧报告不要直接混用；旧 MP4 需要按新代码重新渲染才会产生新口径 JSON。图册格点卡片优先显示最终重采样位移，旧的非模板库格点视频继续显示投影位移。对应回归测试为 `tests/test_velocity_gallery.py`，交接说明见 [HANDOVER_20261108.md](HANDOVER_20261108.md)。

`spatial_comparison` 同时计算 raw、projection_only、projected（此时代表重采样）三组对同一 GT 的 Chamfer、尾部误差、F1 和参照密度，确保空间改善不是靠破坏宏观分布获得。

`occupancy_comparison` 比较投影/重采样与 GT 的 26 邻域占据度直方图 TV、各方向的相邻占格比例误差及重复点比例误差，均是到 GT 的差异而非越整齐越好。逐帧原值保存在 `occupancy_diagnostics`。GT 格残差若较大，这些占格诊断也可能受到原点错位影响，应先核对标定。不能依据该 val 片段反复选出最像它的训练模板或重新拟合原点。

本次仅本地实现和静态检查，没有运行本地测试、标定或渲染，没有修改现有服务器数据、权重和训练。现有无 `--occupancy-bank` 的命令继续做纯格点投影，便于保留对照。

## 批量覆盖已有 20 种动作

同步后执行，读取原视频目录的 manifest，保持原片段起点及顺序，不重新采样 XYZ。先处理 jumpjack、walking、boxing，其余覆盖原来的弯腰、抬腿、正步、深蹲、跑步、扫地、挥手及跌倒等。

```bash
python -u tools/render_occupancy_batch.py \
  --source-dir runs/single_person_v3_velocity/videos/val_actions250_best_mean \
  --occupancy-bank runs/single_person_v3_velocity/occupancy/train_motifs_v1.npz \
  --cache data_cache/single_person_v2_surface_velocity \
  --xyz-checkpoint runs/single_person_v3/best_generated.pt \
  --velocity-checkpoint runs/single_person_v3_velocity/best.pt \
  --grid-profile training-audit --resample-max-move 0.12 \
  --velocity-output mean --velocity-limit 2 \
  --frames 250 --seed 20261108 --device cuda:1 --workers 2 --cpu-threads 2 \
  --output-dir runs/single_person_v3_velocity/videos/val_actions250_occupancy_v1
```

`--workers 2` 同时执行两个独立视频进程，分别加载模型并渲染；调度使用线程池，Matplotlib 在各自子进程中隔离。建议先用 2，资源充足再尝试 4，不保证线性加速。`--cpu-threads 2` 限制每个视频进程的计算线程数。多进程时终端显示总进度、运行/完成/失败数量，每段逐帧进度写入其日志；`--workers 1` 实时显示当前视频的逐帧进度。可以用 `tail -f 视频文件前缀.log` 查看某段详情。

manifest 更新加锁，网页只收录已完成的视频，并在每段结束时更新 `index.html`。匹配配置的已完成视频可以跳过；可以在旧串行目录中修改 workers/cpu-threads 后继续，执行并发数不改变实验配置。须先结束旧批量进程，不要同时启动两个批次写同一目录；运行中进程不会自动应用新代码。残缺文件会标记失败而不会删除。更换模型、模板或配置应使用新目录。如果需要一部分动作，可加 `--actions jumpjack walking boxing goose-step front-leg-stretch`。当前统一原点只是这轮对照设置，各场景是否匹配仍以 GT 格残差核查，不能按更好看的视频调原点。

并发调度回归：`python -m pytest -q tests/test_occupancy_batch.py tests/test_velocity_gallery.py`。本次未在本地运行这两项测试或启动批量任务。

交接入口和未完成事项见 [HANDOVER_20261108.md](HANDOVER_20261108.md)。
