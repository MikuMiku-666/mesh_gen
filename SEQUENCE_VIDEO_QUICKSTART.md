# 连续序列三维视频

`tools/render_sequence_video.py` 将一段连续序列渲染成 MP4。画面从左到右是 **GT + SMPL、生成 A + SMPL、生成 B + SMPL**，全部为三维视图，没有单独的 XY 投影。

三个视图使用同一世界坐标、相机角度和整段固定的坐标范围。SMPL 使用原始标注的姿态、旋转和绝对位置；GT 与生成点云按训练缓存的尺度还原到世界坐标，单位为米。不根据 GT 移动生成点云，也不删除聚团或孤立回波。每个视图显示当前点数。

## 服务器运行

在项目根目录运行。以下示例使用 v3 的 22D 表面速度缓存与生成评测最佳权重；也可以把 checkpoint 换成 `last.pt`，或换成 v2 对应的缓存和权重。

```bash
python tools/render_sequence_video.py \
  --cache data_cache/single_person_v2_surface_velocity \
  --checkpoint runs/single_person_v3/best_generated.pt \
  --data-root dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --sequence normal_fzz_people1_fast_move_walking_001 \
  --split val \
  --start-frame 100 --frames 150 \
  --steps 50 --device cuda \
  --output runs/single_person_v3/videos/walking_100_249.mp4
```

V4 使用 `--cache data_cache/single_person_v4_visibility_training --checkpoint runs/single_person_v4_visibility/best_generated.pt`，其余参数相同。加 `--radial-velocity` 可同时显示径向速度着色，近零速度为绿色。

`--sequence` 是序列目录名，必须属于指定的 `--split`。`--start-frame` 指原始标注的 `frame_index`，不是划分后的样本序号。省略时从该序列第一个有效条件窗口中心开始；`--frames 0` 读取从起点到序列结束的全部有效中心帧。模型需要前后文，因此序列首尾的一部分原始帧不会成为有效中心帧。

请求的区间必须连续、完整、时间戳递增且没有超过缓存阈值的时间断点。脚本不会跳过缺帧后拼接动作；遇到这种情况应选择另一段连续区间。

默认分辨率是 1920×720，帧率根据缓存时间戳的中位间隔计算。可用 `--fps 15` 指定播放帧率；这会改变播放速度。单帧预览需要显式指定 `--fps`。

需要 FFmpeg。已安装的 `ffmpeg` 可直接使用；也可以安装提供编码器的可选依赖：

```bash
python -m pip install imageio-ffmpeg
```

或者用 `--ffmpeg /absolute/path/to/ffmpeg` 指定已有程序。渲染无需桌面窗口，采样与渲染各自有进度条。

## 输出和多样性

相同文件名前缀下保存四个文件：

- `.mp4`：三维并排视频。
- `.preview.png`：首帧预览。
- `.npz`：逐帧 GT、两次生成点云、完整 SMPL 网格、时间戳及随机种子。
- `.json`：权重步数、坐标约定、相机、帧率、点云数据路径等运行信息。

默认输出示例位于被 Git 忽略的 `runs/` 内；图片、视频和 NPZ 本身也已在 `.gitignore` 中。脚本不会覆盖已有视频或同名产物。

A、B 在每一帧使用不同种子独立采样，点数由模型自行预测，生成过程不提供 GT 点数。用 `--seed` 改变整组结果；相同设置可复现相同采样条件。当前模型仍是单帧生成：相邻帧也独立采样，没有额外的时间平滑，因此视频可以直接观察逐帧波动。

本次 21 种动作、27 段测试视频的用户观察，以及验证集诊断和无需训练的相关采样对照命令，见 [V3 视频观察与时间连续性诊断记录](TEMPORAL_CONTINUITY_FINDINGS_20261103.md)。正式诊断结果待服务器运行。

## 批量覆盖测试集动作

`tools/render_sequence_batch.py` 对指定划分的每条序列选取一段连续片段，覆盖该划分中全部动作和受试者。默认每段 150 帧，选择 SMPL 关节旋转变化总量最大的有效连续区间（同分取最早），不根据生成效果或雷达点云密度筛选。该选择适合查看活跃动作，不代表随机抽样的测试集指标。

```bash
python tools/render_sequence_batch.py \
  --cache data_cache/single_person_v2_surface_velocity \
  --checkpoint runs/single_person_v3/best_generated.pt \
  --data-root dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --split test --frames 150 --steps 50 --device cuda \
  --output-dir runs/single_person_v3/videos/test_actions
```

加 `--plan-only` 只保存 `manifest.json` 选段清单，不启动生成。默认串行，可按显存和 CPU 余量加 `--workers 3` 并行生成。每段视频有独立 `.log`；重复运行同一命令可跳过已完成项。编码失败但已保存 NPZ 时会使用 `--render-only` 恢复；存在其他部分产物时保留现场并标记失败，避免覆盖。输出目录和日志均在 Git 忽略的 `runs/` 下。

## 时序噪声对比画廊

`tools/render_temporal_noise_batch.py` 用于对比独立坐标噪声与帧间 AR(1) 相关噪声。它按动作从指定划分选段，默认每动作 1 段连续 300 帧；每段输出 3 个三栏视频：GT、独立噪声、AR(1) 噪声，对应 `--noise-rhos` 中的每个值。同一帧各生成面板共享点数采样；同一片段所有视频共享世界坐标范围。采样 NPZ 先落盘，编码中断后重跑可复用。

```bash
python -u tools/render_temporal_noise_batch.py \
  --cache data_cache/single_person_v2_surface_velocity \
  --checkpoint runs/single_person_v3/best_generated.pt \
  --data-root dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --output-dir runs/single_person_v3/temporal_noise_gallery_YYYYMMDD_HHMMSS \
  --split test --frames 300 --clips-per-action 1 \
  --noise-rhos 0.4 0.6 0.8 --steps 50 --device cuda
```

先加 `--plan-only` 查看 `manifest.json` 中的选段；正式运行复用同一输出目录和参数。输出目录内 `index.html` 是离线网页，支持动作筛选、同步播放、暂停和倍速。该工具只关联坐标噪声，不改变点数采样。rho 候选和结果解释见 [时序噪声诊断记录](TEMPORAL_CONTINUITY_FINDINGS_20261103.md)；不要根据测试集画廊回调超参。

## 换角度，无需重新生成

```bash
python tools/render_sequence_video.py \
  --render-only runs/single_person_v3/videos/walking_100_249.npz \
  --camera-elev 25 --camera-azim 35 \
  --output runs/single_person_v3/videos/walking_100_249_other_view.mp4
```

此模式不加载模型、缓存或 SMPL 资源。`--camera-elev` 控制俯仰角，`--camera-azim` 控制水平观察方向；默认分别为 20、-65 度。加 `--rotate-camera` 可让三个视图的相机同步绕场景旋转一周；默认相机固定，便于比较动作与点云变化。

`--mesh-alpha 0.10` 控制网格透明度，`--point-size 10` 控制点的显示大小；二者只影响渲染。`--width`、`--height` 必须为正偶数。

## 按径向速度着色

可以直接对时序画廊中已经写完的采样 NPZ 重渲染一小段。`--comparison-rho` 选择已有的 AR(1) 采样，与独立噪声采样并排播放。普通三栏 NPZ 省略该参数。

```bash
python -u tools/render_sequence_video.py \
  --render-only runs/single_person_v3/temporal_noise_gallery_20261106_154733/fall_lzh_people1_fast_move_backfall_001_48_347.npz \
  --comparison-rho 0.4 --start-frame 49 --frames 30 \
  --radial-velocity --gt-velocity-sign away \
  --gt-radar-csv dataset_compact/fall_lzh_people1_fast_move_backfall_001/pointcloud/pcdata_aligned.csv \
  --width 1440 --height 640 --point-size 17 \
  --output runs/single_person_v3/videos/backfall_49_78_radial_velocity.mp4
```

生成点使用 15 cm 内最近的 SMPL 网格顶点估计速度，再投影到该雷达点自身的视线方向。至少需要两帧网格，首帧使用前向差分，后续使用后向差分。绿色表示接近零速度，红色表示朝雷达，蓝色表示远离，色标固定为 ±2 m/s。无法估速的点显示为灰色并保留原坐标。

三栏共用一条色标。提供 `--gt-radar-csv` 时，脚本按时间戳与逐点 XYZ 核对配对，GT 使用实测 V。当前暂按 CSV 的单位为 m/s、远离为正处理，绘图前将符号转换为朝向雷达为正。若采集端确认 CSV 已是朝向为正，使用 `--gt-velocity-sign toward`。省略 `--gt-radar-csv` 时，GT 也按同一套 SMPL 几何方法着色。

要从头生成整套速度画廊，在旧任务所在终端按 `Ctrl+C` 停止，等终端提示符返回。同步本地代码后，在服务器项目目录执行下面的命令。时间戳使每次新任务使用独立输出目录。

```bash
out="runs/single_person_v3/temporal_noise_velocity_$(date +%Y%m%d_%H%M%S)"
python -u tools/render_temporal_noise_batch.py \
  --cache data_cache/single_person_v2_surface_velocity \
  --checkpoint runs/single_person_v3/best_generated.pt \
  --data-root dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --output-dir "$out" --split test --frames 300 --clips-per-action 1 \
  --noise-rhos 0.4 0.6 0.8 --steps 50 --device cuda \
  --radial-velocity --gt-velocity-sign away
```

批量模式会按缓存记录的雷达 CSV 路径读取 GT。`index.html` 在启动时写出，每段视频编码完成后即可播放。
