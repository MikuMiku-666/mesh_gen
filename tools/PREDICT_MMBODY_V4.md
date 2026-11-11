# mmBody V4 测试集预测与视频

`predict_mmbody_v4.py` 默认遍历指定缓存的 **test split 每条序列**，预测全部有效中心帧，并为每条序列生成至少 12 秒的连续预览视频。采用缓存已有的测试划分，不重新划分、不根据预测质量选择片段。默认取第一个满足时长的连续区间。

左栏：GT SMPL 网格、关节和实测雷达点云。右栏：同一 GT SMPL 作为位置参照及 V4 预测雷达点云（不是预测人体网格）。共享固定视角和整段坐标范围，保留全部点，不对齐、不去团块、不删除孤立点。点数由模型自主生成，不输入 GT 点数。每帧独立、固定种子采样，不做时间平滑。

同时支持拟合 SMPL 和默认 project 转换保存的投影 SMPL 拓扑网格。输入必须是完成预处理的 V4 cache、与之匹配的 checkpoint、转换后的 mmBody 根目录。

## 服务器运行

同步代码后，在项目已有训练环境中运行。下面使用已存在的 fit50/mmwaveflow S48 缓存和 midfinal 训练目录中的 `best_generated.pt`。这是一个可用权重示例，不代表其在所有指标上最优；使用其他训练结果时替换对应 checkpoint/cache。

```bash
cd /mnt/data/lzy/workspace/mesh_gen

# 回归验证（需要训练环境依赖、matplotlib、Pillow 和 ffmpeg）
python -m pytest -q tests/test_predict_mmbody_v4.py tests/test_sequence_video.py

# 可选：先检查每条测试序列是否有足够长的连续片段，不加载模型、不生成视频
python tools/predict_mmbody_v4.py \
  --cache data_cache/mmbody_fit50_mmwaveflow_v4_s48 \
  --checkpoint runs/mmbody_fit50_mmwaveflow_v4_s48_cosine_midfinal/best_generated.pt \
  --data-root dataset_mmbody_v4_fit50 --plan-only

# 全部测试序列：完整预测 + 每条至少12秒的两栏预览
python -u tools/predict_mmbody_v4.py \
  --cache data_cache/mmbody_fit50_mmwaveflow_v4_s48 \
  --checkpoint runs/mmbody_fit50_mmwaveflow_v4_s48_cosine_midfinal/best_generated.pt \
  --data-root dataset_mmbody_v4_fit50 \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --output-dir runs/mmbody_v4_test_previews \
  --seconds 12 --steps 50 --seed 20261111 --device cuda:0
```

可用 `--sequence <缓存中的序列名>` 先跑一条；可重复指定。全量运行时省略此参数，并使用单独输出目录。GPU 根据空闲情况修改。编码器不在 PATH 时用 `--ffmpeg /path/to/ffmpeg`，也支持环境中已有的 imageio-ffmpeg。

## 输出和续跑

每条序列输出至 `runs/mmbody_v4_test_previews/<sequence>/`：

- `predictions.npz`：全部有效测试中心帧的预测、GT 点云、时间戳、原始帧号、逐帧种子、预测点数和元数据。`generated_points`/`gt_points` 为世界坐标米制扁平数组，`*_offsets[i:i+2]` 定位第 i 帧，支持空帧。没有完整条件窗口的序列边缘或无效帧不生成预测。
- `preview.mp4`：H.264 两栏视频；左右显示同帧、同世界坐标。
- `preview.preview.png`：首帧缩略图。
- `preview.npz`：预览片段的完整网格与点云，方便后续重绘。
- `preview.json`：视频参数、时长、世界范围和预测来源。

根目录 `manifest.json` 逐条记录完成/失败和原因。脚本不悄悄跳过不足时长的序列：记录失败并返回非零退出码，继续处理其他序列。完整 test split 由输入 cache 决定；mmWaveFlow 协议通常是 5 个场景、每场景 2 条序列。

`--seconds` 最小 10，默认 12。按真实时间戳跨度选择连续片段，不循环播放或跨缺帧拼接。播放帧率为 `(帧数-1)/时间跨度`（正常 mmBody 为 14 FPS）；编码时长还包含最后一帧的显示时间，因此略长于选取跨度。原始时间戳保留在产物中。

相同命令再次执行会复用已保存的全序列预测并跳过完成的视频。输出目录绑定 checkpoint/cache 指纹及参数，换权重或参数需换目录。异常中断可能留下 `preview.mp4` 或首帧图但没有完成的 `preview.json`；检查后删除这两个不完整文件，再执行同一命令即可复用 `predictions.npz`。服务器数据、权重和训练进程不会被修改，产物放在已忽略的 `runs/` 下。
