# 雷达采样格输出模拟

本轮目标是复现离散采样结构，而非原始 RF 回波或完整检测概率。复用已经保存的生成点，不重新训练或运行 XYZ 扩散；三个面板为：**原始 GT、同一份未处理生成点、采样格投影后的生成点**。

## 场景参数与原理

轻微高度变化可能不显著改变宏观的人体点云分布，但会改变距离和方向离散格在世界坐标中的位置。当前配置高度 2.1 m 与训练样本有效高度 2.404 m 相差约 30 cm，不能在细粒度量化时忽略；也不因此判定多场景中某一套标定必然错误。

提供两个**显式选择的参数快照**，不是自动读取/执行私有 MATLAB：

| `--grid-profile` | CSV 坐标原点 / m | 用途 |
|---|---|---|
| `debug-current` | 0, 0, 2.275 | 本次核查 Debug 当前配置的输出模拟 |
| `training-audit` | 0, 0, 2.404 | 已核查训练样本的有效采样原点，不能假定覆盖所有场景 |

可用 `--origin X Y Z` 指定实际场景的 CSV 坐标原点，覆盖预设；不从当前 val/test 帧 GT 拟合原点。距离步长 0.059765625 m，两个原始耦合搜索角步长 1°、搜索范围 ±80°，有效距离 0.2–8 m；可选 Doppler 步长为 0.06053073347107438 m/s。数值快照独立实现于 `sampling_grid.py`，原始参考代码继续全部受 `/references/` 忽略。

本坐标约定下，方向格为 `[-sin(b), -sin(e), -sqrt(1-sin(b)^2-sin(e)^2)]`。只保留根号内非负的耦合角对，先选最近的可行方向，再选最近的有效距离 bin。它不是直接在最终 azimuth/elevation 各按 1° 舍入，也不是笛卡尔等距体素。

每点独立投影，保留 N、行顺序、重复点，不做删点、合并、均匀化或随机抖动。超量程、雷达后方和原点处的点仍保留并投影到有效格，JSON 显式报告相应数量及位移；这类点可能发生较大移动，不能将范围收缩误称为物理准确性改善。

原 XYZ/V 模型仍使用原来的条件、归一化和雷达配置，模型参数不变。采样格原点独立记录；图中的雷达星标显示输出格原点，同时 JSON 保留原模型条件雷达位置。改变输出格不代表已经修正旧模型内部的物理条件。

## 服务器运行

先同步代码并运行回归检查，然后用已有的 250 帧开合跳归档模拟。默认重新预测未处理点和投影点的 V，统一使用同一速度权重和 mean/sample 模式；不会拿 GT V 给生成点赋值。

```bash
python -m pytest -q tests/test_sampling_grid.py tests/test_velocity.py tests/test_sequence_video.py

python -u tools/render_sampling_grid_video.py \
  --input runs/single_person_v3_velocity/videos/val_actions250_best_mean/normal_sjy_people1_fast_move_jumpjack_001_54_303.npz \
  --grid-profile debug-current \
  --cache data_cache/single_person_v2_surface_velocity \
  --xyz-checkpoint runs/single_person_v3/best_generated.pt \
  --velocity-checkpoint runs/single_person_v3_velocity/best.pt \
  --velocity-source recompute --velocity-output mean \
  --frames 250 --device cuda:1 --velocity-limit 2 \
  --output runs/single_person_v3_velocity/grid_simulation/jumpjack_debug_current.mp4
```

如果已确认该场景应使用 2.404 m，在同一命令添加 `--origin 0 0 2.404`，并换用新输出前缀；也可显式选择 `--grid-profile training-audit`。先对照 Debug 参数与场景参数，不把选择更好看的高度当成独立标定验证。走路、拳击可换用同目录已存在的归档：

- `normal_sjy_people1_fast_move_walking_001_190_439.npz`
- `normal_sjy_people1_fast_move_boxing_001_7_256.npz`

三个例子均属于 val。若先检查流程，可使用 `--frames 30` 和新的输出路径。学习速度在最终投影 XYZ 上重新预测；sample 模式对处理前后使用相同种子，减少随机 V 抽样对对比的干扰。`--quantize-v` 仅对第三栏追加 Doppler 量化，默认关闭，以区分空间格与速度格的影响。

也可显式用 `--velocity-source preserve` 做纯位置消融，此时不需要 cache/两个 checkpoint，两个生成栏携带源归档中同一份 V，报告会标注 preserved。它适合隔离排列变化，不代表 V 已与新位置重新一致。输入必须已有实测和预测 V；旧学习速度三栏 NPZ 的真实生成点位于 `--source-panel 1`（默认），第 0 槽是 GT 点的预测面板，不应误选。

## 输出与判断

保存 MP4、preview、NPZ、JSON；不覆盖输入或已有输出。阶段进度显示逐帧投影/速度预测与编码。JSON 包含：

- 原始与投影后对同一 GT 的 Chamfer、5/10/20% 尾部 Chamfer、F1 和 GT 参照密度指标；是片段诊断，不替代随机条件、多次采样的正式验证。
- 投影位移的均值、P95、最大值，以及范围外/雷达后方/退化视线点数；N 始终保留。
- GT 自身到该预设格的重建残差。此处只诊断预设是否匹配当前场景，不使用该 GT 调参，也不改变 GT。若残差显著，先检查场景和导出坐标版本。
- 输出格配置、原模型雷达位置、速度权重摘要及 epoch、原始 NPZ 摘要、V 是否重新预测或量化。

重点看第三栏能否形成接近 GT 的条带，同时宏观位置、密度和覆盖没有明显恶化。细节更有规律并不自动等于更真实；尤其要检查大位移和边界点。新增工具尚未运行服务器实验，本次仅实现代码并作静态检查。

重新上色/换相机可复用新 NPZ：

```bash
python tools/render_sequence_video.py \
  --render-only runs/single_person_v3_velocity/grid_simulation/jumpjack_debug_current.npz \
  --velocity-limit 3 \
  --output runs/single_person_v3_velocity/grid_simulation/jumpjack_debug_current_limit3.mp4
```

渲染器会识别采样格比较，不对生成点伪造 GT 逐点 V MAE。
