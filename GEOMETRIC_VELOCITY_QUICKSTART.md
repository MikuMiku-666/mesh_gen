# 无需训练的最近邻几何速度基线

保留雷达点 XYZ，给每个点关联最近的 SMPL 表面采样点，再将该采样点的三维运动速度投影到当前雷达点的视线方向。默认不限制匹配距离，不加随机噪声，不使用速度分支权重，也不需要重新训练 XYZ 模型。

`nearest_radial_velocity` 接受任意表面采样点或完整网格顶点的位置及速度。评测和 XYZV 导出复用当前 22D 缓存里的表面锚点及其已计算的连续帧速度（通常 48 个三角面中心）；视频沿用完整 SMPL 网格顶点及其帧间差分速度。二者采样集合不同，不能把其匹配率或误差直接混为同一基线。

## 同一批真实 XYZ 上比较两种关联规则

同步代码后，在服务器仓库根目录执行：

```bash
python -u -m radar_diffusion.evaluate_geometric_velocity \
  --cache data_cache/single_person_v2_surface_velocity \
  --split val --max-examples 512 --seed 20261107 \
  --velocity-positive away --csv-units-per-mps 1 \
  --output runs/single_person_v3_velocity/geometric_val_512.json
```

不需要 checkpoint 或 GPU。缓存需是现有的 22D 表面速度缓存，不需重建。默认条件抽样与速度分支训练验证的 `512` 条件、seed `20261107` 相同；用 `--max-examples 0` 可评估整个 split。输出路径不得已存在。

JSON 中同时报告 `radius_15cm`（超过 15 cm 则不赋值）与 `unrestricted`（任意距离最近锚点），每种方法按全部点、`≤15 cm`、`15–30 cm`（左开右闭）、`>30 cm` 分组。包括点数、赋值点数、覆盖率、已赋值点 MAE、运动点方向准确率，并保留按序列结果和序列宏平均。方向评分纳入 `|实测 V| > 0.2 m/s` 的已赋值点，按 CSV 单位换算阈值。

两种规则在 15 cm 内使用相同预测；旧规则在远处无预测，其 MAE 为 null，不能当作零，也不能把旧规则只在近处的总 MAE 与新规则覆盖全部点的总 MAE直接解释为同点改进。观察远处外推是否可用，应看相应距离桶的 MAE、方向准确率和覆盖率；与学习分支比较也应保持条件与点集合一致。距离是到最近采样点的距离，不是到完整人体连续表面的精确距离。

V 标签仍是同一真实 XYZ 行的实测 CSV V。`--velocity-positive` 表示 CSV 正方向；`--csv-units-per-mps` 只转换预测的物理速度，不修改标签。例如 cm/s 使用 100。默认命令沿用 m/s、远离为正的假设，单位/符号及时间对齐仍需确认。此算法只产生确定性数值，没有预测概率密度，所以 NLL 为 null，不额外拟合噪声分布。

## 为生成 XYZ 直接补 V

用现有的 22D `condition_v3.npz`，只需在原采样命令上添加 `--geometric-velocity`：

```bash
python -m radar_diffusion.sample \
  --checkpoint runs/single_person_v3/best_generated.pt \
  --condition generated/condition_v3.npz \
  --geometric-velocity --geometric-velocity-positive away \
  --geometric-csv-units-per-mps 1 \
  --samples 4 --steps 50 --seed 1234 --device cuda:1 \
  --output generated/radar_v3_geometric_xyzv.npz
```

输出保留原 `points`、`mask`、`counts` 等字段，增加 `velocity`、`points_xyzv`、`velocity_valid`、`velocity_nearest_distance_m` 及 `velocity_nearest_anchor`。XYZ 世界坐标和点数不变，不将点吸附到人体。V 正负方向及单位由上述参数决定，metadata 记录无距离截断的规则及来源。该选项与 `--velocity-checkpoint` 互斥。

通常全部有效点都有速度。点恰好位于雷达位置时视线无法定义，此时 V 为 NaN 且 `velocity_valid=false`；不能用零掩盖缺失。补齐行 V 为零，仍由 `mask` 排除。外推距离仅作诊断，不用于删点或改变点位置。

## 已有视频取消 15 cm 限制

原 `tools/render_sequence_video.py` 命令保留原参数，添加：

```bash
--radial-velocity --velocity-radius 0
```

`0` 表示无限距离，正数表示最大米数；默认仍为 `0.15`。已有保存的序列 NPZ 可使用 `--render-only` 重新上色，不需重新生成 XYZ 或训练。若包含 AR(1) 多模式 gallery，继续用原来的 `--comparison-rho` 选取比较模式。使用新的 MP4 输出路径，保留原视频用于比较。

若要让 GT 继续显示实测 V，保留原来的 `--gt-radar-csv ... --gt-velocity-sign away`；否则 GT 也使用几何估计。视频颜色统一为朝向雷达为正，色标仍为 ±2 m/s，超过色标只是显示饱和，未裁剪计算出的速度。无限距离时，仅距离远不再导致灰点；缺少有效连续帧或视线退化仍可能缺失。此入口只改变视频上色，数值 XYZV 导出使用上一节的采样入口。

## 服务器回归检查

```bash
python -m pytest -q tests/test_geometric_velocity.py tests/test_velocity.py tests/test_sequence_video.py tests/test_cli.py
```

覆盖近点结果保持一致、远点外推、逐点视线投影、单位与符号、坐标缩放、空点集、距离分桶、缺失覆盖率、视频上色及 XYZV 导出。本次仅做静态语法/差异检查，未在本地运行测试、生成视频或启动服务器作业。先运行服务器检查及验证集基线，再决定是否修改已训练速度分支的先验；当前分支及其检查点保持原来的 15 cm 逻辑。
