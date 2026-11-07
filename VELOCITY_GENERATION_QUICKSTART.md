# 实测 V 监督的速度生成分支（2026-11-07）

无需训练的对照方案已另行实现：见 [最近邻几何速度基线](GEOMETRIC_VELOCITY_QUICKSTART.md)。可在任意距离赋值 V、按距离分组评测，并给旧视频重新上色；不改变本文学习分支的模型配置或已保存权重。

本版在已有 V3 XYZ 模型上训练独立速度分支，生成配对的 `XYZ＋V`。目标是学习当前采集条件下的实测雷达速度分布，供后续数据增强使用。代码已实现；本次未在本地运行测试、训练或生成验证产物，服务器同步后按下面顺序验证。

## 模型与监督

建模分解为 `p(XYZ,N | C) · p(V | XYZ,C)`，其中 `C` 是 SMPL 轨迹及固定雷达条件。现有 V3 的权重全部冻结，包括条件编码器；速度分支读取逐点 XYZ、冻结编码器的几何 token、全局条件及几何速度先验，输出每点 3 分量高斯混合的权重、均值和尺度，以实测 V 的负对数似然训练。推理时先用扩散模型采样 XYZ，再为对应点采样 V。

- **标签配对：** `RadarFrameDataset(include_velocity=True)` 直接读取缓存 `attributes` 的第 4 列，与前三列 XYZ 使用同一个 frame offset 和行顺序。保留原 CSV V 数值，不把 SMPL 速度当作标签。已有含 XYZV 的缓存无需重建。
- **几何先验：** 在已有 22D 条件的 48 个表面锚点中寻找最近锚点，以其世界速度投影到当前点的雷达视线。15 cm 内匹配时提供有符号先验；超出距离或视线退化时先验置零，并显式提供缺失标记和最近距离。未匹配点仍参与实测 V 监督，可输出非零速度。这里使用三角面中心锚点，与此前视频的最近完整网格顶点算法不同，不能直接对比两者匹配率或基线误差。
- **分布生成：** 学习对几何先验的残差和不确定性；不把每点限制在先验值上，也不裁剪到视频色标范围。`velocity` 是随机采样值，`velocity_mean` 是条件均值诊断，两者用途不同。
- **空帧与补齐：** 空帧参与帧数统计，没有 V 损失；补齐位置由 mask 排除，输出补齐值为零。每个非空训练帧的平均 NLL 等权。

`--velocity-positive away|toward` 必填，表示**原 CSV V** 的正方向，仅转换几何先验符号。`--csv-units-per-mps` 表示 1 m/s 对应多少 CSV 数值单位，默认 1；只转换几何先验，不改标签。`--velocity-scale` 是正的数值归一化尺度，默认 1，输出恢复为 CSV 单位；不得用验证或测试目标拟合它。若 CSV 为 cm/s，可设 `--csv-units-per-mps 100 --velocity-scale 100`。以下命令沿用既有视频的假设：CSV 是 m/s、远离雷达为正；这仍需设备说明和训练集审计确认，代码不据此宣称单位或对齐已经验证。

## 服务器验证与训练

在服务器仓库根目录执行。以下路径沿用当前 V3 快速指南；GPU 编号按实际空闲资源调整。

```bash
# 回归检查：标签配对、先验符号/单位、概率密度、空帧、冻结权重、恢复及 XYZV 导出
python -m pytest -q tests/test_velocity.py tests/test_data.py tests/test_model_v3.py tests/test_v2_pipeline.py tests/test_cli.py

# 小规模流程验证；使用独立目录，不与正式模型混用
python -u -m radar_diffusion.train_velocity \
  --cache data_cache/single_person_v2_surface_velocity \
  --xyz-checkpoint runs/single_person_v3/best_generated.pt \
  --output runs/single_person_v3_velocity_smoke \
  --velocity-positive away --csv-units-per-mps 1 --velocity-scale 1 \
  --epochs 1 --batch-size 16 --max-train-examples 64 --max-eval-examples 32 \
  --device cuda:1

# 完整训练；默认每轮遍历全部训练窗口，固定 512 个验证条件
python -u -m radar_diffusion.train_velocity \
  --cache data_cache/single_person_v2_surface_velocity \
  --xyz-checkpoint runs/single_person_v3/best_generated.pt \
  --output runs/single_person_v3_velocity \
  --velocity-positive away --csv-units-per-mps 1 --velocity-scale 1 \
  --epochs 10 --batch-size 16 --max-eval-examples 512 \
  --seed 20261107 --device cuda:1
```

要求 XYZ checkpoint 为 22D 表面速度条件的 V3，并与缓存的归一化、SMPL 资产及雷达配置一致。训练只更新速度分支，不写回 XYZ checkpoint。`best.pt` 按固定验证条件的逐点 NLL 最小选择，`last.pt` 用于恢复；每轮写入 `metrics.jsonl`。完整 split 评估可用 `--max-eval-examples 0`。这套选模只针对 V，不替代 XYZ 原有的生成评测协议。

默认显示每轮训练和验证的进度条，包括批次数、百分比、已用时间、预计剩余时间及批次速度。附加 `loss` 是当前批次的帧平均 NLL，`nll` 和 `mae` 是本轮已处理有效点的累计平均 NLL 与条件均值 MAE；MAE 沿用 CSV V 单位。启动时先提示加载 XYZ 权重，再显示训练/验证帧数及目标轮数。需要纯日志时添加 `--no-progress`，每轮 JSON 和 `metrics.jsonl` 仍照常输出。独立评测同样默认显示进度。

代码同步不会改变已经启动的进程。若旧版正在训练，可先保留其已完成轮次的 `last.pt`，结束旧进程后按下面的恢复方式启动新版；不需要从头训练。

输出目录可以直接复用：目录为空时从头训练；已有 `last.pt` 时，原命令会自动恢复，也可显式添加 `--resume runs/single_person_v3_velocity/last.pt`。如果目录非空且没有 `last.pt`，会提示保留已有文件并使用新目录，不自动清理或混写结果。`--epochs` 仍是总目标轮数，必须大于已完成轮数。恢复核对父 XYZ checkpoint 的 SHA256、缓存 index 的 SHA256、分支配置、batch、学习率、抽样上限和 seed，恢复优化器及数据打乱状态。当前按完整 epoch 保存；轮中中断从上个已保存 epoch 继续。父 XYZ 文件需要保持原文件，后续覆盖它会导致校验拒绝。

## 在真实 XYZ 上独立评测 V

```bash
python -m radar_diffusion.train_velocity \
  --cache data_cache/single_person_v2_surface_velocity \
  --xyz-checkpoint runs/single_person_v3/best_generated.pt \
  --resume runs/single_person_v3_velocity/best.pt \
  --evaluate-only --split val --max-eval-examples 0 \
  --velocity-positive away --csv-units-per-mps 1 --velocity-scale 1 \
  --output runs/single_person_v3_velocity/val_velocity.json --device cuda:1
```

使用自定义 `--components` 或归一化设置训练时，评估/恢复传入相同设置。评测目标仅使用对应 split；训练阶段不允许用 test 选模。确定方案后可把 `--split val` 改为 `--split test`，使用新的输出路径做最终留出报告。

报告包括：逐点平均 NLL、全部点的条件均值 MAE、匹配/未匹配点分别的条件均值 MAE、匹配点的几何先验 MAE、有效点数和空帧数。比较分支与先验应使用**相同匹配点**的 MAE。方向准确率只取 `|实测 V| > 0.2 m/s`（换算为 CSV 单位）的点，以条件均值符号评分；不同于此前视频审计要求两侧都超过阈值的口径。没有有效样本的指标为 null。

NLL 用恢复到 CSV 单位的密度计算，MAE 保留 CSV 单位。NLL 的数值随单位选择改变，不可跨单位直接比较。MAE 用于均值诊断，不能单独证明采样分布正确。本入口报告实际 XYZ 上的条件速度诊断；自主生成 XYZV 联合分布、多次采样 W1 及后续 V6 对照协议见 [XYZV 验证实验](XYZV_VALIDATION_EXPERIMENTS.md)。V6 下游训练尚未执行。

## 为新 SMPL 条件生成 XYZV

用 [V3 指南](DENSITY_V3_QUICKSTART.md#生成评测与可视化) 的 `prepare condition --surface-velocity` 导出同版本的 `generated/condition_v3.npz`，然后：

```bash
python -m radar_diffusion.sample \
  --checkpoint runs/single_person_v3/best_generated.pt \
  --velocity-checkpoint runs/single_person_v3_velocity/best.pt \
  --condition generated/condition_v3.npz \
  --output generated/radar_v3_xyzv.npz \
  --samples 4 --steps 50 --seed 1234 --device cuda:1
```

输出保留原有 `points[samples,N,3]`（世界坐标 XYZ，米）、`mask`、`counts`、局部诊断及 metadata，新增：

| 字段 | 含义 |
|---|---|
| `velocity[samples,N]` | 与 XYZ 同行的随机 V，原 CSV 单位/正负方向 |
| `points_xyzv[samples,N,4]` | 世界坐标 XYZ 与 V 拼接，可用于后续数据增强转换 |
| `velocity_mean[samples,N]` | 条件分布均值，辅助检查 |

V 使用独立随机数流；相同 XYZ 参数与种子下，增加速度分支不会改变 XYZ。有效行以 mask 为准，不依赖 V 是否为零。metadata 记录分支配置及训练是否为抽样实验。原采样命令不传 `--velocity-checkpoint` 时仍只导出 XYZ。

## 首版边界与后续实验

本版速度在给定 XYZ、SMPL 后逐点独立采样，没有专门建模同一帧或连续帧的相关随机残差。已有视频渲染/批量序列导出未接入该分支；此处 NPZ 单条件采样入口已支持 XYZV。外部 SMPL 数据导入、51 帧打包和 V6 训练仍是后续工作。

先完成上面的服务器回归与训练，检查匹配点误差、未匹配点误差及似然，再在固定动作/距离/身体区域比较多次生成的 V 幅度、方向、时间变化和 XYZV 联合分布；XYZ 继续按真实 GT 分布标准报告点数、覆盖和尾部 Chamfer。最后用真实数据训练 V6 对照“真实＋生成 XYZV”，仅在真实留出集判断增强收益。当前没有训练结果或性能提升结论。
