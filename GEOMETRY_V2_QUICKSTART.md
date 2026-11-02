# 几何条件 V2：单人、单雷达、可变点数 XYZ 生成

## 本轮合并的改进

1. 真实 SMPL 24 关节轨迹条件，每个关节保留自己的 15 帧运动信息；不再仅把整个人体压成一个向量。
2. 48 个固定采样面的真实变形后三角面中心与法向。加入到雷达的方向、斜距、偏轴角、入射角余弦和人体朝向下的观察方向。
3. 点集内部交互＋噪声点对 24 关节和 48 表面锚点的 cross-attention；每层注入运动、扩散步和点数条件。
4. 默认 192 维、6 块、6 个注意力头、32 个诱导 token。完整训练缓存上限1985点时约 634 万参数，仍保留不同样本的真实点数。
5. 改为扩散 v-prediction，使用稳定的坐标恢复公式；增加对真实点云质心的轻量辅助损失。这里的 v 是扩散参数化，**不是雷达速度 V**，输出仍只有 XYZ。
6. 默认 EMA=0.999。评测和独立生成优先读取 EMA；恢复训练使用在线参数和匹配的优化器状态，同时恢复 EMA。
7. 增加实际生成验证、世界坐标评测、按象限／动作／距离分层、多种子统计和位置可视化。

本轮已实现并完成小规模检查，尚未进行 V2 收敛训练，也没有证明它优于 V1。多项改动是按用户要求合并实施，不能把后续收益归因于其中某一个模块。

## 方位与表面条件

传感器默认世界位置 `(0,0,2.1)` 米，主轴 `(0,0,-1)`。同一动作平移到不同位置、雷达保持固定时，各关节与表面的雷达相对坐标、方向、距离、入射角都会改变，点数头和去噪器均读取这些条件。

几何条件包含世界坐标和人体朝向下的观察方向，保留 X/Y 符号区分不同象限。不假定垂直安装的天线方向图绕竖直轴完全对称，也不凭主轴信息虚构视场角或近距盲区。

表面法向和入射角为**软条件**，没有把背面点删除、把检测点投影到 Mesh 或把法向当作完整射频可见性。真实数据中的遮挡、漏检、旁瓣、多径和材料效应仍需模型学习。48 个锚点也不是输出点数上限。

### 绝对位置如何保留

坐标变换始终是：

```text
训练相对点 = (原世界坐标点 - 已知 SMPL Th) / 训练集尺度
输出世界点 = 生成相对点 * 同一尺度 + 原 SMPL Th
```

SMPL 的 Th 不由生成器预测或改写，不用真实点云质心构造条件，也不在生成后单独对齐点云质心。Th 是 EasyMocap 标签的平移参考，不强称它等于真实骨盆中心：SMPL 关节保留相对 Th 的模型内偏移。

V2 屏蔽旧全局特征中的绝对 Th 通道，保留相对雷达位置及局部几何。同一坐标系原点整体平移时（人体、点云、雷达共同平移），相对条件保持；只移动人体、雷达固定时，观察条件会变化。最后加回原 Th，恢复实际世界位置。

这保证坐标处理不主动搬动人体，**不保证尚未训练好的点云没有位置预测误差**。新增世界坐标质心偏差、范围和覆盖指标会直接量化偏移，不通过 ICP 或独立重心对齐掩盖它。质心训练目标也是实际雷达点云质心，不把所有云强行拉到 Th。

## SMPL 资源与几何协议

请将中性模型放在服务器：

```text
/mnt/data/lzy/workspace/mesh_gen/assets/smpl/SMPL_NEUTRAL.pkl
```

本机映射为 `Z:/workspace/mesh_gen/assets/smpl/SMPL_NEUTRAL.pkl`。资源不进 Git，仅需要中性模型，生成几何缓存后训练不再读取这个大模型文件。新动作条件导出时仍需同一资源。

几何模块复现当前 EasyMocap 的 `world = Rodrigues(Rh) @ LBS(poses, shapes) + Th` 约定；不擅自额外补偿根关节枢轴。与 EasyMocap 同资产、非零 pose/Rh/Th/shape 的一帧对比，顶点最大绝对差约 `2.38e-7` 米、关节约 `1.19e-7` 米。它是转换一致性证据，不是雷达预测精度。

缓存记录模型 SHA-256、固定面采样索引、关节／表面字段顺序及坐标约定；新动作导出资源必须与训练几何缓存一致。旧 chumpy 格式的中性资产有兼容读取，不必安装 chumpy；其稀疏关节回归器需要 scipy。

## 同步与生成新版缓存

本地改动通过 `push.bat` 推送后，在服务器项目目录：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
git pull --ff-only
python -m pip install scipy tqdm matplotlib
```

使用原来能训练的 PyTorch 环境，不替换厂商 PyTorch。然后在**已完成 V1 缓存**上添加几何：

```bash
python -u -m radar_diffusion.prepare_v2 \
  --base-cache data_cache/single_person_v1 \
  --root dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --output data_cache/single_person_v2
```

不会重新读取全部 CSV 或复制已有点云数组，不需要删除旧缓存。V2 以相对路径引用 V1 的点云文件，另外生成关节与表面数据，所以**保留整个 V1 缓存目录**。原训练／验证／测试划分及 train-only 归一化不变，源 SMPL 若与 V1 不再匹配会明确报错。

中断后原命令可继续复用已经完成的几何文件，几何资产／标签 hash 或配置改变时使用新输出目录。只有全部处理完成才写 `index.json`。首次预计算需要遍历所有标签，不能据本地少量帧耗时承诺服务器全量时间。

`--limit-per-split 1` 仅用于另一个目录的小缓存检查，会标记 partial，不能当作完整实验。原有 CSV／SMPL 行序同步的待确认状态会保留，增加几何不会自动解决采集时刻对应问题。

## 一次训练整套 V2

```bash
python -u -m radar_diffusion.train \
  --cache data_cache/single_person_v2 \
  --architecture v2 \
  --output runs/single_person_v2 \
  --device cuda \
  --epochs 1 \
  --batch-size 8 \
  --num-workers 4 \
  --eval-every 5000 \
  --generation-eval-every 1000 \
  --generation-eval-samples 32 \
  --generation-eval-steps 50
```

默认按 epoch 全量训练：每轮打乱全部有效训练样本，无放回、无遗漏，最后不足一个 batch 也训练；不再进行有放回的序列均衡抽样。验证／测试保持原划分。当前训练集 218930 个样本，batch=8 时一轮 27367 步，最后一批 2 个样本。上面的命令先完成 1 轮；需要多轮时把 `--epochs 1` 改为目标总轮数，例如 `--epochs 10`。不指定时也默认 1 轮。

这里采用与服务器 `mm-smpl` 标准 V3/V6 训练分支一致的全局窗口混合原则：先将全部训练序列的有效窗口放入同一个索引池，再对整个池执行随机排列，最后组成 batch。同一 batch 可以包含不同人员、动作和序列，不先按序列各自训练或仅在单个文件内打乱。15 帧条件窗口内部始终保持时间顺序，中心帧点云及 N 随对应窗口一起取出。新 epoch 使用新的排列；随机混合不强制每批具有固定的人员／动作配额。

实现参考为 `mm-smpl/train_smpl_ddp.py` 的 `SequentialFPSAugSampler.__iter__` 和 `train_smpl_ddpv3.py` 的 `assert_global_window_shuffle`。这里仅参考采样组织原则，不引入其 FPS、yaw 增强或多人轨迹配比。启动时打印 `Global shuffle: mixing windows across all ... train sequences`，`config.json`／检查点中的 `training_plan.sampling_scope` 为 `global_across_all_train_sequences`。

进度条显示当前 epoch 和总训练步数，日志记录每批所属 epoch、实际样本数及是否完成整轮。每轮结束都会保存 last.pt。显式 `--steps` 仅保留用于限定步数的检查，它可能在一轮中途停止，不能与 `--epochs` 同时传入。

使用当前能正常运行的 cuda／PPU 兼容环境。自动架构模式也会根据几何缓存选择 V2；这里显式指定防止误读旧缓存。默认 EMA 已启用，`--ema-decay 0` 可关闭。原 V1 权重保留用于比较，**不能作为 V2 的 resume**。新架构、条件和训练目标需要新任务。

恢复 V2 时使用同一缓存及自己的 last.pt：

```bash
python -u -m radar_diffusion.train \
  --cache data_cache/single_person_v2 \
  --output runs/single_person_v2 \
  --resume runs/single_person_v2/last.pt \
  --device cuda --epochs 10 --batch-size 8 --num-workers 4 \
  --eval-every 5000 --generation-eval-every 1000
```

`--epochs 10` 表示目标总共完成 10 轮，不是额外增加 10 轮。新检查点保存模型／优化器／EMA／随机数及当前 epoch、已完成 batch 的游标；多进程预读取不会推进这个游标，因此中途恢复可继续本轮剩余样本。一轮中途恢复须保持原 batch-size，完成整轮后可调整。

之前有放回抽样的 V2 检查点仍可恢复；因为无法知道历史上每个样本的覆盖情况，会从一个新的完整轮次开始计数，保留历史权重、优化器和 step，并明确打印提示。已经启动的旧训练进程需要停止、同步代码后用 `--resume` 重启才能切换。

V2 的 `denoise` 是 v-MSE，与 V1 的 epsilon-MSE 数值不可直接比较；评测另提供同定义的 epsilonMSE，但生成质量仍以实际采样指标和图像为准。

### 检查点的含义

- `last.pt`：最近的在线参数、优化器、EMA 等，用于恢复。
- `best.pt`：验证损失代理最优；推理读取其 EMA，不代表生成质量全面最优。
- `best_generated.pt`：固定小验证组自主采样后，10cm F1 最好的候选；不是全量测试结论。

每个检查点仍保留所有评测信息，避免只盯一个分数。训练中的生成验证只读取验证集，默认在各序列中取固定少量条件，包含真实点数未知的完整生成过程。它会记录世界坐标空间指标、点数误差及固定样本标识。关闭可设 `--generation-eval-every 0`。

## 更合理的生成评测

先在固定留出验证样本上每个条件生成多次：

```bash
python -m radar_diffusion.evaluate \
  --cache data_cache/single_person_v2 \
  --checkpoint runs/single_person_v2/best_generated.pt \
  --split val --max-examples 256 \
  --sample-steps 50 --samples-per-condition 4 \
  --device cuda --output runs/single_person_v2/val_generated.json
```

`--max-examples 256` 按序列做固定种子抽样，避免只评估文件头部的一个动作；0 为全量。每条件 4 次采样先按条件平均，报告均值与标准差，不只挑最好的一次。

| 指标 | 含义和限制 |
|---|---|
| 点数 NLL、MAE、W1、空帧率 | 数量预测及分布；MAE 不能单独代表随机生成正确性 |
| Chamfer（米） | 世界坐标双向最近邻距离，不移除绝对位置误差；受点数影响 |
| Precision/Recall/F1 @ 5/10/20 cm | 近邻覆盖和无关点比例；仍是随机观测的一对一辅助指标 |
| 质心 XYZ 偏移与 L2、5/95 分位范围及 extent 误差 | 查整体漂移、尺度和高度分布，目标是雷达云而非完整人体表面 |
| 10 cm 体素 IoU | 固定世界原点网格的空间占据重合，不独立重心对齐 |
| 雷达斜距、偏轴角、环形方位角和高度分布 W1 | 检查吊顶观察几何，方位角保留 ±pi 环绕关系 |
| kNN 距离分布差异 | 局部密度；确定性查询最多512点、邻居仍在全点集搜索，记录实际 k 和查询点数 |
| 同条件多次生成的质心差异 | 描述多样性，不能把更大的抖动自动当成更好 |

报告另按序列、动作、相对雷达的象限及人体参考点到雷达的距离段统计，并提供序列宏平均。当前数据没有覆盖的象限不会被伪造为有性能证据。空点云单独计数，单边空的 F1/IoU 记0，双空的几何距离无定义，不偷偷忽略这些失败。

密度、距离等分布比较、条件控制和下游效用需要共同判断。单帧真实观测不是该条件下唯一正确点集；上述指标还不能替代更全面的条件分布验证和真实下游姿态实验。确定设置后才评估 test，不依据 test 重选网络。

## 世界坐标可视化

```bash
python tools/visualize_generation.py \
  --cache data_cache/single_person_v2 \
  --checkpoint runs/single_person_v2/best_generated.pt \
  --output-dir runs/single_person_v2/visual_val \
  --split val --samples 4 --steps 50 --device cuda
```

输出共享世界坐标的 XY/XZ 图、原始生成数据和逐 seed 指标，显示 SMPL Th、表面锚点和雷达位置。不按各云单独居中、不隐藏远处异常点。指定 `--sequence 序列名 --frame-index 帧号` 可复现某个已接纳的验证帧。

## 新动作独立生成

```bash
python -m radar_diffusion.prepare condition \
  --smpl new_motion/smpl.json --frame-index 100 --fps 15 \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --output generated/condition_v2.npz
python -m radar_diffusion.sample \
  --checkpoint runs/single_person_v2/best_generated.pt \
  --condition generated/condition_v2.npz \
  --output generated/radar_v2.npz --samples 4 --steps 50 --device cuda
```

15 是示例动作帧率，需按新动作实际帧率填写。只需要 SMPL 和已知雷达配置，不需要真实点云。生成默认采样 N，输出 XYZ 世界坐标、mask 和 counts。不能把输出 mask 的补齐行当成检测点。

## 参考

- [MHCDIFF](https://arxiv.org/html/2409.18364v1)：局部 SMPL 几何引导点云扩散；这里的关节／表面 cross-attention 是本项目实现，不宣称复现其人体表面重建结果。
- [Progressive Distillation](https://arxiv.org/html/2202.00512v2)：扩散输出参数化与采样稳定性的方法依据；本项目没有实现蒸馏。
- [RadarGen](https://radargen.github.io/)：几何、分布及属性多维度雷达生成评测参考；其汽车 BEV 任务与本项目不同。
