# 单人、单雷达、单帧生成：使用说明

本文保留 V1 的数据和模型说明。新版关节／表面 cross-attention、雷达视角条件、v-prediction、EMA 和扩展评测见 [几何条件 V2](GEOMETRY_V2_QUICKSTART.md)。原 V1 缓存和模型仍受支持，V2 新增几何缓存后使用独立训练任务。

本版已经实现数据解析、固定人员划分、缓存准备、点数分类分布、条件 XYZ 扩散、训练、评估和独立 SMPL 条件采样。实现的是可运行基线，尚无收敛训练结果或生成质量结论。

## 当前协议

- 雷达文件：用户已确认的 `pointcloud/pcdata_aligned.csv`。
- 雷达世界位置：约 `(0,0,2.1)` 米，垂直向下；按世界 z 向上解释，参数记录于划分文件。
- CSV：第一列时间戳，随后是四个等长块 `[X...,Y...,Z...,V...]`。第 i 个 X/Y/Z/V 配成同一个点。允许行尾多余逗号；不把四个相邻数当一个点。
- 输出：单帧可变点数 XYZ。V 保存在缓存用于后续扩展，本版不生成 V。
- 条件：中心帧及前后各 7 帧的 SMPL 参数，共 15 帧。轴角转为旋转矩阵前两列，另编码 Rh、shapes、Th、相对雷达的根位置／距离／偏轴角和根速度等，共 173 维／帧。
- 当前无需 SMPL 模型资产，因此没有计算真实关节位置和逐关节雷达距离；这是参数条件基线，与方案中的关节几何增强需区分。
- 雷达坐标以现成 aligned 数据为准，不再次应用安装外参或第二路的高度修正。SMPL 的 Th 用作相对坐标中心，生成时仅凭条件即可恢复世界坐标。
- 对 CSV 与 SMPL 暂按同序号行配对，行数不一致直接报错；**是否已完成真实时间对齐还待确认，行数一致本身不能证明同步。** 缓存和模型会保留 `alignment_status`。

## 固定划分

文件为 `splits/single_person_v1.json`，详细动作覆盖见 `splits/single_person_v1_report.md`。

| 集合 | 人员标识 | 序列 | 原始 SMPL 帧 |
|---|---|---:|---:|
| train | jcq, ljz, lzy, qm, qqx, wjz, yzh, zjr, zxs | 132 | 222,950 |
| val | fzz, sjy | 31 | 52,159 |
| test | lzh, yhl | 27 | 39,241 |

190 段单人数据全部归组，50 段多人数据排除。分组按目录中的人员标识进行，所有同人动作和 take 同组，不能逐帧随机拆分。同人标识是否完全对应真人身份仍依赖采集记录。

训练动作覆盖 23/23；验证 20/23；测试 21/23，缺少 `move_jumping-rope`、`move_lie`。这是一份跨人员划分，不是保证每类动作均衡的随机划分。以后不要根据测试效果重新选择人员。

上表是原始帧数；有效训练样本数由缓存报告给出。构造窗口时要求每帧恰好一名有效且身份连续的人、帧索引连续、雷达行有效、时间戳递增且间隔不超过 0.25 秒。完整窗口之外的首尾帧不作为目标；不跨序列、不跨标签缺失插窗口。

有时间戳但没有点的行保留为 N=0；空 SMPL 标签、坏雷达行及缺文件不当成空场景。坏行保留原始行位置，避免后续帧错位。时间阈值可通过 `--max-gap` 调整，需与数据时间协议一致。

## 环境

使用 Python 3.10+、NumPy、PyTorch 和 tqdm。测试另需 pytest。本地已使用现有环境验证，不需要重新安装 CUDA 或人体模型包。已有环境仅缺进度条依赖时运行 `python -m pip install tqdm`，不要为此替换厂商 PyTorch。

服务器若使用厂商 PPU PyTorch，保留厂商环境，不要用普通 PyPI torch 覆盖。`--device auto` 优先 CUDA/MPS，否则 CPU；其他已注册设备后端需显式指定 `--device`，并按厂商说明初始化运行环境。当前没有验证服务器 PPU 吞吐或算子兼容性。

## 准备缓存

在项目根目录运行。本地读取 Z 盘、输出到本地：

```powershell
python -m radar_diffusion.prepare cache --root Z:/workspace/mesh_gen/dataset_compact --split splits/single_person_v1.json --output data_cache/single_person_v1
```

手动把代码同步到服务器项目后，在服务器项目根目录运行：

```bash
python -m radar_diffusion.prepare cache --root dataset_compact --split splits/single_person_v1.json --output data_cache/single_person_v1
```

只读源数据，缓存输出必须在数据根目录以外。按序列写入 `.npz`；成功完成才写 `index.json`。中断后重跑相同命令会复用源文件大小／修改时间及准备签名匹配的序列，不需要重新下载已完成序列；输入或配置变化时使用新输出目录或明确 `--overwrite`。

`index.json` 记录每段的有效窗口数、零点样本、坏行、过滤数量、点数分位数，以及 train/val/test 汇总。归一化和最大点数**只由训练部分**确定，验证／测试超过训练点数支持范围的样本会单独统计，不静默裁掉。训练数据不做 FPS、点数截断或重复补点。补齐只用于 batch，mask 参与网络和损失。

快速贯通检查可以另建小缓存：

```bash
python -m radar_diffusion.prepare cache --root dataset_compact --output data_cache/smoke_v1 --limit-per-split 1
```

这只读每组一段，会标记 `partial=true`。其统计和模型均不能当作全量实验结论，训练也不会据此保存“完整验证最优”模型。`data_cache/`、`runs/`、`generated/` 已排除于 Git。

## 训练和恢复

```bash
python -m radar_diffusion.train --cache data_cache/single_person_v1 --output runs/single_frame_v1 --device auto --epochs 1 --batch-size 8
```

默认宽度 128、4 块集合交互、4 头、16 个诱导 token；GRU 编码 15 帧参数条件。点数头预测 `0..训练最大点数` 的分类概率；去噪器显式读取条件与 N。

训练按 epoch 全量遍历：每轮打乱训练窗口，无放回地各使用一次，保留最后不足一批的样本；默认 1 轮，使用 `--epochs N` 设置目标总轮数。损失为点数交叉熵加噪声 MSE，坐标项按非空样本的有效元素归一化。默认扩散 1000 步；采样使用 DDIM。所有零点 batch 仍能训练点数头。

默认显示实时训练进度条，包括已完成／总步数、耗时、预计剩余时间、每秒步数，以及当前总损失（loss）、点数损失（count）和去噪损失（noise）。验证时单独显示批次进度，恢复训练时从已保存步数继续显示。启动时也会打印实际使用的设备。需要关闭终端进度条时加 `--no-progress`，文件日志仍会正常保存。

产物包括 `config.json`、`metrics.jsonl`、`last.pt`，完整验证有可用指标时保存 `best.pt`。本版没有实现 EMA，使用实际模型参数选 best；后续若增加 EMA 应独立记录。每次实验使用新的输出目录，避免覆盖旧结果。

```bash
python -m radar_diffusion.train --cache data_cache/single_person_v1 --output runs/single_frame_v1 --resume runs/single_frame_v1/last.pt --device auto --epochs 10 --batch-size 8
```

`--epochs` 是目标总轮数。恢复权重、优化器、随机数及轮内已消费 batch 的游标，并核对缓存指纹；多进程预读取不影响保存的消费位置，一轮中途恢复须保持 batch-size。旧有放回采样的检查点从一个新的完整轮次开始计数。显式 `--steps` 仍表示目标总步数，可能中途停止一轮，仅用于限定步数的运行，与 `--epochs` 互斥。只加载本项目生成、来源可信的检查点。

## 验证

```bash
python -m radar_diffusion.evaluate --cache data_cache/single_person_v1 --checkpoint runs/single_frame_v1/best.pt --split val --max-batches 0 --output runs/single_frame_v1/val.json
```

默认评估点数负对数似然和噪声预测损失；`--max-batches 0` 表示全量，否则默认只检查前 10 批。加 `--sample-steps 50` 可检查自主采样的点数分布 MAE、W1 和空点率。噪声损失依赖真实 N，仅属去噪诊断，不等于完整生成质量。自主点数统计使用模型采样 N，不借用真实点数。

超出训练点数支持范围的样本明确报告；整体 NLL 在这种情况下没有有限值，另报告支持范围内 NLL，不能把后者当作全数据似然。自主点数分布统计仍计入这些超限真实样本。

本版评估入口尚不包含完整几何／部位密度、时序或下游姿态质量评测。它用于首版模型调试，不能单靠 loss 或点数指标宣称生成质量达标。测试集仅在确定设置后使用 `--split test` 最终评估。

## 用新的 SMPL 生成

先导出只依赖 SMPL 的条件，例子中的 15 表示**输入动作已知帧率**，不是脚本推断出的采集帧率。SMPL JSON 使用现有合并格式 `frames[{frame_index,persons}]`。

```bash
python -m radar_diffusion.prepare condition --smpl new_motion/smpl.json --frame-index 100 --fps 15 --output generated/condition_100.npz
python -m radar_diffusion.sample --checkpoint runs/single_frame_v1/best.pt --condition generated/condition_100.npz --output generated/radar_100.npz --samples 4 --steps 50 --seed 1234 --device auto
```

生成时不读取真实目标点云。默认自主采样 N；`--count` 仅用于固定点数诊断，会在输出元数据中标记人为指定。

输出 NPZ 的 `points` 是世界坐标 `[样本数, 本批最大N, 3]`，`mask` 指示实际点，`counts` 保存每个样本的数量；无效补齐位置清零。有效点可通过 `points[i][mask[i]]` 提取。元数据包含种子、模型步数、坐标恢复规则及点数来源。V 尚不输出。

## 检查

```bash
python -m pytest tests -q
```

测试覆盖属性块配对、坏行不移位、缺标签／身份／时间断点、训练统计隔离、人员划分、padding 屏蔽、点排列等变、空点云、反向传播和训练／采样入口。
