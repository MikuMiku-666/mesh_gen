# V2 点数与固定 GT 点数的小实验

这两个实验只读检查点和缓存，不训练或修改权重。先同步本地代码，在服务器原训练环境运行。

## 一次完成两个实验

```bash
cd /mnt/data/lzy/workspace/mesh_gen
git pull --ff-only

python -u -m radar_diffusion.count_experiments \
  --cache data_cache/single_person_v2 \
  --checkpoint runs/single_person_v2_full_b16/last.pt \
  --output runs/single_person_v2_full_b16/count_diagnostics \
  --device cuda \
  --max-examples 64 \
  --count-draws 1000 \
  --generation-repeats 4 \
  --sample-steps 50 \
  --plot-examples 12 \
  --seed 20261103 \
  --cohort-seed 20261103
```

从验证集按序列分层选出固定 64 个条件。每个条件抽样 1000 次点数；空间实验各生成 4 次自主点数点云和 4 次固定 GT 点数点云，总共 512 份生成结果。使用检查点内的 EMA（存在时）。`--max-examples 0` 是全部验证条件，通常不需要用于这两个小实验。输出目录须为新的目录，防止多次实验混在一起。

先仅做快速点数检查，可使用新输出目录并加 `--count-only`，这样不运行点云扩散，也不输出空间对比图。

## 实验一：预测分布偏差还是随机波动

直接从点数头的分类概率计算精确均值、标准差、mode、median、5%/95% 分位数、空帧概率、GT NLL，以及相对于该次实测 N 的期望绝对误差。同时用独立随机流抽取 1000 个 N，记录经验统计与每个抽样值。

检查 `counts.csv`：

- `mean`、`std`、`q05/q95`：模型认为该条件会产生多少点、波动多大。
- `mean_bias`：模型均值减去 GT 点数；`absolute_mean_bias` 为绝对值。
- `expected_absolute_error`：当前预测分布与本帧实测 N 的期望绝对误差。
- `variance_component`、`squared_bias_component`：期望平方误差的精确分解，前者是模型自身的方差，后者为模型均值相对本帧 GT 的平方差；两者之和为 `expected_squared_error`。它不能分解 MAE。
- `gt_in_model_90pct_interval`：本帧实测 N 是否落在模型的中心90%区间内；不是对真实条件分布已校准的证明。

一个条件目前只有一帧真实观测，不能仅凭 GT 偏离模型均值，就断言模型的条件均值学错。应跨多个条件综合看偏差方向、区间覆盖和波动范围。

## 实验二：自主 N 与 GT N 的空间对比

自主分支从同一点数头独立抽 N，然后将这个 N 传给原模型；它没有读取 GT N。GT 分支仅将 N 换为实测点数，其他人体条件、模型权重、采样步数相同。原去噪模型不修改。

每个条件和 repeat 都有独立的哈希随机种子，两个分支使用同一个坐标种子。由于 N 不同，随机张量尺寸不同，**不保证逐点共享相同初始噪声**；这里比较多次生成的统计结果，不将其视为逐点重建。当 N 相同时，两分支的输入、种子与采样路径完全一致。

所有空间指标使用米制世界坐标，不做独立质心对齐或 ICP。统计先对同一条件的重复采样平均，再对条件平均；另提供序列宏平均。

- `free_generation`：所有条件的自主生成指标。
- `oracle_generation`：GT N 在模型支持范围内的固定点数指标。
- `free_generation_supported_pairs`：只看可配对条件的自主指标，避免 GT 超限时比较不同集合。
- `delta_fixed_minus_free`：在匹配条件和重复编号上逐对计算差值。Chamfer／质心距离的负值、F1／IoU 的正值表示固定 GT N 后改善。缺失距离不会被当作零，报告中保留跳过数量。

如果固定 GT N 后形状和覆盖明显改善，说明数量控制是重要限制；若改善不大，点的位置、局部密度和条件利用仍需处理。生成器本身以 N 为条件，因此这也是更换 N 条件后的综合响应，不等价于仅对同一云增删点。

GT N 超出模型上限时，记录该条件并跳过 oracle 分支；自主分支仍运行，绝不静默截断 GT。双空时几何 F1 无定义，`selection_f1_10cm` 将正确双空记1、单边空记0，几何指标和空帧匹配同时报告。

## 输出文件

- `summary.json`：两个实验的汇总，以及固定 GT N 前后的差值。
- `counts.csv`：逐条件点数统计，可用表格软件查看。
- `conditions.jsonl`：每个条件的1000个点数抽样和每次空间指标，运行时逐条件保存。
- `count_probabilities.npz`：逐条件完整点数概率向量和条件标识。
- `plots/`：事先均匀选出的最多12个条件，每张显示点数直方图、真实点云、自主 N 和 GT N 的 XY/XZ 图；展示第一次生成，不根据结果挑选最好的一次。
- `clouds/`：所有条件的实测／自主／GT N 米制世界点云、原始 Th、点数抽样；名称对应 `conditions.jsonl` 的 number。

空间实验通常比只抽 N 耗时多。终端有逐条件进度条。结果完成后可提供 `summary.json`、`counts.csv` 和 `plots/`，无需上传检查点或缓存。
