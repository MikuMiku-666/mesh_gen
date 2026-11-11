# V4 可见性条件训练

V4 在 V3 的 22D 表面几何条件之外，增加独立的区域可见性编码器（13D）和全局物理编码器（8D）。默认配置使用 24 个关节和 48 个表面几何令牌。区域物理编码进入表面令牌，全局物理编码进入全局条件，二者同时进入点数条件。训练沿用 V3 的损失、真实 GT 监督和评测协议。

## mmBody 上从头训练 V4 S48

将 mmBody 官方数据解压到服务器项目目录下的 `dataset_mmbody/`。该目录下直接包含 `train/sequence_*/` 和 `test/<scene>/sequence_*/`，每个序列使用 `mesh/frame_*.npz` 和 `radar/frame_*.npy`。转换输出写入独立的 `dataset_mmbody_v4_projected/`，原始目录只读。两者均由 `.gitignore` 排除。[mmBody 官方下载说明](https://github.com/Chen3110/mmBody#dataset-download)

默认用 NumPy 和 SciPy 将 mmBody 已标注的 SMPL-X 顶点直接投影到 SMPL 拓扑。表面令牌和几何遮挡读取同一份投影网格。投影只需要以下两个本地资产。矩阵来自 [SMPL-X 官方模型对应关系](https://github.com/vchoutas/smplx/tree/main/transfer_model#smpl-x-to-smpl)。

| 默认路径 | 用途 |
|---|---|
| `assets/smplx_transfer/smplx2smpl_deftrafo_setup.pkl` | 官方 Model correspondences 下载中的 SMPL-X 到 SMPL 对应矩阵 |
| `assets/smpl/SMPL_NEUTRAL.pkl` | V4 使用的 SMPL 三角面拓扑、中性表面采样和手部锚点 |

全局条件仍是 173 维。输入使用原始的 21 个身体局部旋转、前 10 个 SMPL-X 体形系数和标注骨盆位置。手部两个旋转槽取单位旋转，手部几何锚点用 SMPL 关节回归器从投影网格计算。其余体形系数和手部姿态通过已标注顶点影响投影几何。新数据使用独立的条件版本和训练归一化。

转换以官方雷达原点 `(0, 0, 0)` 为准，对人体网格和实测雷达 XYZ 同时应用 `(X, Y, Z) → (X, Z, -Y)`，使 mmBody 的正深度对应 V4 的 `-Z` 前向。只用序列内相同数字帧号配对，跳过没有配对的帧并保留编号间断。时间默认用 `frame_index / 14` 秒近似，可通过 `MMBODY_FPS` 指定已核实的帧率。实测点云在前 22 个人体关节的包围盒外扩 0.5 米后裁剪，保留框内的实测点、原始点数变化和空帧，不做固定 N 重采样。可见性继续使用原有角度网格作几何近似。

验证集默认取官方训练目录里编号最后的两个完整序列，官方测试序列全部留出。该规则按序列隔离。运行时可用 `MMBODY_VAL_SEQUENCES` 调整留出的序列数。点数上限与归一化由新的训练数据计算。

在服务器项目根目录先验证转换，再建缓存和训练。默认投影用 CPU，使用现有训练环境即可。`--method fit` 仍可运行旧的官方拟合方式，需准备官方仓库和原拟合环境。整套旧流程可通过 `MMBODY_CONVERSION_METHOD=fit` 启用。

```bash
cd /mnt/data/lzy/workspace/mesh_gen
python -m pytest -q tests/test_prepare_mmbody.py tests/test_geometry.py tests/test_prepare_physics_cache.py
time python -m radar_diffusion.prepare_mmbody --check-only --batch-size 8
bash tools/prepare_mmbody_v4.sh

bash tools/train_visibility_v4_ddp.sh --surface-points 48 \
  --cache data_cache/mmbody_projected_v4_s48 --output runs/mmbody_projected_v4_s48_cosine \
  --noise-schedule cosine --dist-backend gloo --eval-every 1250 --generation-eval-every 1250
```

`--check-only` 在实际下载数据上转换一个小批次并打印裁剪后的点数，不写文件。`prepare_mmbody_v4.sh` 串联转换、基础缓存、22D 几何缓存、可见性缓存校验和 V4 组合缓存。已完成的序列在源文件和转换配置一致时复用。原始路径、转换输出和缓存路径分别可通过 `MMBODY_ROOT`、`MMBODY_CONVERTED_ROOT` 和 `MMBODY_CACHE_PREFIX` 覆盖。更改转换配置时使用新的转换目录和缓存前缀。

拟合对照可以加 `--method fit --fit-iterations 10 --check-only`，每轮拟合最多 10 次，并打印最终网格相对映射目标的顶点误差均值和第 95 百分位。省略 `--fit-iterations` 时读取官方配置。需要建立短拟合版全量缓存时，可运行 `MMBODY_CONVERSION_METHOD=fit MMBODY_FIT_ITERATIONS=10 bash tools/prepare_mmbody_v4.sh`，默认使用带 `_fit10` 的转换目录和缓存前缀。

双卡拟合可先用 `--check-only` 检查吞吐、实际批量、峰值显存和拟合误差。下面的批量上限是每张卡 2,048 帧，设备编号按当前进程可见的 CUDA 设备排列。

```bash
time python -m radar_diffusion.prepare_mmbody --method fit --fit-iterations 50 \
  --fit-devices 0 1 --batch-size 2048 --check-only
```

去掉 `--check-only` 即可生成全量 SMPL 标签和对齐的雷达 CSV。每张卡使用一个独立进程处理序列，显存不足时减半重试。完成的序列可以用相同命令复用。生成标签后，用相同的迭代上限和批量参数准备 V4 缓存。

```bash
MMBODY_CONVERSION_METHOD=fit MMBODY_FIT_ITERATIONS=50 MMBODY_FIT_DEVICES='0 1' \
  MMBODY_FIT_BATCH_SIZE=2048 bash tools/prepare_mmbody_v4.sh
```

训练后的正式评测用 `data_cache/mmbody_projected_v4_s48` 和新权重，按项目评测标准比较实测 GT 的点数、覆盖、Chamfer 尾部和多尺度密度。确认候选后再使用 `--split test`。[项目评测标准](EVALUATION_STANDARD.md)

```bash
python -m radar_diffusion.evaluate --cache data_cache/mmbody_projected_v4_s48 \
  --checkpoint runs/mmbody_projected_v4_s48_cosine/best_generated.pt \
  --split test --max-examples 128 --sample-steps 50 --samples-per-condition 2 \
  --seed 20261103 --cohort-seed 20261103 --device cuda \
  --output runs/mmbody_projected_v4_s48_cosine/test.json
```

## mmWaveFlow 的 mmBody 对照划分

论文对照使用官方全部 20 个训练序列，共 39,892 帧。测试使用 `lab1`、`lab2`、`furnished`、`poor_lighting`、`rain` 各两个序列，共 20,207 帧。`smoke` 和 `occlusion` 被排除。场景列表与官方加载器一致。[mmWaveFlow 加载器](https://github.com/suchang-99/mmWaveFlow/blob/main/dataloader/mmBody_DataLoader.py)

已经完成的 50 次拟合结果可以直接作为输入。只建立划分清单可运行以下命令，输出会核对序列名称、帧数和完成标记。

```bash
python -m radar_diffusion.prepare_mmbody_split --root dataset_mmbody_v4_fit50 \
  --output data_cache/mmbody_fit50_mmwaveflow_split.json
```

建立划分并继续准备 V4 缓存可使用下列命令。该模式从已有转换结果建立清单，缓存前缀默认为 `data_cache/mmbody_fit50_mmwaveflow`，归一化由全部 20 个训练序列重新计算。

```bash
MMBODY_SPLIT_PROTOCOL=mmwaveflow MMBODY_CONVERSION_METHOD=fit MMBODY_FIT_ITERATIONS=50 \
  bash tools/prepare_mmbody_v4.sh
```

该划分的验证集为空。当前训练使用 `midpoint-final` 评测计划，训练总步数达到一半时抽取 128 个固定测试条件简评，训练结束后对全部可用测试条件做一次完整 CD 评测。以 10 轮训练为例，简评发生在第 5 轮末尾，全评发生在第 10 轮末尾。中途结果只作监控并保存 `midpoint.pt`，最终全量结果才用于保存 `best_generated.pt` 和 `best.pt`。因此本计划只有最终模型参与全量评测，评测频率与作者每轮测试选模有所不同，结果中应注明。

两向最近邻平方距离均值相加，记录单位为平方米。点数由模型自主预测，GT 使用每帧全部实测有效点，一次生成使用 50 步采样。距离矩阵分块计算，每一侧使用该帧自己的有效点数取均值。日志另报告点数 MAE 和单边空云数。空云的 CD 标记为无定义，出现单边空云的评测不能替换最佳 checkpoint；全部正确匹配的空云可以记选模分数为零。需要复现每轮测试时仍可使用 `--generation-eval-each-epoch` 和默认的 `periodic` 计划。

公开实现保存模型时使用的 `cd` 对应 M2D 增强任务，本项目生成任务采用 D2M CD。这里沿用相同测试划分和平方 CD 公式；当前计划只完整评测最终模型，不再逐轮测试选模。条件输入、坐标处理与任务方向的差异应单独说明。[官方模型输出](https://github.com/suchang-99/mmWaveFlow/blob/main/model/mWGModel.py) · [官方 CD](https://github.com/suchang-99/mmWaveFlow/blob/main/utils/universal_utils.py)

```bash
bash tools/train_visibility_v4_ddp.sh --surface-points 48 \
  --cache data_cache/mmbody_fit50_mmwaveflow_v4_s48 \
  --output runs/mmbody_fit50_mmwaveflow_v4_s48_cosine_midfinal \
  --epochs 10 \
  --noise-schedule cosine --dist-backend gloo --dist-timeout-minutes 360 \
  --eval-every 0 --generation-eval-every 0 --generation-eval-plan midpoint-final \
  --generation-eval-split test --generation-selection-metric chamfer-l2 \
  --generation-eval-samples 128 --generation-final-eval-samples 0 \
  --generation-final-mmwaveflow-512 \
  --generation-final-mmwaveflow-emd-repo references/PyTorchEMD \
  --generation-final-mmwaveflow-require-emd \
  --generation-eval-repeats 1 --generation-eval-steps 50 \
  --validation-batch-size 32 --preload-data --num-workers 0
```

DDP 入口默认使用两张卡，每卡 batch size 为 64，全局为 128，可用 `BATCH_SIZE` 调整每卡批量。训练已有固定页内存和非阻塞设备传输。`--preload-data` 在训练前把各进程使用的完整序列解码到主机内存，启动时打印 GiB 和耗时。每个 DDP 进程保有一份训练缓存，主进程另预读测试集。初始命令使用零个数据工作进程，避免额外复制驻留数据。测试选模在主卡批量执行，另一张卡在同步点等待。可变点数下，每批实际生成的最大点数会影响评测显存占用，可通过 `--validation-batch-size` 调整。

简评与最终全评都有独立进度条，显示批次、已处理帧数、生成最大点数和预计剩余时间。训练总进度在评测期间暂停。中途简评前和最终全评前先保存 `last.pt`，评测结束后再次更新。分布式同步超时默认 360 分钟，可用 `--dist-timeout-minutes` 调整，以覆盖主卡长时间评测期间其他卡的等待。正在运行的旧进程需要重新启动才会加载这些设置。

按需加载时，`--memory-sequences` 默认只缓存最近 8 个序列，`--num-workers` 启用常驻读取进程，`--prefetch-factor` 指定每个工作进程提前准备的批次数，默认 2。全局随机打乱下，全量预读可以避免序列 LRU 淘汰后的重复磁盘读取。日志和 checkpoint 会记录所用选模协议、随机种子、测试条件列表以及数据加载设置。正式报告应联合查看自主点数生成的分布指标。

这里对齐了训练和测试的序列、原始帧成员以及平方 CD 公式。本方法按真实可变点数评测，mmWaveFlow 使用固定点数输入与输出，结果中需要注明采样差异。现有 15 帧完整窗口会产生 39,612 个训练中心帧和 20,067 个测试中心帧，端点处理需要在逐帧论文对照中明确。mmWaveFlow 在 mmBody 上以稠密深度点云为条件，本方法以 SMPL 为条件且使用时间上下文。比较数值还需要明确坐标处理、生成后处理以及 EMD 在不等点数下的定义，记录输入条件差异。

服务器可运行 `python -m pytest -q tests/test_prepare_mmbody.py tests/test_data.py tests/test_evaluation_protocol.py tests/test_training_epochs.py tests/test_distributed_training.py` 验证划分、预读、选模和训练入口。

## 最终评测的固定 512 点附加对照

上述训练命令已增加 `--generation-final-mmwaveflow-512`：仅在训练结束时自动追加 512 点对照，中途简评不执行。最终评测复用原生可变点数生成和全点 CD，每批另做一次固定 512 点生成，避免逐帧运行 50 步采样。训练目录自动保存 `final_evaluation.json`，包含原生 CD、点数误差、空云统计以及 `mmwaveflow_fixed512` 三组结果；同样写入最终评测日志。512 点诊断不参与选模，选模仍使用原生可变点数 CD。该开关适用于 `midpoint-final` 计划，沿用最终评测的 split、条件、步数和重复次数。

训练自动对照和离线对照共用实现。离线评测仍可增加 `--mmwaveflow-512`，在原报告旁追加 `mmwaveflow_fixed512` 字段。原有空间、点数、密度、集合级指标继续按自主可变点数结果计算。新增字段同时提供三组逐帧平方 CD。

| 字段 | 生成结果与 GT |
|---|---|
| `native_full` | 原生可变点数生成与完整实测 GT |
| `resampled_native` | 同一原生生成点云与 GT 分别抽样或重复到 512 点 |
| `fixed512_generation` | 同一模型直接生成 512 点，与相同的 512 点 GT 比较 |

采样复用公开 mmBody 加载器的规则，超过 512 点随机无放回抽取，少于 512 点重复已有点并随机补齐余数。使用局部固定种子，记录每个条件的 GT 指纹。报告包含逐帧均值、公开配置测试 batch size 为 256 时的不等权尾批均值，以及与 `native_full` 的配对 CD 差值。两组 512 点对照另计算原版 `PyTorchEMD.earth_mover_distance(reference, generated, False) / 512`。

```bash
python -m radar_diffusion.evaluate \
  --cache data_cache/mmbody_fit50_mmwaveflow_v4_s48 \
  --checkpoint runs/mmbody_fit50_mmwaveflow_v4_s48_cosine_midfinal/best_generated.pt \
  --split test --max-examples 0 --sample-steps 50 --samples-per-condition 1 \
  --batch-size 8 --device cuda:0 --mmwaveflow-512 \
  --mmwaveflow-emd-repo references/PyTorchEMD --mmwaveflow-require-emd \
  --output runs/mmbody_fit50_mmwaveflow_v4_s48_cosine_midfinal/test_native_512_emd.json
```

EMD 使用作者指定的 PyTorchEMD CUDA 扩展。本项目已在服务器 PT 环境（PyTorch 2.3 / PPU-ZW810E）用 `tools/prepare_pytorch_emd_ppu.py` 适配并编译到 `references/PyTorchEMD`，安装与数值自检见 [PYTORCH_EMD_PPU.md](tools/PYTORCH_EMD_PPU.md)。上述命令用 `--mmwaveflow-emd-repo references/PyTorchEMD` 指向该目录（含 `emd.py` 和编译好的 `emd_cuda`）；安装为 `PyTorchEMD.emd` 时也可自动发现。[原版 PyTorchEMD](https://github.com/daerduoCarey/PyTorchEMD)

训练自动评测对应参数为 `--generation-final-mmwaveflow-emd-repo references/PyTorchEMD` 和 `--generation-final-mmwaveflow-require-emd`，上方训练命令已包含这两项，因此训练结束的最终自动评测会同时产出 CD 与 EMD（`final_evaluation.json` 的 `mmwaveflow_fixed512`）。启动训练时会检查 EMD 扩展并打印可用性；默认允许缺少扩展，仍计算 CD，EMD 显式为空并记录原因。启用 require 开关时，缺少扩展会在训练开始前报错。同步后可在服务器执行 `python -m pytest -q tests/test_mmwaveflow_evaluation.py tests/test_evaluation_protocol.py` 验证最终自动接入、批量固定点数生成、种子一致性和原生指标保留。

需要强制完整 CD/EMD 对照时，在上述命令中增加 `--mmwaveflow-require-emd`。扩展不可用时会在评测开始前明确报错。省略此开关时仍可得到 CD 对照，EMD 显式为 null，并记录缺失原因和 `strict_cd_and_emd_available=false`。该扩展已在服务器 PPU-ZW810E（PyTorch 2.3）通过数值自检：同位置点集代价≈0、单轴平移 1 m 代价≈1，覆盖 17/512 点；与 NVIDIA 版在真实数据上的数值一致性仍建议用相同点云核对。

坐标按米计算，GT 与预测共同减去该次采样的 GT 质心，保留预测相对 GT 的位置偏差。CD 使用公开实现的非零 GT 掩码、两个方向平方最近邻均值之和，EMD 使用原版近似运输平方代价除以 512，两者记录为平方米。这里没有对生成云单独做居中，也没有在主指标前插入体素降采样。公开主评测代码直接对解码结果计算指标；README 的 1mm 体素下采样提示涉及生成结果的后续使用。

固定点数和 CD/EMD 实现可以对齐到公开代码。完整论文复现仍有 SMPL 与深度输入、15 帧上下文导致的端点缺失、跨模型坐标约定与原始随机采样序列等差异，因此报告显式记录 `publication_protocol_fully_matched=false`，并列出差异。公开主评测对 GT 输入单独居中，本方法将物理坐标输出变换到同一 GT 坐标框架中比较。报告保留这些坐标语义，避免把位置误差变化当成点数影响。[公开评测代码](https://github.com/suchang-99/mmWaveFlow/blob/main/model/mWGModel.py)

服务器回归命令为 `python -m pytest -q tests/test_mmwaveflow_evaluation.py tests/test_evaluation_protocol.py tests/test_cli.py`。

## 原采集数据的 V4 准备

本次仅准备训练入口与验收，不启动正式训练。模型是否改善生成分布，需要训练后的留出集、多 seed 对照；缓存与代码验证通过不代表生成质量已改善。

## 数据与版本

- 几何源：`data_cache/single_person_v2_surface_velocity`，保留原 22D 语义。
- 可见性源：`data_cache/single_person_v3_visibility_v2`，`human_visibility_v2`。
- 组合训练入口：`data_cache/single_person_v4_visibility_training`，索引 `version=4`。
- 新模型：`radar_visibility_v4`；训练参数用 `--architecture v4`。
- 正式输出：`runs/single_person_v4_visibility`。

组合缓存仅保存引用与来源签名，不复制旧点云或几何缓存。区域 13D / 全局 8D 标准化仅由 train 的有效窗口中心拟合；所有区域共用每通道统计。常量通道的 scale 取 1。val/test 不参与拟合。

准备器核对基础缓存、几何索引、物理索引、SMPL 资产、固定面集、区域顺序、划分及逐帧对齐。正式训练拒绝 partial 缓存。检查点保存物理条件和标准化来源；断点恢复、评测和采样使用相同条件，来源不一致时拒绝运行。

旧 V3 检查点继续使用旧缓存。V4 是独立架构，不能用旧 V3 的 `last.pt` 作为 V4 断点恢复；默认从头训练。

## 重建准备流程

完整流程和历史验收入口见 [HANDOVER_20261108.md](HANDOVER_20261108.md)。原始 NumPy 后端继续保留；服务器可用显式 native 后端和独立序列并行构建。native 只加速射线栅格化，聚合仍用 NumPy；其源码 hash、编译选项和运行参数写入缓存索引，编译产物写入忽略的 `runs/` 目录。

```bash
python -m pytest -q tests

python -u tools/prepare_physics_cache_parallel.py \
  --base-cache data_cache/single_person_v1 \
  --root dataset_compact --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --geometry-cache data_cache/single_person_v2_surface_velocity \
  --grid-profile training-audit --surface-points 48 --supersample 8 \
  --workers 16 --raster-backend native \
  --output data_cache/single_person_v3_visibility_v2

python -u tools/validate_physics_cache.py \
  --cache data_cache/single_person_v3_visibility_v2 \
  --require-complete --verify-source \
  --report runs/validation/visibility_v2_full_check.json

python -u tools/prepare_physics_training_cache.py \
  --cache data_cache/single_person_v2_surface_velocity \
  --physics-cache data_cache/single_person_v3_visibility_v2 \
  --output data_cache/single_person_v4_visibility_training
```

不要在训练期间重写源缓存或索引。并行数和后端不改变数值签名，但运行记录改变会影响索引 hash；若确实重建来源索引，须重新准备组合训练入口，并按来源检查决定能否复用检查点。

## 最终启动训练

在服务器项目目录、PT 环境运行：

```bash
bash tools/train_visibility_v4.sh
```

脚本采用现有 V3 基线的配置：width 192、6 blocks、6 heads、32 inducing、1000 diffusion steps、batch 16、10 epochs、lr 0.0002、seed 1234、EMA 0.999、4 个数据加载进程，设备 `cuda:1`。验证种子及每 5000 步的生成验证配置也与基线一致。PPU 通过该环境的 CUDA 接口使用。

中断后恢复：

```bash
bash tools/train_visibility_v4.sh \
  --resume runs/single_person_v4_visibility/last.pt
```

脚本末尾允许追加显式参数，例如 `--device cuda:0`。更改训练计划应记录在实验说明中；不要覆盖既有 V3 输出。

## 96 锚点对照（2026-11-09）

V4-96 使用 96 个 SMPL 表面锚点。每个锚点对应 22D 表面条件和 13D 可见性条件，模型共接收 24 个关节和 96 个表面几何令牌。对照使用相同的 V1 点云缓存、划分、15 cm 局部归属半径、10 轮训练计划和生成验证协议。几何原点为 2.1 m，物理原点为 2.404 m，角度子采样为 8×。

同步代码后，在服务器 PT 环境执行：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
bash tools/prepare_visibility_v4_96.sh
bash tools/train_visibility_v4.sh --surface-points 96
```

准备脚本依次构建 22D 几何缓存、物理缓存，验证所有序列，再生成组合索引。原 V1 点云通过索引引用。缓存与输出路径如下。

| 用途 | 路径 |
|---|---|
| 22D 几何 | `data_cache/single_person_v2_surface_velocity_s96` |
| 可见性 | `data_cache/single_person_v3_visibility_v2_s96` |
| 组合训练索引 | `data_cache/single_person_v4_visibility_training_s96` |
| 训练产物 | `runs/single_person_v4_visibility_s96` |

可见性默认使用 16 个序列进程和 Linux native 后端。通过 `VISIBILITY_WORKERS` 调整并发，或通过 `VISIBILITY_RASTER_BACKEND=numpy` 选择 NumPy。中断后用相同配置重跑准备脚本，已完成的序列可复用。

训练入口会校验组合缓存的锚点数。首次训练从随机初始化开始。恢复时使用同一 96 点缓存及其检查点：

```bash
bash tools/train_visibility_v4.sh --surface-points 96 \
  --resume runs/single_person_v4_visibility_s96/last.pt
```

导出新 SMPL 条件时，给 `radar_diffusion.prepare condition` 传入 `--surface-points 96 --surface-velocity --physics-training-cache data_cache/single_person_v4_visibility_training_s96`，并选择对应的 SMPL 资产。评测将同一组合缓存与 96 点检查点配对。

本地完整回归为 **184 passed、3 skipped**。96 点用例从合成 SMPL 构建真实 NumPy 栅格缓存，验证组合缓存、两步训练与恢复、离线评测、SMPL 条件导出和采样。两个 Bash 入口也在本地隔离目录中完成了并行准备和一轮合成训练（4 步），检查点确认为 96 锚点。另在本地 RTX 4070 SUPER 用正式模型宽度及层数检查 CUDA 前向、反向和采样，batch 为 2，包含 1,985 点样本，物理分支梯度有限且非零。3 项 Linux native 用例在本地 Windows 环境跳过。

生成质量用同条件的 V4-48 / V4-96 对照评估。联合报告 F1、尾部 Chamfer、点数误差和 5/10/20 cm 的 GT 参照密度指标。局部回波归属率用于诊断锚点覆盖。

## 双卡 DDP（2026-11-09）

`torchrun` 入口把同一份代码切成两个 rank；`--batch-size` 是**每张卡**的 batch，全局 batch 为 `batch_size * world_size`。rank 0 负责验证、生成验证、日志和 checkpoint；其余 rank 只参与训练并在验证点等待。checkpoint 保存未包装的模型/EMA/优化器，因此 `evaluate`、`sample` 和旧单卡脚本仍可读取。

启动前确认：

- 两张卡对当前进程可见（`CUDA_VISIBLE_DEVICES` 不要只留一张）。
- 48 使用 `data_cache/single_person_v4_visibility_training`；96 先执行 `bash tools/prepare_visibility_v4_96.sh`，再使用 `_s96` 组合缓存。
- DDP 模式会丢弃每个 epoch 末尾不足一个全局 batch 的样本（默认 64×2=128 时约几十个，可忽略）；不丢样本需要额外的加权损失实现，当前未启用。
- 当前 V4 train split 没有空帧；若未来缓存含空帧，DDP 的平均损失与单卡目标不完全等价，需要另行加权。若出现 DDP unused-parameter 报错，可在命令末尾追加 `--ddp-find-unused-parameters`（会略增开销）。

```bash
cd /mnt/data/lzy/workspace/mesh_gen

# 48 锚点，2 卡，每卡 64 -> 全局 128
bash tools/train_visibility_v4_ddp.sh

# 96 锚点（先准备 _s96 三个缓存）
bash tools/train_visibility_v4_ddp.sh --surface-points 96
```

默认 `NPROC_PER_NODE=2`、`BATCH_SIZE=64`、`LR=4e-4`、`WARMUP_STEPS=500`。`LR` 没有自动按 batch 缩放；4e-4 是从单卡 2e-4 的保守值，正式比较前应先用短程验证确认。需要覆盖时：

```bash
NPROC_PER_NODE=2 BATCH_SIZE=32 LR=4e-4 WARMUP_STEPS=500 \
  bash tools/train_visibility_v4_ddp.sh --surface-points 96
```

中断恢复时所有 rank 必须使用相同的 96/48 缓存、world size 和 batch size：

```bash
bash tools/train_visibility_v4_ddp.sh --surface-points 96 \
  --resume runs/single_person_v4_visibility_s96_ddp/last.pt
```

DDP 恢复会精确恢复模型、优化器、EMA 和 sampler 游标；rank 0 的扩散噪声 RNG 也恢复，rank>0 使用按 rank 派生的种子重新开始噪声序列。如果需要逐 rank 比特级一致的恢复，需要另行保存每个 rank 的 RNG 状态。

`--dist-backend` 默认 `auto`（有 NCCL 用 NCCL，否则 gloo）；如果厂商后端有专用后端名，可追加 `--dist-backend <name>`。gloo + CUDA 可以运行但通常明显更慢；若厂商的 `is_nccl_available()` 为 False 且 gloo 不支持当前加速器张量，需要确认厂商提供的分布式后端名。`--surface-points` 必须是脚本第一个参数；其他参数在它之后追加。

服务器验证命令：

```bash
python -m pytest -q tests/test_distributed_training.py
python -m pytest -q tests/test_training_epochs.py tests/test_physics_training_cache.py
```

## 采样与速度分支

训练后的评测继续使用 `python -m radar_diffusion.evaluate`，传入组合训练缓存和 V4 检查点。生成验证的条件切片与训练共用同一组条件字段。

新动作推理时，`python -m radar_diffusion.prepare condition` 可通过 `--physics-training-cache data_cache/single_person_v4_visibility_training`、`--surface-velocity` 和 `--smpl-model`，从新 SMPL 标签计算物理量，再由 `python -m radar_diffusion.sample` 使用检查点内的 train 标准化。新动作无需出现在原缓存中，不读取该动作的实测点云作为条件。

速度训练入口支持 V4，但速度分支绑定其 XYZ 检查点。旧 V3 速度权重不能静默挂到新 V4 检查点；需要在 V4 XYZ 训练完成后单独准备对应速度分支。

### 48 / 96 锚点动作视频

下面的批处理从验证集和测试集合并挑选，每种动作取一段连续有效的 300 帧。优先选动作幅度较大的片段，无法凑齐 300 帧的序列记录在 `manifest.json`。每个视频左栏是真实 GT，中栏是 V4 48 锚点，右栏是 V4 96 锚点。两个模型使用同帧、同种子，各自预测点数。三栏共用世界坐标、相机和速度色标。

```bash
cd /mnt/data/lzy/workspace/mesh_gen
out=runs/validation/v4_s48_vs_s96_video_300
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python -u tools/render_sequence_batch.py \
  --cache data_cache/single_person_v4_visibility_training \
  --checkpoint runs/v4_s48_ddp_b128_parallel/best_generated.pt \
  --compare-cache data_cache/single_person_v4_visibility_training_s96 \
  --compare-checkpoint runs/v4_s96_ddp_b128_parallel/best_generated.pt \
  --data-root dataset_compact --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --split heldout --one-per-action --frames 300 --steps 50 --seed 20261103 \
  --devices cuda:0 cuda:1 --workers 4 --output-dir "$out"
```

完成后打开输出目录的 `index.html`。页面与视频放在一起，可按动作筛选和播放。每段同时保存 MP4、首帧预览和采样 NPZ。命令加 `--plan-only` 可先查看选片清单。用相同参数重跑会复用完成的片段，已有有效 NPZ 的片段可以直接续做渲染。四个并发任务分配到两张卡，显存紧张时可改用 `--workers 2`。

颜色表示由同一 SMPL 网格估算的径向速度。低速为黑色，远离雷达为蓝色，朝向为红色，找不到速度参考的点为灰色。速度估计用于观看动作，V4 XYZ 权重本身只生成点云位置与点数。

同步后可用 `python -m pytest -q tests/test_sequence_video.py tests/test_learned_video_batch.py tests/test_velocity_gallery.py` 验证渲染、并行入口和网页生成。

## 验收边界

验收包括：完整回归、NumPy/native 真实帧对比、串并行数组一致性、两档小规模构建、复用文件完整性、全量逐序列数据契约，以及 V4 条件响应、梯度、检查点恢复、评测和新 SMPL 导出采样。PPU 验收中的未训练模型、短小合成测试和正式训练产物分开保存，不能当作已训练模型。

物理缓存默认原点 2.404 m 来自格点一致假设；原几何条件保留 2.1 m，两者均显式记录。可见性不是检出概率，也不包含完整 RF、CFAR、材料或多径。没有新增均匀化、去团块或孤立回波删除；质量判断仍遵循 [EVALUATION_STANDARD.md](EVALUATION_STANDARD.md)。
