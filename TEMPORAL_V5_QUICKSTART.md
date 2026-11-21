# V5 时序点云生成与自主点数分档

实现日期：2026-11-16，架构 `radar_temporal_v5`，不是 mm-smpl 的版本号。新增 30 帧共享条件、6 帧输出。本地小型合成数据测试已通过，**尚未正式训练，不能声称中心抖动或 V6 骨盆误差已有改善**。

本实现承接 [时序设计](TEMPORAL_POINT_CLOUD_DESIGN_20261116.md) 和 [ISAB 实现方案](TEMPORAL_ISAB_IMPLEMENTATION_HANDOVER_20261116.md)。用户本轮要求同时实现时序生成和自主分档，取代此前讨论中暂不同时改变数量机制的边界。真实雷达的非均匀分布仍按 [评测标准](EVALUATION_STANDARD.md) 判断。

## 实现范围

- 新训练默认读取共享 **30 帧 SMPL 条件**，联合生成中间 **6 帧**；排列为前 12 帧条件＋6 帧目标＋后 12 帧条件，属于离线生成。每个目标仍使用自己的 15 帧局部窗、关节、表面与可见性条件。
- 每个 ISAB 块先从当前**带噪点集**读取 R=32 个摘要，然后沿物理帧轴对同槽位摘要做时间注意力和相对位置偏置，再回读到点。时序分数规模为 `R*F²`，不把全部点做跨帧全连接，不假设点行号跨帧对应。
- 片段共享一个扩散步，各帧各点使用独立高斯创新；保留 v prediction、DDIM 和 V4 逐帧中心/局部占据/局部数量似然/密度监督。本版没有新增时序平滑损失、相关噪声或流模型。
- XYZ 保持相对各帧已知 SMPL Th 的坐标，另输入片段内 Th 位移，输出按各帧 Th 还原世界坐标，不按目标点云质心居中。
- 新点数头自主选择 **32/64/128/256 个实际输出点**，整段共用一档；各帧另有非空概率头，空帧输出 0 个有效点。
- 片段只能来自同序列连续有效中心，检查原始帧号与时间间隔。打乱完整片段，不能将随机 batch 行当邻帧。支持 preload、消费游标、EMA、完整恢复与 torchrun。

训练入口、输出根、架构和评测协议独立。旧 V2–V4 点数 MAE 和历史选模协议保持原定义；**V5 不再报告原始点数 MAE**。

## 30 帧感受野与 6 帧生成

`--context-frames 30 --clip-frames 6` 将两个长度独立配置：

- 30 帧 SMPL 参数经过已有 GRU 编码，保留全部 30 个特征 token。6 个目标分别通过带相对帧位置偏置的注意力读取这些 token，更新去噪条件与点数/非空头条件。
- 只有 6 帧点云进入加噪、v 预测、点云时序 ISAB 和输出。额外 24 帧提供人体运动条件；GT 点云监督仍为 6 帧。
- 共享条件每个片段编码一次，采样时在反向扩散循环外计算。新增注意力是 `6*30`，原点云时序项仍为 `R*6²`；整体开销增加多少需实测，不按 30 帧点云估算。
- 现有完整 V4 缓存保存了全序列 SMPL 特征和 Th，可以直接读取，无需重建缓存。数据集利用连续、重叠的已验收局部窗确认更长上下文的身份和时间连续性；边缘或上下文不足的目标片段会减少。局部窗和已有 train-only 归一化保留。
- 模型配置 `context_frames=0` 保留原结构：六个 15 帧局部窗联合覆盖 20 帧。旧 checkpoint 缺少该字段时按 0 加载，参数结构不变；新训练入口默认 30。
- 从 0 切到 30 需要新输出根和对应训练，不能直接作为同任务 resume 改参数。长条件能提供更完整的运动信息，但对中心抖动的改善仍需定量对照；30 帧条件分支不改变“带噪点集只在 6 帧内部交流”的范围。

例如生成第 100–105 帧，共享条件读取第 88–117 帧。若比较 20 与 30 帧感受野，固定六个目标帧、档位、采样步数和 seed，并核对报告中的实际条件清单；更严格的上下文筛选可能改变可用帧集合。

## 分档与采样协议

此前只确定了候选档位，没有确定经验分位数对应的边界，也未验证动作内正态性。因此本版先用明确、可配置的默认规则，不称为统计最优：

1. 取片段中非空帧原始 N 的中位数。
2. 按最近档位分配，默认边界 **48/96/192**，边界取较小档。例如中位数 100→128，230→256。
3. 该档位是整段标签，每个非空 GT 帧标准化到 K。全空片段不监督档位，但保留非空概率监督。
4. 推理只用条件预测，不传 GT N、档位或空帧掩码。默认按概率采样；`--decision mode` 单独标记为确定性对照。

`--count-levels` 配置预算；`--tier-boundaries` 可传入另行在 **train** 上确定的边界，数量为档位数减一。配置随 checkpoint 固定，不从 val/test 拟合，不在 resume 时更改。训练 `config.json` 记录 train 点数经验分位数和档位直方图，统计单位为**训练片段中的帧出现次数**，重叠片段重复计数，不等于原始唯一帧总体分布，也不是正态性检验。

此前“统一 128，大于 128 下采样、小于 128 上采样”的设想可用 **`--count-levels 128`** 运行，需新输出根；单档时档位损失为零，仍学习空帧概率。

标准化：

- **N>K**：按固定世界原点 10cm 网格分组，对分组后的点行秩作系统采样。每格获得其原始质量比例对应的向下或向上取整预算；格内选真实行，无放回。不使用均匀表面目标或默认 FPS。
- **0<N<K**：保留全部真实行，再均衡重复，各行重复次数最多差一次；不扰动坐标制造新位置。
- **N=0**：保持空帧、全 false mask。
- `source_rows` 追踪人工重复；原本坐标相同的真实回波不去重。数据集启用 XYZV 时两者用同一行索引。
- seed、序列名和原帧号保证重采样复现，**不保证中心不会抖动**。跨片段选择不同 K 时也可能改变采样子集，需评测验证。

## 与 MM-SMPL 对齐的受试人留出实验

新 V5 和后续点云生成 V6 共用 [single_person_smpl_holdout_20261116.json](splits/single_person_smpl_holdout_20261116.json)，完整采用 MM-SMPL 的 `option/splits/subject_holdout_20261116/subject_split.json` 中的录制键和集合归属。服务器上的 `dataset_compact` 已包含全部 233 条的主雷达 CSV 和 SMPL 标签。主目录与 `1radar/dataset/` 下的同名录制保留各自的完整键，读入与缓存均按完整路径区分。

| 集合 | 受试人 | 旧 mesh_gen | 对齐后两项目 | 其中 `1radar/dataset/` |
|---|---|---:|---:|---:|
| train | fzz, jcq, lzy, qm, qqx, wjz, yhl, yzh, zjr, zxs | 132 | 184 | 42 |
| val | lzh | 31 | 15 | 0 |
| test | sjy, ljz | 27 | 34 | 13 |

旧 `mesh_gen` 缓存根据早期的平铺目录清单构建。新协议补入全部 55 条嵌套录制，并按 MM-SMPL 的正式清单排除旧版多出的 12 条录制。测试集覆盖 22 类动作，其中 `sjy` 18 条、`ljz` 16 条。实际可用帧数和片段数由各模型的窗口及有效性筛选决定。旧 V4/V5 的训练集含有新 test 的 3 条录制，旧 val 含有另 18 条，因此新实验从随机初始化起步。

### 重建 233 条录制的训练缓存

先通过 Git 同步同一个提交里的新清单和嵌套路径读取代码。服务器在 `main` 时可执行 `git pull --ff-only origin main`。若 V4 capacity 队列仍在运行，等队列结束后再同步。缓存构建在 CPU 上完成，并按 184 条训练录制重新拟合归一化。

```bash
(
set -e
cd /mnt/data/lzy/workspace/mesh_gen
export CUDA_VISIBLE_DEVICES=""
HOLDOUT_CACHE=data_cache/single_person_smpl_holdout_20261116
HOLDOUT_SPLIT=splits/single_person_smpl_holdout_20261116.json
if [[ ! -r "$HOLDOUT_SPLIT" ]]; then
  printf 'Missing split manifest: %s. Sync the holdout commit first.\n' "$HOLDOUT_SPLIT" >&2
  exit 1
fi
GEOMETRY=(--base-cache "$HOLDOUT_CACHE/base" --root dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl --surface-points 48)

python -m pytest -q tests/test_prepare_physics_cache.py tests/test_v6_synthetic_tools.py
python -u -m radar_diffusion.prepare cache --root dataset_compact \
  --split "$HOLDOUT_SPLIT" --output "$HOLDOUT_CACHE/base"
python -u -m radar_diffusion.prepare_v2 "${GEOMETRY[@]}" \
  --surface-velocity --output "$HOLDOUT_CACHE/surface_velocity"
python -u tools/prepare_physics_cache_parallel.py "${GEOMETRY[@]}" \
  --geometry-cache "$HOLDOUT_CACHE/surface_velocity" --grid-profile training-audit --supersample 8 \
  --workers "${VISIBILITY_WORKERS:-16}" --raster-backend native --output "$HOLDOUT_CACHE/visibility"
python -u tools/validate_physics_cache.py --cache "$HOLDOUT_CACHE/visibility" \
  --require-complete --verify-source
python -u tools/prepare_physics_training_cache.py \
  --cache "$HOLDOUT_CACHE/surface_velocity" --physics-cache "$HOLDOUT_CACHE/visibility" \
  --output "$HOLDOUT_CACHE/training"
)
```

### 仅用卡 0 从头训练 V5

在服务器的 `PT` 环境中执行。进程只看到物理卡 0，训练和训练内验证都使用进程内的 `cuda:0`。沿用旧 V5 的 batch size 16、20 轮、30 帧条件和 6 帧生成设置。

```bash
(
set -e
cd /mnt/data/lzy/workspace/mesh_gen
export CUDA_VISIBLE_DEVICES=0
python - <<'PY'
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Expected exactly one visible CUDA device")
print("Visible cuda:0:", torch.cuda.get_device_name(0))
PY
python -u -m radar_diffusion.train_v5 \
  --cache data_cache/single_person_smpl_holdout_20261116/training \
  --output runs/v5_temporal_smpl_holdout_20261116_gpu0_b16 \
  --epochs 20 --batch-size 16 --device cuda:0 \
  --clip-frames 6 --context-frames 30 --count-levels 32 64 128 256 \
  --noise-schedule cosine --seed 1234 --preload-data --num-workers 0
)
```

卡 0 有计算负载也可启动。恢复本次中断的训练时，保持 batch size 16 和输出目录，并追加 `--resume runs/v5_temporal_smpl_holdout_20261116_gpu0_b16/last.pt`。

后续点云生成 V6 直接读同一份组合缓存；若输入特征需要重做缓存，基础准备仍显式传入同一份 split 清单。用 `lzh` 选模，`sjy` 和 `ljz` 用于最终测试。比较生成版本时固定共同有效的录制与帧、采样步数、seed、重复次数和评分协议。若把 V4 纳入正式对照，V4 也按这份清单从头训练。

选定 V5 检查点后，在项目根目录评测新 test 的全部合格非重叠片段：

```bash
CUDA_VISIBLE_DEVICES=0 python -m radar_diffusion.evaluate_v5 \
  --cache data_cache/single_person_smpl_holdout_20261116/training \
  --checkpoint runs/v5_temporal_smpl_holdout_20261116_gpu0_b16/best_generated.pt \
  --split test --max-clips 0 --sample-steps 50 --repeats 2 --seed 20261116 \
  --device cuda:0 --preload-data \
  --output runs/validation/v5_temporal_smpl_holdout_20261116_gpu0_b16/test.json
```

若以 MM-SMPL 做下游评测，使用同一受试人协议训练的骨架权重，并在共同帧上评测实测与合成点云。V5 合成点云提供 XYZ，实测与合成的配对骨架评测使用 XYZ 输入版本。结果按序列汇总，并分别报告两位测试人的表现及等权平均。

## 既有 V5 的训练与恢复

本次只改本地代码；服务器数据、权重和训练进程未修改。**capacity 队列运行时不要同步其 code hash 覆盖的代码**，包括本次 `radar_diffusion/*.py`，按 [AGENTS.md](AGENTS.md) 和 [capacity 说明](tools/V4_CAPACITY_EXPERIMENTS.md) 安排同步。

同步后先在服务器运行小测试及短 smoke（以下命令未在服务器执行）：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
python -m pytest -q tests/test_v5_temporal.py tests/test_model_v2.py tests/test_model_v3.py tests/test_model_v4.py

python -m radar_diffusion.train_v5 \
  --cache data_cache/single_person_v4_visibility_training \
  --output runs/v5_temporal_tiers_f6_smoke \
  --steps 2 --batch-size 1 --clip-frames 6 --context-frames 30 \
  --count-levels 32 64 128 256 --noise-schedule cosine \
  --preload-data --num-workers 0 --device cuda:0 \
  --eval-every 2 --save-every 2 --validation-clips 2 \
  --generation-clips 1 --generation-steps 2 --generation-repeats 1
```

正式实验从新根开始。20 epochs 仅作可调整的初始预算，不代表已验证收敛：

```bash
python -m radar_diffusion.train_v5 \
  --cache data_cache/single_person_v4_visibility_training \
  --output runs/v5_temporal_tiers_f6_c30 \
  --epochs 20 --batch-size 2 --clip-frames 6 --context-frames 30 \
  --count-levels 32 64 128 256 --noise-schedule cosine \
  --preload-data --num-workers 0 --device cuda:0
```

可选 `--init-v4 runs/single_person_v4_visibility/best_generated.pt` 仅复用兼容空间权重，要求归一化、几何、可见性来源一致；不复制旧自由点数头、扩散 schedule 或优化器。结构尺寸不兼容会报错。

`--lr` 属于续训 identity，`--resume` 不能改学习率。要在已有权重上换 LR 继续训练，用 `--init-v5 <源 checkpoint>` 开新输出根：架构从源 `model_config` 继承（无需重复结构参数，显式传入且不一致会报错），优化器、消费游标、step、best 记录和 RNG 全部重置，因此新 LR 独立生效。默认加载源的 **EMA 权重**（`--init-v5-weights online` 改用在线权重；源无 EMA 时自动回退），因为 `best_generated` 就是按 EMA 评分的，从平滑后的最优点起步比从抖动的在线迭代起步更合适。归一化、几何、可见性来源必须与当前缓存一致。来源 step、LR、权重种类和缓存指纹记入 `config.json` 与检查点的 `initialization`，便于对照。

```bash
python -u -m radar_diffusion.train_v5 \
  --cache data_cache/single_person_smpl_holdout_20261116/training \
  --output runs/v5_holdout_lr5e5_warm110k_20261121 \
  --init-v5 runs/v5_temporal_smpl_holdout_20261116_gpu0_b16/best_generated.pt \
  --device cuda:0 --steps 30000 --batch-size 16 --lr 5e-5 \
  --seed 1234 --preload-data --num-workers 0
```

新输出根必须为空，**重定向日志要放在输出根之外**，否则 shell 先建日志文件会让空目录检查失败。其余选择与验证设置沿用默认值即与源run一致（`ema-decay .999`、`validation-clips 128`、`generation-clips 8`、`generation-steps 50`、`generation-repeats 2`、`validation-seed 20261116`）。探针跑完后若确认有效，可在同输出根用 `--resume last.pt` 延长，此时 LR 不变、identity 一致。

双卡将入口换成 `torchrun --standalone --nproc_per_node=2 -m radar_diffusion.train_v5`，使用新输出根并指定服务器可用后端，例如 `--device cuda --dist-backend gloo`。`batch-size` 是**每卡片段数**，F=6、batch=2 即每卡 12 帧。本地已通过两进程 CPU/Gloo 的微型训练与恢复，未验证厂商双卡性能。Preload 默认开启，每 rank 独占一份 CPU 数据。

续训保持原模型、数据指纹、采样设置、批大小、验证和优化器设置，增加 `--resume <同任务 last.pt>`，延长总 epochs/steps。V5 允许在续训时调整数据加载方式、worker 数、LRU 和预取量。消费游标在每次优化器更新后前进。检查点：

- `last.pt`：完整恢复点，含模型、EMA、优化器、消费游标和各 rank RNG。
- `best_loss.pt`：固定验证条件的最低损失。
- `best_generated.pt`：按 `generated_vs_raw` 的序列宏 F1@10cm 选出的候选（不是 `generated_vs_canonical`），不代表全部质量最优。

### Windows 单卡低内存续训

将完整 V4 缓存的 `index.json`、它引用的点云、几何、可见性文件及可见性 `index.json` 原样复制到本地，保留各文件的相对路径。复制 `last.pt` 和两个 best 权重到本地训练目录。下面沿用原始运行的单卡 batch 16 和 20 个 epoch：

```powershell
python -m radar_diffusion.train_v5 `
  --cache data_cache/v5_4070/single_person_v4_visibility_training `
  --output runs/v5_temporal_tiers_f6_c30_b16_4070 `
  --resume runs/v5_temporal_tiers_f6_c30_b16_4070/last.pt `
  --epochs 20 --batch-size 16 --device cuda:0 `
  --mmap-data --num-workers 1 --prefetch-factor 1 --memory-sequences 32 --save-every 100
```

从保存了多张 GPU 随机数状态的服务器断点首次迁移时，追加 `--resume-source-cuda-index 0`，其中 `0` 是保存时训练进程看到的 GPU 索引。本地恢复时可直接使用上面的命令。`--mmap-data` 启动时在输出目录内逐序列校验数据并生成临时映射文件，随后由系统按需读取页面，约需额外 3 GiB 磁盘空间。上述设置由一个 worker 预取一个批次，沿用原来的全局片段顺序。

在上述命令中启用 `--adaptive-prefetch --num-workers 6 --prefetch-factor 4 --ram-reserve-gib 4` 可让 V5 在单进程训练中自动试探预取量。worker 数和每个 worker 的预取批数是上限。从断点记录的可用档位开始，每档跳过 16 步预热并用 96 个训练步比较步速，训练内验证和保存耗时另计。候选档需要至少快 5% 才保留，可用内存连续低于阈值时降档。切换只重建读取器，并从已消费的批次之后继续。日志用 `adaptive_prefetch` 记录试探、保留和回退。

## 评测

```bash
python -m radar_diffusion.evaluate_v5 \
  --cache data_cache/single_person_v4_visibility_training \
  --checkpoint runs/v5_temporal_tiers_f6_c30/best_generated.pt \
  --split val --max-clips 32 --sample-steps 50 --repeats 2 \
  --seed 20261116 --device cuda:0 --preload-data \
  --output runs/validation/v5_temporal_tiers_f6_c30/val.json \
  --export-dir runs/validation/v5_temporal_tiers_f6_c30/clips
```

协议 `temporal_tier_allocation_v5_v1`。报告记录条件指纹、预处理设置、采样和权重来源。片段组按序列均衡固定，候选片段默认不重叠。对比时保持条件、配置、步数、seed、重复数一致。

| 指标 | 含义 |
|---|---|
| `allocation.accuracy` / `confusion` | argmax 档位与协议目标的匹配；混淆矩阵行为目标、列为预测。 |
| `nll` / `brier` / `probability_mass_tv` | 档位概率校准、平均预测概率与经验档位比例的质量 TV。 |
| `lower_tier_rate` / `higher_tier_rate` | 相对**协议目标档位**选小/选大，不是原始 N>K 就判错。 |
| `sampled_*` | 自主采样实际选档表现；全空参考片段不进入档位指标；每次重复算一次片段决策。 |
| `presence` | 非空概率 Brier、非空判定准确率、参考及生成空帧率。 |
| `preprocessing` | 非空帧的人工重复率、原始观测保留比例、原始 N 分位数。 |
| `spatial` | 生成/原始 GT、生成/标准化 GT、标准化/原始 GT 三组；世界中心、Chamfer/F1、尾部、5/10/20cm 质量 TV 和邻域 W1，含序列宏统计。 |
| `temporal` | 三组的均值及逐轴 lower median 中心增量差、真实/生成步长、速度差、非等间隔加速度差；空帧配对记 null 并计数。 |

选档准确只说明符合预算协议，**不单独证明空间分配合理**。重点检查 `canonical_vs_raw`：标准化是否先改变了 GT 中心、时间增量和密度。步长小不自动更好，中心要匹配真实运动。局部数量似然仍作为训练监督，局部诊断改为归一化质量 TV，不把原始 N 的 MAE 换个名字。冻结 V6 的骨盆误差还需另做相同条件下游实测。

### 与 V4 逐帧生成对比

给同一个评测命令加 `--v4-checkpoint`，即可在同一批目标帧和原始 GT 上对比两个模型。V4 每帧使用自己的局部 SMPL、几何和可见性条件，独立采样点数和 DDIM 初始噪声。`--max-clips 0` 会评测指定 split 内全部满足上下文要求的非重叠片段。

```bash
python -m radar_diffusion.evaluate_v5 \
  --cache data_cache/single_person_v4_visibility_training \
  --checkpoint runs/v5_temporal_tiers_f6_c30_b16/best_generated.pt \
  --v4-checkpoint runs/single_person_v4_visibility/best_generated.pt \
  --split val --max-clips 0 --sample-steps 50 --repeats 2 \
  --seed 20261116 --device cuda:1 --preload-data \
  --output runs/validation/v4_v5_best_paired/val.json
```

`spatial.v4_generated_vs_raw` 和 `temporal.v4_generated_vs_raw` 是 V4 的独立摘要。比较质心位移时看 `paired_temporal.v4` 和 `paired_temporal.v5` 的 `sequence_macro.mean_step_error_m`。这两个数使用同一批片段内部的有效转移及采样重复，要求两模型和 GT 在参与的帧都有点。各项指标的 `overall` 会给出有效和跳过的样本数。

### 冻结 V6-XYZ 的下游评测

用同一份三通道 V6-XYZ 权重分别推理实测雷达、V4 和 V5。输入序列来自生成器 test 与 V6 test 的交集。两种生成器自主预测点数，使用同一组目标帧和 DDIM 步数。导出保留世界坐标、原始时间戳和对应 SMPL 标签。合成 CSV 的 V 列为格式占位，V6-XYZ 使用 XYZ。

快速评测用 `--frames-per-sequence 156`，取每条序列靠近中点的连续帧。服务器全量用 `--frames-per-sequence 0`，按原始行号导出所有可用且互不重叠的 V5 片段。缺少生成条件的行保留时间戳和空点云。V6 沿用 checkpoint 的窗口和质量过滤，只在三组都有结果且对应指标有限的帧上比较。若要复现本地结果，使用本地评测的 V4 125,000 步、V5 165,000 步和 V6-XYZ 第 27 轮权重，权重哈希记录在各阶段的元数据中。

```bash
cd /mnt/data/lzy/workspace/mesh_gen
PYTHON=/root/miniconda3/envs/PT/bin/python
SMPL_ROOT=/mnt/data/lzy/workspace/mm-smpl
OUT=runs/validation/v6_xyz_v4_v5_full
# 指定已同步到服务器的 V5 权重文件
: "${V5_CHECKPOINT:?Set V5_CHECKPOINT to the transferred checkpoint}"

"$PYTHON" -m tools.export_v6_xyz_pair \
  --cache data_cache/single_person_v4_visibility_training \
  --v4-checkpoint runs/single_person_v4_visibility/best_generated.pt \
  --v5-checkpoint "$V5_CHECKPOINT" --source-data-root "$SMPL_ROOT/dataset" \
  --source-split-manifest "$SMPL_ROOT/checkpoints/smpl/dataset_split.json" \
  --output-root "$OUT" --frames-per-sequence 0 \
  --sample-steps 50 --seed 20261116 --device cuda:0

"$PYTHON" -m tools.evaluate_v6_xyz_pair \
  --export-root "$OUT" --mm-smpl-root "$SMPL_ROOT" \
  --v6-checkpoint "$SMPL_ROOT/checkpoints/smplv6/v6_xyz_ptv2_official_g6_8_10_w51_b32/best.pt" \
  --device cuda --batch-size 6
```

两条命令都支持在参数和输入一致时加 `--resume`。`evaluation/{real,v4,v5}` 保留 V6 完整单组报告，`comparison/comparison.md` 汇总公共帧的 MPJPE、根对齐 MPJPE、MPVPE、根对齐 MPVPE、PA-MPJPE、骨盆位置和根旋转误差。逐帧骨盆位移见 `comparison/pelvis_steps.csv`，使用原始帧号，只有连续且三组共同有效的端点才参与。

### 旧测试集实测与 V5 的 V6-XYZ 双栏静帧

用旧 V5 缓存的 test 和旧 V6-XYZ 权重对应的 test 清单取交集（当前 7 条录制）。每条先导出中段 156 个连续帧，包含 V6 的 51 帧输入窗所需的历史；再从两侧都有预测的原始帧中等间距挑选最多 6 帧。两侧都从相同的冻结 V6-XYZ 权重分别推理，沿用权重的输入预处理。左侧显示原始实测雷达 XYZ，右侧显示 V5 生成 XYZ，橙色网格是各侧各自的 V6 SMPL 预测。每条序列的左右栏及各张快照共用世界坐标范围、相机与米制比例。点数标在各栏标题。

同步两个工具后，在服务器 Bash 执行：

```bash
(
set -e
cd /mnt/data/lzy/workspace/mesh_gen
export CUDA_VISIBLE_DEVICES=0
PT_PYTHON=/root/miniconda3/envs/PT/bin/python
SMPL_ROOT=/mnt/data/lzy/workspace/mm-smpl
PAIR_RUN=runs/validation/v5_old_test_v6_xyz
V5_WEIGHTS=runs/v5_temporal_tiers_f6_c30_b16/best_generated.pt
V6_XYZ_WEIGHTS="$SMPL_ROOT/checkpoints/smplv6/v6_xyz_ptv2_official_g6_8_10_w51_b32/best.pt"

"$PT_PYTHON" -m tools.export_v6_xyz_pair \
  --cache data_cache/single_person_v4_visibility_training \
  --v5-checkpoint "$V5_WEIGHTS" \
  --source-data-root "$SMPL_ROOT/dataset" \
  --source-split-manifest "$SMPL_ROOT/checkpoints/smpl/dataset_split.json" \
  --output-root "$PAIR_RUN/export" --frames-per-sequence 156 \
  --sample-steps 50 --seed 20261116 --device cuda:0

"$PT_PYTHON" -m tools.render_v6_xyz_v5_frames \
  --export-root "$PAIR_RUN/export" --mm-smpl-root "$SMPL_ROOT" \
  --checkpoint "$V6_XYZ_WEIGHTS" --output "$PAIR_RUN/frames" \
  --images-per-sequence 6 --batch-size 6 --device cuda
)
```

浏览 `runs/validation/v5_old_test_v6_xyz/frames/index.html`，其中 PNG 文件名使用原始帧号。`frames/manifest.json` 记录时间戳、点数、共同有效帧数、取景范围和权重哈希。导出中断后可用原参数加 `--resume`。重新渲染时可保留已有导出，给渲染命令一个新的 `--output`。

## 只用 SMPL 条件生成

用现有 `python -m radar_diffusion.prepare condition ...` 为连续 F 帧分别导出条件；每个文件保留自己的 W 帧窗。使用同一 SMPL 文件、FPS、资产、雷达参数、`--surface-velocity`、`--physics-training-cache`，参见 [V4 条件导出](PHYSICS_VISIBILITY_TRAINING.md)。

```bash
python -m radar_diffusion.sample_v5 \
  --checkpoint runs/v5_temporal_tiers_f6_c30/best_generated.pt \
  --conditions generated/condition100.npz generated/condition101.npz \
    generated/condition102.npz generated/condition103.npz \
    generated/condition104.npz generated/condition105.npz \
  --context-smpl /path/to/same_sequence/smpl/smpl.json \
  --output generated/v5_clip100.npz --steps 50 --samples 2 --device cuda:0
```

输入不读取 GT 雷达。30 帧模型用 `--context-smpl` 指向导出这六个局部条件时的同一 SMPL JSON，自动按导出文件 FPS 和目标帧号截取完整 30 帧，检查身份/时间连续性和局部窗口对齐；旧 `context_frames=0` 模型继续使用原来的六文件接口。输出世界坐标 `points[S,F,Nmax,3]`、mask、counts、档位概率和时间戳。padding 置零，按 mask 使用。`--tier-value 128` 为强制档位诊断，会明确标记。本版生成 XYZ，未新增 V 的时序生成分支。

## 消融与限制

- 相同设置、新输出根加 `--no-temporal-attention` 得到空间独立去噪对照；保留相同分档与条件。加 `--count-levels 128` 可固定预算。
- 本地 33 项测试通过，含 CPU/GPU 上 30 帧首尾条件到 6 帧输出的有效梯度、原 checkpoint 严格加载、上下文断点过滤，以及原/新分支训练、精确恢复、评测和 SMPL 推理。原版还通过两进程 CPU/Gloo 一步训练、保存、续训到第二步；没有正式效果或速度/显存结论。
- **长序列片段间重建引导未实现**，本版只报告片段内部时序，不保证独立片段的接缝连续，不逐行平均无序点集。
- 动作内正态性、经验覆盖选边界、冻结 V6 归因、真实训练和留出测试仍待执行。默认四档中点边界不是已被统计证明的最终选择。

实现入口为 `radar_diffusion/{model_v5,data_v5,count_tiers,train_v5,evaluate_v5,sample_v5}.py`，测试 `tests/test_v5_temporal.py`。通用 checkpoint 工厂支持 V5；旧单帧 sample/evaluate 遇到 V5 时提示使用新入口。
