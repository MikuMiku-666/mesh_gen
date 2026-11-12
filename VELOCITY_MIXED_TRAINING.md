# GT 与预生成点混合的速度分支训练

## 双卡入口（当前推荐）

生成和训练均支持 `torchrun --standalone --nproc-per-node=2`。原 `python` 单卡入口仍可用。
先同步代码，在tmux终端执行：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
conda activate PT
bash tools/run_velocity_mixed_dual.sh check
bash tools/run_velocity_mixed_dual.sh smoke
bash tools/run_velocity_mixed_dual.sh all
```

`check`运行合成CPU/Gloo两进程回归及原专项；`smoke`在两张真实卡上生成128个train/32个val条件、每条件2套，
并从头训练1轮，产物在独立的 `_smoke` 目录。检查真实CUDA/NCCL闭环后再运行`all`。
smoke训练使用每卡32；生成阶段按序列划分，短序列的所选条件不足32时会自然形成小批，
因此smoke不保证覆盖全量预生成batch32的峰值显存。
这些检查需用户在服务器执行，本地未代跑。

`all`先预生成全部218930个train条件＋512个val条件、每条件3套，再从头训练速度分支10轮。
使用显式卡号0、1，覆盖旧tmux环境里的`CUDA_VISIBLE_DEVICES=0`；如需改卡用`VELOCITY_GPUS=1,2 bash ...`。
脚本提供`prepare`和`train`分步入口，日志同时输出终端及`runs/velocity_mixed_dual_logs/`。
任一阶段失败都会停止后续阶段。

- 全量缓存：`data_cache/v4_cosine_velocity_pool_full_d3_ddp_b32_v2`
- 全量权重：`runs/v4_cosine_velocity_mixed_scratch_full_d3_k4_ddp_b32_v2/{best,last}.pt`
- 生成 `--batch-size 32` 是**每卡32条件**；分配整条序列以保持同序列batch边界和随机seed不变。
- 训练 `--batch-size 64` 是**全局64/每卡32**；不传此参数时默认每卡32（单卡32、双卡64）。
  新采样器精确划分全局批次，不重复真实样本、不丢最后小批次。
  某卡末批没有样本时只使用掩码哑样本保持DDP同步，该哑样本不进入损失或统计。
- 每个rank按实际有效帧数量缩放损失，使DDP平均梯度对应全局有效帧均值；即使某卡没有有效监督也参与同步。
- 混合验证按rank无重复分片，汇总计数与误差总和后再求均值。原真实点固定验证仅主卡执行并广播结果，保留原有口径。
- 只有rank0保存epoch日志、best/last；导出仍可读取`conditional_velocity_v1`，权重键不带DDP前缀。
- 两卡各自预加载参考数据与生成缓存，CPU内存约为单卡进程的两倍；XYZ主干各卡冻结，训练仅更新速度分支。
- 生成进度按完整序列保存，rank各写自己的完成记录/进度；全部完成后rank0校验分片并合并最终index。
  中断后同代码同参数`--resume`可用不同卡数续建，world size不影响生成identity；不能并发启动两套独立launcher写同一池。
- **旧版生成代码的identity不兼容新版，请使用上述新输出根。**旧数据/训练进程不自动迁移或停止。
  新版单/双卡可以使用同一个已经完成的新版pool。训练卡数记入identity，更换卡数需新训练根＋权重初始化。
- 修改同步代码仍会改变capacity队列指纹；队列运行时不要同步。所有服务器任务由用户启动。

底层训练命令示例（从头训练，不传`--init-checkpoint`）：

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  --module radar_diffusion.train_velocity_mixed \
  --cache data_cache/single_person_v4_visibility_training \
  --generated-cache data_cache/v4_cosine_velocity_pool_full_d3_ddp_b32_v2 \
  --xyz-checkpoint runs/v4_s48_ddp_b128_cosine/best_generated.pt \
  --output runs/v4_cosine_velocity_mixed_scratch_full_d3_k4_ddp_b32_v2 \
  --epochs 10 --batch-size 64 --learning-rate 1e-3 \
  --gt-weight .5 --knn-k 4 --knn-radius-m .20 --knn-sigma-m .10 \
  --preload-data --device cuda
```

下文保留单卡流程和监督定义；单卡也使用新版全局batch语义（与原单卡batch数值相同）。

本方案新增离线生成缓存与独立训练入口，原 `train_velocity` 及导出流程保持兼容。
本地只修改代码；测试、生成、训练由用户在服务器执行。同步前确认 capacity 整条队列已结束：
新增 `radar_diffusion/*.py` 同样会改变 runner 的代码指纹。不要停止或重启正在运行的任务来同步。

## 当前结构

`radar_diffusion/velocity.py` 的 `VelocityBranch`：

1. 查询最近的 SMPL surface anchor，使用表面速度与雷达视线计算径向速度先验。
   点到 anchor 超过 15cm 时该先验置零，并提供匹配有效标记；这与 GT 点 kNN 半径是不同概念。
2. 点查询特征：归一化 XYZ（3）＋先验 V（1）＋匹配标记（1）＋点到 anchor 距离米（1），共6维。
3. `Linear(6,width) -> SiLU`；查询冻结 XYZ 条件编码器的 geometry tokens（cross attention）。
4. query 加 attention 输出，再拼接全局条件，`Linear(2*width,width) -> SiLU -> Linear(width,3*K)`。
5. K个高斯的权重、均值残差、尺度；均值=几何先验+残差，尺度=`softplus(raw)+0.02`。
   以混合高斯 NLL 训练，可输出条件均值或随机速度样本。

当前 V4 S48 cosine：width=192，attention heads=6，K=3，分支约225225参数，XYZ主干冻结。
本次不改变这个结构；推理仍不需要 GT。V 为 away 正向的 m/s，默认配置与现有CSV一致。

## 混合监督

- GT XYZ 用其自身 V 直接监督，不格点化 GT、不改写真实回波。
- 缓存点先通过冻结XYZ模型的预测 count head + 扩散采样，再执行 occupancy bank 格点化。
  生成流程不使用 GT V 或 oracle 点数。每条件保存多个独立随机 draw。
- 每个生成点，查询**同一帧**GT XYZ的 k 个近邻，仅在半径内保留标签连接，按高斯距离权重归一化。
  损失是各邻居速度标签的加权 NLL；不是先平均 V，也不是速度向量/scene flow监督。
- 距离全部按米计算。默认 k=4、radius=20cm、sigma=10cm 是可调实验起点，并非校准过的最优值。
  k=1 是最近邻对照。真实重合回波保留，速度大小/正负不参与过滤。
- 每帧分别计算 GT 与有标签支持的生成点的平均 NLL，再以默认1:1权重合并。
  某帧只有GT可用时使用GT项；双方都不可用则跳过。无近邻的生成点仍保留在覆盖分母中。
- 输出生成监督覆盖率、邻居连接数、平均最近距离、生成伪目标 expected MAE/NLL，以及原真实点验证指标。
  生成伪目标误差不是精确逐点真值误差，必须配合独立 XYZV分布/V6下游对比。
- `best.pt` 按固定val条件及全部draw上的 `mixed_validation.mixed_frame_nll` 选择。
  此分数包含伪标签，不与旧速度模型的真实点NLL直接比较；需用同一缓存先评估旧模型作为基线。
  验证生成监督覆盖低于默认50%时拒绝保存该轮best，避免大量无标签点被掩盖。

## 缓存范围与随机性

默认抽取8192个train条件、512个val条件，每条件3套，分别从各split按序列分层抽取。
**训练只使用缓存所含条件的 GT＋生成点，不会额外遍历未缓存的GT帧。**这个有界实验标记 `partial=True`。
如需全部train条件，准备缓存时加 `--max-train-conditions 0`，并用新的缓存/训练目录。

train每轮每条件使用一套，条件特定的初始相位＋epoch使三套循环轮换；这不是每轮重新扩散生成。
val固定遍历全部三套。需要增加随机覆盖时新建包含更多draw的缓存。
`--preload-data` 会将参考train/val和生成缓存全部装入内存，沿用用户选择的单进程内存取数方案。

缓存记录XYZ权重、参考index、bank、参数、生成代码指纹和每个序列分片的哈希。
`--resume`只复用身份相同的完整分片。修改batch size会改变随机流，需要新目录。
不写入mm-smpl数据树，不覆盖已有V6合成评测文件。

## 服务器步骤

以下使用服务器已存在的V4 cosine、train-only bank以及V4真实点速度权重。
所有日志放在训练目录外。先同步本地全部新增文件，然后运行检查：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
/root/miniconda3/envs/PT/bin/python -m py_compile tools/prepare_velocity_generated.py radar_diffusion/velocity_generated.py radar_diffusion/train_velocity_mixed.py
/root/miniconda3/envs/PT/bin/python -m pytest -q tests/test_velocity_mixed.py tests/test_velocity.py tests/test_v6_synthetic_tools.py
mkdir -p runs/velocity_mixed_logs
```

在持久终端里预生成缓存（默认8192/512条件、各3套；约26112个生成帧，实际耗时由吞吐决定）：

```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/PT/bin/python tools/prepare_velocity_generated.py \
  --cache data_cache/single_person_v4_visibility_training \
  --xyz-checkpoint runs/v4_s48_ddp_b128_cosine/best_generated.pt \
  --occupancy-bank runs/single_person_v3_velocity/occupancy/train_motifs_v1.npz \
  --output data_cache/v4_cosine_velocity_pool_8192_d3 \
  --max-train-conditions 8192 --max-val-conditions 512 --draws 3 \
  --steps 50 --batch-size 8 --device cuda --resume \
  2>&1 | tee runs/velocity_mixed_logs/prepare.log
```

先用相同缓存和相同kNN配置评估当前V4速度模型，作为混合指标的基线：

```bash
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/PT/bin/python -m radar_diffusion.train_velocity_mixed \
  --cache data_cache/single_person_v4_visibility_training \
  --generated-cache data_cache/v4_cosine_velocity_pool_8192_d3 \
  --xyz-checkpoint runs/v4_s48_ddp_b128_cosine/best_generated.pt \
  --init-checkpoint runs/v4_s48_cosine_velocity_v2/best.pt \
  --evaluate-only --preload-data --device cuda \
  --output runs/velocity_mixed_logs/baseline_v4.json
```

从当前V4速度权重微调到新目录：

```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/PT/bin/python -m radar_diffusion.train_velocity_mixed \
  --cache data_cache/single_person_v4_visibility_training \
  --generated-cache data_cache/v4_cosine_velocity_pool_8192_d3 \
  --xyz-checkpoint runs/v4_s48_ddp_b128_cosine/best_generated.pt \
  --init-checkpoint runs/v4_s48_cosine_velocity_v2/best.pt \
  --output runs/v4_cosine_velocity_mixed_8192_d3_k4 \
  --epochs 10 --batch-size 16 --learning-rate 1e-4 \
  --gt-weight .5 --knn-k 4 --knn-radius-m .20 --knn-sigma-m .10 \
  --preload-data --device cuda --no-progress \
  2>&1 | tee runs/velocity_mixed_logs/train.log
```

首次运行用 `--init-checkpoint` 仅加载模型权重，不继承优化器或旧epoch。
中断续训时删除 `--init-checkpoint ...`，保留其余参数并使用相同输出目录（自动恢复last.pt），
或显式给 `--resume <新训练目录>/last.pt`。`--epochs`是混合训练的总轮数。
改变k、半径、sigma、混合权重、学习率、batch、缓存或训练代码指纹须新建输出根。
若要继续利用旧权重，在新目录使用 `--init-checkpoint`。

新checkpoint保持 `conditional_velocity_v1`，可直接用于现有导出工具的 `--velocity-checkpoint`。
比较V6时必须新建导出根（已有结果受identity保护），不得把旧速度生成的CSV当成新模型结果。
为隔离速度影响，固定XYZ权重、生成seed、batch、steps和bank，再比较原/混合速度模型。
