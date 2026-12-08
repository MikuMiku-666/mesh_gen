# 项目评测约定

用户明确确认：真实雷达点云是非均匀分布，局部聚团、疏密变化和孤立回波不应默认视为错误。

- 开展评测、模型分析或密度相关改动前，遵循 [评测标准](EVALUATION_STANDARD.md)。
- 以匹配条件下的GT分布为参照，比较聚集位置、尺度、点数比例和覆盖；不以点云均匀性作为默认质量标准。
- 不默认添加排斥损失、去团块或孤立点删除来美化结果；如需相关实验，应说明目的及其与真实分布的关系。
- 区分全局点数、局部点数占比、绝对位置、覆盖和采样随机性；F1候选冠军不等于全部指标最优。
- 优先本地修改，由用户通过Git同步；服务器数据、权重和训练进程只读。生成图片、图册、压缩包和日志遵循 `.gitignore`。

## 训练数据管线

- 2026-11-29 起，新的自有雷达 1 单人实验统一使用 `splits/single_person_smpl_holdout_20261129.json` 和服务器 `/mnt/data/lzy/dataset_compact`。新版为 211/21/35 条序列，和 MM-SMPL 的 `subject_holdout_20261129` 一致。使用 `bash tools/prepare_single_person_holdout_20261129.sh` 构建 `data_cache/single_person_smpl_holdout_20261129/training`。历史实验照各自的清单与数据指纹恢复。

- 自有数据（132 序列、全局 shuffle）的 V4/capacity 长跑必须加 `--preload-data`。runner 的小 LRU 默认（`--memory-sequences 8`；历史服务器 `--num-workers 0`，本地 runner 现为 4）只适合短 smoke：8 序列 LRU 会在几乎每个样本上重新 `np.load`、SHA256 校验和可见性对齐，实测约 46 ms/sample、step 约 1.8 s；preload 后约 0.07 ms/sample、step 约 0.1 s。
- Preload 约 2.32 GiB/rank（约 7 s，2 rank 约 4.6 GiB）。内存不足时改用 `--num-workers 4` 并提高 `--memory-sequences`，不要用 0/8 跑长任务。
- 数据管线参数属于 capacity runner 的 manifest identity；改参数必须新建输出根，不能用 `--resume` 直接改。保留 checkpoint 的切换步骤见 `tools/V4_CAPACITY_EXPERIMENTS.md`。
- 队列运行期间不要同步 `radar_diffusion/*.py` 或 `tools/run_v4_capacity_experiments.py`；runner 在每阶段前校验 code hash，代码变化会导致后续阶段被拒绝。
- 训练进程默认只读；停止/重启需用户明确确认。

## GPU 显存

- PPU 上 `ppu-smi` 接近整卡的占用读数**不等于真实需求**。2026-12-07 实测 `rd_angle` 测角训练长期停在 98,284/98,304 MiB（只剩 20 MiB），在 `--joint-detector-start-step` 打开检测器梯度后的第一个反向就 `CUDA error: out of memory`（死在 step 116,685）；同一 checkpoint 加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 后 `--resume`、同样开检测器梯度，整段只占 17,514 MiB，零 OOM。旧读数主要是缓存分配器长期跑下来的碎片化段，不是模型需求。
- 长训练一律带 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。判断显存压力要看能否从驱动申请到新块，不要只看占用读数，也不要因为"看起来满了"就砍 batch 或改双卡。
- 显存峰值跳变点在检测器/关节梯度开启的那一步（`--joint-detector-scope full` 要为检测器 ResUNet 的反向保留激活）。跨这个节点 loss 口径也会变（joint 阶段把 RD 检测损失并入 total loss），前后 loss 数值不可直接比较。
- OOM 复盘保留原 `stderr.log` 的栈，续跑写新日志文件。续跑脚本与原启动脚本只差环境变量和 `--resume`，其余逐字相同（2026-12-07 例：`runs/rd_angle_logits_parts_occupancy_joint_soft_20261207_gpu1_b8/launch_gpu1_resume_20261207.sh`）。

## 测试与验证

- 后续所有模型的正式训练都要预设中途和最终的大验证节点。每个节点使用全量验证集或固定的 50% 验证子集，保存对应 checkpoint 与逐项指标，并保留大验证表现更好的候选权重。比较节点时使用相同验证帧和指标口径。日常小验证用于监测训练走势，模型选择以大验证为依据。测试集留给最终评估。
- 需要运行测试或生成验证产物时，优先提供可在服务器上直接运行的命令，供用户同步代码后执行。只有用户明确要求在本地生成时，才在本地运行相应测试或生成验证产物。
