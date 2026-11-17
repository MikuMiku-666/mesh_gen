# mesh_gen

SMPL 运动条件下的雷达点云生成。已实现单人、单雷达、单帧的可变点数 XYZ 条件扩散：V1 基线、加入关节／表面几何条件的 V2，以及增加运动先验和局部密度监督的 V3。V3 需要 22D 表面速度缓存，并且训练时要显式指定 `--architecture v3`；`auto` 对几何缓存仍选择 V2。

训练默认完整遍历训练集 1 个 epoch，`--epochs N` 指定总轮数；每轮随机打乱、无放回抽样，保留最后不足一批的样本。验证／测试保持独立。

评测以真实雷达点云的非均匀分布为目标：聚团本身不判错，比较位置、尺度、点数占比及覆盖是否符合GT。详见[雷达分布评测标准](EVALUATION_STANDARD.md)。

新增 V5：30 帧 SMPL 条件、连续 6 帧联合扩散，ISAB 摘要跨帧交流，自主选择 32/64/128/256 点预算；训练、分配评测和多帧推理见 [V5 时序版本使用说明](TEMPORAL_V5_QUICKSTART.md)。目前通过本地简单测试，尚未正式训练验证效果。

- [密度条件 V3：22D 缓存、运动先验、局部密度训练与评测](DENSITY_V3_QUICKSTART.md)
- [实测 V 监督：冻结 V3、训练速度分支与 XYZV 采样](VELOCITY_GENERATION_QUICKSTART.md)
- [手臂速度修正：近处学习预测、部位运动场与远处外推（待实现）](ARM_VELOCITY_CORRECTION_DESIGN_20261111.md)
- [无需训练的几何速度：无限距离最近邻、分组评测与旧视频上色](GEOMETRIC_VELOCITY_QUICKSTART.md)
- [XYZV 自主生成验证：多次采样、速度联合分布与 V6 对照协议](XYZV_VALIDATION_EXPERIMENTS.md)
- [学习速度三栏视频：实测 GT、GT 点预测、生成点预测](LEARNED_VELOCITY_VIDEO.md)
- [雷达采样格模拟：原始生成与离散投影三栏对照](SAMPLING_GRID_SIMULATION.md)
- [格点占据重采样：训练邻格模板、固定 N 与投影对照](GRID_OCCUPANCY_RESAMPLING.md)
- [完整网格雷达可见性缓存：角度栅格、遮挡与区域聚合](PHYSICS_VISIBILITY_CACHE.md)
- [V4 可见性条件训练：独立编码器、组合缓存与启动命令](PHYSICS_VISIBILITY_TRAINING.md)
- [服务器准备验收：全量缓存、V4 PPU 验证与最终训练入口](SERVER_ACCEPTANCE_20261108.md)
- [V4 输入/容量验证计划（2026-11-12）：条件消融、小样本过拟合与 capacity sweep](V4_INPUT_CAPACITY_VALIDATION_20261112.md)
- [2026-11-08 交接说明：物理可见性缓存与占据重采样修复](HANDOVER_20261108.md)
- [无需训练的几何速度：无限距离最近邻、分组评测与旧视频上色](GEOMETRIC_VELOCITY_QUICKSTART.md)
- [几何条件 V2：新版缓存、训练、评测、可视化](GEOMETRY_V2_QUICKSTART.md)

- [点数波动与固定 GT 点数的两个诊断实验](COUNT_DIAGNOSTICS.md)
- [表面速度 V2：独立缓存、训练与评测](SURFACE_VELOCITY_V2_QUICKSTART.md)
- [生成评测协议：抽样、主指标、checkpoint 与比较](EVALUATION_PROTOCOL_20261103.md)
- [连续序列三维视频：GT / 生成 A / 生成 B，均叠加 SMPL](SEQUENCE_VIDEO_QUICKSTART.md)
- [V3 视频观察与时间连续性诊断记录：已确认行为、用户反馈与待验证方案](TEMPORAL_CONTINUITY_FINDINGS_20261103.md)
- [中心抖动与时序生成设计记录（2026-11-16）：Video Diffusion 迁移、128 点上下采样、统计选档与 Flow 消融](TEMPORAL_POINT_CLOUD_DESIGN_20261116.md)
- [多帧联合生成实现方案与耗时分析交接（2026-11-16）：时序 ISAB 最小侵入、摘要 token 跨帧交流、FLOPs/显存估算](TEMPORAL_ISAB_IMPLEMENTATION_HANDOVER_20261116.md)

- [实现使用说明：数据划分、训练、验证、生成](SINGLE_FRAME_QUICKSTART.md)
- [固定单人划分报告](splits/single_person_v1_report.md)

- [原始条件扩散讨论](SMPL_CONDITIONAL_RADAR_DIFFUSION_PLAN_20261102.md)
- [可行性评审与建议实施顺序](DIFFUSION_FEASIBILITY_REVIEW_20261102.md)
- [可变点数生成的推荐方案与论文依据](SMPL_RADAR_VARIABLE_COUNT_DESIGN_20261102.md)
- [速度条件生成设计：物理依据、审计与实施顺序](VELOCITY_CONDITIONED_GENERATION_DESIGN_20261103.md)
- [人体一次散射物理先验融合方案：可解释性边界与后续实验（待实施）](HUMAN_SINGLE_BOUNCE_PHYSICS_DESIGN_20261107.md)
- [2026-11-02 数据审计结果](analysis/diffusion_audit_20261102/audit.json)

## 只读数据审计

脚本仅依赖 Python 标准库。读取全部顶层合并 SMPL 标签，按 `--sample` 指定序列扫描两路雷达 CSV；不扫描嵌套 `1radar/dataset`，不修改源数据。输出目录必须在数据根目录以外。

```powershell
python tools/audit_diffusion_data.py --root Z:/workspace/mesh_gen/dataset_compact --output analysis/diffusion_audit_20261102 --sample fall_fzz_people1_fast_move_backfall_001
```

可重复传入 `--sample`。本次已保存的报告使用六段序列，重新使用上面命令会覆盖报告，仅保留该命令所选的 CSV 抽查结果。报告中的四通道统计以等长通道块解释；物理单位、同步和几何对齐仍需核验。Linux 使用时替换数据根路径即可。

所有代码和文档优先在本地修改，通过 Git 推送至 GitHub，再在服务器拉取；不自动启动训练。

## 快速上传

双击 `push.bat`，自动暂存未忽略的全部改动（含新增、修改和删除），有变化时以 `Update mesh_gen` 为提交说明创建提交，再把当前分支推送到已配置的 `origin`。当前仓库为 `git@github.com:MikuMiku-666/mesh_gen.git`。

遵循 `.gitignore`，排除数据集、缓存、模型权重，以及生成的图片、视频、PDF 和压缩包。`analysis/` 中的图册、逐次 JSON/CSV 日志等运行产物也不上传；保留分析脚本、Markdown 说明、顶层小型验证记录及 README 引用的基线审计 JSON。已跟踪的产物移出 Git 索引后，本地文件仍保留。

不直接复制至 Z 盘，不强制推送。即使没有新改动，也会推送已有的本地提交。推送失败时保留本地提交，修复 Git 身份、SSH 认证或分支冲突后可重新运行。

```bat
push.bat /dry-run /no-pause
push.bat /no-pause
```

第一条只预览本地状态，不暂存、不提交、不联网推送；第二条执行提交与推送，结束后直接退出。需要本机 Git 已配置提交身份和 GitHub SSH 认证。

推送完成后，在服务器执行：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
git pull --ff-only
```

如果服务器有本地代码修改或分支分叉，先处理对应 Git 提示，再拉取。未跟踪且被忽略的数据集目录不参与 Git 同步。
