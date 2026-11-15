# V6 单雷达速度屏蔽诊断

复用 `runs/v6_synth_v4cosine_v2` 已导出的四套点云与原始 V6 权重，不重训、不重新生成。
需要用户同步 **mesh_gen 和 mm-smpl 两个仓库**的本地改动。未在本地运行测试，未启动服务器任务。

## 已有结果

服务器 `comparison_test/comparison.md`：7 条生成器 test 序列，8,663 个公共帧。

| 输入 | MPJPE mm | root MPJPE mm | PA-MPJPE mm |
|---|---:|---:|---:|
| 真实点云 | 110.1598 | 75.6292 | 61.9455 |
| pred seed 20261112 | 121.6324 | 85.8255 | 70.4420 |
| pred seed 20261113 | 121.1886 | 85.1130 | 69.8419 |
| pred seed 20261114 | 120.3956 | 85.2693 | 70.1947 |
| 生成 XYZV + 真实点数 | 121.2469 | 83.8714 | 68.4321 |

真实点数没有消除差距，不能将退化只归因于点数。前踢腿、挥手的退化较明显，仰卧起坐略有改善。
上述姿态指标不能直接分辨 XYZ 与 V；必须实际屏蔽 V 后再比较。

## 运行

同步后，在有空闲卡时由用户运行（默认单卡顺序执行）：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
bash tools/run_v6_velocity_ablation.sh check
CUDA_VISIBLE_DEVICES=0 bash tools/run_v6_velocity_ablation.sh evaluate
bash tools/run_v6_velocity_ablation.sh compare
```

`check` 执行静态编译和 mm-smpl 的屏蔽专项测试。
`evaluate` 运行 5 次：真实点云 V=0，以及四套合成点云 V=0。原 XYZV 结果复用。
真实点云复用原 FPS 缓存；合成点云继续使用空缓存和 in-memory FPS。
屏蔽放在 V6 模型输入处，复制输入张量，仅将第四通道置零，Beta 聚合和指标前向均生效。
因此不改变数据质量筛选、坐标、中心、掩码和采样点数，也不改写源 CSV 或已有缓存。

输出：`runs/v6_synth_v4cosine_v2/velocity_ablation/` 下的 `comparison_all.md`、
`comparison_val.md`、`comparison_test.md`、`comparison.json`。
JSON 包含各指标序列宏差距、逐序列数据与 coverage。val 经过生成器选模，优先解读 test。

## 解读

- `gap_v = 合成XYZV误差 − 真实XYZV误差`。
- `gap_v0 = 合成XYZ,V=0误差 − 真实XYZ,V=0误差`。
- `gap_reduction = gap_v − gap_v0`。正值表示屏蔽 V 后两者差距缩小。

必须同时看四个绝对误差：如果真实输入屏蔽后退化很多，也会导致差距缩小，不能直接宣称合成速度是主因。
若合成输入绝对误差改善、真实输入变化较小、且差距在多个 seed 和重点动作上持续缩小，才支持优先排查 V。
若 V=0 后仍有近似大小的差距，优先检查 XYZ 空间分布、人体部位覆盖和时序一致性；余量仍含点数等因素。
真实点数集只辅助排查，不能解释为严格误差上界，也不保证消除采样随机性。

这是同权重输入屏蔽诊断，零速度可能造成分布偏移，不能把 gap reduction 当作可加的速度误差占比。
若需严格 XYZ-only 结论，需要匹配训练协议的 XYZ-only V6 重训对照。
汇总会检查权重配置、精度、逐帧覆盖和 FPS 点数一致性，所有结果使用统一公共帧与逐指标共同有效行。
原始真实基线为双卡，本轮默认单卡；报告保留原配置，此差异可能带来浮点变化。
