# RD Angle 的 unmatched 与 SMPL 部位分区审计

审计日期为 2026-12-04。本记录检查 `rd_part_occupancy_poisson_v1` 使用的人体部位标签，源指标为 `predicted.body_parts.per_part.unmatched`。用户确认数据中绝大部分点来自真实人体回波，评测继续以匹配条件下的真实 GT 分布为参照。

正式大验证中，GT 的 `unmatched` 占比达到 **58.26%**，生成点为 **49.60%**。当前骨段分区对真实回波的覆盖明显不足。SMPL 拟合误差、时间或坐标对齐偏差、骨段分区的形状与半径都可能参与形成这一结果，各因素的贡献仍待量化。

**正式验证证据**

| 项目 | 本次记录 |
|---|---|
| 训练损失协议 | `rd_part_occupancy_poisson_v1` |
| 部位指标协议 | `smpl_bone_parts_v3` |
| checkpoint 步数 | 38,895，epoch 1.0 |
| 验证范围 | 固定 50% 验证子集，2,274 clips、21 条序列 |
| 角度解码 | 随机采样，每个条件 2 次，温度 0.5 |
| 聚合方式 | 序列宏平均，每条序列等权 |

| unmatched 指标 | GT | 生成点 |
|---|---:|---:|
| 平均点数/帧 | 85.0002 | 82.1014 |
| 平均占比 | 58.2599% | 49.5993% |

该区域的点数绝对误差为 30.7558 点/帧，计数偏差为 -2.8989 点/帧。占比来自逐帧归一化、再按序列汇总的统计，因此“平均占比”和“平均点数除以平均总点数”可能不同。

同一训练的 128 clips 小验证中，第 30,000、40,000、50,000 步的 GT `unmatched` 占比均约为 58.24%。GT 分区覆盖问题在该固定小验证子集上也持续存在。

正式验证的服务器产物为

```text
/mnt/data/lzy/workspace/mesh_gen/runs/rd_angle_logits_parts_occupancy_poisson_holdout_20261203_server_cpu_b8/training/validation.jsonl
/mnt/data/lzy/workspace/mesh_gen/runs/rd_angle_logits_parts_occupancy_poisson_holdout_20261203_server_cpu_b8/training/validation_38895.json
/mnt/data/lzy/workspace/mesh_gen/runs/rd_angle_logits_parts_occupancy_poisson_holdout_20261203_server_cpu_b8/training/milestone_38895.pt
```

**当前 unmatched 的含义**

`part_membership` 使用 SMPL 骨段构造空间分区，包含 15 个人体部位和一个 `unmatched` 类别。躯干使用脊柱到颈部的骨段，头部使用颈部到头部的骨段，骨盆使用两条髋部连接的最小距离。

设点到部位骨段的距离为 $d_p$，最近骨段距离为 $d_{\min}$，当前实现计算

$$
m_p=\operatorname{softmax}_p\left[-\frac{d_p^2-d_{\min}^2}{2\sigma^2}\right],
\qquad
h=\operatorname{sigmoid}\left(\frac{r-d_{\min}}{\tau}\right).
$$

人体部位的归属质量为 $h m_p$，`unmatched` 的归属质量为 $1-h$，最终使用 `argmax` 得到硬标签。当前参数为 $r=0.15$ m、$\sigma=0.04$ m、$\tau=0.02$ m。

这个判据测量点到骨段的距离。人体网格的体表厚度、头部外形和衣着轮廓尚未直接进入分区边界。真实人体回波可能位于骨段 15 cm 范围之外。多个骨段竞争归属时，有效范围还会收紧。例如最大骨段归属质量 $m_{\max}=0.5$ 时，人体部位胜过 `unmatched` 所需的最近距离约为

$$
d_{\min}<r+\tau\log m_{\max}\approx0.1361\ \mathrm{m}.
$$

`unmatched` 因而表示当前几何分区未覆盖的区域。其数值无法直接作为背景点或非人体点的比例。规则见 [part_membership](radar_diffusion/rd_angle_parts.py#L76)。

**GT 小样本的半径敏感性**

从验证序列列表的第一条、中间一条和最后一条序列，分别沿 accepted centers 均匀抽取 30 帧，共 90 帧、14,710 个 GT 点。读取基础缓存 `attributes` 的有限 XYZ，并用对应帧 `joint_features[..., :3] + translations` 恢复世界坐标骨架。

半径比较在独立、单线程诊断进程的内存中执行，其他分区参数采用当前实现。小样本使用基础缓存 GT，正式验证使用 RD 对齐 GT，下面的比例适用于这 90 帧样本。

| 序列 | 帧数 | GT 点数 | 15 cm | 20 cm | 25 cm | 30 cm |
|---|---:|---:|---:|---:|---:|---:|
| `fall_lzh_people1_fast_move_backfall_001` | 30 | 3,392 | 57.84% | 37.29% | 22.91% | 11.20% |
| `normal_lzh_people1_fast_move_mixed-waving-bend-drink-walking_004` | 30 | 4,479 | 46.55% | 30.54% | 19.74% | 11.61% |
| `normal_lzh_people1_fast_move_waving_001` | 30 | 6,839 | 74.05% | 55.80% | 37.42% | 20.05% |
| 全部抽样点汇总 | 90 | 14,710 | **61.94%** | **43.84%** | **28.69%** | **15.44%** |

最后一行按全部抽样点汇总，点数较多的序列权重更高。它与正式验证的序列宏平均使用不同的样本和聚合口径。

| 最近骨段距离分位数 | 距离 |
|---|---:|
| P50 | 17.69 cm |
| P75 | 26.04 cm |
| P90 | 32.40 cm |
| P95 | 37.62 cm |

15 cm 配置下，小样本中未分配点最近骨段的前六项分别为头部 4,006 点、右前臂 816 点、左上臂 730 点、右上臂 540 点、躯干 526 点、左前臂 514 点。这些是几何最近区域，真实语义归属仍需结合点云与 SMPL 叠加检查。头颈区域值得优先核查。

半径变化显著影响覆盖率，支持重新设计区域边界。更大的半径也会增加相邻部位的竞争，尤其在手臂靠近躯干、双腿接近或肢体交叉时。最终配置需要同时考察归属覆盖率和跨部位误分。

**对当前损失与指标的影响**

- `occupancy_losses` 为 `unmatched` 保留独立 GT 计数和占比目标。该类别的目标点数可以大于零，真实点仍参与这两项监督。
- 有匹配角度标签的查询继续接受角度交叉熵监督，`unmatched` 也作为一个标签组参与按部位平均。
- `_coverage_terms` 的 `scored` 条件排除了 `unmatched` GT。正式大验证中约 58.26% 的 GT 点占比因此缺少这项部位覆盖监督。
- `BodyPartCoverage` 对 `unmatched` 的 Recall 输出为 `null`。人体部位 Recall 需要结合 GT 归属覆盖率解释。
- 真实手脚回波若被归为 `unmatched`，相应人体部位的目标计数会被低估，部分帧可能形成错误的空部位目标。
- 全身 F1 使用完整的 RD 对齐 GT。全身 F1 的改善与部位标签的准确性需要分别核验。

实现位置包括 [occupancy_losses](radar_diffusion/rd_angle_parts.py#L56)、[_coverage_terms](radar_diffusion/rd_angle_parts.py#L99)、[BodyPartCoverage](radar_diffusion/rd_angle_parts.py#L163) 和 [角度交叉熵](radar_diffusion/rd_angle_model.py#L450)。

部位损失接入前遗漏了 GT 分区覆盖率审计。当前数据已确认这一检查缺口，后续部位监督的有效性需要把标签覆盖率纳入判断依据。

**原因判断与修订方向**

现有证据确认了 GT 区域覆盖不足和对半径的高度敏感性。SMPL 拟合误差、时间对齐、坐标标定、骨段形状与实际体表的差异，都仍需针对性量化。缓存中的 `alignment_status` 为 `row_order_pending_confirmation`，该字段记录了仍需核验的对齐假设，定位应以时间轴与同帧叠加检查为依据。

修订方向是结合 SMPL 体表或软部位归属，对不确定标签降低语义监督权重，同时让完整真实 GT 参与空间覆盖约束。用户确认的大部分人体回波应继续作为生成目标保留。

区域定义修订会同时影响 GT 目标计数、完整角度概率积分和验证指标。当前 [_part_probabilities](radar_diffusion/rd_angle_model.py#L391) 使用骨架包围盒加半径筛选人体射线，并把其余角度概率计入 `unmatched`，因此它需要与归属函数同步修订。切换时应记录新的分区与损失协议、checkpoint 来源和输出目录。

后续对照继续使用固定验证帧，报告 GT 归属覆盖率、完整 GT 空间覆盖、各部位点数误差及空部位误生成。保留原协议和修订协议的读数，可以识别模型变化与区域定义变化各自带来的影响。

**复核来源**

- 整理文档时仓库基线为 `7587a7aafaaea7e2ce4f709da1afed816fc64c79`。
- 实际训练代码来自服务器运行目录下的独立 `code` 快照。
- 快照内 `radar_diffusion/rd_angle_parts.py` 的 SHA256 为 `c0c9992851a9a387d17482126b35bd3d61274680e04fe03e180c1b521c67c45c`。
- 分区覆盖与点数统计从上述验证 JSON 读取，半径敏感性数据来自本次 90 帧只读诊断。
- 数据保留与真实分布参照原则见 [EVALUATION_STANDARD.md](EVALUATION_STANDARD.md)。
