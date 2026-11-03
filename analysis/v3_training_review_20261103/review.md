# V3 十轮训练结果初步评审（2026-11-03）

结论：训练完整、数值正常。相比同样22D表面速度条件的V2，V3有小幅精细空间与密度分布收益，但点数MAE和质心误差没有改善；现有证据不足以称为明显、稳定的全面升级。

## 完整性与比较协议

- 10轮全部完成，每轮218930样本、13684个batch，共136840次更新；末批2个样本保留，最后采样器epoch=10、batch_in_epoch=0。训练数值没有NaN/Inf。
- V3从头训练，batch16，6块192维，50步采样，EMA=.999，22D表面速度条件，局部占据/正点数/密度监督均启用。
- 比较固定验证128条件、每条件2次，采样与cohort seed均20261103；训练生成协议fingerprint相同，31序列，未使用test。
- 比较基线为single_person_v2_surface_velocity_b16，同样10轮、batch16、22D条件。该V2在40000步之前曾使用另一生成协议；这里只用后段匹配协议，不把旧协议冠军混入排名。
- 主指标采用序列宏平均：先平均同条件seed，再平均每序列条件，最后平均序列。下面全部主指标采用此口径。它与此前按条件平均报告的数值不可直接混比。

| 模型/检查点 | 步数 | F1@10cm % ↑ | F1@5cm % ↑ | Chamfer cm ↓ | 质心L2 cm ↓ | 点数MAE ↓ | 体素IoU % ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 velocity best | 125000 | 55.00 | 22.43 | 12.11 | 16.77 | 48.91 | 11.66 |
| V3 best | 120000 | 55.60 | 24.67 | 12.01 | 17.26 | 53.15 | 11.70 |
| V3 last | 136840 | 55.40 | 25.36 | 12.02 | 17.40 | 52.07 | 11.70 |

## 最佳模型与趋势

V3 best_generated.pt确认为120000步，序列宏F1@10cm=55.60%；last.pt为136840步，55.40%，差距小。末期两个连续三次评估窗口平均提升仅0.026个百分点，属于描述性平台。不是严格收敛或显著性检验。

本地读取best_generated.pt做了同128条件/2次/50步的自主复评，主分数与服务器记录一致。验证单次训练种子、两位人员代号的范围有限；128条件用于训练选模，不能当作独立测试集结论。扩大验证时仍须同时复评全部候选。

V3最佳相比V2速度版最佳：F1@10cm提高0.60个百分点，F1@5cm提高2.25个百分点，Chamfer仅下降约0.10cm，点数MAE反而增加约4.24点。条件平均kNN距离W1从5.10cm降至4.87cm，改善约4.5%。收益偏向细节/密度分布，数量问题仍存在，不能把整体收益归因到某一个新增模块。

## 局部头与数量泛化

全量验证中，占据Brier从5000步0.1821降至最终0.1550，正区域点数MAE从6.336降至5.909，说明局部头在学习。它们使用真实点云构造监督区域，属于teacher-forced目标诊断，并非自主生成的局部覆盖质量。

全量验证总点数CE从5000步5.258升至最终5.440，训练轮均值则持续降至4.805，数量分支仍有泛化/校准问题。V3总loss新增多项辅助项，不能直接与V2总loss数字比较。

局部辅助强度来自各区域的边际估计，既不硬分配生成点，也未强制其总和等于全局点数预测。因此局部监督存在、损失下降，并不自动保证自主总N更准确。

## 生成图与下一步

已固定前跌、弯腰、坐姿、行走四个动作的验证序列中点，使用自主N和同seed生成对比，图中不裁异常点、不居中或ICP对齐，也不按结果选最好seed。两模型大体分布接近。原始GT本身具有显著局部聚集和疏密变化，聚集本身不应被视为生成错误。后续需要比较聚集的位置、尺度、点数比例及覆盖是否与GT一致，不能以点云均匀性作为质量标准。四帧可视化不能替代总体指标。

当前优先保留best_generated.pt（120000）和last.pt作为候选，不建议在同一设置下直接再追加十轮。下一步更需要确认跨条件的数量校准、局部点分配，以及新增模块是否对稀疏/密集、静止/运动部位有一致帮助。若要正式选最终模型，再对保留候选采用相同的更大验证协议统一复评；不按test调模型。

![训练对比](training_comparison.png)

![生成对比](generation_comparison.png)

## V3 自主局部统计（同128条件、256次生成）

```json
{
  "caveat": "geometric region proxies, not scatterer identity; pooled descriptive statistics, no independent-anchor significance claim",
  "local_radius_m": 0.15,
  "means": {
    "count_mae_all_regions": 2.5883290313649923,
    "occupancy_f1": 0.5658375853723476,
    "unmatched_count_absolute_error": 19.796875
  },
  "motion_strata": {
    "effective_abs_vr_ge_0.1": {
      "generated_detection_rate": 0.35382955771305286,
      "generated_occupied": 1968,
      "generated_points": 13330.0,
      "generated_positive_count_mean": 6.7733739837398375,
      "reference_detection_rate": 0.3505933117583603,
      "reference_occupied": 1950,
      "reference_points": 12314.0,
      "reference_positive_count_mean": 6.314871794871795,
      "regions": 5562
    },
    "near_zero_abs_vr_lt_0.05": {
      "generated_detection_rate": 0.26237864077669903,
      "generated_occupied": 1081,
      "generated_points": 5978.0,
      "generated_positive_count_mean": 5.530064754856614,
      "reference_detection_rate": 0.22815533980582525,
      "reference_occupied": 940,
      "reference_points": 5220.0,
      "reference_positive_count_mean": 5.553191489361702,
      "regions": 4120
    }
  },
  "samples": 256,
  "scope": "autonomous generation with sampled N; unique surface regions plus unmatched; repeated GT per draw"
}
```

这里没有相同分区下的V2自主区域基线，因此不能据这些局部数值单独宣称V3胜出。运动分组是观测相关性诊断，不是实际传感器门限或因果证据。

## 对局部聚集的说明修正

经用户提醒，重新读取此前四帧对应的原始 pcdata_aligned.csv，按时间戳后X/Y/Z/V四段配对解析。原始XYZ与缓存用于对比的GT最大误差约1.2e-7m，确认图中的GT正确。弯腰、坐姿、行走三帧中，分别约67%、66%、74%的点在10cm内至少还有5个邻点，GT本身有显著聚集。这是这几帧的描述性统计，不是评价生成器的阈值，也不能单据此确定散射来源。此前将局部聚团直接列为问题的表述过于笼统，现已修正。原始核对记录和图位于 ../raw_cloud_distribution_check_20261103/。
