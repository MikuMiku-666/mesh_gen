# RD logits 第二阶段软目标

软目标默认关闭，`--unmatched-soft-weight 0` 保留原有监督路径。
开启时使用 `rd_unmatched_joint_angles_v1` 协议。

## 目标与注意力

- occupancy 候选池仍为预测 RD 格、GT 格和 top-k 格的并集。
- 开启软目标后，在完整候选池上重新匹配：先锁定全部精确 GT 格，再尝试尚未使用的邻格。
  由于 occupancy 池已包含所有 GT 格，GT 点会由各自的精确格占用，其余查询不再重复领取这些硬标签。
- 补入 GT 格获得其真实坐标对应的硬角度标签，原预测格之间的注意力上下文保持不变。
  监督掩码与注意力 key 掩码分别计算，新增硬标签不会把补入的 GT 格变成信息来源。
- 对仍未匹配的有效查询，用 RD 距离和多普勒距离的高斯核加权真实点。
  仅使用合法、朝向雷达下半空间的 GT 方向；核总质量不足时跳过该查询。
- 每个查询的核权重归一化后，计算成对的联合负对数似然：

  `sum_i w_i * [-log P(az_i) - log P(el_i | az_i)]`。

  第二个角度始终以该 GT 自己的第一个角度为条件，保留多峰之间的配对关系。
  相同的 query/azimuth 会合并，条件头分块计算，避免构造 query × GT × elevation-bin 激活张量。

该项仍是方向上的弱监督，会参考已被其他格配对的 GT；它没有定义剩余点数预算，
也没有新增连续 XYZ 回归。检测、部位计数和空间覆盖约束仍需保留。

## 参数与续训

- `--unmatched-soft-weight`：有限、非负，默认 `0`。
- `--unmatched-soft-sigma RANGE_CELLS DOPPLER_CELLS`：两个有限正数，默认 `1.5 1.5`。
- `--unmatched-soft-min-mass`：有限、非负，默认 `0.05`。
- 开启软目标仅支持 `--mode logits`。

开启时，协议版本、权重、核宽度、最小质量和硬标签策略均保存在
`config.json` 与 checkpoint 的 `identity.unmatched_soft` 中。
普通 `--resume` 必须保持这些设置一致；`--resume-with-new-part-loss`
也不会绕过软目标身份检查。

关闭软目标时不新增该身份字段，兼容旧版未开启软目标的 checkpoint。
旧版已开启软目标的 checkpoint 没有记录这些参数，无法可靠还原其训练身份。
若需要从旧权重切换到本协议，应使用新输出目录和 `--init-angle <checkpoint>`，
明确重新设置软目标参数。此方式加载角度模型和 checkpoint 中的检测器权重，
重新初始化优化器、采样器进度和训练日程，不是保留原状态的断点续训。

## 回归命令

按项目约定，同步后在服务器上运行；无需修改数据或启动训练：

```bash
cd /mnt/data/lzy/workspace/mesh_gen
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python3 -m pytest -q -p no:cacheprovider \
  tests/test_rd_angle.py tests/test_rd_angle_occupancy.py
```

新增用例检查成对联合损失及梯度、共享方位角的混合目标、交叉组合非法时的数值稳定性、
padding 屏蔽、精确 GT 补入后的一对一硬标签与注意力隔离、参数合法性及续训拒绝规则。
训练效果仍需从同一初始化权重、固定验证帧和相同训练曝光进行消融比较。
