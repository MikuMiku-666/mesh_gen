# 实测 XYZV 回投 RD 格点验证

验证日期为 2026-11-23。以下结论适用于已对照的雷达 1 数据。

**原始实测 XYZV 可以回投到对应帧的距离–Doppler（RD）格，恢复最终检出的占据标签。** 使用输出格原点 `(0, 0, 2.404) m`、距离步长 `0.059765625 m`、速度步长 `0.060530733471074377 m/s` 和零速列 `64`，五条序列的 **1,223,801 个有效点**全部落在对应 RD 矩阵内。回投位置得到的实测 RD 幅值也整体高于错帧、速度镜像和相邻距离格对照。

## 数据和帧对齐

服务器上使用同批导出的 RD、对齐元数据和原始点云 CSV：

```text
/mnt/data/sjy/Radar_HAR/raw_data&frame_label/
  new_data/<sequence>/
    alignment.txt
    rdmap_aligned.npy
    rdmap2_aligned.npy
    syn.json
  dataset_compact/<sequence>/pointcloud/
    pcdata_aligned.csv
    pcdata2_aligned.csv
```

`alignment.txt` 定义矩阵为 `float32 [frame, range, Doppler]`，每帧大小 `128 × 128`。矩阵保存未取对数、未归一化的幅值 `sqrt(sum(abs(FFT2)^2, axis=TX/RX))`，不含 CFAR 检出掩码。`rdmap_aligned.npy[k]` 对应雷达 1 CSV 的第 `k+1` 行，RD 行列和 `k` 都从 0 开始。对照中，每条序列的 NPY、CSV 和 `syn.json` 帧数一致，所有 `syn.json[k].frame_id` 均为 `k`，CSV 时间戳字符串与 `syn.json[k].pointcloud_timestamp` 全部一致。

## 回投公式

使用预算重采样前的雷达 1 原始 XYZV。XYZ 为米，V 为 CSV 的实测径向速度，符号直接沿用 `alignment.txt` 的约定。

```text
r = sqrt(x² + y² + (z - 2.404)²)
r_bin = round(r / 0.059765625)
v_bin = round(v / 0.060530733471074377) + 64
amplitude = rdmap_aligned[frame, r_bin, v_bin]
```

先计算距离和速度除以步长后的取整残差，再独立检查格号是否落在 `[0, 127]`。越界记录单列统计，避免把它们夹到矩阵边缘。走路序列前 5 帧各有一条已核实的全零 `(0, 0, 0, 0)` 占位记录，这 5 条未标为检出。`2.404 m` 是这批 CSV 的有效输出格原点，与旧几何条件里记录的 `2.1 m` 用途不同。换雷达或数据版本时，分别读取对齐说明和坐标转换约定。雷达 2 的轴步长不同，本次实证结果仅覆盖雷达 1。 [格点实现](radar_diffusion/sampling_grid.py) · [输出格原点约定](PHYSICS_VISIBILITY_CACHE.md#原点与边界)

## 验证结果

| 序列 | 帧数 | 有效 XYZV 点 | 全零占位 |
|---|---:|---:|---:|
| `normal_jcq_people1_fast_move_drink_001` | 1,836 | 193,866 | 0 |
| `normal_lzy_people1_fast_move_waving_001` | 1,550 | 276,558 | 0 |
| `normal_lzh_people1_fast_move_jumpjack_001` | 1,351 | 407,920 | 0 |
| `normal_jcq_people1_fast_move_walking_001` | 1,256 | 136,939 | 5 |
| `fall_lzy_people1_fast_move_backfall_001` | 1,585 | 208,518 | 0 |
| **合计** | **7,578** | **1,223,801** | **5** |

有效点的距离取整残差最大为 `1.41 × 10⁻⁵` 个格，Doppler 最大为 `9.64 × 10⁻⁶` 个格。所有有效点均在 RD 矩阵内，且本批帧内没有重复的 `(r_bin, v_bin)`。其他数据仍可用累加计数保留同一格的多个输出点。

同一个有效点分别读取正确格和故意错位的对照格。胜率按 `A_correct > A_control` 计算，幅值差为逐点的 `20 log10(A_correct / A_control)`，表中报告其中位数。速度镜像排除镜像后列号相同的点，时间错位排除超出序列边界的点。

| 对照位置 | 配对数 | 正确格幅值更高 | 幅值差中位数 |
|---|---:|---:|---:|
| 同帧，速度正负号翻转 | 1,213,233 | 74.0% | +5.86 dB |
| 同一格，改读下一帧 | 1,223,285 | 71.3% | +4.46 dB |
| 同一格，向后错 16 帧 | 1,211,573 | 83.7% | +10.20 dB |
| 同帧同速度，距离向外移一格 | 1,223,801 | 68.3% | +3.26 dB |
| 同帧同距离，Doppler 列向右移一格 | 1,223,801 | 58.6% | +0.64 dB |

格点残差验证了 XYZV 的离散量化口径。实测幅值对照进一步支持了帧索引、距离轴和 Doppler 符号。表里的胜率是幅值对照，dB 是幅值比，两者都不能解释为 CFAR 命中率或 SNR。

## 训练标签的含义

对每个有效帧，将原始 XYZV 回投的次数累计到 `count[r_bin, v_bin]`，再用 `count > 0` 得到二值占据。标签描述的是经过 **CFAR、测角和后处理后最终留下的输出点**。某格为零只表示最终点云在该格无输出。若要单独监督原始 CFAR 判决，需要保存 CFAR 通过的候选格列表或掩码。

对于 SMPL 条件生成，可以从 SMPL 运动与雷达标定计算候选 RD 格，用原始 XYZV 回投得到的占据或计数作为训练标签。已经验证的映射允许批量构造这些标签，训练和自主生成都可以省去实测 RD 幅度图。RD 标签约束距离和有符号速度，三维落点的方位、俯仰与局部点数仍需单独监督和评测。 [项目评测标准](EVALUATION_STANDARD.md)
