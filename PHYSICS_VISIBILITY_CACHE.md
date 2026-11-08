# 人体完整网格的雷达角度栅格可见性缓存（2026-11-08）

这是 [HUMAN_SINGLE_BOUNCE_PHYSICS_DESIGN_20261107.md](HUMAN_SINGLE_BOUNCE_PHYSICS_DESIGN_20261107.md) 的**阶段 1**：独立几何可见性缓存。它只把完整 posed SMPL 网格投影到已确认的离散雷达搜索角网格，输出每个固定表面区域的可见面积、立体角、入射角和距离统计。

交接入口和未完成事项见 [HANDOVER_20261108.md](HANDOVER_20261108.md)。

缓存构建工具不修改 V1/V2/V3 缓存和权重，也不读取实测点云作为物理条件。后续按用户要求已实现独立的 V4 条件编码器、组合训练缓存和训练入口，见 [PHYSICS_VISIBILITY_TRAINING.md](PHYSICS_VISIBILITY_TRAINING.md)。正式训练和 A/B/C 生成质量消融尚未启动，不能宣称生成结果已经更接近真实点云。

## 与 references 实际生成流程的对应

- 角度支撑遵循 [references/SAMPLING_STRUCTURE_FINDINGS.md](references/SAMPLING_STRUCTURE_FINDINGS.md)：两个搜索角均为 `-80:1:80` 度，DBF 在离散角度上取最大值，不做谱峰插值。
- 坐标遵循已核对 CSV 约定：`r` 为斜距，`b/e` 为两个搜索角；输出格点的重建关系与 `SamplingGrid` 一致。缓存中的 `regions.npz` 和索引记录该约定。
- 实际采集链路是 RD 单元 FFT → 带历史背景的 CFAR → 16 通道 DBF → `get_3d_points` → 坐标变换 → 范围/连通簇处理。本缓存**只做几何可见性**，不模拟这些检测步骤。

以下量没有被建模，索引中也显式记录：RCS/材料、天线方向图、16 通道 DBF、CFAR 与背景记忆、Doppler、多径、测量噪声、检测阈值、空间裁剪和小连通簇筛选。因此这里输出的是**可见性条件**，不是检出概率，也不是模拟点云。

## 原点与边界

- 当前 `training-audit` 的 2.404 m 是由现有 GT 格点结构反推的**输出格原点**，不是独立测得的硬件安装参数；本缓存默认用它作为几何射线原点，并在 `radar_origin_note` 中记录这是格点一致假设。
- 旧模型缓存中的 `radar_position_m`（2.1 m）是旧 checkpoint 的条件；索引同时保存 `base_radar_position_m` 和物理缓存的 `radar_position_m`，不要静默互换。
- 设备 FOV/波束配置未知时，不伪造真实视场；当前只实现已确认的前向 `-Z`、±80°、1° 搜索网格，其他方向会被拒绝。

## 方法

1. **完整网格。** 使用 `SMPLGeometry.world_mesh` 重建每帧完整 posed SMPL 网格；不使用 48 个表面锚点代替网格做遮挡判断。
2. **固定区域。** 48 个表面锚点仍来自原缓存固定的面索引。所有网格面按“中性模板面心到最近锚点”划分成 48 个固定区域，区域身份跨帧不变；每个锚点面属于自己的区域。区域划分和中性面积保存在 `regions.npz`。
3. **离散角度深度/ID 缓冲。** 在 ±80° 的连续角度支撑上默认以 0.125° 的中点子射线积分，保留最近的前向面。子射线用于面积积分，不是设备实际离散波束。直边在 `(b,e)` 中会弯曲，因此用边上方向余弦的解析极值计算包围盒；跨越雷达平面的三角面保守检查全部子射线，避免漏掉其前向部分。
4. **聚合。** 每个中靶子射线按其立体角 `dΩ`、距离 `r` 和入射余弦 `cosθ` 换算可见面积 `dA = r² dΩ / cosθ`，再按区域汇总；同时用完整网格的精确射线判断锚点面心是否被更近表面遮挡。
5. **无 GT。** 工具读取 SMPL 标签、时间戳、帧号、窗口中心和标签有效位，并读取 V1 的 `features` / `translations` 核对动作条件来源；从不读取 `attributes` 中的实测 XYZV。用旧基础缓存的雷达原点重算条件进行核对，用物理缓存自己的原点计算可见性。物理量对所有划分都可生成，不含留出集目标信息。

## 特征

每个区域的 13 维特征（顺序固定，写入索引）：

| 字段 | 定义 |
|---|---|
| `visible_area_fraction` | 可见面积 / 区域总面积，裁剪到 [0, 1] |
| `visible_area_m2` | 可见面积，米² |
| `total_area_m2` | 区域总面积，米² |
| `front_area_fraction` | 朝雷达面积 / 总面积 |
| `backface_area_fraction` | 背面面积 / 总面积 |
| `occluded_area_fraction` | `max(front_area_fraction - visible_area_fraction, 0)`；含遮挡、角度支撑外和积分误差，不能解释为纯遮挡比例 |
| `visible_solid_angle_sr` | 可见部分对应立体角之和 |
| `visible_incidence_cos_mean` | 可见面积加权平均入射余弦 |
| `visible_incidence_cos_min` | 可见像素中的最小入射余弦（掠射） |
| `visible_range_mean_m` | 可见面积加权平均斜距 |
| `visible_range_min_m` | 可见部分最小斜距 |
| `anchor_center_visible` | 锚点面心是否朝雷达且未被完整网格遮挡（0/1） |
| `anchor_front_facing` | 锚点面心是否朝雷达（0/1） |

全局 8 维：`visible_area_fraction`、`visible_area_m2`、`total_area_m2`、`visible_solid_angle_sr`、`visible_incidence_cos_mean`、`visible_range_mean_m`、`anchor_visible_fraction`、`front_area_fraction`。

面积在物理像素尺度上积分，轮廓边缘存在离散误差；合成平面测试随着超采样加密收敛。当前默认 `supersample=8`，允许到 16；更大值主要增加内存/时间，不自动增加物理信息。

## 缓存格式

```text
<output>/
  index.json                 # 版本、签名、网格/资产、区域、特征名、划分和序列摘要
  regions.npz                # face_region、锚点面索引、区域面数、中性面积
  visibility/<sequence>.npz  # region_features、global_features、visibility_valid、
                             # frame_indices、timestamps、centers、label_valid、签名
```

`visibility_valid` 表示该帧网格和总面积有效；它不代表一定有可见面积，逐帧是否可见由 `global_features` 的可见面积/立体角判断。

`index.json` 的 `version` 为 `human_visibility_v2`，`preparation_signature` 绑定网格、SMPL 资产、角度格、超采样、遮挡容差和固定面集。`--geometry-cache` 可选，用于交叉核对同源 V2/V3 缓存的面集、资产和 base hash；不匹配会拒绝运行。

审查修正升级为 v2：解析边界和跨雷达平面三角面的处理改变了数值结果；旧 `human_visibility_v1` 缓存应保留，v2 使用新输出目录重建。特征名称和维度不变。本文以默认 48 区域说明；传入 `--surface-points K` 时所有区域轴长度为 K。

当前只积分角度支撑内的前向几何，不按 `range_min_m/range_max_m` 裁剪可见面；范围参数记录在格点配置中，不代表这里模拟了距离门或检测范围。

### 数据结构（读取方硬约束）

`regions.npz`：

| 数组 | dtype / shape | 含义 |
|---|---|---|
| `face_region` | int32 `[F]` | 每个网格面所属区域 0..47 |
| `region_face_indices` | int64 `[48]` | 锚点面索引，决定区域顺序 |
| `region_face_counts` | int64 `[48]` | 每区域面数，均 ≥1 |
| `region_neutral_face_area_m2` | float64 `[48]` | 中性模板面积 |
| `signature` / `asset_sha256` | 字符串 | 与索引一致 |

`visibility/<sequence>.npz`：

| 数组 | dtype / shape | 含义 |
|---|---|---|
| `region_features` | float32 `[T,48,13]` | 每帧每区域特征 |
| `global_features` | float32 `[T,8]` | 每帧全局特征 |
| `visibility_valid` | bool `[T]` | 网格/总面积有效 |
| `frame_indices` | int64 `[T]` | 与 SMPL/雷达行对齐的帧号 |
| `timestamps` | float64 `[T]` | 时间戳 |
| `centers` | int64 `[C]` | V1 窗口中心索引 |
| `label_valid` | bool `[T]` | V1 标签有效位 |
| `signature` / `smpl_sha256` | 字符串 | 复用校验 |

区域特征顺序以 `physics_visibility.REGION_FEATURE_NAMES` 和索引的 `regions.region_feature_names` 为准；全局特征以 `GLOBAL_FEATURE_NAMES` 为准。不要按位置猜测或静默改变顺序。改变版本、特征顺序、区域划分、角度格、超采样、容差、资产或固定面集时，必须新建缓存目录/版本，并重新训练使用方模型。

### 复现与版本边界

- 模块没有随机数；相同输入、相同签名产生相同数组。
- 构建及复用前都重算 SMPL 条件，核对其与 V1 的帧号、标签有效位、特征和位移；同帧数但不同动作来源会被拒绝。缓存复用还校验 `signature`、逐序列 `smpl_sha256`、四个对齐数组及 dtype，并重新检查特征有限性、有效帧和窗口中心。基础索引变化会使签名变化。基础缓存必须完整；无效非中心雷达行的 NaN 时间戳按原样保留，不移动行。
- `selection` 区分 partial/完整选择；两者不能混写同一目录。
- 完整网格重建、区域划分和物理积分都在 CPU/numpy 上完成，不依赖 GPU/PPU；后续模型训练才涉及 PPU。
- 原交接记录 v1 合成 1.6 万面网格在 8× 超采样下约 1 秒/帧（历史参考）；v2 尚未计时，完整数据规模以服务器实测为准。

## 服务器命令

先跑合成几何回归（不读数据、不训练）：

```bash
python -m pytest -q tests/test_physics_visibility.py tests/test_prepare_physics_cache.py
```

先做单序列烟雾缓存，使用新目录，不用于训练：

```bash
python -u tools/prepare_physics_cache.py \
  --base-cache data_cache/single_person_v1 \
  --root dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --geometry-cache data_cache/single_person_v2_surface_velocity \
  --grid-profile training-audit \
  --surface-points 48 --supersample 4 \
  --limit-per-split 1 \
  --output data_cache/single_person_v3_visibility_v2_smoke
```

确认摘要和单帧特征后，再跑完整缓存（新目录）：

```bash
python -u tools/prepare_physics_cache.py \
  --base-cache data_cache/single_person_v1 \
  --root dataset_compact \
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl \
  --geometry-cache data_cache/single_person_v2_surface_velocity \
  --grid-profile training-audit \
  --surface-points 48 --supersample 8 \
  --output data_cache/single_person_v3_visibility_v2
```

查看输出：

```bash
python - <<'PY'
import json
from pathlib import Path
import numpy as np
root=Path('data_cache/single_person_v3_visibility_v2')
index=json.loads((root/'index.json').read_text(encoding='utf-8'))
assert index['version'] == 'human_visibility_v2'
print(index['version'], index['radar_position_m'], index['base_radar_position_m'])
print(json.dumps(index['summary'], ensure_ascii=False, indent=2))
name=index['splits']['train'][0]
with np.load(root/index['sequences'][name]['file']) as z:
    T=index['sequences'][name]['frames']; K=index['regions']['surface_points']
    for key, dtype, shape in (
        ('region_features', 'float32', (T,K,13)),
        ('global_features', 'float32', (T,8)),
        ('visibility_valid', 'bool', (T,)),
        ('frame_indices', 'int64', (T,)),
        ('timestamps', 'float64', (T,)),
        ('label_valid', 'bool', (T,)),
        ('centers', 'int64', (index['sequences'][name]['samples'],)),
    ):
        assert z[key].dtype == np.dtype(dtype) and z[key].shape == shape, key
    assert str(z['signature']) == index['preparation_signature']
    assert np.isfinite(z['region_features']).all() and np.isfinite(z['global_features']).all()
    assert z['visibility_valid'][z['centers']].all()
    assert (z['global_features'][z['visibility_valid'],1] > 0).any()
    print(name, z['region_features'].shape, z['global_features'].shape,
          int(z['visibility_valid'].sum()))
    print(z['global_features'][z['visibility_valid']].mean(0))
with np.load(root/'regions.npz') as r:
    assert (r['region_face_counts'] >= 1).all()
    assert r['face_region'].shape == (index['mesh']['face_count'],)
    assert np.array_equal(np.bincount(r['face_region'], minlength=K), r['region_face_counts'])
    assert np.array_equal(r['face_region'][r['region_face_indices']], np.arange(K))
    print(r['region_face_counts'], r['region_neutral_face_area_m2'].sum())
PY
```

如果工具报告“No visible front faces”，先检查网格法向/绕序、雷达原点和射线方向，不要通过放宽阈值掩盖。局部缓存与完整缓存的划分选择不同，必须使用不同输出目录。

## 已验证与未验证

最新直接服务器执行结果见 [SERVER_ACCEPTANCE_20261108.md](SERVER_ACCEPTANCE_20261108.md)：完整回归 186 passed，190 序列 / 314,350 帧全量缓存已通过逐序列验收；V4 组合训练入口及 PPU 真实 batch 16 前后向也已通过。正式训练尚未启动。下方本地与用户早期回报保留作历史记录，不替代最新服务器验收。

2026-11-08 用户回报服务器运行 `tests/test_physics_visibility.py`、`tests/test_prepare_physics_cache.py`、`tests/test_velocity_gallery.py`、`tests/test_occupancy_batch.py`，结果为 **18 passed in 2.11s**。该结果覆盖合成/工具回归；真实数据 smoke / 全量缓存及模型/PPU 验证仍待完成。

2026-11-08 复审本地已复跑当前 v2 合成/工具测试：**15 passed**。覆盖原平面/遮挡/确定性测试、解析边极值/跨雷达平面与穷举射线逐像素对照，以及 partial 基础缓存拒绝、复用逐帧对齐/中心有效性、NaN 非中心行等工具回归。合成测试不替代真实数据/PPU 验证；完整缓存、训练和生成视频仍未在本地运行。

未在本地运行完整数据缓存、训练或生成视频；未修改服务器数据、权重和进程。完整缓存的实际规模、单帧耗时和可见面积分布需在服务器上核对，输出日志与缓存遵循 `.gitignore`。

## 下一阶段

1. V4 已接入 48 区域物理条件，并保留原 22D 几何路径；完成服务器准备验收后，由用户运行训练命令。
2. 完成 V3 基线与 V4 可见性条件的对照。散射代理/软先验属于后续 C 组，尚未实现；使用真实留出集、多 seed，报告 F1/Chamfer、GT 参照密度、速度、时序和 unmatched。
3. 物理条件只做软条件/软先验，实测 GT 仍是最终监督；不能用“更符合仿真”替代“更接近真实点云”。
