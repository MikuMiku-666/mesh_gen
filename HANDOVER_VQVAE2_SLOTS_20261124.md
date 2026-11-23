# 2026-11-24 交接说明：VQ-VAE 2 槽位诊断、whole9 布局与粗点监督

本文是 2026-11-23 夜间至 11-24 工作的交接入口。设计细节见 [RADAR_VQVAE2_DESIGN_20261117.md](RADAR_VQVAE2_DESIGN_20261117.md) §8.1/§8.2；诊断报告见 [VQVAE2_COARSE_DIAGNOSTICS_20261123.md](VQVAE2_COARSE_DIAGNOSTICS_20261123.md)；评测口径见 [EVALUATION_STANDARD.md](EVALUATION_STANDARD.md)。

**状态**：除 commit `363417e`（whole9_v2）外，本文涉及的改动均未提交；服务器仍停在 `6eb2f3a`，未启动新训练，训练进程未改动。本文不替代 `git status` / `git diff`。

## 1. 交接范围

### 已完成

1. **whole9_v2 区域布局**（已提交 `363417e`）：8 个整骨区域 + 1 个颈→头区域，共 9 个区域 Query + 23 个自由 Query；布局写入配置和检查点 identity，旧区域检查点自动还原 `split12_v1`。
2. **粗点集合监督 `coarse_chamfer`**（未提交）：直接约束 folding 之前的粗点位置，新 run 默认权重 0.1；旧检查点权重按 0 恢复。
3. **槽位诊断工具与报告**（未提交）：`tools/analyze_vqvae2_coarse.py`、`tools/render_vqvae2_coarse_report.py`、报告与图；服务器只读复跑数字一致。
4. **GT 对照基线工具**（未提交）：`tools/analyze_vqvae2_coarse_baseline.py`，给槽位诊断补“随机重采样 / 完美跟踪”两个参照。
5. **法向厚度测量工具**（未提交）：`tools/measure_normal_thickness.py`；结论是暂不采用“一法向一点”的厚度先验。

### 未完成

- 任何使用 `coarse_chamfer` 或 `whole9_v2` 的新训练；采样阶段（stage B）行为；槽位身份约束本身。
- 粗点监督对位置/时序是否有改善，尚无训练证据。

## 2. 结论摘要（可直接引用）

- 多数粗点位置合理：粗点到最近 GT 平均 6.23 cm，86.6% ≤10 cm。
- 但细点展开确实承担位置补偿：细点组质心平均偏离粗点 8.92 cm；slot 19/28 在约一半帧里距 GT >20 cm，各预算档都远，其细点仍能贴到 7–9 cm。
- 槽位存在跨部位跳动，但属于少数：同槽位帧间位移 17.45 cm，介于随机重采样（53.8 cm）与完美跟踪（6.9 cm）之间；可信部位切换率 20.7%（随机 64.2%，跟踪 3.9%）；左右手直接切换只有 4 次/5,645 对。
- 集合监督（`coarse_chamfer`）能约束位置，但对槽位排列不敏感，不解决跨帧身份；需要新训练后用同一诊断对照。
- 法向厚度：GT 云本身在 SMPL 表面外约 7 cm（85% 在外侧），重建并不比 GT 更厚；现在加“同一法向只出一个点”的硬先验会与 GT 冲突。

## 3. 区域布局 whole9_v2（已提交）

- 组成：左右上臂、前臂、大腿、小腿各一个整骨区域，加颈关节 12→头关节 15 的头部区域；骨段不再分半，不给手/脚单独区域；区域半径 15 cm，区域损失权重 0.25。旧布局 `split12_v1`（12 骨分半、24 区域＋8 自由）保留用于旧检查点。实现见 `radar_diffusion/vqvae2.py` 的 `LIMB_BONES`、`LIMB_REGION_LAYOUTS`、`from_checkpoint`。
- 设计动机：区域 Query 比例接近 GT 点数占比。240 clip / 1440 帧实测（seed 20261123）：whole9 覆盖 40.8% 的 GT 预算点（去掉头 31.4%，头区单独 14.6%），区域槽位容量只有 28.1%。
- **每区域上限 `budget // 32` 是真正瓶颈**：68.2% 的区域内 GT 点超过上限（各档 72.0/70.0/68.2/67.4%），99% 帧溢出；把上限放宽到 `budget // 9` 仍有 27–39% 超限。
- 头区最堵也最不“纯”：15.35 点/帧、占全云 12.0%，各档均值 2.1/4.4/8.8/20.9，上限 1/2/4/8；半径从 10 cm 到 15 cm 覆盖从 5.0% 涨到 14.6%，说明 15 cm 的“头区”大部分是颈周肩/上胸回波。
- 新 run 默认 batch 8；与 b2 baseline（batch 2）不是单变量对照。区域版必须用新输出目录，不能 resume 偷换布局。

## 4. 粗点集合监督 coarse_chamfer（未提交）

- 位置：`radar_diffusion/vqvae2.py` 的 `forward` 末段；解码器通过 `return_coarse_details` 返回粗中心与“参与输出”的掩码（`radar_diffusion/folding_decoder.py`）。CLI 为 `--coarse-weight`。
- 定义：`coarse_weight *` 双向平均平方 Chamfer（与重建 Chamfer 同一个 `batched_squared_chamfer`），对象是“参与有效输出的粗中心”和“当前预算化 GT 全部有效点”，在 scaled、Th 相对坐标下计算，对非空帧取均值。不做 FPS、下采样或去重，不设均匀性目标。
- 掩码：纯自由版为 `slot < budget`（budget ≥32 时恒全部参与）；区域版为 `count > 0` 的区域中心，加上实际进入输出的自由中心（`free_used`，与 `_fold_regions` 的 round-robin 前缀一致）。空帧与 padding 不参与。
- 默认与恢复：`RadarVQVAEConfig.coarse_weight = 0.1`（新 run）；`from_checkpoint` 对缺字段的旧检查点设 0，恢复/评测保持原目标。权重属于 manifest identity，改权重必须新输出目录。
- 日志：`train.jsonl` / `validation.jsonl` 单列 `coarse_chamfer`；`reconstruction` 与两项 best 选择规则不变。
- 测试：本地 `tests/test_folding_decoder.py`、`tests/test_vqvae2.py`、`tests/test_vqvae2_coarse_diagnostics.py` 共 **16 passed**；覆盖梯度、空帧/padding、权重关闭、旧检查点身份、排列不变性。注意诊断测试用 `from tools...` 导入，服务器 pytest 会撞上已知的 `tools` 包遮蔽（本地无此问题）。

## 5. 槽位诊断（b2 baseline，step 543k）

### 协议

固定序列平衡 val cohort，seed=20261116，128 个 6 帧片段、15 条验证序列、768 非空帧、640 对连续帧；预算 32/64/128/256 帧数为 72/168/414/114。坐标统一为米制、相对各帧 Th；比较保留预算化 GT 全部有效行。服务器单线程 CPU 约 30 s，脚本经 stdin 运行，不落文件、不占 GPU。

### 位置与细点补偿

| 指标 | 结果 |
|---|---:|
| 粗点→最近 GT 平均距离 | 6.23 cm |
| GT→最近粗点平均距离（原始 GT 参照 10.01 cm） | 9.89 cm |
| 粗点距 GT ≤10 / ≤20 cm | 86.58% / 95.08% |
| 粗点 15 cm 内无 GT | 7.67% |
| 最终细点→最近 GT / GT→细点 | 4.90 / 5.41 cm |
| 细点相对所属粗点平均偏移 | 11.31 cm |
| 细点组质心相对粗点平均偏移 | 8.92 cm |

逐槽位：slot 19 距 GT 21.2 cm、质心偏移 27.1 cm；slot 28 约 19.8 cm / 23.6 cm。补充核查：两者分别有 52.3%/46.4% 的帧距 GT >20 cm，且 32/64/128/256 各档都远（不是只在 256 档承担离群尾部覆盖）；其细点组仍距 GT 7.3/8.3 cm——是真实的锚点偏移，folding 在替它们补偿。

### 帧间槽位与切换

| 指标 | 模型 |
|---|---:|
| 同槽位帧间位移 | 17.45 cm |
| Hungarian 重匹配后平均位移 / 平均收益 | 15.73 cm / 1.72 cm |
| 重匹配改变槽位 / 其中收益 >5 cm | 60.45% / 18.18% |
| 两帧都可信槽位对 | 5,645（占 27.6%） |
| 部位标签改变 | 1,166（pooled 20.66%，逐对均值 21.10%） |
| 左右手臂跨侧 / 左右手直接切换 | 28（0.50%）/ 4 |

具体实例：饮水序列 `normal_lzh_people1_fast_move_drink_001` 的 slot 16，frame 99→100→101 在左手→右手→左手之间跳，两次各约 71 cm（图 `hand_switch.png`）。slot 16 的其他指标正常（仅 1% 帧距 GT >20 cm），属于语义跳变而非位置失败。

### 对照基线（本次新增）

同 cohort、同指标，在 GT 预算云上构造两种参照：每帧独立重采样 32 点（无时序对应）与完美跟踪（首帧取锚点、后续吸附最近 GT 点）。

| 指标 | 模型 | 随机重采样 | 完美跟踪 |
|---|---:|---:|---:|
| 同索引帧间位移 | 17.45 cm | 53.8 cm | 6.9 cm |
| Hungarian 后位移 | 15.73 | 23.0 | 6.9 |
| >5 cm 重排收益占比 | 18.18% | 70.1% | 0 |
| 可信部位切换（pooled） | 20.66% | 64.2% | 3.9% |
| 每对可信槽位数 | 8.82 | 5.33 | 10.53 |

即槽位时序一致性明显好于随机，但离可跟踪集合还差约 2.5 倍位移、5 倍切换率。60.45% 的“重排”只有 1.72 cm 平均收益，不能当作交换率。

### 口径与局限

- 部位标签是最近 SMPL 骨段的几何代理（25 cm 内、最近与次近部位差 ≥2 cm），不是真实散射体身份；GT 没有身份标签。
- 只覆盖片段内连续帧、两帧都可信的 27.6% 槽位对；左右手 4 次只是下界性质的观察。
- GT-latent 重建诊断，不是自主生成；未测采样阶段。
- 随机/跟踪基线是构造参照（锚点吸附可能偏稳），不是 GT 身份真值。

## 6. 法向厚度测量（附带结论）

- 方法：`tools/measure_normal_thickness.py`。用与缓存 sha 一致的 SMPL 模板逐帧重建完整网格（13776 面），把 GT 预算云和重建点换算回世界坐标，测到最近面片平面的有符号法向距离和“法向堆叠对”（切向 <2 cm、法向高差 >3 cm）。网格链路已校验：重建的 48 个表面 token 与缓存 `surface_features + Th` 最大差 0.0 mm。
- b2 `last.pt`（step 583k，128 clip / 768 帧）：GT |d| 中位 70.4 mm、p90 200.3 mm，有符号中位 +67.8 mm、85% 在皮肤外侧；重建 59.2 / 189.1 mm、+55.5 mm、82%。去偏后帧内散布 92.5 vs 94.3 mm；法向堆叠对 106（约 1.1%）vs 123（约 1.3%，按各档点对数汇总）。
- 结论：GT 本身沿 SMPL 法向就很散（63% >5 cm），重建没有额外堆点；硬“一法向一点”先验会指向比 GT 薄 7 cm 的表面，暂不采用。若将来用于 stage B 采样，先用同一工具测采样输出的散布。

## 7. 待决策

1. **whole9_v2 是否启动、是否开粗点监督**：若按默认启动，`whole9_v2` 与 `coarse_weight=0.1` 两个变量同时变化。要与 limb24 b8（coarse 0）或 b2 做单变量比较，必须显式 `--coarse-weight 0`；要单独验证粗点监督，建议 32 自由点＋0.1 的新 run。
2. **是否先停 `limb24_free8_b8`**：PPU0 余量很小、cuda:1 被他人占用，启动新 run 需要先停它，需用户明确确认。
3. **槽位身份**：`coarse_chamfer` 不解决；可选结构性方案是区域 Query（whole9 本身就是部位身份锚），或另做轻量时序项。不建议冻结/盲目平滑，会抹掉真实回波变化。
4. **粗点监督的覆盖项风险**：GT→最近粗点方向会奖励覆盖稀疏/离群回波，可能把个别中心留在尾部；新 run 后检查 slot 19/28 是否回位，同时 Chamfer 与尾部指标不能退化。

## 8. 文件与命令

### 改动清单（截至本文）

- 已提交：`363417e`（whole9_v2、布局版本化、`from_checkpoint`）。
- 未提交（修改）：`radar_diffusion/vqvae2.py`、`radar_diffusion/folding_decoder.py`、`radar_diffusion/train_vqvae2.py`、`tests/test_vqvae2.py`、`tests/test_folding_decoder.py`、`RADAR_VQVAE2_DESIGN_20261117.md`。
- 未提交（新增）：`VQVAE2_COARSE_DIAGNOSTICS_20261123.md`、`tools/analyze_vqvae2_coarse.py`、`tools/render_vqvae2_coarse_report.py`、`tools/analyze_vqvae2_coarse_baseline.py`、`tools/measure_normal_thickness.py`、`tests/test_vqvae2_coarse_diagnostics.py`、本文。

### 只读复现（服务器，不落文件、不占 GPU）

```bash
# 槽位诊断（大 JSON 到 stdout，可再接解析器）
ssh pku1 'cd /mnt/data/lzy/workspace/mesh_gen && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B - --cache data_cache/single_person_smpl_holdout_20261116/training \
--checkpoint runs/vqvae2_f6_c30_smpl_holdout_gpu0_b2_20261122_182745/best_reconstruction.pt \
--max-clips 128 --seed 20261116' < tools/analyze_vqvae2_coarse.py

# GT 对照基线（随机重采样 vs 完美跟踪）
ssh pku1 'cd /mnt/data/lzy/workspace/mesh_gen && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B - --cache data_cache/single_person_smpl_holdout_20261116/training \
--checkpoint runs/vqvae2_f6_c30_smpl_holdout_gpu0_b2_20261122_182745/best_reconstruction.pt \
--max-clips 128 --seed 20261116 --queries 32' < tools/analyze_vqvae2_coarse_baseline.py

# 法向厚度
ssh pku1 'cd /mnt/data/lzy/workspace/mesh_gen && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B - --cache data_cache/single_person_smpl_holdout_20261116/training \
--checkpoint runs/vqvae2_f6_c30_smpl_holdout_gpu0_b2_20261122_182745/last.pt \
--smpl-model assets/smpl/SMPL_NEUTRAL.pkl --clips 128 --batch-size 8 --device cpu' < tools/measure_normal_thickness.py
```

### 新训练（仅示意，需用户确认后执行）

```bash
# 区域版默认 batch 8；权重和布局都进 identity，必须用新输出目录
python -m radar_diffusion.train_vqvae2 \
  --cache data_cache/single_person_smpl_holdout_20261116/training \
  --output runs/vqvae2_f6_c30_smpl_holdout_whole9_coarse01_<日期> \
  --device cuda:0 --epochs <待定> \
  --limb-region-queries --limb-region-layout whole9_v2 \
  --coarse-weight 0.1 --preload-data
# 单变量布局对照：--coarse-weight 0；单独验证粗点监督：32 自由点 + 0.1
```

### 测试

```bash
python -m pytest -q tests/test_folding_decoder.py tests/test_vqvae2.py tests/test_vqvae2_coarse_diagnostics.py
```

## 9. 术语与坑

- **coarse query / slot / 粗点**：32 个 coarse query 的预测中心；纯自由版第 i 个输出点属于 `i % 32` 号槽位。
- **区域容量**：每区域上限 `budget // 32`（1/2/4/8），与区域数量无关；whole9 的 9 个区域最多 9/32 预算。
- **预算化 GT**：`canonical_indices` 子采样后的 GT 云（含约 11% 重复点），所有损失与诊断都用它。
- 坐标：scaled（`xyz_scale=0.3297`）、相对各帧 Th；关节特征 xyz 也除以同一 scale。
- **coarse_weight 进 manifest identity**：改权重必须新目录；旧检查点按 0 恢复。
- **服务器未同步新代码**；训练进程只读，停止/重启需用户确认；cuda:1 被他人占用，不要使用；`tools` 包遮蔽只影响服务器 pytest 的 `from tools...` 导入。