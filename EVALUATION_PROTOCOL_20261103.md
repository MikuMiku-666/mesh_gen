# 生成评测协议（2026-11-03）

本文定义训练内生成验证、独立验证集评测和 checkpoint 选择的统一口径。`quality` 与 `evaluate` 应使用同一条件生成流程和指标实现；报告保存协议指纹，只有指纹相同的报告才能直接比较。

## 固定验证 cohort 与生成

- 从 validation split 按 sequence 样本比例分层，使用固定 `cohort-seed` 无放回精确抽取128个条件。旧版 `train32` 实际只有31个条件，不能作为本协议的可比结果。
- 每个条件生成2次，默认使用50个扩散步。独立评测推荐 `--split val --max-examples 128 --samples-per-condition 2 --seed 20261103 --cohort-seed 20261103 --sample-steps 50 --batch-size 8`。
- 每个条件、每次生成的 RNG seed 由 base seed、`sequence:frame` 和 `sample_id` 单独哈希生成。结果不受 batch 分组或此前条件生成点数影响。不同模型若预测点数 N 不同，不承诺逐点初始噪声对齐。
- 训练内生成验证建议每5000 steps进行一次，参数为 `--generation-eval-samples 128 --generation-eval-repeats 2 --generation-eval-seed 20261103 --generation-eval-cohort-seed 20261103 --generation-eval-steps 50`。验证损失使用 `--validation-batch-size 8 --validation-seed 20261103`，独立于训练 batch、学习率和训练 seed。
- 保存条件 ID 与真实点摘要、seed、样本数、扩散步数、指标汇总定义及协议指纹。独立 `evaluate` 报告的 `generation_validation` 应包含 `protocol_fingerprint`、`selection_score`、`sequence_macro` 和 `condition_samples`。

固定 cohort 是为了让候选模型在相同条件上评估，不代表另一个 seed 下的条件完全相同。改动 cohort、生成 seed、点云预处理、指标定义或采样设置都会改变协议指纹；不同指纹的分数不应直接排序。

## 主指标和汇总顺序

主选择指标为 **sequence macro empty-aware F1@10cm**：

1. 对每个条件先对两次生成的分数取平均。
2. 在每个 sequence 内，对其条件等权平均。
3. 对 sequence 等权平均，得到最终主分数。

空集合按 empty-aware 规则评分：预测与真实点云都为空时，选择分数记为1；仅一方为空时记为0。几何 F1 的双空值仍记为 `null` 并单独报告覆盖率，避免把约定分数误解为有几何匹配。不得把数量分数和几何分数随意加权成一个综合指标。

并列报告数量 NLL、数量 MAE、数量 Wasserstein-1、Chamfer、质心误差、F1@5cm、F1@20cm 和 IoU。可同时报告逐条件、逐 sequence 数值及覆盖情况；这些辅助指标不替代主指标。

## Checkpoint 选择和旧结果解释

- `best_generated.pt`：按上述主指标选择的生成评测最优 checkpoint。
- `best.pt`：为旧流程兼容保留的名称，表示 loss 代理最优；`best_loss.pt` 与其权重相同并显式标注 loss 语义。
- `last.pt`：最新训练恢复点。最终训练 step 也要参加与中途评测相同的 checkpoint 选择。

旧版 `best.pt` 与 `last.pt` 的排序不能说明生成质量排序，因为 `best.pt` 原本按 validation loss 选择，并非按生成主指标。旧 `best_generated` 若来自31条件、每条件1次，其条件组、聚合方式、随机数流及 batch 行为都与新协议不同；与128条件、每条件2次的新结果直接比较会混淆 cohort 差异、随机波动和选择指标变化。旧版全局 RNG 还会受 batch 分组及先前条件预测点数影响。不能据此断言新 `best_generated` 必然胜过 `last`，也不能期待任意更换条件或 seed 后最优排序不变。

恢复训练时如果评测参数或协议指纹变化，对应 best 分数重置；新口径首次评测并替换冠军时，旧 best 权重归档为 `previous_protocol_before_step_*`。保留模型权重、优化器和训练进度。已经运行中的进程不会自动载入新代码或切换协议，需停止后以 resume 方式启动新进程。恢复时保持原任务的缓存、输出目录及轮内 batch-size，仅增加新的评测参数即可。原报告没有新协议指纹时，需要统一重新评测候选权重，不能把旧分数套入新主指标。

## 比较候选与确认评测

`tools/compare_evaluations.py` 接受多个评测 JSON，仅在协议指纹相同的报告之间进行配对 sequence 差值比较，并列辅助指标；其输出是描述性比较，不构成显著性检验。用法：

```bash
python tools/compare_evaluations.py \
  --reports analysis/model_a.json analysis/model_b.json \
  --output analysis/comparison.json
```

反复在同一小验证组上挑最优会产生 winner's curse（选择偏差）：被选中的分数往往包含有利的随机波动。最终确认时应对所有候选 checkpoint 使用同一较大验证组重新评估，例如512个条件、每条件4次，固定 `--cohort-seed 20261104 --seed 20261105`；不能只重评 `last`。该确认 cohort 目前可能与用于选择的 cohort 少量重叠，因此不得称为独立或不相交确认集。当前工具尚未实现剔除重复条件；需要严格独立确认时，应准备不重叠的条件集后再评估。

不使用 test split 挑 checkpoint 或实验设置。模型与实验方案确定后，才可将 test 用作最终一次报告。
