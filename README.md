# mesh_gen

SMPL 运动条件下的雷达点云生成。已实现单人、单雷达、单帧的可变点数 XYZ 条件扩散基线。

- [实现使用说明：数据划分、训练、验证、生成](SINGLE_FRAME_QUICKSTART.md)
- [固定单人划分报告](splits/single_person_v1_report.md)

- [原始条件扩散讨论](SMPL_CONDITIONAL_RADAR_DIFFUSION_PLAN_20261102.md)
- [可行性评审与建议实施顺序](DIFFUSION_FEASIBILITY_REVIEW_20261102.md)
- [可变点数生成的推荐方案与论文依据](SMPL_RADAR_VARIABLE_COUNT_DESIGN_20261102.md)
- [2026-11-02 数据审计结果](analysis/diffusion_audit_20261102/audit.json)

## 只读数据审计

脚本仅依赖 Python 标准库。读取全部顶层合并 SMPL 标签，按 `--sample` 指定序列扫描两路雷达 CSV；不扫描嵌套 `1radar/dataset`，不修改源数据。输出目录必须在数据根目录以外。

```powershell
python tools/audit_diffusion_data.py --root Z:/workspace/mesh_gen/dataset_compact --output analysis/diffusion_audit_20261102 --sample fall_fzz_people1_fast_move_backfall_001
```

可重复传入 `--sample`。本次已保存的报告使用六段序列，重新使用上面命令会覆盖报告，仅保留该命令所选的 CSV 抽查结果。报告中的四通道统计以等长通道块解释；物理单位、同步和几何对齐仍需核验。Linux 使用时替换数据根路径即可。

所有代码和文档优先在本地修改，再手动同步至 Z 盘；不自动启动训练或同步。
