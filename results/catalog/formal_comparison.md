# 开发片段对比表

协议：seed=42，训练区间 `[0,3000)`，测试区间 `[3000,6000)`；AP 为 average precision。

仅代表开发片段，不是全量数据集结论。主模型使用资产完整的新重跑；消融仅纳入 v3，并校验非目标配置一致。均值基线已对齐 window64/max/full 评分，历史逐点基线不用于本表。

| 数据集 | 方法 | Clean AUROC | Clean AP |
|---|---|---:|---:|
| SMAP | dualpath | 0.9999 | 0.9983 |
| SMAP | mean_reconstruction | 0.5562 | 0.0353 |
| SMAP | no_prototype | 1.0000 | 1.0000 |
| SMAP | fixed_fusion | 0.9998 | 0.9944 |
| MSL | dualpath | 0.6271 | 0.0239 |
| MSL | mean_reconstruction | 0.8450 | 0.0612 |
| MSL | no_prototype | 0.6187 | 0.0236 |
| MSL | fixed_fusion | 0.6336 | 0.0244 |

干预明细见 `formal_intervention_comparison.csv`。
