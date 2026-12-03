---
AIGC:
    Label: "1"
    ContentProducer: 001191440300708461136T1XGW3
    ProduceID: 2f006c321ce56c6b2d3ad7159dc053b7_1db79997eee011f1aa8b525400dc9a98
    ReservedCode1: HAyJKz414CLkhoO3rmX/wSa75DVP4kOwwnN7AuSMCKbFvbRtwd6v7QnLvgO+PbN1eg+AQ63XSYygs9W3/PQNhfFceqEXoGJc8NqpoRYcCIjVLFHUZvZC02Tq/FrT1mUhKnnxRUMPGbRZDdSzVze0GMWzpkznj7x8wFfucmRg/S6tPchQ2UxR6bg0foY=
    ContentPropagator: 001191440300708461136T1XGW3
    PropagateID: 2f006c321ce56c6b2d3ad7159dc053b7_1db79997eee011f1aa8b525400dc9a98
    ReservedCode2: HAyJKz414CLkhoO3rmX/wSa75DVP4kOwwnN7AuSMCKbFvbRtwd6v7QnLvgO+PbN1eg+AQ63XSYygs9W3/PQNhfFceqEXoGJc8NqpoRYcCIjVLFHUZvZC02Tq/FrT1mUhKnnxRUMPGbRZDdSzVze0GMWzpkznj7x8wFfucmRg/S6tPchQ2UxR6bg0foY=
---

# results 实验目录索引

共 25 个实验目录 + `catalog/`、`data_audit/`。按用途分六组，目录名保持原样未做移动——`src/ucr_pipeline/ablation.py`、`baseline_simad.py` 中有 `Path(__file__).parent.parent.parent/'results'/<子目录>` 的硬编码推导，13 份 `docs/` 文档也引用了 `results/` 的具体子路径，重排目录会打断这些引用。

需要跨实验对比时看 `catalog/`；需要按类型收敛目录树时，先同步改上述代码默认值再移动。

---

## 一、双路主实验（正式结果，MSL/SMAP × seed）

| 目录 | 文件 | 体积 | 内容 |
|---|---:|---:|---|
| `reproduced_dualpath_seed42` | 33 | 11.4 MB | seed 42 复现结果，7 json + 18 npy + 每数据集 summary.md |
| `formal_dualpath_seed43` | 33 | 11.4 MB | seed 43 正式结果，同上结构 |
| `formal_dualpath_seed44` | 33 | 11.4 MB | seed 44 正式结果，同上结构 |

## 二、消融实验（verified_ablation_v3）

| 目录 | 文件 | 体积 | 内容 |
|---|---:|---:|---|
| `verified_ablation_v3_seed42` | 65 | 22.8 MB | 13 json + 36 npy + 4 份 per-variant summary.md（fixed_fusion / no_prototype 等） |
| `verified_ablation_v3_seed43` | 65 | 22.8 MB | 同上 |
| `verified_ablation_v3_seed44` | 65 | 22.8 MB | 同上 |

## 三、对齐基线（reconstruction baseline）

| 目录 | 文件 | 体积 | 内容 |
|---|---:|---:|---|
| `aligned_baseline_seed42` | 31 | 0.2 MB | MSL/SMAP 均值重构基线，7 json + 18 npy + 2 summary.md |
| `aligned_baseline_seed43` | 31 | 0.2 MB | 同上 |
| `aligned_baseline_seed44` | 31 | 0.2 MB | 同上 |

## 四、UCR 主线

| 目录 | 文件 | 体积 | 内容 |
|---|---:|---:|---|
| `ucr_decision_v3` | 195 | 70.8 MB | UCR 主线决策实验，最大目录（51 json + 96 npy） |
| `ucr_evidence_inventory` | 19 | 0.1 MB | UCR 证据盘点，含 130 类 reconstruction-only 汇总、demo 案例 |
| `ucr_pilot_v2` | 38 | 12.5 MB | UCR 预实验第二版（11 json + 18 npy） |
| `ucr_pilot_v1` | 13 | 4.3 MB | UCR 预实验第一版（4 json + 6 npy），已被 v2 覆盖 |
| `ucr_capacity_v1` | 26 | 8.3 MB | UCR 容量实验（8 json + 12 npy） |
| `ucr_probe` | 3 | 5.1 MB | 小样本探针，仅 `batch_summary.json` |

## 五、毕设重构与诊断

| 目录 | 文件 | 体积 | 内容 |
|---|---:|---:|---|
| `mv_bachelor_v1` | 25 | 14.1 MB | 多变量毕设实验主体（9 json + manifest） |
| `masked_control_v1` | 14 | 8.1 MB | 掩码对照实验（6 json + manifest） |
| `frozen_residual_prototypes_v1` | 13 | 4.0 MB | 冻结残差原型验证（5 json） |
| `bachelor_reconstruction_v2` | 7 | 4.2 MB | 毕设重构第二版（3 json + manifest） |
| `bachelor_statistics_v2` | 8 | 1.9 MB | 毕设统计量汇总（4 json） |
| `bachelor_scoring_diagnostic_v2` | 5 | 1.7 MB | 评分口径诊断（1 summary.json） |
| `supplementary_segments_v1` | 27 | 0.3 MB | 补充片段实验（2 json + manifest） |
| `bachelor_failure_diagnostic_v1` | 2 | 0 MB | 失败原因诊断，内容极少，为早期草稿 |

## 六、汇总与审计

| 目录 | 文件 | 体积 | 内容 |
|---|---:|---:|---|
| `catalog` | 24 | 0.1 MB | **跨实验汇总表**：`result_catalog.md` 汇总 33 条实验记录，另含 ablation/baseline seed summary 的 csv/json/md |
| `data_audit` | 3 | 0.3 MB | 数据审计清单：MV 与 UCR 的 dataset manifest |

---

## 阅读顺序建议

1. `catalog/result_catalog.md` — 先看全量指标总表（注意：33 条记录协议不完全一致，不可直接横比）
2. `catalog/ablation_seed_summary.md` / `baseline_seed_summary.csv` — 多 seed 汇总
3. 主实验 → 消融 → 基线，按上表一、二、三顺序逐层对照
4. UCR 主线看 `ucr_decision_v3`，其前置演进为 `ucr_pilot_v1` → `ucr_pilot_v2` → `ucr_capacity_v1`

## 遗留问题

- 25 个目录均无 README，本文件为唯一入口说明
- `ucr_pilot_v1` 已被 `ucr_pilot_v2` 取代，属可归档旧版（约 4.3 MB）
- `bachelor_failure_diagnostic_v1` 仅 2 个 json，最早草稿
- 同名同内容小文件（`results/` 各实验目录内独立产生的 summary）约 11.9 MB 重复，未处理
*（内容由AI生成，仅供参考）*
