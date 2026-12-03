# 对比候选表

同一数据集、模型和 seed 出现多条记录时，保留全部记录并标记为 `duplicate_group`，不得直接平均。

| 数据集 | 模型 | seed | 状态 | AUROC | AP | 重复数 | 结果文件 |
|---|---|---:|---|---:|---:|---:|---|
| MSL | baseline | 42 | duplicate_group | 0.6315133739888287 | 0.02423307121932178 | 2 | `results\intervention_scan_d1_seed42\MSL_baseline_seed42.json` |
| MSL | baseline | 42 | duplicate_group | 0.6271497636377726 | 0.023946611887585015 | 2 | `results\reproduced_dualpath_seed42\MSL_baseline_seed42.json` |
| MSL | baseline | 43 | single_candidate | 0.6947380343485284 | 0.028760002938302054 | 1 | `results\formal_dualpath_seed43\MSL_baseline_seed43.json` |
| MSL | baseline | 44 | single_candidate | 0.662720341458471 | 0.02601059682224799 | 1 | `results\formal_dualpath_seed44\MSL_baseline_seed44.json` |
| MSL | fixed_fusion | 42 | single_candidate | 0.6336415282174175 | 0.024354914639359296 | 1 | `results\verified_ablation_v3_seed42\MSL_fixed_fusion_seed42.json` |
| MSL | mean_reconstruction_baseline | 42 | single_candidate | 0.8450441428068983 | 0.06123486532348599 | 1 | `results\aligned_baseline_seed42\MSL_results.json` |
| MSL | mean_reconstruction_baseline | 42 | single_candidate | 0.4405368671423717 | 0.026342616734388234 | 1 | `results\formal_baseline_seed42\MSL_results.json` |
| MSL | mean_reconstruction_baseline | 43 | single_candidate | 0.8450441428068983 | 0.06123486532348599 | 1 | `results\aligned_baseline_seed43\MSL_results.json` |
| MSL | mean_reconstruction_baseline | 43 | single_candidate | 0.4405368671423717 | 0.026342616734388234 | 1 | `results\formal_baseline_seed43\MSL_results.json` |
| MSL | mean_reconstruction_baseline | 44 | single_candidate | 0.8450441428068983 | 0.06123486532348599 | 1 | `results\aligned_baseline_seed44\MSL_results.json` |
| MSL | mean_reconstruction_baseline | 44 | single_candidate | 0.4405368671423717 | 0.026342616734388234 | 1 | `results\formal_baseline_seed44\MSL_results.json` |
| MSL | no_prototype | 42 | single_candidate | 0.6186609915887238 | 0.02363983727445699 | 1 | `results\verified_ablation_v3_seed42\MSL_no_prototype_seed42.json` |
| SMAP | baseline | 42 | single_candidate | 0.9736804885888782 | 0.8337219189727119 | 1 | `results\intervention_mvp_ep3\SMAP_baseline_seed42.json` |
| SMAP | baseline | 42 | single_candidate | 0.5627646049843609 | 0.35463452249713945 | 1 | `results\artifact_smoke3\SMAP_baseline_seed42.json` |
| SMAP | baseline | 42 | duplicate_group | 0.9997659166582585 | 0.9930426321523369 | 2 | `results\intervention_scan_d1_seed42\SMAP_baseline_seed42.json` |
| SMAP | baseline | 42 | duplicate_group | 0.9999475330440925 | 0.9982932833677531 | 2 | `results\reproduced_dualpath_seed42\SMAP_baseline_seed42.json` |
| SMAP | baseline | 43 | single_candidate | 0.9980385430329937 | 0.9560307986554047 | 1 | `results\formal_dualpath_seed43\SMAP_baseline_seed43.json` |
| SMAP | baseline | 44 | single_candidate | 0.9990111996771265 | 0.972233320820652 | 1 | `results\formal_dualpath_seed44\SMAP_baseline_seed44.json` |
| SMAP | consistency | 42 | duplicate_group | 0.9355962712954035 | 0.7685396204952474 | 5 | `results\intervention_mvp_augmentation_ep3\SMAP_consistency_seed42.json` |
| SMAP | consistency | 42 | duplicate_group | 0.9817936354869816 | 0.8775435499425808 | 5 | `results\intervention_mvp_ep3\SMAP_consistency_seed42.json` |
| SMAP | consistency | 42 | duplicate_group | 0.9180585020893604 | 0.5502750930345396 | 5 | `results\intervention_mvp_normalized_ep3\SMAP_consistency_seed42.json` |
| SMAP | consistency | 42 | duplicate_group | 0.04806171648987465 | 0.04573702049429369 | 5 | `results\intervention_scan_smoke\SMAP_consistency_seed42.json` |
| SMAP | consistency | 42 | duplicate_group | 0.10658952105432336 | 0.046591547746530064 | 5 | `results\intervention_scan_smoke_gentle\SMAP_consistency_seed42.json` |
| SMAP | fixed_fusion | 42 | single_candidate | 0.9998264554535364 | 0.9944072324947594 | 1 | `results\verified_ablation_v3_seed42\SMAP_fixed_fusion_seed42.json` |
| SMAP | mean_reconstruction_baseline | 42 | single_candidate | 0.4944385026737968 | 0.03968696250429996 | 1 | `results\baseline_smoke\SMAP_results.json` |
| SMAP | mean_reconstruction_baseline | 42 | single_candidate | 0.5562062354959136 | 0.03533615238281952 | 1 | `results\aligned_baseline_seed42\SMAP_results.json` |
| SMAP | mean_reconstruction_baseline | 42 | single_candidate | 0.48902835233578856 | 0.027884989267206874 | 1 | `results\formal_baseline_seed42\SMAP_results.json` |
| SMAP | mean_reconstruction_baseline | 43 | single_candidate | 0.5562062354959136 | 0.03533615238281952 | 1 | `results\aligned_baseline_seed43\SMAP_results.json` |
| SMAP | mean_reconstruction_baseline | 43 | single_candidate | 0.48902835233578856 | 0.027884989267206874 | 1 | `results\formal_baseline_seed43\SMAP_results.json` |
| SMAP | mean_reconstruction_baseline | 44 | single_candidate | 0.5562062354959136 | 0.03533615238281952 | 1 | `results\aligned_baseline_seed44\SMAP_results.json` |
| SMAP | mean_reconstruction_baseline | 44 | single_candidate | 0.48902835233578856 | 0.027884989267206874 | 1 | `results\formal_baseline_seed44\SMAP_results.json` |
| SMAP | no_prototype | 42 | single_candidate | 1.0 | 1.0 | 1 | `results\verified_ablation_v3_seed42\SMAP_no_prototype_seed42.json` |
| SMAP | unknown | 42 | single_candidate | 0.7333333333333333 | 0.2517684829984872 | 1 | `results\intervention_scan_smoke\SMAP_seed42.json` |
