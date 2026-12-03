# SMAP · reconstruction_baseline · seed 43

## Clean 指标

- AUROC: `0.5562062354959136`
- AP（结果字段 auprc）: `0.03533615238281952`

## 数据范围

- train: `[0, 3000]`; test: `[3000, 6000]`
- 通道数: `25`; 异常点数: `85`

## 评估协议

- window=64, aggregate=max, pool=max
- normalization: test transformed with training per-channel statistics

指标明细见同目录下的 `*_metrics.csv`，训练曲线见 `*_train_losses.csv`。
