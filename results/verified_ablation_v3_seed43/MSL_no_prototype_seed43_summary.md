# MSL · no_prototype · seed 43

## Clean 指标

- AUROC: `0.6481272838910052`
- AP（结果字段 auprc）: `0.025172486494351703`

## 数据范围

- train: `[0, 3000]`; test: `[3000, 6000]`
- 通道数: `55`; 异常点数: `57`

## 评估协议

- window=64, aggregate=max, pool=max
- normalization: test transformed with training per-channel statistics

指标明细见同目录下的 `*_metrics.csv`，训练曲线见 `*_train_losses.csv`。
